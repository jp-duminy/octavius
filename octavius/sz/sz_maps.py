"""

Thermal and kinetic Sunyaev-Zel'dovich maps of the gas around a halo: the Compton-y map, its y-weighted electron
temperature, the kinetic SZ map b = tau v_los / c, and the Thomson optical depth tau.

Every gas particle contributes sigma_T N_e k T_e / (m_e c^2) to y, sigma_T N_e v_los / c to b and sigma_T N_e to tau,
with N_e its number of electrons, spread over the pixels with the projected SPH kernel and divided by the pixel area.
This follows TT_model and TK_model of pymsz by Weiguang Cui (https://github.com/weiguangcui/pymsz), reimplemented on
Octavius's gas reading with a numba projection. The SZ images at any frequency, the FITS files and the mock telescope
observations (octavius.sz.pymsz.telescope) use pymsz's code, included with his permission.

The maps are non-relativistic (pymsz's SZpack corrections are not included), and b is positive for gas moving towards
the observer, who looks along the line of sight from +infinity.

"""

# type checking (semantic)
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from astropy.cosmology import FLRW

    from ..xray import XrayGas

# default libraries
from dataclasses import dataclass, replace

# other packages
import numpy as np
from numba import get_num_threads, njit, prange

# internal imports
from ..log import get_logger
from ..photometry.photometry_helpers import KERNEL_INT_MAP, build_interpolation_table
from ..version import __version__
from .pymsz import sz_spectra
from .pymsz.sz_spectra import C_KMS, KB_KEV, KPC, ME_KEV, MP, SIGMA_T, TCMB

logger = get_logger()

# gas quantities needed for the SZ maps, and those read when the snapshot has them
SZ_GAS_COLUMNS = ["pos", "vel", "mass", "temperature", "smoothing_length", "metallicity", "helium_fraction"]
OPTIONAL_SZ_GAS_COLUMNS = ["electron_abundance", "sfr", "wind_delay_time"]

COMPONENTS = ("total", "thermal", "kinetic")
FOOTPRINT_PIXELS_FOR_ANALYTIC_NORMALISATION = 64  # wider kernels are normalised by their area instead of their sum


def electron_numbers(
    masses: np.ndarray,
    metallicities: np.ndarray,
    helium_fractions: np.ndarray,
    electron_abundances: np.ndarray | None,
    solar_mass_g: float,
) -> np.ndarray:
    """
    Returns the number of electrons of each gas particle (masses in Msun): n_e / n_H times the number of hydrogen atoms
    if the snapshot gives the electron abundance n_e / n_H, else that of fully ionised hydrogen and helium.

    AI-generated: claude-opus-5-5
    """
    hydrogen_fractions = 1.0 - metallicities - helium_fractions
    hydrogen_atoms = hydrogen_fractions * masses * solar_mass_g / MP

    if electron_abundances is None:
        return hydrogen_atoms * (1.0 + 0.5 * helium_fractions / hydrogen_fractions)

    return hydrogen_atoms * electron_abundances


def rotation_matrix(axis: str | np.ndarray | list[float]) -> np.ndarray:
    """
    Returns the matrix R that turns positions into image coordinates, new = pos @ R, with the line of sight along the
    third axis. As pymsz's rotate_data, axis is 'x' (image plane (y, z)), 'y' (image plane (x, z)) or 'z' (image
    plane (x, y)); the angles [alpha, beta, gamma] in degrees of the rotations around the x, y and z axes; or a 3x3
    rotation matrix.

    AI-generated: claude-opus-5-5
    """
    if isinstance(axis, str):
        permutations = {
            "x": [[0.0, 0.0, 1.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]],
            "y": [[1.0, 0.0, 0.0], [0.0, 0.0, 1.0], [0.0, 1.0, 0.0]],
            "z": [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]],
        }
        if axis.lower() not in permutations:
            raise ValueError(f"axis must be 'x', 'y', 'z', three angles or a 3x3 matrix, not '{axis}'.")
        return np.array(permutations[axis.lower()])

    axis = np.asarray(axis, dtype=np.float64)
    if axis.shape == (3, 3):
        return axis
    if axis.shape != (3,):
        raise ValueError(f"axis must be 'x', 'y', 'z', three angles or a 3x3 matrix, not shape {axis.shape}.")

    # rotation matrix of pymsz (http://inside.mines.edu/fs_home/gmurray/ArbitraryAxisRotation/)
    sin_a, sin_b, sin_g = np.sin(np.radians(axis))
    cos_a, cos_b, cos_g = np.cos(np.radians(axis))
    return np.array(
        [
            [cos_b * cos_g, cos_g * sin_a * sin_b - cos_a * sin_g, cos_a * cos_g * sin_b + sin_a * sin_g],
            [cos_b * sin_g, cos_a * cos_g + sin_a * sin_b * sin_g, cos_a * sin_b * sin_g - cos_g * sin_a],
            [-sin_b, cos_b * sin_a, cos_a * cos_b],
        ]
    )


@njit(cache=True)
def _projected_kernel(q: float, kernel_table: np.ndarray) -> float:
    """
    Linearly interpolates the projected kernel table at q = (impact parameter) / (smoothing length); zero for q >= 1.

    AI-generated: claude-opus-5-5
    """
    if q >= 1.0:
        return 0.0
    n_bins = len(kernel_table) - 1
    position = q * n_bins
    index = min(int(position), n_bins - 1)
    fraction = position - index
    return (1.0 - fraction) * kernel_table[index] + fraction * kernel_table[index + 1]


@njit(cache=True, parallel=True)
def project_onto_grid(
    image_x: np.ndarray,
    image_y: np.ndarray,
    smoothing_lengths: np.ndarray,
    weights: np.ndarray,
    n_pixels: int,
    pixel_size: float,
    kernel_table: np.ndarray,
    n_chunks: int,
) -> np.ndarray:
    """
    Spreads each particle's weights (n_particles, n_maps) over the square grid of n_pixels x n_pixels pixels centred
    on the origin, with the projected SPH kernel evaluated at the pixel centres. Each particle's kernel values are
    normalised to sum to one over its whole footprint (including pixels off the grid), so the weights are conserved;
    a particle that covers no pixel centre goes into the pixel it lies in. Returns the maps (n_maps, row = y,
    column = x), summed over the particles.

    AI-generated: claude-opus-5-5
    """
    n_particles, n_maps = weights.shape
    half_width = 0.5 * n_pixels * pixel_size
    chunk_size = (n_particles + n_chunks - 1) // n_chunks
    partial_maps = np.zeros((n_chunks, n_maps, n_pixels, n_pixels))

    for chunk in prange(n_chunks):
        for p in range(chunk * chunk_size, min(n_particles, (chunk + 1) * chunk_size)):
            x = image_x[p] + half_width  # from the grid's corner
            y = image_y[p] + half_width
            h = smoothing_lengths[p]

            # pixels whose centres ((i + 1/2) pixel_size) lie within h of the particle
            i_low = int(np.ceil((x - h) / pixel_size - 0.5))
            i_high = int(np.floor((x + h) / pixel_size - 0.5))
            j_low = int(np.ceil((y - h) / pixel_size - 0.5))
            j_high = int(np.floor((y + h) / pixel_size - 0.5))

            total = 0.0
            if i_high - i_low > FOOTPRINT_PIXELS_FOR_ANALYTIC_NORMALISATION:
                total = (h / pixel_size) ** 2  # the table integrates to one over the unit disc
            else:
                for i in range(i_low, i_high + 1):
                    dx = (i + 0.5) * pixel_size - x
                    for j in range(j_low, j_high + 1):
                        dy = (j + 0.5) * pixel_size - y
                        total += _projected_kernel(np.sqrt(dx * dx + dy * dy) / h, kernel_table)

            if total <= 0.0:  # smaller than a pixel and between pixel centres
                i = int(np.floor(x / pixel_size))
                j = int(np.floor(y / pixel_size))
                if 0 <= i < n_pixels and 0 <= j < n_pixels:
                    for m in range(n_maps):
                        partial_maps[chunk, m, j, i] += weights[p, m]
                continue

            for i in range(max(i_low, 0), min(i_high, n_pixels - 1) + 1):
                dx = (i + 0.5) * pixel_size - x
                for j in range(max(j_low, 0), min(j_high, n_pixels - 1) + 1):
                    dy = (j + 0.5) * pixel_size - y
                    kernel = _projected_kernel(np.sqrt(dx * dx + dy * dy) / h, kernel_table) / total
                    if kernel > 0.0:
                        for m in range(n_maps):
                            partial_maps[chunk, m, j, i] += weights[p, m] * kernel

    return partial_maps.sum(axis=0)


@dataclass(frozen=True)
class SZMaps:
    """
    Thermal and kinetic SZ maps of a halo, indexed [row = y, column = x] of the image plane, with the line of sight
    along the third axis of the rotation.

    - compton_y: Compton y
    - y_weighted_temperature: y-weighted electron temperature (keV; 0 where y = 0)
    - kinetic_b: b = tau v_los / c, positive for gas moving towards the observer (Delta T_kSZ = T_CMB b)
    - optical_depth: Thomson optical depth tau

    Pixel sizes are in physical kpc at the snapshot time and in arcsec at the observed redshift (nan at redshift 0).
    component chooses what sz_maps() (and so a Telescope) sees: "total" (tSZ + kSZ), "thermal" or "kinetic"; the
    thermal and kinetic properties return copies with the component set.

    AI-generated: claude-opus-5-5
    """

    compton_y: np.ndarray
    y_weighted_temperature: np.ndarray
    kinetic_b: np.ndarray
    optical_depth: np.ndarray
    pixel_kpc: float
    pixel_arcsec: float
    redshift: float  # at which the halo is observed
    snapshot_redshift: float
    halo_index: int
    centre: np.ndarray  # physical kpc
    r500: float  # physical kpc
    rotation: np.ndarray  # new positions = pos @ rotation
    bulk_velocity: np.ndarray  # km/s, subtracted from the gas velocities (zeros if not)
    sky_position: tuple[float, float] = (194.95, 27.98)  # (RA, Dec) of the image centre in degrees, for the WCS
    cmb_temperature: float = TCMB
    component: str = "total"
    n_particles: int = 0  # gas particles projected
    electron_abundance_from_snapshot: bool = False  # else the gas is taken to be fully ionised

    # the names of the sky interface of pymsz's Telescope.observe
    @property
    def ar(self) -> float:
        return self._angular_pixel()

    @property
    def Tcmb(self) -> float:
        return self.cmb_temperature

    @property
    def sp(self) -> tuple[float, float]:
        return self.sky_position

    @property
    def red(self) -> float:
        return self.redshift

    @property
    def n_pixels(self) -> int:
        return self.compton_y.shape[0]

    @property
    def thermal(self) -> SZMaps:
        return replace(self, component="thermal")

    @property
    def kinetic(self) -> SZMaps:
        return replace(self, component="kinetic")

    def _angular_pixel(self) -> float:
        if not np.isfinite(self.pixel_arcsec):
            raise ValueError("The maps have no angular pixel size: make them with a redshift above 0.")
        return self.pixel_arcsec

    def sz_maps(self, freqs: float | np.ndarray, unit: str = "MJy/sr") -> np.ndarray:
        """
        Returns the SZ images (of self.component) at the observed frequencies freqs (GHz), shape (n_freqs, n_pixels,
        n_pixels), in unit: 'MJy/sr' (Delta I_nu, default), 'Jy/pixel', 'K' or 'uK' (Delta T_CMB), or 'Dn' (photon
        occupation number Delta n). This is the interface used by Telescope.observe.

        AI-generated: claude-opus-5-5
        """
        if self.component not in COMPONENTS:
            raise ValueError(f"component must be one of {COMPONENTS}, not '{self.component}'.")
        freqs = np.atleast_1d(np.asarray(freqs, dtype=np.float64))
        x = sz_spectra.freq_to_x(freqs, self.cmb_temperature)

        occupation = np.zeros((len(freqs),) + self.compton_y.shape)
        if self.component in ("total", "thermal"):
            occupation += sz_spectra.tsz_nonrel(x)[:, None, None] * self.compton_y[None]
        if self.component in ("total", "kinetic"):
            occupation += sz_spectra.ksz_nonrel(x)[:, None, None] * self.kinetic_b[None]

        pixel_arcsec = self._angular_pixel() if unit == "Jy/pixel" else None
        return sz_spectra.dn_to_unit(occupation, freqs, unit, self.cmb_temperature, pixel_arcsec)

    def integrated_y(self, radius_kpc: float) -> float:
        """
        Returns the integrated Compton Y (physical Mpc^2, i.e. D_A^2 times the solid-angle integral) of the pixels
        whose centres lie within radius_kpc (physical) of the image centre: a cylinder along the line of sight.

        AI-generated: claude-opus-5-5
        """
        centres = (np.arange(self.n_pixels) + 0.5 - 0.5 * self.n_pixels) * self.pixel_kpc
        within = centres[None, :] ** 2 + centres[:, None] ** 2 <= radius_kpc**2
        return float(self.compton_y[within].sum() * self.pixel_kpc**2 * 1.0e-6)

    def write_fits(
        self, filename: str, freqs: np.ndarray | None = None, unit: str = "MJy/sr", overwrite: bool = False
    ) -> None:
        """
        Writes the maps to a FITS file with a tangent-plane WCS, in pymsz's layout. With freqs (GHz), the primary HDU
        holds the SZ images (of self.component) in unit, shape [n_freqs, n_pixels, n_pixels] with the frequencies in
        the FREQn keywords (readable by SkyMaps.from_fits), and the maps are extensions YSZ, TEY, BSZ and TAU;
        without, the primary HDU is the Compton-y map.

        AI-generated: claude-opus-5-5
        """
        import astropy.io.fits as fits
        from astropy.time import Time

        if not filename.endswith(".fits"):
            filename += ".fits"

        def add_wcs(header: fits.Header, pixel_value: str, comment: str) -> None:
            pixel_degrees = self.pixel_arcsec / 3600.0 if np.isfinite(self.pixel_arcsec) else 0.0
            header["RADESYS"] = ("ICRS", "International Celestial Ref. System")
            header["CTYPE1"] = ("RA---TAN", "Coordinate type")
            header["CTYPE2"] = ("DEC--TAN", "Coordinate type")
            header["CUNIT1"] = ("deg", "Units")
            header["CUNIT2"] = ("deg", "Units")
            header["CRPIX1"] = (0.5 * (self.n_pixels + 1), "X of reference pixel (image centre)")
            header["CRPIX2"] = (0.5 * (self.n_pixels + 1), "Y of reference pixel (image centre)")
            header["CRVAL1"] = (float(self.sky_position[0]), "RA of reference pixel (deg)")
            header["CRVAL2"] = (float(self.sky_position[1]), "Dec of reference pixel (deg)")
            header["CD1_1"] = (-pixel_degrees, "RA deg per column pixel")
            header["CD1_2"] = (0.0, "RA deg per row pixel")
            header["CD2_1"] = (0.0, "Dec deg per column pixel")
            header["CD2_2"] = (pixel_degrees, "Dec deg per row pixel")
            header["PIXVAL"] = (pixel_value, comment)

        maps = [
            ("YSZ", self.compton_y, "y", "Compton y parameter"),
            ("TEY", self.y_weighted_temperature, "keV", "Compton-y weighted electron temperature"),
            ("BSZ", self.kinetic_b, "tau*v/c", "tau v_los/c, >0 towards observer"),
            ("TAU", self.optical_depth, "tau", "Thomson optical depth"),
        ]
        if freqs is not None:
            freqs = np.atleast_1d(np.asarray(freqs, dtype=np.float64))
            primary = fits.PrimaryHDU(np.asarray(self.sz_maps(freqs, unit), dtype=np.float32))
            add_wcs(primary.header, unit, "SZ signal, frequencies in FREQn keywords (GHz)")
            primary.header["CTYPE3"] = ("FREQ-TAB", "frequency index, see FREQn keywords")
            for k, frequency in enumerate(freqs):
                primary.header[f"FREQ{k + 1}"] = (float(frequency), f"frequency (GHz) of plane {k + 1}")
            primary.header["SZCOMP"] = (self.component, "SZ component of the images")
            extensions = maps
        else:
            primary = fits.PrimaryHDU(np.asarray(self.compton_y, dtype=np.float32))
            add_wcs(primary.header, "y", "Compton y parameter")
            extensions = maps[1:]

        header = primary.header
        header["TCMB"] = (float(self.cmb_temperature), "CMB temperature (K) used for x and units")
        header["HALO"] = (int(self.halo_index), "Octavius halo index")
        for k in range(3):
            header[f"RCVAL{k + 1}"] = (float(self.centre[k]), "halo centre (physical kpc)")
        header["R500"] = (float(self.r500), "halo r500c (physical kpc)")
        header["PSIZE"] = (float(self.pixel_kpc), "pixel size (physical kpc at the snapshot time)")
        header["AGLRES"] = (float(self.pixel_arcsec), "pixel size (arcsec)")
        header["REDSHIFT"] = (float(self.redshift), "redshift at which the halo is observed")
        header["SNAPZ"] = (float(self.snapshot_redshift), "redshift of the snapshot")
        header["ORIGIN"] = ("Octavius (SZ maps after pymsz)", "github.com/weiguangcui/pymsz")
        header["VERSION"] = (__version__, "Octavius version")
        header["DATE-OBS"] = Time.now().tt.isot

        hdus = [primary]
        for name, data, pixel_value, comment in extensions:
            extension = fits.ImageHDU(np.asarray(data, dtype=np.float32), name=name)
            add_wcs(extension.header, pixel_value, comment)
            hdus.append(extension)
        fits.HDUList(hdus).writeto(filename, overwrite=overwrite)


def make_sz_maps(
    gas: XrayGas,
    cosmology: FLRW,
    solar_mass_g: float,
    n_pixels: int = 500,
    half_width_kpc: float | None = None,
    pixel_arcsec: float | None = None,
    redshift: float | None = None,
    axis: str | np.ndarray | list[float] = "z",
    depth_kpc: float | None = None,
    subtract_bulk_velocity: bool = True,
    exclude_star_forming: bool = False,
    exclude_winds: bool = False,
    kernel_type: str = "CUBIC",
    interpolation_bins: int = 5000,
    sky_position: tuple[float, float] = (194.95, 27.98),
) -> SZMaps:
    """
    Projects the gas around a halo (from OctaviusAnalyser.get_xray_gas, with the SZ columns) into SZ maps.

    The pixel size is pixel_arcsec at the observed redshift (the snapshot's by default) if given, else 2 half_width_kpc
    / n_pixels (physical kpc; half_width_kpc defaults to the gas region's radius). depth_kpc keeps only the gas within
    that distance of the centre along the line of sight. With subtract_bulk_velocity, the mass-weighted mean velocity
    of the gas within r500c is subtracted before the kinetic map is made, as pymsz removes the halo's bulk motion.

    AI-generated: claude-opus-5-5
    """
    columns = gas.columns
    observed_redshift = gas.redshift if redshift is None else float(redshift)
    arcsec_per_kpc = cosmology.arcsec_per_kpc_proper(observed_redshift).value if observed_redshift > 0 else np.nan

    if pixel_arcsec is not None:
        if not observed_redshift > 0:
            raise ValueError("pixel_arcsec needs a redshift above 0: give the redshift at which the halo is observed.")
        pixel_kpc = pixel_arcsec / arcsec_per_kpc
    else:
        if half_width_kpc is None:
            half_width_kpc = gas.region_radius if gas.region_radius > 0 else 5.0 * gas.r500
        pixel_kpc = 2.0 * half_width_kpc / n_pixels
        pixel_arcsec = pixel_kpc * arcsec_per_kpc

    keep = np.ones(gas.n_particles, dtype=bool)
    if exclude_star_forming and "sfr" in columns:
        keep &= columns["sfr"] <= 0.0
    if exclude_winds and "wind_delay_time" in columns:
        keep &= columns["wind_delay_time"] <= 0.0

    offsets = columns["pos"] - gas.centre
    velocities = columns["vel"]
    bulk_velocity = np.zeros(3)
    if subtract_bulk_velocity:
        within_r500 = keep & (np.sum(offsets**2, axis=1) <= gas.r500**2)
        if np.any(within_r500):
            bulk_velocity = np.average(velocities[within_r500], weights=columns["mass"][within_r500], axis=0)

    rotation = rotation_matrix(axis)
    image_positions = offsets @ rotation
    line_of_sight_velocities = (velocities - bulk_velocity) @ rotation[:, 2]

    half_width = 0.5 * n_pixels * pixel_kpc
    smoothing_lengths = columns["smoothing_length"]
    keep &= (np.abs(image_positions[:, 0]) < half_width + smoothing_lengths) & (
        np.abs(image_positions[:, 1]) < half_width + smoothing_lengths
    )
    if depth_kpc is not None:
        keep &= np.abs(image_positions[:, 2]) <= depth_kpc

    n_electrons = electron_numbers(
        masses=columns["mass"][keep],
        metallicities=columns["metallicity"][keep],
        helium_fractions=columns["helium_fraction"][keep],
        electron_abundances=columns["electron_abundance"][keep] if "electron_abundance" in columns else None,
        solar_mass_g=solar_mass_g,
    )
    temperatures_kev = columns["temperature"][keep] * KB_KEV
    thomson_areas = SIGMA_T * n_electrons  # cm^2

    # y, y T_e, b and tau per particle times the pixel area; the y T_e map is divided by y afterwards
    weights = np.empty((len(n_electrons), 4))
    weights[:, 0] = thomson_areas * temperatures_kev / ME_KEV
    weights[:, 1] = weights[:, 0] * temperatures_kev
    weights[:, 2] = thomson_areas * line_of_sight_velocities[keep] / C_KMS
    weights[:, 3] = thomson_areas

    kernel_table = build_interpolation_table(n_bins=interpolation_bins, kernel_type=KERNEL_INT_MAP[kernel_type])
    logger.info(
        f"Projecting {len(n_electrons):,} gas particles of halo {gas.halo_index} onto {n_pixels} x {n_pixels} pixels "
        f"of {pixel_kpc:.3g} kpc."
    )
    maps = project_onto_grid(
        image_x=np.ascontiguousarray(image_positions[keep, 0]),
        image_y=np.ascontiguousarray(image_positions[keep, 1]),
        smoothing_lengths=np.ascontiguousarray(smoothing_lengths[keep]),
        weights=weights,
        n_pixels=n_pixels,
        pixel_size=pixel_kpc,
        kernel_table=kernel_table,
        n_chunks=get_num_threads(),
    )
    maps /= (pixel_kpc * KPC) ** 2

    compton_y = maps[0]
    y_weighted_temperature = np.divide(maps[1], compton_y, out=np.zeros_like(compton_y), where=compton_y > 0)

    return SZMaps(
        compton_y=compton_y,
        y_weighted_temperature=y_weighted_temperature,
        kinetic_b=maps[2],
        optical_depth=maps[3],
        pixel_kpc=float(pixel_kpc),
        pixel_arcsec=float(pixel_arcsec),
        redshift=observed_redshift,
        snapshot_redshift=gas.redshift,
        halo_index=gas.halo_index,
        centre=gas.centre,
        r500=gas.r500,
        rotation=rotation,
        bulk_velocity=bulk_velocity,
        sky_position=tuple(sky_position),
        n_particles=int(np.sum(keep)),
        electron_abundance_from_snapshot="electron_abundance" in columns,
    )
