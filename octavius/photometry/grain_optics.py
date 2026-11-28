"""

Optical properties of dust grains, for extinction computed from a simulation's own grain-size bins.

Contains:

- a reader for B. T. Draine's tables of absorption and scattering efficiencies Q_abs(a, lambda) and Q_sca(a, lambda)
  for spherical grains, and a function to convert them into the HDF5 table shipped with Octavius;
- grain_opacities(), which turns a set of grain-size bins (radius and material per bin) into mass extinction and
  absorption coefficients kappa(lambda) per bin, for single-size bins.

The shipped table (data/draine_grain_optics.hdf5) contains graphite (Draine & Lee 1984; Laor & Draine 1993, the
1/3-2/3 approximation for its anisotropy) and smoothed astronomical silicate (Weingartner & Draine 2001), for 81 radii
from 0.001 to 10 micron and 241 wavelengths from 0.001 to 1000 micron. The original tables are from
https://www.astro.princeton.edu/~draine/dust/dust.diel.html

"""

# default libraries
from importlib.resources import files
from pathlib import Path

# other packages
import h5py
import numpy as np

# grain material in the snapshot -> optical material in the table
GRAIN_OPTICS_TABLE = Path(str(files("octavius").joinpath("data", "draine_grain_optics.hdf5")))
MATERIAL_OPTICS = {
    "carbonaceous": "graphite",
    "silicate": "silicate",
}

MICRON_TO_CM = 1.0e-4
ANGSTROM_TO_MICRON = 1.0e-4


def read_draine_q_table(table_path: Path) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """
    Reads one of Draine's text tables of grain efficiencies (e.g. Gra_81, suvSil_81). Each block of the file is one
    grain radius, listing wavelength, Q_abs, Q_sca and g = <cos theta> from long to short wavelengths. Returns:

    - radii: (n_radii) grain radii in micron, ascending
    - wavelengths: (n_wavelengths) wavelengths in micron, ascending
    - q_abs: (n_radii, n_wavelengths) absorption efficiencies
    - q_sca: (n_radii, n_wavelengths) scattering efficiencies

    AI-generated: claude-opus-5-5
    """
    lines = Path(table_path).read_text().splitlines()

    n_radii = int(lines[3].split()[0])
    n_wavelengths = int(lines[4].split()[0])

    radii = np.empty(n_radii)
    rows = np.empty((n_radii, n_wavelengths, 4))

    line_idx = 5
    for radius_idx in range(n_radii):
        while "radius(micron)" not in lines[line_idx]:  # skip blank lines between blocks
            line_idx += 1

        radii[radius_idx] = float(lines[line_idx].split()[0])
        line_idx += 2  # skip the radius line and the column header

        for wavelength_idx in range(n_wavelengths):
            rows[radius_idx, wavelength_idx] = [float(value) for value in lines[line_idx].split()]
            line_idx += 1

    rows = rows[:, ::-1, :]  # the file lists long to short wavelengths
    wavelengths = rows[0, :, 0]

    return radii, wavelengths, rows[:, :, 1], rows[:, :, 2]


def write_grain_optics_table(graphite_path: Path, silicate_path: Path, output_path: Path) -> None:
    """
    Converts Draine's graphite and silicate efficiency tables into the HDF5 table used by Octavius.

    Parameters
    ----------
    graphite_path: Path
        Draine's graphite table (Gra_81).
    silicate_path: Path
        Draine's smoothed astronomical silicate table (suvSil_81).
    output_path: Path
        The HDF5 file to write.

    AI-generated: claude-opus-5-5
    """
    with h5py.File(output_path, "w") as f:
        f.attrs["source"] = "B. T. Draine, https://www.astro.princeton.edu/~draine/dust/dust.diel.html"

        for material, table_path in (("graphite", graphite_path), ("silicate", silicate_path)):
            radii, wavelengths, q_abs, q_sca = read_draine_q_table(table_path=table_path)

            group = f.create_group(material)
            group.attrs["source_file"] = Path(table_path).name
            group.create_dataset("radii_micron", data=radii)
            group.create_dataset("wavelengths_micron", data=wavelengths)
            group.create_dataset("q_abs", data=q_abs.astype(np.float32), compression="gzip", shuffle=True)
            group.create_dataset("q_sca", data=q_sca.astype(np.float32), compression="gzip", shuffle=True)


def grain_opacities(
    radii_micron: np.ndarray,
    materials: list[str],
    grain_density: float,
    wavelengths_angstrom: np.ndarray,
    table_path: Path = GRAIN_OPTICS_TABLE,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Computes the mass extinction and absorption coefficients of single-size grain bins,
    kappa(lambda) = 3 Q(a, lambda) / (4 rho a), in cm^2 per gram of dust.

    Efficiencies are interpolated linearly in log(radius) and log(wavelength) for each material; outside the table's
    wavelength range they are held at the values at its ends.

    Parameters
    ----------
    radii_micron: np.ndarray
        (n_bins) grain radius of each bin, in micron.
    materials: list[str]
        (n_bins) material of each bin: 'carbonaceous' or 'silicate'.
    grain_density: float
        Density of the grain material in g/cm^3 (the simulation's value, for consistency with its grain numbers).
    wavelengths_angstrom: np.ndarray
        (n_wavelengths) rest-frame wavelengths in Angstrom.
    table_path: Path, optional
        The grain optics table (defaults to the one shipped with Octavius).

    Returns
    -------
    kappa_ext, kappa_abs: tuple[np.ndarray, np.ndarray]
        (n_bins, n_wavelengths) mass extinction and absorption coefficients in cm^2/g.

    AI-generated: claude-opus-5-5
    """
    log_wavelengths = np.log10(wavelengths_angstrom * ANGSTROM_TO_MICRON)
    n_bins = len(radii_micron)

    kappa_ext = np.empty((n_bins, len(wavelengths_angstrom)))
    kappa_abs = np.empty((n_bins, len(wavelengths_angstrom)))

    with h5py.File(table_path, "r") as f:
        for bin_idx in range(n_bins):
            group = f[MATERIAL_OPTICS[materials[bin_idx]]]
            log_table_radii = np.log10(group["radii_micron"][:])
            log_table_wavelengths = np.log10(group["wavelengths_micron"][:])
            q_abs_table = group["q_abs"][:].astype(np.float64)
            q_sca_table = group["q_sca"][:].astype(np.float64)

            log_radius = np.log10(radii_micron[bin_idx])
            if log_radius < log_table_radii[0] - 1e-6 or log_radius > log_table_radii[-1] + 1e-6:
                raise ValueError(
                    f"Grain radius {radii_micron[bin_idx]} micron lies outside the optics table "
                    f"({10 ** log_table_radii[0]:.3g}-{10 ** log_table_radii[-1]:.3g} micron)."
                )

            # interpolate between the two neighbouring table radii, in log space
            upper = int(np.clip(np.searchsorted(log_table_radii, log_radius), 1, len(log_table_radii) - 1))
            weight = (log_radius - log_table_radii[upper - 1]) / (log_table_radii[upper] - log_table_radii[upper - 1])

            q_per_radius = []
            for q_table in (q_abs_table, q_sca_table):
                log_q = (1.0 - weight) * np.log10(np.maximum(q_table[upper - 1], 1e-300)) + weight * np.log10(
                    np.maximum(q_table[upper], 1e-300)
                )
                q_per_radius.append(10.0 ** np.interp(log_wavelengths, log_table_wavelengths, log_q))

            q_abs, q_sca = q_per_radius
            mass_per_area = 4.0 * grain_density * radii_micron[bin_idx] * MICRON_TO_CM / 3.0  # g/cm^2 per unit Q

            kappa_abs[bin_idx] = q_abs / mass_per_area
            kappa_ext[bin_idx] = (q_abs + q_sca) / mass_per_area

    return kappa_ext, kappa_abs


def galaxy_extinction_curves(
    grain_masses: np.ndarray,
    offsets: np.ndarray,
    kappa_ext: np.ndarray,
    kappa_abs: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Computes the opacity of each galaxy's dust, weighting each grain-size bin's opacity by the galaxy's dust mass in
    that bin. This is the extinction law of the galaxy's grain mixture, independent of where the dust lies relative to
    the stars.

    Parameters
    ----------
    grain_masses: np.ndarray
        (n_gas, n_bins) dust mass per grain-size bin of the galaxies' gas, concatenated galaxy by galaxy.
    offsets: np.ndarray
        (n_galaxies + 1) offsets such that grain_masses[offsets[i] : offsets[i + 1]] belongs to galaxy i.
    kappa_ext, kappa_abs: np.ndarray
        (n_bins, n_wavelengths) mass extinction and absorption coefficients of each bin, in cm^2/g.

    Returns
    -------
    galaxy_kappa_ext, galaxy_kappa_abs: np.ndarray
        (n_galaxies, n_wavelengths) mass extinction and absorption coefficients of each galaxy's dust, in cm^2/g
        (NaN for galaxies without dust in the bins).
    galaxy_grain_masses: np.ndarray
        (n_galaxies, n_bins) the dust mass in each bin, summed over each galaxy's gas.

    AI-generated: claude-opus-5-5
    """
    n_galaxies = len(offsets) - 1
    galaxy_grain_masses = np.zeros((n_galaxies, grain_masses.shape[1]))

    for galaxy_idx in range(n_galaxies):
        galaxy_grain_masses[galaxy_idx] = grain_masses[offsets[galaxy_idx] : offsets[galaxy_idx + 1]].sum(axis=0)

    total_dust = galaxy_grain_masses.sum(axis=1, keepdims=True)
    with np.errstate(invalid="ignore", divide="ignore"):
        mass_fractions = np.where(total_dust > 0.0, galaxy_grain_masses / total_dust, np.nan)

    return mass_fractions @ kappa_ext, mass_fractions @ kappa_abs, galaxy_grain_masses
