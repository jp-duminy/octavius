"""

Functions to handle executing the photometry pipeline (physics in photometry_computations.py). This is from where the pipeline imports.

"""

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from ..data_management import SimulationData, OctaviusConfig, GroupStore, ParticleStore
    from ..data_management.conventions import SimulationAttributes, OctaviusConstants
    from .photometry_tables import PhotometryTable

# other packages
import numpy as np
from astropy import units as u

# internal imports
from .._core import DATASET_REGISTRY
from .._core.rotations import build_rotation_matrices
from .dust_curves import (
    atten_calzetti,
    atten_conroy,
    atten_power_law,
    extinct_cardelli,
    extinct_lmc,
    extinct_smc,
)
from .photometry_helpers import (
    extinct_madau,
    build_interpolation_table,
    StarData,
    GasData,
    SSPData,
    DustData,
    FilterData,
    PhotometryConstants,
    DUST_CURVE_IDX,
    LOS_AXIS_MAP,
    KERNEL_INT_MAP,
)
from .photometry_tables import read_photometry_table
from .grain_optics import grain_bin_materials, grain_opacities
from .photometry_computations import compute_photometric_properties
from .._core.arithmetic import guarded_divide
from ..log import get_logger
from .._core.datasets import INDEX

logger = get_logger()


# NOTE: photometry has a different signature to the other run functions
# since they're optional, everything works out; I nonetheless tried a bunch of
# other hacky methods to avoid this.
def run_photometry(
    simulation_data: SimulationData,
    config: OctaviusConfig,
    keep_spectra: bool = False,
    orientation: str | np.ndarray | None = None,
) -> None:
    """
    Top-level executor for photometry.
    """
    if "galaxies" not in simulation_data.groups:
        logger.info("Skipping photometry: no galaxies found.")
        return
    logger.info("Preparing photometry data.")

    photometry_table = read_photometry_table(table_path=config.photometry_table_path)
    constants = simulation_data.constants
    sim = simulation_data.simulation
    kernel_table = build_interpolation_table(
        n_bins=config.interpolation_bins, kernel_type=KERNEL_INT_MAP[config.kernel_type]
    )
    los_axis = LOS_AXIS_MAP["Z"] if isinstance(orientation, str) else LOS_AXIS_MAP[config.viewing_axis]

    # construct dust curves
    wavelengths = photometry_table.wavelengths
    n_wavelengths = len(wavelengths)
    dust_curves = _build_dust_curves(wavelengths=wavelengths, n_wavelengths=n_wavelengths, alpha=config.power_law_alpha)

    # construct delta_nu (c/lambda**2 * bin width)
    wavelengths_cm = wavelengths * u.angstrom.to(u.cm)  # convert to CGS
    delta_lambda = np.gradient(wavelengths_cm)
    delta_nu = (constants.C_CGS / wavelengths_cm**2) * delta_lambda

    # metal column density -> stellar A_v conversion factor
    Z_col_to_A_v = (
        constants.M_SUN_G
        * constants.X_H
        * (1 + sim.redshift) ** 2
        / (constants.KPC_CM**2 * constants.PROTON_MASS_G * constants.AV_TO_NH * constants.Z_SUN_WATSON)
    )

    # precompute cosmic extinction (Madau 1995): ssp table is in rest frame so shift
    madau_transmission = extinct_madau(wavelengths=wavelengths * (1.0 + sim.redshift), redshift=sim.redshift)

    # prefactor for absolute magnitude flux (10pc)
    flux_factor_abs = constants.L_SUN_CGS / (4.0 * np.pi * (10.0 * constants.PC_CM) ** 2)
    # prefactor for apparent magnitude flux (luminosity distance)
    if sim.redshift < 1e-10:
        flux_factor_app = flux_factor_abs
        logger.debug(
            "Snapshot is at z = 0; apparent magnitudes are equal to absolute magnitudes as luminosity distance is zero."
        )
    else:
        flux_factor_app = (
            constants.L_SUN_CGS
            / (4.0 * np.pi * sim.cosmology.luminosity_distance(sim.redshift).to("cm").value ** 2)
            * (1.0 + sim.redshift)
        )  # apparent magnitude is computed by blueshifting band; correct for corresponding (1+z) flux reduction

    # UV bounds
    uv_start_idx = np.searchsorted(wavelengths, 1500.0)
    uv_end_idx = np.searchsorted(wavelengths, 3000.0)

    # galaxy data
    galaxies = simulation_data.groups["galaxies"]
    gal_com_pos = galaxies["com_pos_baryon"]
    gal_ssfr, gal_Z = _prepare_galaxy_quantities(
        galaxies=galaxies, Z_sun=constants.Z_SUN_ASPLUND
    )  # REVIEW: asplund metallicity is inherited convention
    star_offsets, star_idx = galaxies.get_particle_csr(ptype="star")
    gas_offsets, gas_idx = galaxies.get_particle_csr(ptype="gas")

    # filter data transmission coefficients [0, 1] + normalisations for the apparent and absolute magnitude integrands
    transmission_weighted_abs, transmission_norm_abs, transmission_weighted_app, transmission_norm_app = (
        _build_filter_transmissions(
            wavelengths=wavelengths,
            n_wavelengths=n_wavelengths,
            delta_nu=delta_nu,
            phot_table=photometry_table,
            bands=config.bands,
            redshift=sim.redshift,
        )
    )

    # build namedtuples
    stars = simulation_data.particles["star"]
    star_data = StarData(
        pos=stars["pos"],
        vel=stars["vel"],
        mass=stars["mass"],
        age=stars["age"],
        metallicity=stars["metallicity"],
        offsets=star_offsets,
        idx_sorted=star_idx,
    )

    # ascertain whether to include dust
    gas = simulation_data.particles["gas"]
    use_dust = config.use_dust and ("dust_mass" in gas.columns)  # both flags have to pass
    use_grain_bins = config.extinction_law == "GRAIN_BINS"

    if use_grain_bins:
        grain_masses, grain_opacities_ext, grain_opacities_abs, grain_materials = _prepare_grain_bins(
            gas=gas, sim=sim, wavelengths=wavelengths, constants=constants
        )
    else:
        grain_masses = np.zeros(shape=(0, 0), dtype=np.float32)
        grain_opacities_ext = np.zeros(shape=(0, 0), dtype=np.float64)
        grain_opacities_abs = np.zeros(shape=(0, 0), dtype=np.float64)

    if not config.wind_extinction:
        if "wind_delay_time" in gas.columns:
            is_wind = gas["wind_delay_time"] > 0.0
            grain_masses = remove_wind_dust(dust=grain_masses, is_wind=is_wind) if use_grain_bins else grain_masses
            logger.info(
                f"Wind extinction off: the dust of {is_wind.sum()} decoupled wind particles does not attenuate."
            )
        else:
            is_wind = None
            logger.info("Wind extinction off, but the snapshot has no wind particles.")
    else:
        is_wind = None

    use_two_phase = use_grain_bins and config.dust_phases == "TWO_PHASE"
    if use_two_phase:
        grain_masses, cloud_index, cloud_columns, cloud_interp_idx, cloud_interp_weight = _prepare_two_phase(
            gas=gas,
            sim=sim,
            grain_masses=grain_masses,
            grain_materials=grain_materials,
            wavelengths=wavelengths,
            constants=constants,
            clouds_per_particle=config.clouds_per_particle,
            n_cloud_wavelengths=config.cloud_wavelength_points,
        )
    else:
        cloud_index = np.zeros(shape=0, dtype=INDEX)
        cloud_columns = np.zeros(shape=(0, 0), dtype=np.float32)
        cloud_interp_idx = np.zeros(shape=n_wavelengths, dtype=INDEX)
        cloud_interp_weight = np.zeros(shape=n_wavelengths, dtype=np.float64)

    if use_dust:
        dust_mass = gas["dust_mass"]
        dust_metallicity = np.ones_like(dust_mass)
        logger.debug("Using dust from snapshot.")
    else:
        dust_mass = gas["mass"]
        dust_metallicity = gas["metallicity"]
        logger.debug("Computing dust from Li (2019) relation.")

    if is_wind is not None:  # also for the extinction laws, which use the dust (or metal) column
        dust_mass = remove_wind_dust(dust=dust_mass, is_wind=is_wind)

    gas_data = GasData(
        pos=gas["pos"],
        smoothing_lengths=gas["smoothing_length"],
        dust_mass=dust_mass,
        metallicity=dust_metallicity,
        grain_masses=grain_masses,
        cloud_index=cloud_index,
        cloud_columns=cloud_columns,
        offsets=gas_offsets,
        idx_sorted=gas_idx,
    )

    ssp_data = SSPData(
        spectra=photometry_table.spectra,
        mass_remaining=photometry_table.mass_remaining,
        ages=photometry_table.ages,
        metallicities=photometry_table.metallicities,
    )

    use_rotation = orientation is not None
    if use_rotation:
        rotation_matrices = build_rotation_matrices(galaxies["L_baryon"], orientation)
    else:
        rotation_matrices = np.zeros((0, 3, 3))

    phot_constants = PhotometryConstants(
        split_age=config.split_age,
        los_axis=los_axis,
        c_kms=constants.C_KMS,
        boxsize=sim.boxsize,
        redshift=sim.redshift,
        mw_dust_to_metal=constants.MW_DUST_TO_METAL,
        Z_sun=constants.Z_SUN_ASPLUND,  # 0.0134
        Z_col_to_A_v=Z_col_to_A_v,
        use_cosmic_ext=config.use_cosmic_extinction,
        use_dust=use_dust,
        use_grain_bins=use_grain_bins,
        use_two_phase=use_two_phase,
        use_rotation=use_rotation,
        keep_spectra=keep_spectra,
        rotation_matrices=rotation_matrices,
    )

    dust_data = DustData(
        dust_curves=dust_curves,
        dust_law_idx=DUST_CURVE_IDX[config.extinction_law],
        grain_opacities_ext=grain_opacities_ext,
        grain_opacities_abs=grain_opacities_abs,
        cloud_interp_idx=cloud_interp_idx,
        cloud_interp_weight=cloud_interp_weight,
        gal_ssfr=gal_ssfr,
        gal_Z=gal_Z,
    )

    filter_data = FilterData(
        transmission_weighted_abs=transmission_weighted_abs,
        transmission_norm_abs=transmission_norm_abs,
        transmission_weighted_app=transmission_weighted_app,
        transmission_norm_app=transmission_norm_app,
        flux_factor_abs=flux_factor_abs,
        flux_factor_app=flux_factor_app,
    )

    logger.info("Computing photometric properties for galaxies.")
    (
        mag_abs,
        mag_abs_nodust,
        mag_app,
        mag_app_nodust,
        luminosity_fir,
        beta,
        beta_nodust,
        spectra_dust,
        spectra_nodust,
    ) = compute_photometric_properties(
        star_data=star_data,
        gas_data=gas_data,
        ssp_data=ssp_data,
        filter_data=filter_data,
        dust_data=dust_data,
        phot_constants=phot_constants,
        gal_com_pos=gal_com_pos,
        n_galaxies=galaxies.n_groups,
        delta_nu=delta_nu,
        wavelengths=wavelengths,
        uv_start_idx=uv_start_idx,
        uv_end_idx=uv_end_idx,
        madau_transmission=madau_transmission,
        kernel_table=kernel_table,
    )

    results: dict[str, np.ndarray] = {}

    for band_idx, band_name in enumerate(config.bands):
        results[f"mag_abs_{band_name}"] = mag_abs[:, band_idx]
        results[f"mag_abs_nodust_{band_name}"] = mag_abs_nodust[:, band_idx]
        results[f"mag_app_{band_name}"] = mag_app[:, band_idx]
        results[f"mag_app_nodust_{band_name}"] = mag_app_nodust[:, band_idx]

    results["luminosity_fir"] = luminosity_fir
    results["beta"] = beta
    results["beta_nodust"] = beta_nodust

    if keep_spectra:
        results["spectra"] = spectra_dust
        results["spectra_nodust"] = spectra_nodust

    galaxies.write_batch(results=results)  # use write_batch for shape checking

    logger.info("Photometric properties computed for galaxies.")


def _prepare_galaxy_quantities(galaxies: GroupStore, Z_sun: float) -> tuple[np.ndarray, np.ndarray]:
    """
    Prepares galaxy quantities needed for photometry with astropy-backed unit conversions. Returns:

    - gal_ssfr: specific ssfr of galaxies in log10(Gyr**-1)
    - gal_Z: sfr-weighted galaxy metallicity in log10(dimensionless)
    """
    ssfr_to_gyr_inv = (DATASET_REGISTRY["sfr"].unit / DATASET_REGISTRY["mass"].unit).to(u.Gyr**-1)

    ssfr_gyr = guarded_divide(
        numerator=(galaxies["sfr"] * ssfr_to_gyr_inv),
        denominator=(galaxies["mass_star"]),
        fill_value=0.0,
    )
    ssfr_gyr[ssfr_gyr <= 0.0] = 1e-30  # prevent NaN/inf
    gal_ssfr = np.log10(ssfr_gyr)
    Z_sfr_weighted = np.nan_to_num(
        galaxies["metallicity_gas_sfr_weighted"], nan=0.0
    )  # masked to NaN for undefined groups; set to zero as we want magnitudes for all galaxies
    Z_ratio = guarded_divide(
        numerator=Z_sfr_weighted,
        denominator=Z_sun,
        fill_value=0.0,
    )
    Z_ratio[Z_ratio <= 0.0] = 1e-30  # prevent NaN/inf
    gal_Z = np.log10(Z_ratio)

    return gal_ssfr, gal_Z


def _prepare_grain_bins(
    gas: ParticleStore,
    sim: SimulationAttributes,
    wavelengths: np.ndarray,
    constants: OctaviusConstants,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, list[str]]:
    """
    Prepares extinction from the snapshot's dust grain-size bins: each bin is a single grain size, with the optical
    properties of its material (graphite for carbonaceous grains, astronomical silicate) and the simulation's grain
    density. If the snapshot has the aromatic share of each particle's carbon dust (KIARA's DustAromaticFractions),
    only that share is graphite and the rest is amorphous carbon, without the 2175 A bump. Returns:

    - grain_masses: (n_gas, n_bins) dust mass per bin: carbonaceous bins (aromatic, then amorphous carbon when
      tracked), then silicate
    - opacities_ext: (n_bins, n_wavelengths) optical depth per unit column (Msun per comoving kpc^2), extinction
    - opacities_abs: (n_bins, n_wavelengths) likewise for absorption alone
    - materials: (n_bins) material of each bin, for grain_opacities()

    AI-generated: claude-opus-5-5
    """
    if "dust_masses_carbonaceous" not in gas.columns or "dust_masses_silicate" not in gas.columns:
        raise ValueError(
            "extinction_law GRAIN_BINS needs the dust mass in each grain-size bin, which this snapshot does not have."
        )
    if sim.dust_grain_radii is None or sim.dust_grain_density is None:
        raise ValueError(
            "extinction_law GRAIN_BINS needs the grain-size bin radii and grain density from the snapshot."
        )

    radii = sim.dust_grain_radii
    n_radii = len(radii)
    if gas["dust_masses_carbonaceous"].shape[1] != n_radii:
        raise ValueError(
            f"Expected {n_radii} grain-size bins per material, found {gas['dust_masses_carbonaceous'].shape[1]}."
        )

    aromatic_fraction = gas["dust_aromatic_fraction"] if "dust_aromatic_fraction" in gas.columns else None
    grain_masses, materials = grain_bin_materials(
        carbon_masses=gas["dust_masses_carbonaceous"],
        silicate_masses=gas["dust_masses_silicate"],
        aromatic_fraction=aromatic_fraction,
    )

    kappa_ext, kappa_abs = grain_opacities(
        radii_micron=np.tile(radii, len(materials) // n_radii),
        materials=materials,
        grain_density=sim.dust_grain_density,
        wavelengths_angstrom=wavelengths,
    )

    # columns are in Msun per comoving kpc^2: convert to physical g/cm^2
    column_to_cgs = constants.M_SUN_G * (1.0 + sim.redshift) ** 2 / constants.KPC_CM**2

    logger.info(
        f"Extinction from {len(materials)} grain-size bins ({radii[0]:.3g}-{radii[-1]:.3g} micron, "
        f"grain density {sim.dust_grain_density} g/cm^3"
        + (", carbon split by its aromatic share)." if aromatic_fraction is not None else ").")
    )

    return grain_masses, kappa_ext * column_to_cgs, kappa_abs * column_to_cgs, materials


def remove_wind_dust(dust: np.ndarray, is_wind: np.ndarray) -> np.ndarray:
    """
    Returns a copy of the gas dust (per particle, or per particle and grain-size bin) with none in the decoupled wind
    particles, for wind_extinction False: the winds are narrow streams launched from the ISM, which the kernel-smoothed
    dust of the particles spreads over the galaxy.

    AI-generated: claude-opus-5-5
    """
    without_winds = dust.copy()
    without_winds[is_wind] = 0.0

    return without_winds


def two_phase_cloud_terms(
    grain_masses: np.ndarray,
    cold_fraction: np.ndarray,
    covering_fraction: np.ndarray,
    radius: np.ndarray,
    opacities_ext: np.ndarray,
    opacities_abs: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """
    The dust of KIARA's two-phase subgrid ISM, as the KIARA-RT FUV absorption (rt_thermochemistry.c): the dust is split
    like the gas mass, a fraction f_c of it in cold clouds and the rest in the warm phase. N clouds of radius
    R_cl = R_p (phi / N)^(1/3) fill a fraction phi of the particle's sphere (radius R_p) and cover a fraction
    C = N^(1/3) phi^(2/3) of its cross-section. Along a mean chord (4 R_p / 3) the warm dust gives the uniform optical
    depth times (1 - f_c), and the clouds transmit, on average over where they sit, T_chord = 1 - C (1 - exp(-tau_cl)),
    with tau_cl = kappa (f_c rho_d / phi) (4 R_cl / 3) = kappa f_c Sigma_p / C along a mean chord of a cloud, where
    Sigma_p = m_d / (pi R_p^2). For optically thin clouds C tau_cl = kappa f_c Sigma_p and the total is the uniform
    result; thick clouds remove only the light they cover.

    Parameters (for the particles with clouds)
    ----------
    grain_masses: (n, n_bins) dust mass per grain-size bin [Msun]
    cold_fraction: (n) f_c
    covering_fraction: (n) C, > 0
    radius: (n) R_p in comoving kpc
    opacities_ext, opacities_abs: (n_bins, n_wavelengths) optical depth per unit column (Msun per comoving kpc^2)

    Returns:

    - warm_masses: (n, n_bins) the warm-phase dust, (1 - f_c) grain_masses
    - cloud_columns: (n, 2 n_wavelengths) pi R_p^2 log T_chord for extinction, then pi R_p^2 log T_chord times
      tau_abs / tau_ext of the clouds (the absorbed share of the light they remove)

    AI-generated: claude-opus-5-5
    """
    area = np.pi * radius**2
    cloud_column = (cold_fraction / covering_fraction / area)[:, None] * grain_masses  # f_c Sigma_p / C per bin
    tau_ext = cloud_column @ opacities_ext
    tau_abs = cloud_column @ opacities_abs
    removed = covering_fraction[:, None] * (-np.expm1(-tau_ext))
    log_transmission = np.log(np.clip(1.0 - removed, 1e-300, None))  # C = 1 and thick clouds: no light through
    absorbed_share = np.divide(tau_abs, tau_ext, out=np.zeros_like(tau_ext), where=tau_ext > 0.0)

    cloud_columns = np.concatenate(
        (area[:, None] * log_transmission, area[:, None] * log_transmission * absorbed_share), axis=1
    )
    warm_masses = (1.0 - cold_fraction)[:, None] * grain_masses

    return warm_masses, cloud_columns


def _prepare_two_phase(
    gas: ParticleStore,
    sim: SimulationAttributes,
    grain_masses: np.ndarray,
    grain_materials: list[str],
    wavelengths: np.ndarray,
    constants: OctaviusConstants,
    clouds_per_particle: float,
    n_cloud_wavelengths: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """
    Prepares the two-phase dust (two_phase_cloud_terms) from KIARA's subgrid ISM: the cold mass fraction f_c
    (SubgridColdFraction) and cold-phase density rho_c (SubgridDensities) give the clouds' volume filling fraction
    phi = f_c rho / rho_c of each particle, as in KIARA-RT. Particles with f_c <= 1e-6 or without a cold-phase density
    keep all their dust in a uniform phase, as do all particles outside the subgrid ISM. The cloud transmission is
    evaluated at n_cloud_wavelengths log-spaced wavelengths, and interpolated in log wavelength. Returns:

    - warm_masses: (n_gas, n_bins) grain_masses with the cloud dust removed
    - cloud_index: (n_gas) row in cloud_columns, -1 for particles without clouds
    - cloud_columns: (n_cloud, 2 n_cloud_wavelengths), float32
    - interp_idx, interp_weight: (n_wavelengths) interpolation from the cloud wavelengths

    AI-generated: claude-opus-5-5
    """
    for column in ("subgrid_cold_fraction", "subgrid_density", "rho"):
        if column not in gas.columns:
            raise ValueError(f"dust_phases TWO_PHASE needs the gas '{column}', which this snapshot does not have.")

    cold_fraction = np.clip(gas["subgrid_cold_fraction"], 0.0, 1.0)
    rho = gas["rho"]  # physical g/cm^3
    rho_cold = gas["subgrid_density"]  # physical g/cm^3
    dust = grain_masses.sum(axis=1)

    has_clouds = (cold_fraction > 1e-6) & (rho_cold > 0.0) & (rho > 0.0) & (dust > 0.0)
    phi = np.zeros(len(rho))
    phi[has_clouds] = np.minimum(cold_fraction[has_clouds] * rho[has_clouds] / rho_cold[has_clouds], 1.0)
    covering = np.minimum(np.cbrt(clouds_per_particle) * phi ** (2.0 / 3.0), 1.0)
    has_clouds &= covering > 0.0
    cloudy = np.flatnonzero(has_clouds)

    # particle radius, as KIARA-RT (volume m / rho), in comoving kpc
    mass_g = gas["mass"][cloudy] * constants.M_SUN_G
    radius = np.cbrt(3.0 * mass_g / (4.0 * np.pi * rho[cloudy])) / constants.KPC_CM * (1.0 + sim.redshift)

    # cloud wavelengths, log-spaced over the SSP grid, and the interpolation onto it
    log_wavelengths = np.log10(wavelengths)
    log_cloud_wavelengths = np.linspace(log_wavelengths[0], log_wavelengths[-1], n_cloud_wavelengths)
    interp_idx = np.clip(
        np.searchsorted(log_cloud_wavelengths, log_wavelengths, side="right") - 1, 0, n_cloud_wavelengths - 2
    ).astype(INDEX)
    interp_weight = np.clip(
        (log_wavelengths - log_cloud_wavelengths[interp_idx])
        / (log_cloud_wavelengths[interp_idx + 1] - log_cloud_wavelengths[interp_idx]),
        0.0,
        1.0,
    )

    radii = sim.dust_grain_radii
    kappa_ext, kappa_abs = grain_opacities(
        radii_micron=np.tile(radii, len(grain_materials) // len(radii)),
        materials=grain_materials,
        grain_density=sim.dust_grain_density,
        wavelengths_angstrom=10.0**log_cloud_wavelengths,
    )
    column_to_cgs = constants.M_SUN_G * (1.0 + sim.redshift) ** 2 / constants.KPC_CM**2

    warm, cloud_columns = two_phase_cloud_terms(
        grain_masses=grain_masses[cloudy].astype(np.float64),
        cold_fraction=cold_fraction[cloudy],
        covering_fraction=covering[cloudy],
        radius=radius,
        opacities_ext=kappa_ext * column_to_cgs,
        opacities_abs=kappa_abs * column_to_cgs,
    )

    warm_masses = grain_masses.copy()
    warm_masses[cloudy] = warm.astype(grain_masses.dtype)
    cloud_index = np.full(len(rho), -1, dtype=INDEX)
    cloud_index[cloudy] = np.arange(len(cloudy))

    if dust.sum() > 0.0:
        in_clouds = (cold_fraction[cloudy] * dust[cloudy]).sum() / dust.sum()
        logger.info(
            f"Two-phase dust: {len(cloudy)} of {len(rho)} gas particles have subgrid ISM clouds, holding "
            f"{in_clouds:.2f} of the dust; covering fraction median {np.median(covering[cloudy]) if len(cloudy) else 0:.3g} "
            f"({clouds_per_particle:g} clouds per particle, {n_cloud_wavelengths} cloud wavelengths)."
        )

    return warm_masses, cloud_index, cloud_columns.astype(np.float32), interp_idx, interp_weight


def _build_dust_curves(wavelengths: np.ndarray, n_wavelengths: int, alpha: float) -> np.ndarray:
    """
    Constructs the 2D dust curves array, shaped automatically according to the dust curve indices dict and the number of available wavelengths n_wavelengths. Returns:

    - dust_curves: (n_dust_curves, n_wavelengths) array.
    """
    calzetti = atten_calzetti(wavelengths=wavelengths)
    conroy = atten_conroy(wavelengths=wavelengths)
    power_law = atten_power_law(wavelengths=wavelengths, alpha=alpha)
    cardelli = extinct_cardelli(wavelengths=wavelengths)
    smc = extinct_smc(wavelengths=wavelengths)
    lmc = extinct_lmc(wavelengths=wavelengths)

    # pack dust curves into the expected 2D array form
    dust_curves = np.empty(shape=(len(DUST_CURVE_IDX), n_wavelengths), dtype=np.float64)

    dust_curves[DUST_CURVE_IDX["CALZETTI"]] = calzetti
    dust_curves[DUST_CURVE_IDX["CONROY"]] = conroy
    dust_curves[DUST_CURVE_IDX["CARDELLI"]] = cardelli
    dust_curves[DUST_CURVE_IDX["SMC"]] = smc
    dust_curves[DUST_CURVE_IDX["LMC"]] = lmc
    dust_curves[DUST_CURVE_IDX["POWER_LAW"]] = power_law

    return dust_curves


def _build_filter_transmissions(
    wavelengths: np.ndarray,
    n_wavelengths: int,
    delta_nu: np.ndarray,
    phot_table: PhotometryTable,
    bands: list[str],
    redshift: float,
) -> tuple[np.ndarray, ...]:
    """
    Constructs the weights and normalisation for the filter integrands in apparent and absolute magnitudes.
    """
    # allocate output arrays
    n_bands = len(bands)
    transmission_weighted_abs = np.zeros((n_bands, n_wavelengths), dtype=np.float64)
    transmission_norm_abs = np.empty(n_bands, dtype=np.float64)
    transmission_weighted_app = np.zeros((n_bands, n_wavelengths), dtype=np.float64)
    transmission_norm_app = np.empty(n_bands, dtype=np.float64)

    for band_idx, band_name in enumerate(bands):
        curve = phot_table.filters[band_name]

        # absolute magnitude: rest frame (what ssp table outputs)
        T_abs = np.interp(
            wavelengths, curve.wavelength, curve.transmission, left=0.0, right=0.0
        )  # set to 0 outside valid range
        transmission_weighted_abs[band_idx] = T_abs * delta_nu
        transmission_norm_abs[band_idx] = np.sum(T_abs * delta_nu)

        # apparent magnitude: observer frame, shift ssp output
        T_app = np.interp(
            wavelengths, curve.wavelength / (1.0 + redshift), curve.transmission, left=0.0, right=0.0
        )  # set to 0 outside valid range
        transmission_weighted_app[band_idx] = T_app * delta_nu
        transmission_norm_app[band_idx] = np.sum(T_app * delta_nu)

    return transmission_weighted_abs, transmission_norm_abs, transmission_weighted_app, transmission_norm_app
