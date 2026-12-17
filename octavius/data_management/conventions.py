"""

This file can be thought of as a backend warehouse. It contains code units, dtypes,
snapshot unit conversions and physical constants. Also defines the snapshot reader.

"""

# default packages
from dataclasses import dataclass, field, fields
from typing import Any
from yaml import safe_load
from pathlib import Path

# other packages
import h5py
from astropy.constants import codata2022 as codata
from astropy.constants import iau2015 as iau
import astropy.units as u
from astropy.cosmology import FLRW
import numpy as np

# internal imports
from ..log import get_logger

logger = get_logger()

# for config parsing
CONFIG_FIELDS = frozenset(
    {
        "thresholds",
        "physics",
        "radio",
        "fof6d",
        "fof_haloes",
        "properties",
        "photometry",
        "xray",
        "parallelism",
        "logging",
    }
)
FILEPATHS = frozenset({"snapshot_path", "output_dir", "halo_catalogue_path", "photometry_table_path"})
VALID_SIM_TYPES = frozenset({"SIMBA", "SIMBA-C", "SWIFT-KIARA", "SWIFT-EAGLE", "SWIFT-COLIBRE", "TNG"})
VALID_HALO_CATS = frozenset({"SNAPSHOT", "AHF", "HBT-HERONS", "SUBFIND", "FOF", "SNAP_OR_FOF"})
FOF_HALO_SOURCES = frozenset({"FOF", "SNAP_OR_FOF"})  # sources which may run the built-in FOF halo finder
VALID_HALO_CENTRES = frozenset({"MIN_POT", "COM", "SHRINKING_SPHERE"})
VALID_EXT_LAWS = frozenset(
    {"COMPOSITE", "POWER_LAW", "CARDELLI", "CONROY", "CALZETTI", "MIX_CALZ_MW", "SMC", "LMC", "GRAIN_BINS"}
)
VALID_KERNELS = frozenset(["CUBIC", "QUINTIC"])
VALID_DUST_PHASES = frozenset({"UNIFORM", "TWO_PHASE"})
VALID_VIEW_AXES = frozenset({"X", "Y", "Z"})
BARYONIC_PTYPES = frozenset({"gas", "star", "bh"})
VALID_GAS_CRITERIA = frozenset({"COLD", "STARFORMING", "COLD_OR_STARFORMING", "DENSE_ONLY"})
ALWAYS_POSITIVE = frozenset(
    {
        "b",
        "halo_b",
        "velocity_factor",
        "n_io_chunks",
        "interpolation_bins",
        "clouds_per_particle",
        "cloud_wavelength_points",
        "aperture_size",
        "virial_factors",
        "sfr_massive_star_fraction",
        "jet_bh_mass_min",
        "jet_fedd_max",
        "xray_temperature_min",
        "xray_density_max",
        "xray_solar_metallicity",
        "xray_tsl_temperature_min",
    }
)

VALID_LX_FRAMES = frozenset({"REST", "OBSERVED"})

VALID_ENTRIES: dict[str, frozenset[str]] = {
    "lx_frame": VALID_LX_FRAMES,
    "simulation_type": VALID_SIM_TYPES,
    "halo_id_source": VALID_HALO_CATS,
    "extinction_law": VALID_EXT_LAWS,
    "dust_phases": VALID_DUST_PHASES,
    "viewing_axis": VALID_VIEW_AXES,
    "halo_centre": VALID_HALO_CENTRES,
    "kernel_type": VALID_KERNELS,
}

VALID_COMBOS: dict[str, frozenset[str]] = {
    "SWIFT": frozenset({"AHF", "SNAPSHOT", "HBT-HERONS", "FOF", "SNAP_OR_FOF"}),
    "SIMBA": frozenset({"AHF", "SNAPSHOT", "FOF", "SNAP_OR_FOF"}),
    "TNG": frozenset({"SUBFIND", "FOF"}),
}


@dataclass(frozen=True, slots=True)
class OctaviusConfig:
    """
    Octavius config object containing user-configured physics/runtime parameters. This can either be directly parsed from a YAML file with the class method (recommended), or created directly.

    Methods
    -------
    from_yaml()
        Parses a YAML file into the config (recommended usage).

    Notes
    -----

    - 'halo_b' is the linking length of the built-in FOF halo finder (halo_id_source: FOF), in units of the mean DM interparticle separation. This is usually set to 0.2.
    - 'halo_linking_length_ckpc' and 'linking_length_ckpc' (fof6d) optionally set the FOF halo and galaxy linking lengths directly in comoving kpc, overriding 'halo_b' and 'b'. They are needed for zoom simulations, where the mean interparticle separation from the box size and particle count is far larger than the high-resolution spacing.
    - 'halo_attach_ptypes' lists the baryonic ptypes which the FOF halo finder attaches to haloes (all of them if None); unlisted ptypes are given no halo.
    - 'write_halo_ids' writes the FOF HaloIDs back into the snapshot (in its own halo ID dataset), so later runs can use halo_id_source: SNAPSHOT or SNAP_OR_FOF instead of repeating the halo finding.
    - 'min_dm_per_halo_to_store' is the smallest halo (in DM particles) written to the snapshot with write_halo_ids; it defaults to min_dm_per_halo and may only be lower, so later runs can lower min_dm_per_halo. The analysis itself always uses min_dm_per_halo.
    - FRAD is the radiative efficiency (in the accretion formula, usually 0.1).
    - MU is the mean molecular weight (in the virial scaling formulae, usually 0.6)
    - n_io_chunks does not represent chunking through the full pipeline, rather, chunking on reading datasets. This is to alleviate stress on filesystems from multiple ranks simultaneously requesting multi-GB reads, but in practice leaving this at 10 is fine.
    """

    # NOTE: since config is frozen (immutable) the dicts (default mutable) must be created with field(default_factory)
    # default_factory expects a callable so wrap it in lambda:

    snapshot_path: Path
    output_dir: Path
    simulation_type: str
    halo_id_source: str
    cores_per_rank: int

    n_io_chunks: int = 10
    stages: dict[str, bool] = field(
        default_factory=lambda: {
            "find_galaxies": True,
            "properties_core": True,
            "properties_ptype_specific": True,
            "properties_local_environment": True,
            "photometry": True,
            "properties_sz": True,
        }
    )

    process_ptypes: dict[str, bool] = field(
        default_factory=lambda: {
            "gas": True,
            "star": True,
            "dm": True,
            "bh": True,
        }
    )

    min_stars_per_galaxy: int = 16
    min_gas_per_galaxy: int = 0
    min_dm_per_halo: int = 24

    nH_lim: float = 0.13
    T_lim: float = 1.0e5
    FRAD: float = 0.1
    MU: float = 0.6

    sfr_massive_star_fraction: float = 0.290  # SFR in stars >= 5 Msun / total SFR (Chabrier 2003 IMF, 0.1-100 Msun)
    jet_bh_mass_min: float = 1.0e8  # Msun; black holes counted as radio AGN (jets) above this mass...
    jet_fedd_max: float = 0.02  # ...and with 0 < f_Edd below this (Thomas et al. 2021)

    radial_quantiles: dict[str, float] = field(
        default_factory=lambda: {
            "r20": 0.2,
            "half_mass": 0.5,
            "r80": 0.8,
        }
    )
    aperture_size: list[int] = field(default_factory=lambda: [30])
    virial_factors: list[int] = field(default_factory=lambda: [200, 500, 2500])
    halo_centre: str = "MIN_POT"
    distribute_halo_hydrogen: bool = False

    b: float = 0.02
    linking_length_ckpc: float | None = None  # None means b * mean interparticle separation
    velocity_factor: float = 1.0
    subhalo_override: bool = False
    gas_criterion: str = "COLD_OR_STARFORMING"

    halo_b: float = 0.2
    halo_linking_length_ckpc: float | None = None  # None means halo_b * mean DM interparticle separation
    halo_attach_ptypes: list[str] | None = None  # None attaches all baryonic ptypes
    write_halo_ids: bool = False
    min_dm_per_halo_to_store: int | None = None  # None means min_dm_per_halo

    bands: list[str] = field(default_factory=lambda: ["all"])
    extinction_law: str = "COMPOSITE"
    dust_phases: str = "UNIFORM"  # TWO_PHASE: KIARA subgrid ISM clouds (needs extinction_law GRAIN_BINS)
    clouds_per_particle: float = 1.0  # TWO_PHASE: number of cold clouds per gas particle (as KIARART)
    cloud_wavelength_points: int = 96  # TWO_PHASE: wavelengths at which the cloud transmission is evaluated
    viewing_axis: str = "Z"
    use_dust: bool = True
    use_cosmic_extinction: bool = True
    wind_extinction: bool = True  # False: decoupled wind particles add no dust to the extinction
    interpolation_bins: int = 5000
    kernel_type: str = "CUBIC"
    power_law_alpha: float = 1.0
    split_age: float = 0.01
    _keep_spectra: bool = False  # used for standalone photometry, not in YAML file

    lx_bands: list[list[float]] = field(default_factory=lambda: [[0.5, 2.0]])  # keV: catalogue and spectral-fit bands
    lx_frame: str = "REST"  # spectral fits; REST: emitted between the energies (K-corrected); OBSERVED: observed
    xray_temperature_min: float = 2.0e5  # K; X-ray emitting gas is hotter than this...
    xray_density_max: float = 0.01  # ...less dense than this (in proton masses per cm^3), not star-forming nor a wind
    xray_solar_metallicity: float = 0.01295  # Z_sun converting metal mass fractions for the APEC table (as yt, pyXSIM)
    xray_tsl_temperature_min: float = 5.8e6  # K (0.5 keV); only hotter gas enters the spectroscopic-like temperature

    terminal_output_level: str = "INFO"
    keep_logs: bool = False
    quiet: bool = False

    compress_catalogue: bool = True
    halo_catalogue_path: Path | None = None
    photometry_table_path: Path | None = None

    def __post_init__(self) -> None:
        """
        Post-initialisation validation of both sensible and valid config parameters to prevent errors at runtime.
        """
        # auto expand Paths and coerce strings to Paths
        for field_name in FILEPATHS:
            value = getattr(self, field_name)
            if value is not None:
                object.__setattr__(self, field_name, Path(value).expanduser())

        # uppercase all strings which are expected to be uppercase
        for f in fields(self):
            value = getattr(self, f.name)
            if isinstance(value, str) and f.name not in FILEPATHS:
                object.__setattr__(self, f.name, value.upper())

        # str fields which only have certain allowed inputs
        for field_name, valid_entries in VALID_ENTRIES.items():
            user_entered = getattr(self, field_name)
            if user_entered not in valid_entries:
                raise ValueError(
                    f"'{user_entered}' is not a valid choice; please select from {', '.join(valid_entries)}."
                )

        for band in self.lx_bands:
            if len(band) != 2 or not 0 < band[0] < band[1]:
                raise ValueError(f"'lx_bands' entries must be [emin, emax] with 0 < emin < emax (keV), not {band}.")

        if self.halo_attach_ptypes is not None:
            invalid = set(self.halo_attach_ptypes) - BARYONIC_PTYPES
            if invalid:
                raise ValueError(
                    f"'halo_attach_ptypes' contains {', '.join(sorted(invalid))}; "
                    f"please select from {', '.join(sorted(BARYONIC_PTYPES))}."
                )

        # fields which cannot be negative
        for field_name in ALWAYS_POSITIVE:
            user_entered = getattr(self, field_name)

            if isinstance(user_entered, list):
                if any(v <= 0 for v in user_entered):
                    raise ValueError(f"'{field_name}': all entries must be positive.")

            else:
                if user_entered <= 0:
                    raise ValueError(f"'{field_name}' must be positive.")

        # optional absolute linking lengths (blank in the YAML means unset)
        for field_name in ("linking_length_ckpc", "halo_linking_length_ckpc"):
            user_entered = getattr(self, field_name)
            if user_entered is not None and user_entered <= 0:
                raise ValueError(f"'{field_name}' must be positive (or left blank).")

        # the two-phase dust takes each particle's opacity from its grain-size bins
        if self.dust_phases == "TWO_PHASE" and self.extinction_law != "GRAIN_BINS":
            raise ValueError("'dust_phases: TWO_PHASE' needs 'extinction_law: GRAIN_BINS'.")
        if self.cloud_wavelength_points < 2:
            raise ValueError("'cloud_wavelength_points' must be at least 2.")

        # valid permutations of simulation & halo catalogue
        sim_prefix = self.simulation_type.split("-")[0]
        valid_sources = VALID_COMBOS.get(sim_prefix)
        if valid_sources is not None and self.halo_id_source not in valid_sources:
            raise ValueError(
                f"'{self.halo_id_source}' is not currently supported for '{self.simulation_type}'; "
                f"please select from {', '.join(sorted(valid_sources))}."
            )

        if self.write_halo_ids and self.halo_id_source not in FOF_HALO_SOURCES:
            raise ValueError(
                f"'write_halo_ids' only applies to FOF halo finding, not halo_id_source '{self.halo_id_source}'."
            )
        if self.min_dm_per_halo_to_store is None:
            object.__setattr__(self, "min_dm_per_halo_to_store", self.min_dm_per_halo)
        if not 0 <= self.min_dm_per_halo_to_store <= self.min_dm_per_halo:
            raise ValueError(
                f"'min_dm_per_halo_to_store' ({self.min_dm_per_halo_to_store}) must be between 0 and "
                f"'min_dm_per_halo' ({self.min_dm_per_halo})."
            )
        if self.write_halo_ids and sim_prefix == "TNG":
            raise ValueError("'write_halo_ids' is not supported for TNG, whose snapshots have no halo ID datasets.")

        # without a photometry table of their own, users get the Chabrier (2003) IMF table shipped with Octavius
        if self.stages.get("photometry", False) and self.photometry_table_path is None:
            from ..photometry.photometry_tables import DEFAULT_PHOTOMETRY_TABLE  # avoid circular import

            object.__setattr__(self, "photometry_table_path", DEFAULT_PHOTOMETRY_TABLE)

        # HACK: auto-expand photometry bands for user convenience
        if self.stages.get("photometry", False) and self.photometry_table_path is not None:
            from ..photometry.photometry_tables import resolve_band_names, read_filter_names  # avoid circular import

            names, lambda_effs = read_filter_names(self.photometry_table_path)
            object.__setattr__(self, "bands", resolve_band_names(self.bands, names, lambda_effs))

    @property
    def lx_band_names(self) -> list[str]:
        """
        Names of the X-ray luminosity bands, e.g. "0.5_2" for [0.5, 2.0] keV (giving the catalogue column Lx_0.5_2keV).

        AI-generated: claude-opus-5-5
        """
        return [f"{emin:g}_{emax:g}" for emin, emax in self.lx_bands]

    @classmethod
    def from_yaml(cls, config_path: Path | str, **overrides: Any) -> OctaviusConfig:
        """
        Parses an octavius_config.yaml parameter file into the dataclass used internally.
        Names of entries themselves and the file layout must not be changed.

        Parameters
        ----------
        config_path: pathlib.Path or str
            Path object pointing to the config file.
        **overrides: Any
            Any overrides to config fields specified in the YAML.

        Returns
        -------
        config: OctaviusConfig
            The config dataclass.
        """
        config_path = Path(config_path)  # coerce to Path object

        with open(config_path, "r") as f:
            raw = safe_load(f)

        flat = _flatten_config(raw)
        flat.update(overrides)

        return cls(**flat)  # keyword unpacking saves us from a 35 argument instantiation

    @classmethod
    def from_catalogue(cls, catalogue_path: Path | str, **overrides: Any) -> OctaviusConfig:
        """
        Rebuilds the config stored in an Octavius catalogue (the one used to make it).

        Parameters
        ----------
        catalogue_path: pathlib.Path or str
            Path object pointing to an Octavius catalogue.
        **overrides: Any
            Any overrides to config fields stored in the catalogue.

        Returns
        -------
        config: OctaviusConfig
            The config dataclass.

        Notes
        -----
        If the photometry table stored in the catalogue does not exist (e.g. the catalogue has been moved to another
        machine), the photometry stage is turned off with a warning.

        AI-generated: claude-opus-5-5
        """
        with h5py.File(catalogue_path, "r") as f:
            if "metadata/config_parameters" not in f:
                raise KeyError(f"{Path(catalogue_path).name} does not store its config; please provide one.")

            stored = f["metadata/config_parameters"]
            flat: dict[str, Any] = {key: _from_hdf5_value(value) for key, value in stored.attrs.items()}
            for name, group in stored.items():  # dict fields (e.g. stages) are stored as groups
                flat[name] = {key: _from_hdf5_value(value) for key, value in group.attrs.items()}

        # fields from a newer version of Octavius are dropped; fields missing from an older one take their defaults
        known_fields = {f.name for f in fields(cls)}
        unknown_fields = sorted(set(flat) - known_fields)
        if unknown_fields:
            logger.warning(f"Ignoring config fields unknown to this version of Octavius: {', '.join(unknown_fields)}.")
            flat = {key: value for key, value in flat.items() if key in known_fields}

        flat.update(overrides)

        stages = dict(flat.get("stages", {}))
        table_path = flat.get("photometry_table_path")
        if stages.get("photometry", False) and table_path is not None and not Path(table_path).expanduser().exists():
            logger.warning(f"Photometry table {table_path} not found; turning off the photometry stage.")
            stages["photometry"] = False
            flat["stages"] = stages

        return cls(**flat)


def _from_hdf5_value(value: Any) -> Any:
    """
    Converts a config value stored as a HDF5 attribute back to its Python form: arrays to lists, numpy scalars to
    Python ones, and the string 'None' (how None and unset paths are stored) to None.

    AI-generated: claude-opus-5-5
    """
    if isinstance(value, np.ndarray):
        return [_from_hdf5_value(entry) for entry in value.tolist()]
    if isinstance(value, bytes):
        value = value.decode()
    if isinstance(value, np.generic):
        value = value.item()
    if value == "None":
        return None

    return value


def _flatten_config(raw: dict) -> dict:
    """
    Flattens the raw config (in dict form, parsed with yaml) from its nested structure into flat fields (obeying old behaviour so you can just key off config).
    """
    flat: dict = {}
    for key, value in raw.items():
        if isinstance(value, dict) and key in CONFIG_FIELDS:
            for inner_key in value:
                if inner_key in flat:
                    raise ValueError(f"{inner_key} is duplicated in the config.")
            flat.update(value)
        else:
            flat[key] = value

    return flat


@dataclass(frozen=True, slots=True)
class OctaviusConstants:
    """
    The internal constants and scaling relations used in the Octavius pipeline.

    Notes
    -----

    - This is backed by the astropy API and uses the CODATA 2022 & IAU 2015 datasets.
    - Contains some scaling factors.

    To get the astropy datasets please run:

    - from astropy.constants import iau2015 as iau
    - from astropy.constants import codata2022 as codata
    - import astropy.units as u
    """

    # config-dependent parameters
    mu: float = 0.6  # (assuming X=0.7, Y=0.28, Z=0.02)
    frad: float = 0.1

    # fundamental values (CODATA/IAU)
    G_CGS: float = codata.G.cgs.value
    C_CGS: float = codata.c.cgs.value
    C_KMS: float = codata.c.to(u.km / u.s).value
    PROTON_MASS_G: float = codata.m_p.cgs.value
    BOLTZMANN_CGS: float = codata.k_B.cgs.value
    SIGMA_T_CGS: float = codata.sigma_T.cgs.value
    M_SUN_G: float = iau.M_sun.cgs.value
    L_SUN_CGS: float = iau.L_sun.cgs.value
    KPC_CM: float = iau.kpc.cgs.value
    PC_CM: float = iau.pc.cgs.value
    KPC_M: float = iau.kpc.si.value
    GYR_S: float = (1 * u.Gyr).to(u.s).value

    X_H: float = 0.76  # primoridal hydrogen fraction
    MW_DUST_TO_METAL: float = 0.4 / 0.6  # dwek 1998, watson 2011
    Z_SUN_WATSON: float = 0.0189  # watson 2011
    Z_SUN_ASPLUND: float = 0.0134  # asplund 2009
    AV_TO_NH: float = 2.2e21  # watson 2011

    # derived unit conversions
    G_VCIRC: float = codata.G.to(u.km**2 * u.kpc / (u.M_sun * u.s**2)).value
    MSUN_PER_YR_TO_G_PER_S: float = (1 * u.M_sun / u.yr).to(u.g / u.s).value

    # 1.4 GHz radio luminosity relations (Thomas et al. 2021, MNRAS 503, 3492)
    RADIO_FREQUENCY_GHZ: float = 1.4
    CONDON_NONTHERMAL_W_HZ: float = 5.3e21  # W/Hz per Msun/yr of SFR(>= 5 Msun) at 1 GHz, spectral index -0.8
    CONDON_THERMAL_W_HZ: float = 5.5e20  # likewise for thermal emission, spectral index -0.1 (Condon 1992)
    KORDING_POWER_ERG_S: float = 1.0e30  # core radio power nu * P_nu = 1e30 erg/s (Mdot / 4e17 g/s)^(17/12)
    KORDING_MDOT_G_S: float = 4.0e17  # (Kording, Jester & Fender 2008)
    KORDING_INDEX: float = 17 / 12

    # derived factors
    VIRIAL_TEMP_FACTOR: float = field(init=False)
    EDD_FACTOR: float = field(init=False)
    Z_COL_TO_AV: float = field(init=False)

    def __post_init__(self) -> None:

        object.__setattr__(  # expect ~3.6e5
            self,
            "VIRIAL_TEMP_FACTOR",
            self.mu * codata.m_p.cgs.value * u.km.to(u.cm) ** 2 / (2 * codata.k_B.cgs.value),
        )

        object.__setattr__(  # expect ~2.2e-8
            self,
            "EDD_FACTOR",
            (4 * np.pi * codata.G.cgs * codata.m_p.cgs / (self.frad * codata.c.cgs * codata.sigma_T.cgs))
            .to(1 / u.yr)
            .value,
        )


@dataclass(slots=True, frozen=True)
class SimulationAttributes:
    """
    Simulation attributes (e.g. hubble parameter), read/derived from the header information.
    """

    # header attributes
    boxsize: float
    h: float
    scale_factor: float
    w_0: float
    w_a: float
    redshift: float
    omega_matter: float  # I renamed this because O0 isn't very readable
    omega_lambda: float
    mis: float

    # derived
    cosmology: FLRW
    time_gyr: float
    time: float
    Hz: float
    rhocrit: float
    rhocrit_comoving: float
    E_z: float
    omega_matter_z: float
    r200_factor: float

    # dust grain-size bins (single-size bins), for snapshots that have them (e.g. KIARA)
    dust_grain_radii: np.ndarray | None = None  # micron, one radius per bin, shared by all grain materials
    dust_grain_density: float | None = None  # g/cm^3, the simulation's grain material density


@dataclass(frozen=True, slots=True)
class DatasetUnits:
    """
    Astropy unit with the a_exponent baked in; SWIFT cares not for h factors and we divide them out in GIZMO, so we omit it.
    """

    unit: u.UnitBase
    a_exponent: int = 0


# TODO: combine CODE_UNITS and DTYPES into one central abstraction
CODE_UNITS = {
    "pos": DatasetUnits(unit=u.kpc, a_exponent=1),  # kpc * a
    "vel": DatasetUnits(unit=(u.km / u.s)),  # peculiar
    "potential": DatasetUnits(unit=u.km**2 / u.s**2),  # (km/s)**2
    "mass": DatasetUnits(unit=u.M_sun),  # solar masses
    "mass_HI": DatasetUnits(unit=u.M_sun),  # solar masses
    "mass_H2": DatasetUnits(unit=u.M_sun),  # solar masses
    "dust_mass": DatasetUnits(unit=(u.M_sun)),  # solar masses
    "dust_masses_carbonaceous": DatasetUnits(unit=(u.M_sun)),  # solar masses per grain-size bin
    "dust_masses_silicate": DatasetUnits(unit=(u.M_sun)),
    "dust_aromatic_fraction": DatasetUnits(unit=u.dimensionless_unscaled),  # aromatic share of the carbon dust (KIARA)
    "dust_mass_fractions": DatasetUnits(unit=(u.dimensionless_unscaled)),
    "subgrid_cold_fraction": DatasetUnits(unit=u.dimensionless_unscaled),  # cold-phase mass fraction (KIARA)
    "subgrid_density": DatasetUnits(unit=(u.g / u.cm**3)),  # physical CGS density of the cold phase (KIARA)
    "species_HI": DatasetUnits(unit=u.dimensionless_unscaled),
    "species_H2": DatasetUnits(unit=u.dimensionless_unscaled),
    "HI_abundance": DatasetUnits(unit=u.dimensionless_unscaled),
    "H2_fraction": DatasetUnits(unit=u.dimensionless_unscaled),
    "internal_energy": DatasetUnits(unit=(u.cm**2 / u.s**2)),  # CGS
    "temperature": DatasetUnits(unit=u.K),  # kelvin
    "metallicity": DatasetUnits(unit=u.dimensionless_unscaled),  # dimensionless
    "age": DatasetUnits(unit=u.Gyr),
    "rho": DatasetUnits(unit=(u.g / u.cm**3)),  # CGS
    "rhocrit": DatasetUnits(unit=(u.M_sun / u.kpc**3)),
    "helium_fraction": DatasetUnits(unit=u.dimensionless_unscaled),
    "electron_abundance": DatasetUnits(unit=u.dimensionless_unscaled),
    "sfr": DatasetUnits(unit=(u.M_sun / u.yr)),  # solar masses/yr
    "bhmass": DatasetUnits(unit=u.M_sun),  # solar masses
    "bhmdot": DatasetUnits(unit=(u.M_sun / u.yr)),  # solar masses/yr
    "smoothing_length": DatasetUnits(unit=u.kpc, a_exponent=1),  # ckpc
    "wind_delay_time": DatasetUnits(unit=u.Gyr),  # time left as a decoupled wind particle (0 if not a wind)
}

# element symbols keyed by their full names (as SWIFT names its element columns), up to germanium to cover Chem5
ELEMENT_SYMBOLS = {
    "Hydrogen": "H",
    "Helium": "He",
    "Lithium": "Li",
    "Beryllium": "Be",
    "Boron": "B",
    "Carbon": "C",
    "Nitrogen": "N",
    "Oxygen": "O",
    "Fluorine": "F",
    "Neon": "Ne",
    "Sodium": "Na",
    "Magnesium": "Mg",
    "Aluminium": "Al",
    "Aluminum": "Al",
    "Silicon": "Si",
    "Phosphorus": "P",
    "Sulfur": "S",
    "Sulphur": "S",
    "Chlorine": "Cl",
    "Argon": "Ar",
    "Potassium": "K",
    "Calcium": "Ca",
    "Scandium": "Sc",
    "Titanium": "Ti",
    "Vanadium": "V",
    "Chromium": "Cr",
    "Manganese": "Mn",
    "Iron": "Fe",
    "Cobalt": "Co",
    "Nickel": "Ni",
    "Copper": "Cu",
    "Zinc": "Zn",
    "Gallium": "Ga",
    "Germanium": "Ge",
}


def element_fraction_name(symbol: str) -> str:
    """
    Returns the Octavius name of the mass fraction of an element (e.g. 'O' -> 'fraction_O').

    AI-generated: claude-opus-5-5
    """
    return f"fraction_{symbol}"


# element mass fractions are dimensionless
CODE_UNITS.update(
    {
        element_fraction_name(symbol): DatasetUnits(unit=u.dimensionless_unscaled)
        for symbol in set(ELEMENT_SYMBOLS.values())
    }
)

# TODO: allow particle float datasets to be dropped to 32-bit in config, hardcode ID datatypes
DTYPES = {
    "particle_id": np.int64,
    "ptype": np.int8,  # this allows up to 256 ptypes
    # NOTE: quantities requiring 64-bit precision
    "pos": np.float64,
    "vel": np.float64,
    "mass": np.float64,
    "dust_mass": np.float64,
    "dust_masses_carbonaceous": np.float32,  # (n_gas, n_bins): float32 keeps the 2D bins light
    "dust_masses_silicate": np.float32,
    "dust_aromatic_fraction": np.float32,
    "subgrid_cold_fraction": np.float64,
    "subgrid_density": np.float64,
    "rho": np.float64,
    "internal_energy": np.float64,
    "sfr": np.float64,
    "metallicity": np.float64,
    "mass_HI": np.float64,
    "mass_H2": np.float64,
    "potential": np.float64,
    "age": np.float64,
    "bhmass": np.float64,
    "bhmdot": np.float64,
    "smoothing_length": np.float64,
    "wind_delay_time": np.float64,
    # NOTE: external halo readers (AHF) sometimes store absurdly large integers for HIDs
    "HaloID": np.int64,
    "GalID": np.int64,
    "parent_halo": np.int64,
    "ngas": np.int32,  # largest halo in simba had 19mil particles; this should suffice
    "nstar": np.int32,
    "ndm": np.int32,
    "nbh": np.int32,
    "csr_offsets": np.int64,
    "csr_lengths": np.int32,  # same justification as for nparticles
    "csr_indices": np.int64,
}


# FIXME: currently pinned to default GIZMO only
def gadget_unit_conversion_factor(dataset: str, h: float, a: float) -> float:
    """
    Factors for converting standard GADGET units to internal code units.
    Please see http://www.tapir.caltech.edu/~phopkins/Site/GIZMO_files/gizmo_documentation.html#snaps-units
    Astropy for automatic dimensional analysis.
    """
    conversions = {
        "pos": (u.kpc * a / h),
        "vel": (u.km / u.s * np.sqrt(a)),
        "potential": (u.km**2 / u.s**2),
        "mass": (1e10 * u.M_sun / h),  # 1e10 factor is just a Gizmo scaling convention
        "rho": (1e10 * u.M_sun * h**2 / (u.kpc**3 * a**3)),
        "internal_energy": (u.km**2 / u.s**2),
        "sfr": (u.M_sun / u.yr),
        "metallicity": (u.dimensionless_unscaled),
        "fHI": (u.dimensionless_unscaled),
        "fH2": (u.dimensionless_unscaled),
        "age": (u.Gyr),
        "bhmass": (1e10 * u.M_sun / h),
        "bhmdot": (1e10 * u.M_sun / (h * u.kpc / (u.km / u.s))),
        "helium_fraction": (u.dimensionless_unscaled),
        "electron_abundance": (u.dimensionless_unscaled),
        "dust_mass": (1e10 * u.M_sun / h),
        "smoothing_length": (u.kpc * a / h),
        "wind_delay_time": (u.kpc / (u.km / u.s) / h),  # GIZMO code time unit
    }

    snap_unit = conversions[dataset]
    target = CODE_UNITS[dataset]
    target_quantity = a**target.a_exponent * target.unit

    factor = (
        (1 * snap_unit) / target_quantity
    ).decompose()  # 1 * snap_unit is needed to convert to an astropy Quantity
    assert factor.unit == u.dimensionless_unscaled, f"Unit mismatch for {dataset}"

    return factor.value


def output_catalogue_path(snapshot_path: Path, output_dir: Path) -> Path:
    """
    Returns the Path object pointing to the final production output analysis catalogue filename.
    """
    return output_dir / f"octavius_{snapshot_path.stem}.hdf5"
