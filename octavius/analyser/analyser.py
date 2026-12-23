"""

Functionality for post-catalogue analysis of raw snapshots by calling the analysis routines
on a subset of groups in a provided catalogue. Allows users to recompute properties with different
config params, alleviating some of the expensive cost of running the full pipeline.

"""

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from mpi4py.MPI import Comm

    from ..data_management import Internals
    from ..snapshot_io import SnapshotReader
    from ..sz import SZMaps
    from ..utils.loader import GroupCollection, OctaviusCatalogue
    from ..xray import XrayGas
    from ..xray.moxha.observations import Observation

# default libraries
from dataclasses import replace
from pathlib import Path
from functools import cached_property

# other packages
import numba
import numpy as np

# internal imports
from ..run_octavius import get_mpi_communicator
from ..data_management import OctaviusConfig, OctaviusConstants, load_internals
from ..log import configure_logger, get_logger
from ..snapshot_io import build_reader
from ..snapshot_io.reordering import OCTAVIUS_GROUP_NAME, reorder_snapshot, revert_snapshot
from ..sz import make_sz_maps
from .background_particles import count_background_particles
from .extinction_curves import compute_extinction_curves
from .local_densities import compute_local_densities
from .methods import AnalysisPlan
from .particle_data import read_particle_data
from .stages import StageResult
from .sz import read_sz_gas
from .xray import observe_halo, read_xray_gas

INTERNALS_FILEPATH = Path(__file__).parent.parent / "internals.yaml"

logger = get_logger()


def build_analyser(
    catalogue: OctaviusCatalogue,
    config: OctaviusConfig | None = None,
    snapshot_path: Path | None = None,
    enable_parallelism: bool = False,
) -> OctaviusAnalyser:
    """
    Constructs an `OctaviusAnalyser` object for flexible post-catalogue analysis of groups in an Octavius catalogue
    via the existing runtime stages. To take advantage of the analyser, use its `reorder_snapshot` method to
    arrange the data on disc into a HPC-compatible format which enables all the analysis routines to be run this way.

    Parameters
    ----------
    catalogue: OctaviusCatalogue
        OctaviusCatalogue object corresponding to the snapshot.
    config: OctaviusConfig or None
        OctaviusConfig object. If not given, the config stored in the catalogue is used.
    snapshot_path: pathlib.Path or None
        Path object pointing to a snapshot (overrides config field).
    enable_parallelism: bool
        Turns on MPI for the analyser. Multithreading is always used.

    Returns
    -------
    analyser: OctaviusAnalyser
        An OctaviusAnalyser object.

    Notes
    -----
    The config can be modified from the one used to create the snapshot. Pipeline-specific parameters will be disregarded.
    """

    # parallelism
    comm = get_mpi_communicator() if enable_parallelism else None

    # grab the config from the catalogue if not passed
    config_from_catalogue = config is None
    if config_from_catalogue:
        overrides = {"snapshot_path": snapshot_path} if snapshot_path is not None else {}
        config = OctaviusConfig.from_catalogue(catalogue_path=catalogue._cat, **overrides)

    # this is a service to the user to let them avoid passing the snapshot
    if snapshot_path is None:
        if not config.snapshot_path.exists():
            raise FileNotFoundError(
                f"Could not find the snapshot by looking for the one in the catalogue ({config.snapshot_path.name}). Please pass it explicitly."
            )
        snapshot_path = config.snapshot_path

    snapshot_path = Path(snapshot_path)  # in case they passed a string (Kyle's issue)

    # initialise data structures
    constants = OctaviusConstants(mu=config.MU, frad=config.FRAD)
    reader = build_reader(snapshot_path=snapshot_path, constants=constants, config=config)
    internals = load_internals(internals_filepath=INTERNALS_FILEPATH, config=config)

    analyser = OctaviusAnalyser(
        reader=reader, catalogue=catalogue, config=config, constants=constants, internals=internals, comm=comm
    )

    # NOTE: the analyser sets up the logger so these log statements can only go here!
    if config_from_catalogue:
        logger.info("Using the config stored in the catalogue.")

    if comm is not None:
        logger.info(f"MPI enabled: {comm.Get_size()} ranks.")

    return analyser


class OctaviusAnalyser:
    """
    Object-oriented interface for dynamic, on-the-fly analysis of groups in a snapshot from the corresponding
    Octavius catalogue.
    """

    def __init__(
        self,
        reader: SnapshotReader,
        catalogue: OctaviusCatalogue,
        config: OctaviusConfig,
        constants: OctaviusConstants,
        internals: Internals,
        comm: Comm | None = None,
    ) -> None:

        self._reader = reader
        self._catalogue = catalogue
        self._config = config
        self._constants = constants
        self._internals = internals
        self._comm = comm

        numba.set_num_threads(config.cores_per_rank)
        configure_logger(
            snapshot_path=config.snapshot_path.stem,
            rank=comm.Get_rank() if comm is not None else 0,
            output_level=config.terminal_output_level,
        )

        self._collections: dict[str, GroupCollection] = {}
        if catalogue.galaxies is not None:
            self._collections["galaxies"] = catalogue.galaxies
        if catalogue.haloes is not None:
            self._collections["haloes"] = catalogue.haloes

        self._is_reordered = reader.handler.has_path(OCTAVIUS_GROUP_NAME)

        # some consistency checks
        if not self._collections:  # high-z snapshots
            raise ValueError("Catalogue contains no group data!")

        # if the snapshot is reordered, check the catalogue matches it
        self._catalogue_set_order = False
        if self._is_reordered:
            attributes = self._reader.handler.read_attributes(OCTAVIUS_GROUP_NAME)
            self._catalogue_set_order = self._catalogue.timestamp == attributes["catalogue_timestamp"]
            if not self._catalogue_set_order and self._catalogue.timestamp < attributes["timestamp"]:
                raise ValueError(
                    f"The catalogue {self._catalogue._cat.name} is older than the reordered snapshot, so was "
                    "not used to reorder it. Please double check the snapshot and catalogue you passed."
                )

    def __repr__(self) -> str:
        return f"<OctaviusAnalyser> | {self._reader.snapshot_path.stem}"

    def update_config(self, **kwargs) -> None:
        """
        Updates the config object with the specified parameters.

        Parameters
        ----------
        **kwargs
            The keyword arguments are replaced in the config.
        """
        self._config = replace(self._config, **kwargs)
        self._internals = load_internals(internals_filepath=INTERNALS_FILEPATH, config=self._config)

    @cached_property
    def is_root(self) -> bool:
        """
        Returns a `bool` indicating whether this rank is the root, meaning it holds the results. This is to
        help if you are less familiar with MPI: simply check `if analyser.is_root:` before accessing anything in
        the `StageResult` object.
        """
        return self._comm is None or self._comm.Get_rank() == 0

    # TODO: add MPI to this?
    def reorder_snapshot(self, reordered_path: Path | None = None, replace: bool = False) -> Path:
        """
        Reorders an on-disc snapshot into a new file where the particles are laid out on disc according to the
        halo & galaxy assignments stored in the `OctaviusCatalogue` from which this `OctaviusAnalyser` was built.
        This is done by creating a new file to which the snapshot data is copied over and reordered, which is then
        renamed to `reordered_path` once the reordering is complete. No data from the original snapshot is mutated during this
        process: once this function is done, you will have a second snapshot. The process performs checks to ensure
        the new file is fully consistent with the old. By selecting `replace`, the original snapshot will be replaced
        once more consistency checks will be performed, irreversibly deleting it.

        Once you have reordered a snapshot, you must build a new `OctaviusAnalyser` for it.

        Parameters
        -----------
        reordered_path: pathlib.Path or None
            The `Path` object to which you would like the reordered snapshot written.
        replace: bool
            Whether to replace the original snapshot in-place. `False` by default.

        Returns
        -------
        output_path: pathlib.Path
            The `Path` object of the new, reordered snapshot.

        """
        path = None
        if self.is_root:
            path = reorder_snapshot(
                reader=self._reader, catalogue=self._catalogue, output_path=reordered_path, replace=replace
            )

        if self._comm is not None:  # so this doesn't crash other ranks
            path = self._comm.bcast(path, root=0)

        return path

    def revert_snapshot_order(self, reordered_path: Path, new_path: Path) -> Path:
        """
        Undoes the snapshot reordering provided by the `reorder_snapshot()` method.

        Parameters
        -----------
        output_path: pathlib.Path or None
            The `Path` object to which you would like the original-ordered snapshot written.

        Returns
        -------
        output_path: pathlib.Path
            The `Path` object of the new snapshot which has the same ordering as the original.
        """
        path = None
        if self.is_root:
            path = revert_snapshot(
                reordered_path=reordered_path, output_path=new_path, n_io_chunks=self._config.n_io_chunks
            )

        if self._comm is not None:  # so this doesn't crash other ranks
            path = self._comm.bcast(path, root=0)

        return path

    def plan(self, group_indices: list[int] | np.ndarray, group_type: str) -> AnalysisPlan:
        """
        Execute a number of stages in order. This is the recommended way to use the `OctaviusAnalyser`.
        It will chain together multiple routines, and the same ordering optimisations present in the
        pipeline to minimise IO costs. These optimisations make the analysis much more efficient. It is
        also a convenient means of producing an output HDF5 file for saving your results to disc.

        Parameters
        ----------
        group_indices: list[int]
            The indices into the Octavius catalogue of the groups to run on. You should only pass indices corresponding
            to one type of group (e.g. only galaxies or only haloes).
        group_type: str
            The type of group the indices are specified for: ``galaxies`` or ``haloes``.

        Returns
        -------
        plan: AnalysisPlan
            An AnalysisPlan, which lets you chain together multiple analysis routines.
        """
        return AnalysisPlan(analyser=self, group_indices=group_indices, group_type=group_type)

    def compute_core_properties(self, group_indices: list[int] | np.ndarray, group_type: str) -> StageResult:
        """
        Runs the core properties routine for the groups (of one group type) specified by group_indices.

        Parameters
        ----------
        group_indices: list[int]
            The indices into the Octavius catalogue of the groups to run on. You should only pass indices corresponding
            to one type of group (e.g. only galaxies or only haloes).
        group_type: str
            The type of group the indices are specified for: ``galaxies`` or ``haloes``.

        Returns
        -------
        result: StageResult
            A StageResult dataclass from which output columns, aligned to group_indices, can be accessed.
        """
        return self.plan(group_indices, group_type).core_properties().run()

    def compute_ptype_specific_properties(self, group_indices: list[int] | np.ndarray, group_type: str) -> StageResult:
        """
        Runs the particle-type specific properties routine for the groups (of one group type) specified by group_indices.

        Parameters
        ----------
        group_indices: list[int]
            The indices into the Octavius catalogue of the groups to run on. You should only pass indices corresponding
            to one type of group (e.g. only galaxies or only haloes).
        group_type: str
            The type of group the indices are specified for: ``galaxies`` or ``haloes``.

        Returns
        -------
        result: StageResult
            A StageResult dataclass from which output columns, aligned to group_indices, can be accessed.
        """
        return self.plan(group_indices, group_type).ptype_specific_properties().run()

    def compute_photometry(
        self,
        group_indices: list[int] | np.ndarray,
        keep_spectra: bool = False,
        orientation: str | np.ndarray | None = None,
    ) -> StageResult:
        """
        Runs the photometry pipeline for the galaxies specified by group_indices, with optional rotation.

        Parameters
        ----------
        group_indices: list[int]
            The indices into the Octavius catalogue of the galaxies to run on.
        keep_spectra: bool
            Whether or not to keep the galaxy spectra (uses more memory). Default: ``False``
        orientation: str | np.ndarray | None
            Orientation to rotate the galaxies into. ``face-on`` and ``side-on`` are available, or a bespoke (3, 3) rotation
            matrix can be passed. If left blank, the default positions will be used.

        Returns
        -------
        result: StageResult
            A StageResult dataclass from which output columns, aligned to group_indices, can be accessed.
        """
        return self.plan(group_indices, "galaxies").photometry(keep_spectra, orientation).run()

    def compute_extinction_curves(
        self, group_indices: list[int] | np.ndarray, wavelengths: np.ndarray | None = None
    ) -> StageResult:
        """
        Computes the extinction curve of the dust in each galaxy from the snapshot's grain-size bins: the opacity of
        the galaxy's grain mixture, weighting each bin by the galaxy's dust mass in it. This is the dust's extinction
        law, independent of where the dust lies relative to the stars. Only available with ``extinction_law:
        GRAIN_BINS``.

        Parameters
        ----------
        group_indices: list[int]
            The indices into the Octavius catalogue of the galaxies to run on.
        wavelengths: np.ndarray, optional
            Rest-frame wavelengths in Angstrom. Defaults to those of the photometry table, as for the spectra.

        Returns
        -------
        result: StageResult
            Columns, aligned to group_indices (NaN for galaxies without dust in the bins):

            - ``extinction_curve``: (n_galaxies, n_wavelengths) A_lambda / A_V, normalised at 5500 Angstrom
            - ``kappa_ext``, ``kappa_abs``: (n_galaxies, n_wavelengths) extinction and absorption per gram of dust,
              in cm^2/g
            - ``R_V``: (n_galaxies) A_V / (A_B - A_V), with A_B at 4400 Angstrom
            - ``grain_masses``: (n_galaxies, n_bins) dust mass per bin in Msun: carbonaceous bins (graphite; then
              amorphous carbon when the snapshot tracks the aromatic share of the carbon dust), then silicate
            - ``grain_radii``: (n_bins) radius of each bin in micron
            - ``grain_materials``: (n_bins) material of each bin: 'carbonaceous', 'amorphous_carbon' or 'silicate'
            - ``aromatic_fraction``: (n_galaxies) aromatic (graphite) share of the carbon dust, 1 if not tracked
            - ``wavelengths``: (n_wavelengths) in Angstrom
        """
        return compute_extinction_curves(self, group_indices, wavelengths)

    def compute_local_densities(
        self, group_indices: list[int] | np.ndarray, radii: list[float], group_type: str
    ) -> StageResult:
        """
        Computes the local number and mass density for the groups (of one group type) specified by group_indices.
        This is not present in the `AnalysisPlan`, because it needs access to the full catalogue. It is a relatively
        lightweight routine compared to its counterparts though.

        Parameters
        ----------
        group_indices: list[int]
            The indices into the Octavius catalogue of the groups to run on. You should only pass indices corresponding
            to one type of group (e.g. only galaxies or only haloes).
        group_type: str
            The type of group the indices are specified for: ``galaxies`` or ``haloes``.

        Returns
        -------
        result: StageResult
            A StageResult dataclass from which output columns, aligned to group_indices, can be accessed.
        """
        return compute_local_densities(self, group_indices, radii, group_type)

    def get_particle_data(
        self,
        name: str,
        ptype: str,
        group_index: int | list[int] | np.ndarray,
        group_type: str = "galaxies",
        to_units: str | None = None,
        to_physical: bool = False,
    ) -> np.ndarray | tuple[np.ndarray, np.ndarray]:
        """
        Reads a particle quantity from the raw snapshot for the members of one or more groups. Values are returned in
        Octavius code units (h factors removed) unless converted with to_units.

        Parameters
        ----------
        name: str
            The Octavius name of the particle quantity (e.g. ``mass``, ``sfr``, ``metallicity``, ``temperature``).
        ptype: str
            The particle type to read: ``star``, ``gas``, ``dm`` or ``bh``.
        group_index: int or list[int] or np.ndarray
            The index (or indices) into the Octavius catalogue of the group(s) to read particles for.
        group_type: str, optional
            The type of group the indices are specified for: ``galaxies`` (default) or ``haloes``.
        to_units: str, optional
            Target units to convert the quantity to.
        to_physical: bool, optional
            Apply conversion to physical (default: code units, which may be comoving).

        Returns
        -------
        values: np.ndarray
            If group_index is a single integer, the particle values of that group.
        values, offsets: tuple[np.ndarray, np.ndarray]
            If group_index is a list or array, the particle values of all the groups concatenated in the order given,
            and the offsets such that ``values[offsets[i] : offsets[i + 1]]`` belongs to ``group_index[i]``.
        """
        return read_particle_data(self, name, ptype, group_index, group_type, to_units, to_physical)

    def count_background_particles(
        self,
        halo_indices: int | list[int] | np.ndarray | None = None,
        radius: str = "r200c",
        hdf5_group: str = "PartType2",
    ) -> int | np.ndarray:
        """
        Counts the low-resolution background particles of a zoom simulation within a radius of each halo's centre (the
        one its radii were measured from, set by halo_centre), to find haloes contaminated by them. Octavius does not
        otherwise read these particles.

        Parameters
        ----------
        halo_indices: int or list[int] or np.ndarray, optional
            The index (or indices) into the Octavius catalogue of the halo(es); all haloes if not given.
        radius: str, optional
            The catalogue radius to count within (default: ``r200c``), e.g. ``r500c`` or ``r200m``.
        hdf5_group: str, optional
            The snapshot particle group holding the background particles (default: ``PartType2``).

        Returns
        -------
        counts: int or np.ndarray
            The number of background particles within the radius of each halo, or -1 where the halo has no such
            radius (e.g. no r200c). A single integer if halo_indices is a single integer.
        """
        return count_background_particles(self, halo_indices, radius, hdf5_group)

    def get_xray_gas(self, halo_index: int, radius_factor: float = 5.0, region: str = "sphere") -> XrayGas:
        """
        Reads the gas around a halo, in physical units, for making mock X-ray observations of it.

        Parameters
        ----------
        halo_index: int
            The index into the Octavius catalogue of the halo.
        radius_factor: float, optional
            For ``region="sphere"``, the radius of the sphere in units of the halo's r500c (default: 5).
        region: str, optional
            ``sphere`` (default) reads all gas within radius_factor * r500c of the halo's minimum potential, searching
            the whole snapshot; ``halo`` reads only the gas belonging to the halo, which is much quicker for large
            snapshots but misses gas outside the halo's boundary.

        Returns
        -------
        gas: XrayGas
            The gas quantities (keyed by Octavius name) with the halo's centre, r500c, m500c and the cosmology, and
            the positions and masses of the other particle types in the same region (for total mass profiles).
        """
        return read_xray_gas(self, halo_index, radius_factor, region)

    def xray_observation(
        self,
        halo_index: int,
        radius_factor: float = 5.0,
        region: str = "sphere",
        make_grad_fields: bool = False,
        **observation_kwargs,
    ) -> Observation:
        """
        Prepares a `moxha` observation of a halo, so its MakePhotons() and ObservePhotons() methods can be.
        used. Requires the optional XR dependencies (yt, pyXSIM and SOXS: pip install octavius[xray]).

        Parameters
        ----------
        halo_index: int
            The index into the Octavius catalogue of the halo.
        radius_factor: float, optional
            Radius of the gas sphere read, in units of r500c (default: 5); MakePhotons(sphere_R500s=...) should not
            exceed it.
        region: str, optional
            ``sphere`` (default) or ``halo``; see get_xray_gas().
        make_grad_fields: bool, optional
            Passed to moxha's Observation.load_ds() to add gradient fields to the dataset (default: ``False``).
        **observation_kwargs
            Passed to moxha's Observation (save_dir, run_ID, emin, emax, emin_for_EW_values, emax_for_EW_values,
            energies_for_Lx_tot, redshift, ...). box_path and snap_num default to the snapshot's path and number.

        Returns
        -------
        observation: octavius.xray.moxha.observations.Observation
            The Observation, with its dataset loaded and the halo set as its active halo.
        """
        return observe_halo(self, halo_index, radius_factor, region, make_grad_fields, observation_kwargs)

    # FIXME: this one takes lots of arguments, this could probably be moved to the config and then
    # use the update_config() method for the same effect
    def sz_maps(
        self,
        halo_index: int,
        n_pixels: int = 500,
        radius_factor: float = 5.0,
        pixel_arcsec: float | None = None,
        redshift: float | None = None,
        axis: str | np.ndarray | list[float] = "z",
        depth_factor: float | None = None,
        region: str = "sphere",
        subtract_bulk_velocity: bool = True,
        exclude_star_forming: bool = False,
        exclude_winds: bool = False,
        sky_position: tuple[float, float] = (194.95, 27.98),
    ) -> SZMaps:
        """
        Makes the thermal and kinetic SZ maps of a halo (Compton y, its y-weighted temperature, tau v_los / c and the
        optical depth), after pymsz's TT_model and TK_model. The maps can be turned into SZ images at any frequency
        (SZMaps.sz_maps), written to FITS (SZMaps.write_fits), or observed with a mock telescope
        (octavius.sz.Telescope.preset(...).observe(maps)).

        Parameters
        ----------
        halo_index: int
            The index into the Octavius catalogue of the halo.
        n_pixels: int, optional
            Pixels per side of the square image (default: 500).
        radius_factor: float, optional
            Radius of the gas sphere read, in units of r500c (default: 5). Without pixel_arcsec, the image spans this
            radius on either side of the centre.
        pixel_arcsec: float, optional
            Pixel size in arcsec at the observed redshift; the image then spans n_pixels of them.
        redshift: float, optional
            Redshift at which the halo is observed, for the angular sizes (default: the snapshot's). The physical
            sizes are those of the snapshot.
        axis: str, array or list, optional
            Line of sight: 'x', 'y', 'z' (default), the rotation angles [alpha, beta, gamma] in degrees, or a 3x3
            rotation matrix (as in pymsz).
        depth_factor: float, optional
            Keep only the gas within depth_factor * r500c of the centre along the line of sight (default: all).
        region: str, optional
            ``sphere`` (default) or ``halo``; see get_xray_gas().
        subtract_bulk_velocity: bool, optional
            Subtract the mass-weighted velocity of the gas within r500c before the kinetic map (default: ``True``).
        exclude_star_forming: bool, optional
            Leave out star-forming gas (default: ``False``).
        exclude_winds: bool, optional
            Leave out decoupled wind particles, where the snapshot records them (default: ``False``).
        sky_position: tuple, optional
            (RA, Dec) of the image centre in degrees, for the FITS WCS (default: (194.95, 27.98), Coma, as pymsz).

        Returns
        -------
        maps: octavius.sz.SZMaps
            The maps, indexed [y, x] in the image plane, with their pixel sizes in kpc and arcsec.
        """
        gas = read_sz_gas(self, halo_index, radius_factor, region)

        return make_sz_maps(
            gas=gas,
            cosmology=self._reader.simulation_attributes.cosmology,
            solar_mass_g=self._constants.M_SUN_G,
            n_pixels=n_pixels,
            half_width_kpc=gas.region_radius if gas.region_radius > 0 else radius_factor * gas.r500,
            pixel_arcsec=pixel_arcsec,
            redshift=redshift,
            axis=axis,
            depth_kpc=None if depth_factor is None else depth_factor * gas.r500,
            subtract_bulk_velocity=subtract_bulk_velocity,
            exclude_star_forming=exclude_star_forming,
            exclude_winds=exclude_winds,
            kernel_type=self._config.kernel_type,
            interpolation_bins=self._config.interpolation_bins,
            sky_position=sky_position,
        )
