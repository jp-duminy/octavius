"""

File for the SnapshotReader base classes. These should only ever be inherited, not instantiated.

The base classes define the machinery for how data is loaded, so this is where you will find the
implementations of the MPI methods defined in parallel_reads.py; this allows the supported simulation formats
to be easily extended by inheriting a reader and having all the MPI trickery handled for you.

"""

# type checking
from typing import TYPE_CHECKING, Any, Callable

if TYPE_CHECKING:
    from ..data_management.conventions import OctaviusConstants
    from .._core.mpi import RedistributionMap
    from mpi4py.MPI import Comm

# default libraries
from pathlib import Path
from abc import ABC, abstractmethod
from functools import cached_property

# other packages
import h5py
import numpy as np
from astropy.cosmology import FlatLambdaCDM, Flatw0waCDM
import astropy.units as u

# internal imports
from .._core.mpi import redistribute_data
from ..data_management.parallel_reading import split_slab, generate_read_plan
from ..data_management.physics import (
    derive_stellar_age,
    calculate_temperature,
    derive_simulation_attributes,
)
from ..data_management.conventions import (
    SimulationAttributes,
    gadget_unit_conversion_factor,
)
from .._core import DATASET_REGISTRY
from .._core.datasets import ID, INDEX
from .._core.elements import ELEMENT_SYMBOLS, element_fraction_name
from ..log import get_logger

logger = get_logger()

SWIFT_NO_GROUP = 2147483647  # SWIFT's FOFGroupIDs sentinel for particles in no group
HALO_ID_PROVENANCE = "octavius_halo_finder"  # attribute marking snapshot halo IDs which Octavius wrote


class SnapshotReader(ABC):
    """
    Abstract base class for snapshot readers; must be inherited by any reader class.
    """

    ptype_map: dict[str, str] = NotImplemented  # for ptype names
    dataset_map: dict[str, str] = NotImplemented  # for ptype datasets
    dataset_map_overrides: dict[tuple[str, str], str] = (
        NotImplemented  # where common datasets have different ptype-specific names
    )
    column_indices: dict[str, int] = NotImplemented  # 2D arrays which need indexing
    id_map: dict[str, str] = NotImplemented  # for halo IDs and particle IDs
    particle_counts: dict[str, int] = NotImplemented
    derived_columns: dict[str, Callable] = {}
    element_dataset: str | None = None  # 2D dataset of element mass fractions, one column per element
    element_columns: list[str | None] = []  # element symbol of each column (None where a column is not an element)

    def __init__(self, snapshot_path: Path, constants: OctaviusConstants, precision: str, n_io_chunks: int) -> None:

        self.snapshot_path = snapshot_path
        self.constants = constants
        self.n_io_chunks = n_io_chunks  # set from config
        self.precision = precision
        self.global_indices: dict[str, np.ndarray] | None = None  # instantiate to None so serial path works
        self.maps: dict[str, np.ndarray] | None = None
        self.subset_indices: np.ndarray | None = None
        self.simulation_attributes: SimulationAttributes | None = None

        self.inverse_ptype_map = {v: k for k, v in self.ptype_map.items()}
        self.read_header()  # should set SimulationAttributes & particle_counts on self
        self._register_elements()

    def _register_elements(self) -> None:
        """
        Makes the mass fraction of each element in the snapshot readable as its own quantity, fraction_<symbol>
        (e.g. fraction_O), by pointing it at its column of the element mass fraction dataset. Elements beyond the
        number of columns actually in the snapshot are dropped with a warning.

        AI-generated: claude-opus-5-5
        """
        self.dataset_map = dict(self.dataset_map)  # copy so the maps shared by the reader class are not changed
        self.column_indices = dict(self.column_indices)

        if not self.element_columns:
            return

        n_columns = self._count_element_columns()
        if len(self.element_columns) > n_columns:
            missing = [symbol for symbol in self.element_columns[n_columns:] if symbol is not None]
            logger.warning(
                f"{self.element_dataset} has {n_columns} columns but {type(self).__name__} expects "
                f"{len(self.element_columns)}; these elements cannot be read: {', '.join(missing)}."
            )
            self.element_columns = self.element_columns[:n_columns]

        for column, symbol in enumerate(self.element_columns):
            if symbol is None:
                continue

            name = element_fraction_name(symbol)
            self.dataset_map[name] = self.element_dataset
            self.column_indices[name] = column

    def _count_element_columns(self) -> int:
        """
        Returns the number of columns of the element mass fraction dataset (0 if no particle type has it).

        AI-generated: claude-opus-5-5
        """
        with h5py.File(self.snapshot_path, "r") as f:
            for hdf5_group in self.ptype_map:
                if hdf5_group in f and self.element_dataset in f[hdf5_group]:
                    shape = f[hdf5_group][self.element_dataset].shape
                    return shape[1] if len(shape) == 2 else 0

        return 0

    @property
    def available_elements(self) -> list[str]:
        """
        The symbols of the elements whose mass fractions can be read from the snapshot.

        AI-generated: claude-opus-5-5
        """
        return [symbol for symbol in self.element_columns if symbol is not None]

    def missing_dataset_message(self, ptype: str, dataset: str) -> str:
        """
        Explains why a dataset cannot be read, listing the available elements if an element was requested.

        AI-generated: claude-opus-5-5
        """
        if dataset.startswith("fraction_") and dataset not in self.dataset_map:
            symbol = dataset.removeprefix("fraction_")
            available = ", ".join(self.available_elements) or "none"
            return (
                f"'{dataset}': {symbol} is not among the elements of this {type(self).__name__} snapshot. "
                f"Elements available: {available}."
            )

        return f"'{dataset}' is not available for {ptype} in the snapshot."

    def read_dataset(self, ptype: str, dataset: str) -> np.ndarray:
        """
        Reads a particle dataset from the HDF5 file, returning it as an ndarray converted into
        internal code units and appropriate dtype, masked to the rank's allocation.
        """
        if not self.has_dataset(ptype, dataset):
            raise KeyError(self.missing_dataset_message(ptype=ptype, dataset=dataset))

        logger.debug(f"Loading '{dataset}' for {ptype}.")

        if dataset in self.derived_columns:
            return self.derived_columns[dataset](ptype).astype(
                self._dataset_dtype(dataset), copy=False
            )  # passes it to a bespoke function

        return self._read_raw(ptype, dataset)

    def read_requested_columns(
        self,
        ptype: str,
        datasets: list[str],
        sorted_snapshot_indices: np.ndarray,
    ) -> dict[str, np.ndarray]:
        """
        Reads requested datasets for a stage.
        """
        self.subset_indices = sorted_snapshot_indices
        result = {dataset: self.read_dataset(ptype, dataset) for dataset in datasets}

        return result

    def _read_raw(self, ptype: str, dataset: str) -> np.ndarray:
        """
        Reads a HDF5 dataset from the file, handling dtypes, unit conversions, and masks.
        """
        hdf5_group = self.inverse_ptype_map[ptype]
        hdf5_name = self.dataset_map_overrides.get((ptype, dataset), self.dataset_map[dataset])

        # serial mini-slice reads for analyser
        if self.subset_indices is not None:
            read_plan = generate_read_plan(idx_sorted=self.subset_indices)

            with h5py.File(self.snapshot_path, "r") as f:
                hdf5_dataset = f[hdf5_group][hdf5_name]
                conversion_factor = self._unit_conversion_factor(dataset=dataset, hdf5_dataset=hdf5_dataset)
                n_particles = len(self.subset_indices)

                # allocate output
                if dataset in self.column_indices:
                    values = np.empty(n_particles, dtype=hdf5_dataset.dtype)
                else:
                    full_shape = (n_particles,) + hdf5_dataset.shape[1:]
                    values = np.empty(full_shape, dtype=hdf5_dataset.dtype)

                # iterate over the slices and read them into the output
                position = 0
                for read_slice, mask in read_plan:
                    if dataset in self.column_indices:  # 2D columns
                        chunk = hdf5_dataset[read_slice, self.column_indices[dataset]]
                    else:
                        chunk = hdf5_dataset[read_slice]

                    if mask is not None:
                        chunk = chunk[mask]

                    values[position : position + len(chunk)] = chunk
                    position += len(chunk)  # analogous to offsets array

            # close file, convert units and return (no MPI)
            output = self._convert_units(dataset=dataset, values=values, conversion_factor=conversion_factor)

            return output

        # pipeline read path (optional MPI, chunked/slab reads with redistribution)
        slab = self.slabs[ptype]
        slab_length = slab.stop - slab.start

        with h5py.File(self.snapshot_path, "r") as f:
            hdf5_dataset = f[hdf5_group][hdf5_name]
            conversion_factor = self._unit_conversion_factor(dataset=dataset, hdf5_dataset=hdf5_dataset)

            if dataset in self.column_indices:  # for metallicity columns
                col_idx = self.column_indices[dataset]
                raw_array = np.empty(slab_length, dtype=hdf5_dataset.dtype)

                for chunk in split_slab(slab, self.n_io_chunks):
                    offset = chunk.start - slab.start
                    chunk_length = chunk.stop - chunk.start
                    raw_array[offset : offset + chunk_length] = hdf5_dataset[chunk, col_idx]

            else:  # read flat for all others
                full_shape = (slab_length,) + hdf5_dataset.shape[
                    1:
                ]  # this returns () if flat and tuple addition handles it (shape needed for 3d columns)
                raw_array = np.empty(full_shape, dtype=hdf5_dataset.dtype)

                for chunk in split_slab(slab, self.n_io_chunks):
                    offset = chunk.start - slab.start
                    chunk_length = chunk.stop - chunk.start
                    raw_array[offset : offset + chunk_length] = hdf5_dataset[chunk]

            filtered_array = raw_array[self.masks[ptype]]

        # close file, convert units, return
        output = self._convert_units(dataset=dataset, values=filtered_array, conversion_factor=conversion_factor)

        if self.maps is not None:
            result = redistribute_data(local_data=output, redistribution_map=self.maps[ptype], comm=self.comm)
        else:
            result = output

        return result

    def set_maps(
        self,
        slabs: dict[str, slice],
        masks: dict[str, np.ndarray],
        maps: dict[str, RedistributionMap],
        comm: Comm | None,
    ) -> None:
        """
        Sets the per-rank slabs (which part of the dataset it reads); the masks (for the haloes which belong to it);
        the maps (to know where other haloes belong); and the COMM_WORLD object (for MPI)
        """
        self.slabs = slabs
        self.masks = masks
        self.maps = maps
        self.comm = comm
        self.global_indices: dict[str, np.ndarray] = {}

        assert slabs.keys() == masks.keys()

        for ptype in sorted(
            masks
        ):  # must be sorted so ranks iterate in same order, otherwise rank desync crashes can occur
            slab = slabs[ptype]
            global_indices = np.arange(slab.start, slab.stop, dtype=INDEX)[masks[ptype]]
            self.global_indices[ptype] = redistribute_data(
                local_data=global_indices, redistribution_map=maps[ptype], comm=comm
            )

    def has_dataset(self, ptype: str, dataset: str) -> bool:
        """
        Checks whether a dataset exists in the snapshot.
        """
        if dataset in self.derived_columns:  # trying to support this would be tricky, it will raise an error anyway
            return True

        hdf5_group = self.inverse_ptype_map[ptype]
        hdf5_name = self.dataset_map_overrides.get((ptype, dataset), self.dataset_map.get(dataset))

        logger.debug(f"Checking for raw snapshot dataset '{hdf5_name}' ('{dataset}') ")

        if hdf5_name is None:  # if not defined in the dataset maps
            logger.warning(f"{dataset} is not defined to the reader class.")
            return False

        with h5py.File(self.snapshot_path, "r") as f:
            return hdf5_name in f.get(hdf5_group, {})

    @cached_property
    def available_ptypes(self) -> list[str]:
        """
        Finds which ptypes are available in the raw snapshot (using internal names)
        """
        with h5py.File(self.snapshot_path) as f:
            return [pt for raw, pt in self.ptype_map.items() if raw in f and len(f[raw]) > 0]

    def read_full_dataset(self, ptype: str, dataset: str, slab: slice | None = None) -> np.ndarray:
        """
        Reads an entire particle dataset (or just the given slab of it) in internal code units, ignoring the pipeline's
        slabs, masks and redistribution. This is for pre-processing (e.g. halo finding) before the particle
        distribution across ranks is known.
        """
        hdf5_group = self.inverse_ptype_map[ptype]
        hdf5_name = self.dataset_map_overrides.get((ptype, dataset), self.dataset_map[dataset])

        with h5py.File(self.snapshot_path, "r") as f:
            hdf5_dataset = f[hdf5_group][hdf5_name]
            conversion_factor = self._unit_conversion_factor(dataset=dataset, hdf5_dataset=hdf5_dataset)
            if slab is None:
                slab = slice(0, hdf5_dataset.shape[0])
            values = np.empty((slab.stop - slab.start,) + hdf5_dataset.shape[1:], dtype=hdf5_dataset.dtype)

            for chunk in split_slab(slab, self.n_io_chunks):
                values[chunk.start - slab.start : chunk.stop - slab.start] = hdf5_dataset[chunk]

        return self._convert_units(dataset=dataset, values=values, conversion_factor=conversion_factor)

    def read_unmapped_dataset(self, hdf5_group: str, dataset: str) -> np.ndarray:
        """
        Reads a whole dataset (e.g. ``pos``) in internal code units from a particle group that is not mapped to an
        Octavius ptype, such as the low-resolution background particles (PartType2) of zoom simulations. Returns an
        empty array if the group or dataset is not in the snapshot.
        """
        hdf5_name = self.dataset_map[dataset]

        with h5py.File(self.snapshot_path, "r") as f:
            if hdf5_group not in f or hdf5_name not in f[hdf5_group]:
                return np.empty((0, 3) if dataset in ("pos", "vel") else 0, dtype=self._dataset_dtype(dataset))

            hdf5_dataset = f[hdf5_group][hdf5_name]
            conversion_factor = self._unit_conversion_factor(dataset=dataset, hdf5_dataset=hdf5_dataset)
            values = np.empty(hdf5_dataset.shape, dtype=hdf5_dataset.dtype)
            for chunk in split_slab(slice(0, hdf5_dataset.shape[0]), self.n_io_chunks):
                values[chunk] = hdf5_dataset[chunk]

        return self._convert_units(dataset=dataset, values=values, conversion_factor=conversion_factor)

    def read_particle_ids(self, ptype: str) -> np.ndarray:
        """
        Reads the snapshot particle IDs for the specified ptype. Returns an array of IDs.
        """
        hdf5_group = self.inverse_ptype_map[ptype]
        pid_name = self.id_map["particle_id"]

        with h5py.File(self.snapshot_path, "r") as f:
            hdf5_dataset = f[hdf5_group][pid_name]

            if self.maps is None:
                total_length = hdf5_dataset.shape[0]
                particle_ids = np.empty(total_length, dtype=hdf5_dataset.dtype)

                for chunk in split_slab(slice(0, total_length), self.n_io_chunks):
                    offset = chunk.start
                    chunk_length = chunk.stop - chunk.start
                    particle_ids[offset : offset + chunk_length] = hdf5_dataset[chunk]

                result = particle_ids

            else:
                slab = self.slabs[ptype]
                slab_length = slab.stop - slab.start
                particle_ids = np.empty(slab_length, dtype=hdf5_dataset.dtype)

                for chunk in split_slab(slab, self.n_io_chunks):
                    offset = chunk.start - slab.start
                    chunk_length = chunk.stop - chunk.start
                    particle_ids[offset : offset + chunk_length] = hdf5_dataset[chunk]

                filtered_particle_ids = particle_ids[self.masks[ptype]]
                result = redistribute_data(
                    local_data=filtered_particle_ids, redistribution_map=self.maps[ptype], comm=self.comm
                )

        return result.astype(ID)

    def _convert_units(self, dataset: str, values: np.ndarray, conversion_factor: float) -> np.ndarray:
        """
        Converts units and dtype from raw snapshot to Octavius internal.
        """
        values = values.astype(self._dataset_dtype(dataset), copy=False)  # cast before conversion for precision

        if dataset == "age":  # age needs cosmology calls so has a unique branch
            return derive_stellar_age(
                formation_time=values,
                time_gyr=self.simulation_attributes.time_gyr,
                cosmology=self.simulation_attributes.cosmology,
            )

        if conversion_factor != 1.0:
            values *= conversion_factor

        return values

    def _dataset_dtype(self, dataset: str) -> type[np.floating]:
        """
        Helper to get single/double precision for datasets through the user preference.
        """
        if self.precision == "SINGLE":
            return np.float32

        return DATASET_REGISTRY[dataset].dtype

    @abstractmethod
    def read_header(self) -> SimulationAttributes:
        """
        Read header attributes and, where necessary, convert units; must create a SimulationAttributes dataclass.
        """
        ...

    @abstractmethod
    def _unit_conversion_factor(self, dataset: str, hdf5_dataset: h5py.Dataset) -> float:
        """
        Snapshot-specific unit conversion factors.
        """
        ...

    @abstractmethod
    def read_halo_ids(self, ptype: str, slab: slice = slice(None)) -> np.ndarray:
        """
        Reads snapshot-assigned HaloIDs and maps them to a continuous 0-indexed array with a sentinel value of -1.
        """
        ...

    def encode_halo_ids(self, halo_ids: np.ndarray) -> np.ndarray:
        """
        The inverse of read_halo_ids(): maps 0-indexed HaloIDs (sentinel -1) to the snapshot's own convention, for
        writing them back to the snapshot.
        """
        raise NotImplementedError(f"{type(self).__name__} snapshots cannot store halo IDs.")

    def has_halo_ids(self, ptype: str) -> bool:
        """
        Checks whether the snapshot contains HaloIDs for a ptype.
        """
        halo_id_name = self.id_map.get("HaloID")
        if not halo_id_name:
            return False

        with h5py.File(self.snapshot_path, "r") as f:
            return halo_id_name in f.get(self.inverse_ptype_map[ptype], {})

    def write_halo_ids(
        self,
        field_ids: dict[str, np.ndarray],
        slabs: dict[str, slice],
        comm: Comm | None,
        attributes: dict[str, Any],
    ) -> bool:
        """
        Collective. Writes HaloIDs (each rank's slabs, 0-indexed) into the snapshot in its own convention, so they can
        be read back with read_halo_ids(); the datasets are tagged with attributes (provenance). Halo IDs not written
        by Octavius are never overwritten, and an unwritable snapshot is skipped with a warning. Ranks write in turn.
        Returns whether the halo IDs were written.
        """
        rank = comm.Get_rank() if comm is not None else 0
        n_ranks = comm.Get_size() if comm is not None else 1
        ptypes = sorted(field_ids)  # ranks must iterate in same order

        problem = self._create_halo_id_datasets(ptypes=ptypes, attributes=attributes) if rank == 0 else None
        if comm is not None:
            problem = comm.bcast(problem, root=0)
        if problem is not None:
            logger.warning(f"Not writing halo IDs to the snapshot: {problem}")
            return False

        halo_id_name = self.id_map["HaloID"]
        for turn in range(n_ranks):  # HDF5 without MPI-IO cannot be written to by several processes at once
            if rank == turn:
                with h5py.File(self.snapshot_path, "r+") as f:
                    for ptype in ptypes:
                        slab = slabs[ptype]
                        encoded = self.encode_halo_ids(field_ids[ptype])
                        hdf5_dataset = f[self.inverse_ptype_map[ptype]][halo_id_name]

                        for chunk in split_slab(slab, self.n_io_chunks):
                            hdf5_dataset[chunk] = encoded[chunk.start - slab.start : chunk.stop - slab.start]
            if comm is not None:
                comm.Barrier()

        logger.info(f"Wrote halo IDs to {self.snapshot_path} as '{halo_id_name}' for {', '.join(ptypes)}.")
        return True

    def _create_halo_id_datasets(self, ptypes: list[str], attributes: dict[str, Any]) -> str | None:
        """
        Creates the (empty) HaloID datasets, replacing any previously written by Octavius. Returns why the halo IDs
        cannot be written, or None if they can.
        """
        halo_id_name = self.id_map.get("HaloID")
        if not halo_id_name:
            return f"{type(self).__name__} snapshots cannot store halo IDs."

        try:
            f = h5py.File(self.snapshot_path, "r+")
        except OSError as error:
            return f"the snapshot could not be opened for writing ({error})."

        with f:
            for ptype in ptypes:  # check everything before changing anything
                group = f[self.inverse_ptype_map[ptype]]
                if halo_id_name in group and HALO_ID_PROVENANCE not in group[halo_id_name].attrs:
                    return f"{group.name}/{halo_id_name} already exists and was not written by Octavius."

            for ptype in ptypes:
                group = f[self.inverse_ptype_map[ptype]]
                if halo_id_name in group:
                    del group[halo_id_name]
                dataset = group.create_dataset(halo_id_name, shape=(self.particle_counts[ptype],), dtype=ID)
                dataset.attrs.update(attributes)

        return None


class SwiftReader(SnapshotReader):
    """
    Base SWIFT snapshot reader; should not be directly instantiated, only inherited.
    """

    ptype_map: dict[str, str] = {  # invariant for SWIFT snaps
        "PartType0": "gas",
        "PartType1": "dm",
        "PartType4": "star",
        "PartType5": "bh",
    }

    dataset_map: dict[str, str] = {  # SWIFT-invariant names (subset)
        "pos": "Coordinates",
        "vel": "Velocities",
        "mass": "Masses",
        "potential": "Potentials",
        "internal_energy": "InternalEnergies",
        "rho": "Densities",
        "sfr": "StarFormationRates",
        "age": "BirthScaleFactors",
        "metallicity": "MetalMassFractions",
        "temperature": "Temperatures",
        "helium_fraction": "ElementMassFractions",
        "bhmass": "SubgridMasses",
        "bhmdot": "AccretionRates",
        "smoothing_length": "SmoothingLengths",
    }

    dataset_map_overrides: dict[tuple[str, str], str] = {  # global overrides (dynamical vs subgrid bh mass)
        ("bh", "mass"): "DynamicalMasses",
    }

    id_map: dict[str, str] = {  # also invariant for SWIFT
        "particle_id": "ParticleIDs",
        "HaloID": "FOFGroupIDs",
    }

    column_indices = {
        "helium_fraction": 1,  # slice of 2D datasets
    }

    element_dataset = "ElementMassFractions"  # element_columns are read from the snapshot in read_header()

    def __init__(self, snapshot_path: Path, constants: OctaviusConstants, precision: str, n_io_chunks: int) -> None:

        super().__init__(snapshot_path, constants, precision, n_io_chunks)
        self.derived_columns: dict[str, Callable] = {"sfr": self._derive_sfr}

    def read_header(self) -> SimulationAttributes:
        """
        Parses header attributes into a dataclass (does derived quantities too). SWIFT can do simulations with evolving dark energy, so we use flat w0wa cdm cosmology, which reduces to flat lambda cdm when wa = 0; SWIFT also splits the header into cosmology and header fields.
        """
        with h5py.File(self.snapshot_path, "r") as f:
            cosmo = f["Cosmology"].attrs
            header = f["Header"].attrs

            boxsize_vec = header["BoxSize"]  # usually stored as (x, y, z) in Mpc comoving
            boxsize_raw = boxsize_vec[0]
            assert np.allclose(boxsize_vec, boxsize_raw), "Octavius does not presently support non-cubic boxes."

            unit_length_cgs = f["Units"].attrs["Unit length in cgs (U_L)"].item()
            boxsize_cgs = boxsize_raw * unit_length_cgs
            boxsize_kpc = boxsize_cgs / u.kpc.to(u.cm)

            n_star = header["NumPart_Total"][4]
            n_gas = header["NumPart_Total"][0]

            self.n_particles_total = header["NumPart_Total"]
            self.particle_counts = {
                ptype_name: int(self.n_particles_total[int(hdf5_key[-1])])
                for hdf5_key, ptype_name in self.ptype_map.items()
                if ptype_name in self.available_ptypes
            }

            h = cosmo["h"].item()
            a = cosmo["Scale-factor"].item()
            w_0 = cosmo["w_0"].item()
            w_a = cosmo["w_a"].item()
            T_cmb_0 = cosmo["T_CMB_0 [K]"].item()  # I am not sure if this is strictly necessary but I put it in anyway
            redshift = cosmo["Redshift"].item()
            omega_matter = cosmo["Omega_m"].item()
            omega_lambda = cosmo["Omega_lambda"].item()

            self.element_columns = _read_swift_element_columns(f)

        for ptype, count in self.particle_counts.items():
            logger.info(f"  {ptype}: {count:,} particles")

        flat_w0wa_cdm = Flatw0waCDM(
            H0=100 * h, Om0=omega_matter, Tcmb0=T_cmb_0, w0=w_0, wa=w_a
        )  # reduces to lambdacdm if wa=0

        self.simulation_attributes = derive_simulation_attributes(
            cosmology=flat_w0wa_cdm,
            h=h,
            a=a,
            w_0=w_0,
            w_a=w_a,
            redshift=redshift,
            omega_matter=omega_matter,
            omega_lambda=omega_lambda,
            boxsize=boxsize_kpc,
            n_star=n_star,
            n_gas=n_gas,
            constants=self.constants,
        )

        return self.simulation_attributes

    def _unit_conversion_factor(self, dataset: str, hdf5_dataset: h5py.Dataset):
        """
        SWIFT units, parsed from dataset attrs.
        """
        a_exp = hdf5_dataset.attrs["a-scale exponent"]
        h_exp = hdf5_dataset.attrs["h-scale exponent"]
        cgs_factor = hdf5_dataset.attrs["Conversion factor to CGS (not including cosmological corrections)"]

        # a field SWIFT writes in physical units (e.g. KIARA's SubgridDensities) keeps the a-scale exponent of its
        # comoving form in the attributes, but its values carry no factor of a
        if int(np.asarray(hdf5_dataset.attrs.get("Value stored as physical", 0)).ravel()[0]) == 1:
            a_exp = 0.0

        target_units = DATASET_REGISTRY[dataset]
        target_cgs_units = (1.0 * target_units.unit).cgs.value
        a_correction = self.simulation_attributes.scale_factor ** (a_exp - target_units.a_exponent)
        h_correction = self.simulation_attributes.h**h_exp  # code units do not carry h

        unit_factor = (a_correction * h_correction) * (cgs_factor / target_cgs_units)

        return unit_factor

    def read_halo_ids(self, ptype: str, slab: slice = slice(None)) -> np.ndarray:
        """
        Reads (placeholder) FOFGroupIDs as HaloIDs if the external doesn't exist. SWIFT sentinel value is the uint32 max.
        """
        hdf5_group = self.inverse_ptype_map[ptype]
        halo_id_name = self.id_map["HaloID"]

        if slab.start is None:  # SnapshotHaloSource calls this without slab arg
            slab = slice(0, self.particle_counts[ptype])

        slab_length = slab.stop - slab.start

        with h5py.File(self.snapshot_path, "r") as f:
            halo_hdf5_dataset = f[hdf5_group][halo_id_name]
            raw_halo_ids = np.empty(shape=slab_length, dtype=halo_hdf5_dataset.dtype)

            for chunk in split_slab(slab, self.n_io_chunks):
                offset = chunk.start - slab.start
                chunk_length = chunk.stop - chunk.start
                raw_halo_ids[offset : offset + chunk_length] = halo_hdf5_dataset[chunk]

            raw_halo_ids = raw_halo_ids.astype(ID, copy=False)

        sentinel_mask = raw_halo_ids == SWIFT_NO_GROUP  # int32 max value (as for why they do this? I have no idea)
        raw_halo_ids -= 1  # SWIFT is also 1-indexed
        raw_halo_ids[sentinel_mask] = -1

        return raw_halo_ids

    def encode_halo_ids(self, halo_ids: np.ndarray) -> np.ndarray:
        """
        Maps 0-indexed HaloIDs to SWIFT FOFGroupIDs (1-indexed, with SWIFT's sentinel).
        """
        return np.where(halo_ids == -1, SWIFT_NO_GROUP, halo_ids + 1).astype(ID)

    def _derive_sfr(self, ptype: str = "gas") -> np.ndarray:
        """
        Sets the negative SFRs stored in SWIFT snapshots to 0.
        """
        sfrs = self._read_raw(ptype=ptype, dataset="sfr")
        np.maximum(sfrs, 0.0, out=sfrs)

        return sfrs


class GadgetReader(SnapshotReader):
    """
    Parses GADGET-style snapshots. Should only be inherited, never directly instantiated.
    """

    ptype_map = {
        "PartType0": "gas",
        "PartType1": "dm",
        "PartType4": "star",
        "PartType5": "bh",
    }
    dataset_map = {
        "pos": "Coordinates",
        "vel": "Velocities",
        "mass": "Masses",
        "HI_abundance": "NeutralHydrogenAbundance",
        "internal_energy": "InternalEnergy",
        "electron_abundance": "ElectronAbundance",
        "rho": "Density",
        "bhmass": "BH_Mass",
        "bhmdot": "BH_Mdot",
    }

    id_map = {
        "particle_id": "ParticleIDs",
    }

    dataset_map_overrides: dict[tuple[str, str], str] = {}

    def __init__(self, snapshot_path: Path, constants: OctaviusConstants, precision: str, n_io_chunks: int) -> None:

        super().__init__(snapshot_path, constants, precision, n_io_chunks)
        self.unit_conversions = {
            dataset: gadget_unit_conversion_factor(
                dataset, self.simulation_attributes.h, self.simulation_attributes.scale_factor
            )
            for dataset in self.dataset_map
            if DATASET_REGISTRY[dataset].unit != u.dimensionless_unscaled
        }
        self.derived_columns: dict[str, Callable] = {
            "temperature": self._derive_temperature,
        }

    def read_header(self) -> SimulationAttributes:
        """
        Parses header attributes into a dataclass (does derived quantities too); assumes FlatLambdaCDM
        """
        with h5py.File(self.snapshot_path, "r") as f:
            header = f["Header"].attrs

            h = header["HubbleParam"]
            boxsize = header["BoxSize"] / h
            omega_matter = header["Omega0"]
            omega_lambda = header["OmegaLambda"]
            a = header["Time"]
            redshift = header["Redshift"]
            n_star, n_gas = header["NumPart_Total"][4], header["NumPart_Total"][0]

            self.n_particles_total = header["NumPart_Total"]
            self.particle_counts = {
                ptype_name: int(self.n_particles_total[int(hdf5_key[-1])])
                for hdf5_key, ptype_name in self.ptype_map.items()
                if ptype_name in self.available_ptypes
            }

        for ptype, count in self.particle_counts.items():
            logger.info(f"  {ptype}: {count:,} particles")

        flat_lambda_cdm = FlatLambdaCDM(H0=100 * h, Om0=omega_matter)  # always flatlambdacdm for GADGET

        self.simulation_attributes = derive_simulation_attributes(
            cosmology=flat_lambda_cdm,
            h=h,
            a=a,
            w_0=-1,  # always flatlambdacdm
            w_a=0,
            redshift=redshift,
            omega_matter=omega_matter,
            omega_lambda=omega_lambda,
            boxsize=boxsize,
            n_star=n_star,
            n_gas=n_gas,
            constants=self.constants,
        )

        return self.simulation_attributes

    # FIXME: currently only works for default units, doesn't parse exotic snapshot code units
    def _unit_conversion_factor(self, dataset: str, hdf5_dataset: h5py.Dataset) -> float:
        """
        Calls unit conversion factors from Gizmo documentation.
        """
        hdf5_dataset = hdf5_dataset  # unused
        conversion_factor = self.unit_conversions.get(dataset, 1.0)

        return conversion_factor

    def _derive_temperature(self, ptype: str = "gas") -> np.ndarray:
        """
        Reads data to calculate temperature according to method described
        in http://www.tapir.caltech.edu/~phopkins/Site/GIZMO_files/gizmo_documentation.html
        """
        assert ptype == "gas", f"Temperature is configured to be computed from gas, not {ptype}."

        internal_energy = self._read_raw(ptype, "internal_energy")

        try:
            electron_abundance = self._read_raw(ptype, "electron_abundance")
        except KeyError:
            electron_abundance = np.ones_like(internal_energy)

        helium_fraction = self._read_raw(ptype, "helium_fraction")

        temperature = calculate_temperature(
            internal_energy=internal_energy,
            electron_abundance=electron_abundance,
            helium_fraction=helium_fraction,
            constants=self.constants,
        )

        return temperature


def _read_swift_element_columns(f: h5py.File) -> list[str | None]:
    """
    Reads the element of each column of SWIFT's ElementMassFractions from the names SWIFT stores in
    SubgridScheme/NamedColumns, converted to element symbols. Returns an empty list if the names are not stored.

    AI-generated: claude-opus-5-5
    """
    named_columns = f.get("SubgridScheme/NamedColumns/ElementMassFractions")
    if named_columns is None:
        logger.warning("No element names in SubgridScheme/NamedColumns; individual elements cannot be read.")
        return []

    element_columns: list[str | None] = []
    symbols = set(ELEMENT_SYMBOLS.values())

    for raw_name in named_columns[:]:
        name = raw_name.decode() if isinstance(raw_name, bytes) else str(raw_name)

        if name in ELEMENT_SYMBOLS:  # full name, e.g. Oxygen
            element_columns.append(ELEMENT_SYMBOLS[name])
        elif name in symbols:  # already a symbol, e.g. O
            element_columns.append(name)
        else:
            logger.warning(f"Unrecognised element column '{name}' in ElementMassFractions; it will not be readable.")
            element_columns.append(None)

    return element_columns
