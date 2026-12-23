"""

Contains functionality for reordering an arbitrary snapshot on disc into a bespoke, HPC-ordered format
which allows:

- Out-of-core streaming and chunking for OctaviusAnalyser workflows
- Up to 30x faster IO with reduced memory footprint when accessing individual haloes/galaxies from a snapshot
- Much simpler, cache-able access to groups on disc

Among the principal challenges Octavius faces is getting data off disc and into RAM in a way which
suits all formats, is fast, and memory efficient. This issue became the most pressing with the introduction of
the OctaviusAnalyser, which is designed for on-the-fly post-catalogue analysis and rerunning routines on a subset of
the snapshot. Taking control of the layout on data on disc is invasive, but solves all these problems.

"""

# type checking
from typing import TYPE_CHECKING, NamedTuple

if TYPE_CHECKING:
    from .snapshot_readers_base import SnapshotReader
    from ..utils.loader import OctaviusCatalogue

# default libraries
from pathlib import Path
from datetime import datetime, timezone
from time import perf_counter

# other packages
import h5py
import numpy as np

# internal imports
from .._core.datasets import ID, INDEX
from ..data_management.parallel_reading import split_slab
from ..log import get_logger

logger = get_logger()

OCTAVIUS_GROUP_NAME = "octavius"


class ParticleOrdering(NamedTuple):
    """
    Contains the ordering of one ptype as it would look in the reordered snapshot. Uses the classic contiguous
    0-indexed with -1 sentinel value convention, the idea being the `HaloSource` can read these just like
    a snapshot would be able to.

    - order: for position i, gives the original idx of the particle which now sits there
    - halo_ids / subhalo_ids take their usual meaning
    - halo_starts / galaxy_starts: NOT offsets, just where each halo and galaxy starts in the new file

    For reordering:

    new_dataset = old_dataset[order]

    old_dataset[order] = new_dataset
    """

    order: np.ndarray
    halo_ids: np.ndarray
    subhalo_ids: np.ndarray
    halo_starts: np.ndarray
    galaxy_starts: np.ndarray


def reorder_snapshot(
    reader: SnapshotReader, catalogue: OctaviusCatalogue, output_path: Path | None = None, replace: bool = False
) -> Path:
    """
    Writes a copy of the snapshot to `output_path`, reordering the layout of particles on disc such that they
    are in contiguous slices corresponding to the haloes/galaxies in the provided `catalogue`.

    Everything will be copied over before the file takes the name of `output_path`, so you can tell if
    the reorder got interrupted. Everything from the original snapshot is only accessed in read mode.
    """

    # some basic user errors
    if replace == (output_path is not None):
        raise ValueError(
            "The replace and output_path arguments are mutually exclusive, please provide one or the other."
        )
    # find symlinks and make sure we're dealing with a path object
    output_path = reader.snapshot_path.resolve() if replace else Path(output_path)

    if not replace and output_path.exists():
        raise FileExistsError(f"{output_path} already exists.")

    verify_catalogue_matches(reader=reader, catalogue=catalogue)

    logger.info(f"Reordering {reader.snapshot_path.name} by {catalogue._cat.name}.")
    temporary_path = output_path.with_name(f"{output_path.name}.tmp")

    with h5py.File(reader.snapshot_path, "r") as old_file, h5py.File(temporary_path, "w") as new_file:
        # copy over the header/metadata, stamp new metadata on and write the hierarchy
        _copy_attributes(source=old_file, destination=new_file)
        octavius_group = new_file.create_group(OCTAVIUS_GROUP_NAME)
        octavius_group.attrs["timestamp"] = datetime.now(timezone.utc).isoformat()
        octavius_group.attrs["catalogue_name"] = catalogue._cat.name
        octavius_group.attrs["catalogue_timestamp"] = catalogue.timestamp
        logger.info("Successfully copied header and metadata.")

        write_hierarchy(octavius_group, catalogue)
        logger.info("Successfully wrote in the halo/subhalo/galaxy hierarchy.")

        for name in old_file:
            link = old_file.get(name, getlink=True)  # for handling VDS
            ptype = reader.ptype_map.get(name)

            # avoid double-writing symlinks
            if not isinstance(link, h5py.HardLink):
                new_file[name] = link

            # reorder the core octavius ptypes
            elif ptype in reader.particle_counts:
                t0 = perf_counter()

                ordering = order_particles(catalogue, ptype, reader.particle_counts[ptype])
                ptype_group = octavius_group.create_group(ptype)
                ptype_group.attrs["hdf5_group"] = name  # for the revert so we can relocate these particles
                write_new_particle_cols(ptype_group, ordering)
                order = ordering.order
                del ordering  # can get rid of the object
                write_particle_group(old_file[name], new_file.create_group(name), order, reader.n_io_chunks)
                del order  # and get rid of the array we pulled out

                logger.info(f"  {ptype}: reordered in {perf_counter() - t0:.1f}s.")

            # everything else goes over as-is
            elif name == "Cells":  # for swift, move this into the octavius group since it no longer applies
                old_file.copy(name, octavius_group)
            else:
                old_file.copy(name, new_file)

    if replace:  # after this check, the original snapshot is forever gone!
        verify_reordered_snapshot(reader.snapshot_path, temporary_path, reader.n_io_chunks)
    temporary_path.replace(output_path)
    logger.info(f"Successfully created a new snapshot at {output_path}.")

    return output_path


def revert_snapshot(reordered_path: Path, output_path: Path, n_io_chunks: int = 10) -> Path:
    """
    The inverse of `reorder_snapshot()`.
    """
    if output_path.exists():
        raise FileExistsError(f"{output_path} already exists.")

    logger.info(f"Reverting {reordered_path.name} to the original snapshot ordering.")
    temporary_path = output_path.with_name(f"{output_path.name}.tmp")

    with h5py.File(reordered_path, "r") as reordered_file, h5py.File(temporary_path, "w") as reverted_file:
        octavius_group = reordered_file[OCTAVIUS_GROUP_NAME]
        orders = {group.attrs["hdf5_group"]: group["order"] for group in octavius_group.values() if "order" in group}
        _copy_attributes(source=reordered_file, destination=reverted_file)

        for name in reordered_file:
            link = reordered_file.get(name, getlink=True)

            # don't write any octavius stuff to the old snap
            if name == OCTAVIUS_GROUP_NAME:
                continue

            elif not isinstance(link, h5py.HardLink):  # same VDS skip
                reverted_file[name] = link

            elif name in orders:
                order = orders[name][:]
                new_positions = np.empty_like(order)  # position of og particles in reordered file
                new_positions[order] = np.arange(len(order))
                del order
                write_particle_group(reordered_file[name], reverted_file.create_group(name), new_positions, n_io_chunks)
                del new_positions
                logger.info(f"  {name}: reverted successfully.")
            else:
                reordered_file.copy(name, reverted_file)

        if "Cells" in octavius_group:  # same SWIFT edge case but we can move it back to top-level
            octavius_group.copy("Cells", reverted_file)

    temporary_path.replace(output_path)
    logger.info(f"Successfully reverted the snapshot to its original ordering at {output_path}.")

    return output_path


def order_particles(catalogue: OctaviusCatalogue, ptype: str, n_particles: int) -> ParticleOrdering:
    """
    Orders a ptype by field halo -> galaxy -> rest of the halo (by subhalo), with unassigned particles last.
    """
    membership = catalogue.haloes._data["membership"]
    indices, lengths = membership[f"{ptype}_indices"][:], membership[f"{ptype}_lengths"][:]
    depth = membership["depth"][:]

    # get contiguous field halo IDs, subhalos get -1
    is_field = depth == 0
    halo_ids = np.full(n_particles, -1, dtype=ID)
    field_labels = np.cumsum(is_field) - 1  # not applicable to subhaloes
    _label_particles(
        particle_labels=halo_ids,
        indices=indices,
        lengths=lengths,
        group_ids=np.where(is_field, field_labels, -1),
    )

    # same idea but inverted so we get subhaloes
    # NOTE: SubhaloID is the deepest subhalo
    subhalo_ids = np.full(n_particles, -1, dtype=ID)
    subhalo_labels = np.cumsum(~is_field) - 1
    for level in range(1, np.max(depth) + 1):
        _label_particles(subhalo_ids, indices, lengths, np.where(depth == level, subhalo_labels, -1))

    # galaxies we can just do with np.arange since no multi-group nastiness
    galaxy_ids = np.full(n_particles, -1, dtype=ID)
    if catalogue.n_galaxies > 0:
        membership = catalogue.galaxies._data["membership"]
        if f"{ptype}_indices" in membership:  # skip dm
            indices, lengths = membership[f"{ptype}_indices"][:], membership[f"{ptype}_lengths"][:]
            _label_particles(galaxy_ids, indices, lengths, np.arange(catalogue.n_galaxies))

    # now the ordering into contiguous chunks: haloes, then galaxies, then subhaloes
    # the easiest way to put unassigned particles at the back is convert this to an unsigned integer
    # that way the -1s underflow to something enormous so they'll always go last
    order = np.lexsort(
        [labels.view(np.uint64) for labels in (subhalo_ids, galaxy_ids, halo_ids)]
    )  # lexsort sorts in reverse
    halo_ids, galaxy_ids = halo_ids[order], galaxy_ids[order]

    logger.info(f"  {ptype}: {np.count_nonzero(halo_ids != -1):,} of {n_particles:,} in haloes.")

    particle_ordering = ParticleOrdering(
        order=order,
        halo_ids=halo_ids,
        subhalo_ids=subhalo_ids[order],
        halo_starts=_locate_group_starts(halo_ids, n_groups=np.count_nonzero(is_field)),
        galaxy_starts=_locate_group_starts(galaxy_ids, n_groups=catalogue.n_galaxies),
    )

    return particle_ordering


def write_new_particle_cols(group: h5py.Group, ordering: ParticleOrdering) -> None:
    """
    In the new file, writes in the ordering to go back to the original snapshot, as well as the HaloIDs,
    SubhaloIDs, and the starts for galaxies/haloes.

    ONLY call this on the new file!
    """
    group.create_dataset("order", data=ordering.order)
    group.create_dataset("HaloID", data=ordering.halo_ids, compression=1)
    group.create_dataset("SubhaloID", data=ordering.subhalo_ids, compression=1)
    group.create_dataset("halo_starts", data=ordering.halo_starts, compression=1)
    group.create_dataset("galaxy_starts", data=ordering.galaxy_starts, compression=1)


def write_particle_group(old_group: h5py.Group, new_group: h5py.Group, order: np.ndarray, n_io_chunks: int) -> None:
    """
    Writes each dataset in the particle data from `old_group` into the `new_group` address. The rewrite is performed
    ceteris paribus bar the ordering of the particles, which is done according to `order`; the writing is done in
    `n_io_chunks` as with reading to alleviate filesystem stress.
    """
    # copy attributes over
    _copy_attributes(old_group, new_group)

    for name, old_dataset in old_group.items():
        # first: if we're dealing with a VDS, overwriting would mutate the original data by symlink, so check this
        if old_dataset.is_virtual:
            raise NotImplementedError(f"Cannot reorder a virtual dataset ({old_dataset.name})")

        # compression needs special handling and requires the low-level h5py API
        # which doesn't show up on type annotations for reasons I am not sure
        # but we need the DCPL for copying over the exact layout (chunks, compression, etc.)
        storage = old_dataset.id.get_create_plist()
        if old_dataset.dtype.kind == "f" and old_dataset.scaleoffset is not None:
            storage.remove_filter(h5py.h5z.FILTER_SCALEOFFSET)

        new_dataset = new_group.create_dataset(
            name,
            shape=old_dataset.shape,
            dtype=old_dataset.id.get_type(),
            dcpl=storage,
        )
        _copy_attributes(old_dataset, new_dataset)

        column = old_dataset[:]
        for chunk in split_slab(slice(0, len(order)), n_io_chunks):
            new_dataset[chunk] = column[order[chunk]]

        logger.debug(f"    Wrote {new_dataset.name}.")


def write_hierarchy(octavius_group: h5py.Group, catalogue: OctaviusCatalogue) -> None:
    """
    Writes the hierarchy stored in the catalogue onto disc in the snapshot.
    """
    membership = catalogue.haloes._data["membership"]
    hierarchy = octavius_group.create_group("halo_data/membership")

    for name in ("depth", "parent_halo_index", "field_halo_index", "original_ids"):
        membership.copy(name, hierarchy)


def verify_reordered_snapshot(snapshot_path: Path, reordered_path: Path, n_io_chunks: int) -> None:
    """
    Verifies a reordered snapshot matches the original snapshot exactly.
    """
    logger.info(f"Comparing reordered ({reordered_path.name}) and original ({snapshot_path.name}) snapshots.")

    with h5py.File(snapshot_path, "r") as old_file, h5py.File(reordered_path, "r") as new_file:
        for ptype_group in new_file[OCTAVIUS_GROUP_NAME].values():
            if "order" not in ptype_group:
                continue

            order = ptype_group["order"][:]
            hdf5_group = ptype_group.attrs["hdf5_group"]

            for name, old_dataset in old_file[hdf5_group].items():
                new_dataset = new_file[hdf5_group][name]
                column = old_dataset[:]
                for chunk in split_slab(slice(0, len(order)), n_io_chunks):
                    if not np.array_equal(new_dataset[chunk], column[order[chunk]], equal_nan=True):
                        raise RuntimeError(
                            f"{new_dataset.name} in {reordered_path.name} does not match its counterpart in {snapshot_path.name}."
                        )

    logger.info(f"{snapshot_path.name} and {reordered_path.name} agree exactly, the reordering matches. Fire away.")


def verify_catalogue_matches(reader: SnapshotReader, catalogue: OctaviusCatalogue) -> None:
    """
    Runs a bunch of consistency checks to make sure an `OctaviusCatalogue` and the requested snapshot
    are compatible. This means:

    - Has the snapshot been reordered already
    - Do redshift/boxsize match
    - Does the provided catalogue have all necessary information to reorder
    - Does the ptype info match, and is the catalogue's idx mapping consistent with the snapshot

    If any of these checks fail, this function will raise an error.
    """

    # basic checks: is the snapshot already reordered, can this catalogue reorder the snap
    if reader.handler.has_path(OCTAVIUS_GROUP_NAME):
        raise ValueError(f"{reader.snapshot_path.name} has already been re-ordered.")
    if catalogue.haloes is None:
        raise ValueError("The requested catalogue has no haloes; haloes are needed for reordering.")

    # basic check 2: do redshift/boxsize match reasonably
    for name in ("redshift", "boxsize"):
        snapshot_value = getattr(reader.simulation_attributes, name)
        catalogue_value = catalogue.sim_info(name)
        if not np.isclose(snapshot_value, catalogue_value):
            raise ValueError(f"Mismatch in {name} (snapshot: {snapshot_value:.4f} / catalogue: {catalogue_value:.4f}).")

    membership = catalogue.haloes._data["membership"]

    # basic check 3: are all ptypes present
    for ptype in reader.ptype_map.values():
        in_snapshot = ptype in reader.particle_counts
        in_catalogue = f"{ptype}_indices" in membership
        if in_snapshot != in_catalogue:
            raise ValueError(f"'{ptype}' only exists in {'snapshot' if in_snapshot else 'catalogue'}.")
        if not in_snapshot:
            continue

        # basic check 4: for all ptypes, present or not, is the max idx consistent with the number of particles
        n_particles = reader.particle_counts[ptype]
        indices = membership[f"{ptype}_indices"][:]
        max_index = np.max(indices, initial=-1)  # if the ptype is empty, use the sentinel, then the next check fails
        if max_index >= n_particles:
            raise ValueError(
                f"The catalogue has '{ptype}' index {max_index}, but only {n_particles:,} are in the snapshot."
            )

        logger.debug(f"  {ptype}: maximum index {max_index:,} is consistent with the number of snapshot particles.")


def _label_particles(
    particle_labels: np.ndarray, indices: np.ndarray, lengths: np.ndarray, group_ids: np.ndarray
) -> None:
    """
    Helper for assigning the `group_ids` into the `particle_labels` arrays.

    `particle_labels` means particle group IDs, I just renamed it this to avoid confusion.
    """
    labels = np.repeat(group_ids, lengths)
    labelled = labels != -1
    particle_labels[indices[labelled]] = labels[labelled]


def _locate_group_starts(sorted_labels: np.ndarray, n_groups: int) -> np.ndarray:
    """
    Given `sorted_labels` (i.e. the sorted particle indices), finds where each group starts.
    """
    # NOTE: perennial reminder: a group can be empty in one ptype
    starts = np.zeros(n_groups, dtype=INDEX)
    is_start = sorted_labels != -1
    is_start[1:] &= sorted_labels[1:] != sorted_labels[:-1]  # where group IDs change
    positions = np.flatnonzero(is_start)
    starts[sorted_labels[positions]] = positions

    return starts


def _copy_attributes(source: h5py.HLObject, destination: h5py.HLObject) -> None:
    """
    Copies the attributes of a dataset/group into `destination`.
    """
    for name, value in source.attrs.items():
        destination.attrs[name] = value
