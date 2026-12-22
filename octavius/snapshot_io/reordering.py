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

# other packages
import numpy as np

# internal imports
from .._core.datasets import ID, INDEX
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
