"""

Functionality for the OctaviusAnalyser to select and slice groups off a (reordered) snapshot.

"""

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from .analyser import OctaviusAnalyser

# other packages
import numpy as np

# internal imports
from .._core.datasets import INDEX
from ..snapshot_io.dataset_selections import RankSelection
from ..snapshot_io.reordering import OCTAVIUS_GROUP_NAME


def select_group(analyser: OctaviusAnalyser, group_type: str, group_idx: int, ptypes: list[str]) -> RankSelection:
    """
    Computes one `RankSelection` for a group in a reordered snapshot per the Analyser.
    """
    if not analyser._is_reordered:
        raise ValueError(
            "To use the OctaviusAnalyser, please use the reorder_snapshot() method so it can reorder the snapshot on disc "
            "into the appropriate format. If you have already done this and still see this error, please file a bug report!"
        )

    collection = analyser._collections[group_type]
    membership = collection._data["membership"]

    # since the reordered snapshot is haloes -> galaxies, subhaloes need a bit of a workaround
    # which is to read the parent halo into memory, then slice (fingers crossed typical use
    # cases don't make this problematic
    is_subhalo = group_type == "haloes" and membership["depth"][group_idx] > 0
    host = membership["field_halo_index"][group_idx] if is_subhalo else group_idx

    slabs: dict[str, slice] = {}
    masks: dict[str, np.ndarray] = {}

    for ptype in ptypes:
        n_particles = int(membership[f"{ptype}_lengths"][host])
        start = group_start(analyser, group_type, host, ptype) if n_particles > 0 else 0
        slabs[ptype] = slice(start, start + n_particles)

        if is_subhalo:
            if analyser._catalogue_set_order:  # if the catalogue we're reading from made the ordering
                slab_indices = analyser._reader.handler.read_slab(
                    f"{OCTAVIUS_GROUP_NAME}/{ptype}", "order", slabs[ptype]
                )
            else:  # otherwise make a new one
                slab_indices = np.arange(start, start + n_particles, dtype=INDEX)
            masks[ptype] = np.isin(slab_indices, collection.get_particle_indices(ptype, group_idx))

    return RankSelection(slabs=slabs, masks=masks if is_subhalo else None, maps=None, comm=None, global_indices={})


def group_start(analyser: OctaviusAnalyser, group_type: str, group_idx: int, ptype: str) -> int:
    """
    Ascertains where the group starts in the ordered snapshot.
    """
    membership = analyser._collections[group_type]._data["membership"]

    # first case: the catalogue was built from an ordered snap, so get the info
    if not analyser._catalogue_set_order:
        offsets = membership[f"{ptype}_offsets"]
        group_start = offsets[group_idx]
        group_end = offsets[group_idx + 1]

        indices = membership[f"{ptype}_indices"]
        first_particle = indices[group_start]
        last_particle = indices[group_end - 1]  # remember -1! offset+1 is start of next group

        # if not contiguous, for whatever reason
        if (last_particle - first_particle + 1) != (group_end - group_start):
            raise ValueError(
                f"{group_type} {group_idx:,} is not contiguous in the snapshot: check the snapshot/catalogue match."
            )

        return first_particle

    # if not, then this catalogue itself did the reordering, so the ordering is already in the snapshot
    if group_type == "galaxies":
        name, row = "galaxy_starts", group_idx
    else:  # halo_starts is in HaloID order, which only counts field haloes
        name, row = "halo_starts", np.count_nonzero(membership["depth"][:group_idx] == 0)

    # slightly ugly call but this just slices the group
    first_particle = analyser._reader.handler.read_slab(f"{OCTAVIUS_GROUP_NAME}/{ptype}", name, slice(row, row + 1))[0]

    return first_particle
