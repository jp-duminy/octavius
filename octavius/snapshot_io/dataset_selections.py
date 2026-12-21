"""

HDF5 dataset selections. For a given file read, these little dataclasses are for marking
the corresponding indices to take, and tells the reader whether to mask them or do MPI
once they're read.

"""

# type checking
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from mpi4py.MPI import Comm

# default libraries
from dataclasses import dataclass

# other packages
import numpy as np

# internal imports
from .._core.datasets import INDEX
from .._core.mpi import RedistributionMap, redistribute_data


@dataclass(frozen=True, slots=True)
class SliceSelection:
    """
    Straightforward sliced read of a dataset.
    """

    slab: slice

    def local_slab(self, ptype: str) -> slice:
        return self.slab

    def local_mask(self, ptype: str) -> np.ndarray | None:
        return None

    def finalise(self, ptype: str, values: np.ndarray) -> np.ndarray:
        return values


@dataclass(frozen=True, slots=True)
class RankSelection:
    """
    Use build_rank_selection() to make this.

    Everything an MPI rank owns in a HDF5 dataset. The slab for reading, the corresponding rank
    halo assignment masks, the maps for where to Alltoallv, and the MPI comm.

    - slabs: the part of each dataset this rank reads
    - masks: which particles are halo-assigned
    - maps: which rank the particles belong to
    - comm: the consecrated communicator object
    - global_indices: the snapshot index of each particle for this rank
    """

    slabs: dict[str, slice]
    masks: dict[str, np.ndarray] | None
    maps: dict[str, RedistributionMap] | None
    comm: Comm | None
    global_indices: dict[str, np.ndarray]

    def local_slab(self, ptype: str) -> slice:
        return self.slabs[ptype]

    def local_mask(self, ptype: str) -> np.ndarray | None:
        return None if self.masks is None else self.masks[ptype]

    def finalise(self, ptype: str, values: np.ndarray) -> np.ndarray:
        """
        Calls `redistribute_data` for sending particles where they need to go.
        """
        # can return already for serial per build_redistribution_map()
        if self.comm is None or self.maps is None:
            return values

        return redistribute_data(local_data=values, redistribution_map=self.maps[ptype], comm=self.comm)


# TODO: nuke this when done with the refactor
@dataclass(frozen=True, slots=True)
class IndexSelection:
    """
    Temporary for the Analyser.
    """

    indices: np.ndarray

    def finalise(self, ptype: str, values: np.ndarray) -> np.ndarray:
        return values


def build_rank_selection(
    slabs: dict[str, slice],
    masks: dict[str, np.ndarray],
    maps: dict[str, RedistributionMap],
    comm: Comm | None,
) -> RankSelection:
    """
    Builds a `RankSelection` object which holds the snapshot dataset indices of the particles this rank is assigned
    to handle.
    """
    assert slabs.keys() == masks.keys()

    global_indices: dict[str, np.ndarray] = {}

    # must be sorted so ranks iterate in same order, otherwise rank desync crashes can occur
    # it took me a day to find this bug ^
    for ptype in sorted(masks):
        slab = slabs[ptype]
        slab_indices = np.arange(slab.start, slab.stop, dtype=INDEX)[masks[ptype]]
        global_indices[ptype] = redistribute_data(local_data=slab_indices, redistribution_map=maps[ptype], comm=comm)

    return RankSelection(slabs=slabs, masks=masks, maps=maps, comm=comm, global_indices=global_indices)
