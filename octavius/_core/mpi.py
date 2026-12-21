"""

MPI functions: redistribution between ranks and HPC-safe wrappers around the MPI library.

"""

# type checking
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from mpi4py.MPI import Comm

# other packages
import numpy as np

# internal imports
from dataclasses import dataclass
from .._core.datasets import INDEX

# FIXME: alternate way of doing the mini-messages that doesn't require hardcoding stuff like this
MPI_MAX_COUNT = 2**31 - 1  # MPI counts and displacements are C ints (MPI-4 large counts are not always available)
MAX_MESSAGE_BYTES = 2**30  # message size in redistribute_data()'s large-count fallback
REDISTRIBUTION_TAG = 7301  # MPI tag for the large-count fallback's messages


@dataclass(frozen=True, slots=True)
class RedistributionMap:
    """
    Contains global information for where the particles read by each rank need to go:

    - send_order: rank-sorted order for arrays to mask their particles from (np.argsort(owner))
    - send_counts: the number of particles each rank must send
    - rec_counts: the number of particles each rank must receive
    """

    send_order: np.ndarray
    send_counts: np.ndarray
    rec_counts: np.ndarray


def exchange_in_messages(
    ordered_data: np.ndarray,
    send_counts: np.ndarray,
    rec_counts: np.ndarray,
    comm: Comm,
) -> np.ndarray:
    """
    The large-count fallback of redistribute_data(): ordered_data (grouped by destination rank, send_counts rows to
    each) is sent as non-blocking point-to-point messages of at most MAX_MESSAGE_BYTES, so no MPI count overflows
    however much data there is. Returns the received rows, grouped by source rank.
    """
    from mpi4py import MPI

    row_shape = ordered_data.shape[1:]
    received_data = np.empty((int(rec_counts.sum()),) + row_shape, dtype=ordered_data.dtype)
    row_bytes = max(ordered_data.dtype.itemsize * int(np.prod(row_shape)), 1)
    rows_per_message = max(1, MAX_MESSAGE_BYTES // row_bytes)

    send_offsets = np.concatenate([[0], np.cumsum(send_counts)]).astype(INDEX)
    rec_offsets = np.concatenate([[0], np.cumsum(rec_counts)]).astype(INDEX)
    requests = []

    # messages between a pair of ranks with the same tag arrive in the order sent, so chunks pair up in order
    for source in range(comm.size):
        for start in range(rec_offsets[source], rec_offsets[source + 1], rows_per_message):
            stop = min(start + rows_per_message, rec_offsets[source + 1])
            requests.append(comm.Irecv(received_data[start:stop], source=source, tag=REDISTRIBUTION_TAG))
    for dest in range(comm.size):
        for start in range(send_offsets[dest], send_offsets[dest + 1], rows_per_message):
            stop = min(start + rows_per_message, send_offsets[dest + 1])
            requests.append(comm.Isend(ordered_data[start:stop], dest=dest, tag=REDISTRIBUTION_TAG))

    MPI.Request.Waitall(requests)
    return received_data


def build_redistribution_map(
    halo_to_rank: np.ndarray,
    slab_halo_ids: np.ndarray,
    comm: Comm | None,
) -> tuple[RedistributionMap, np.ndarray]:
    """
    Constructs the global RedistributionMap object for a slab of a dataset. Returns:

    - redistribution_map: a RedistributionMap object
    - mask: mask for the slab to filter sentinel/below min_dm_per_halo haloes
    """
    in_halo = (
        slab_halo_ids != -1
    )  # even though rank_assignments masks sentinel particles you still read the dataset (so ignore them again)
    mask = np.zeros(len(slab_halo_ids), dtype=bool)
    mask[in_halo] = (
        halo_to_rank[slab_halo_ids[in_halo]] != -1
    )  # then haloes < min_dm_per_halo also have -1 in the halo_to_rank array
    owner_ranks = halo_to_rank[slab_halo_ids[mask]]

    if comm is None:  # early return for serial case
        send_order = np.arange(
            mask.sum(), dtype=INDEX
        )  # match dataclass signature (redundant work but the alternative is painful)
        send_counts = np.array([mask.sum()], dtype=INDEX)
        rec_counts = send_counts.copy()
        return RedistributionMap(send_order=send_order, send_counts=send_counts, rec_counts=rec_counts), mask

    send_order = np.argsort(owner_ranks, stable=True)
    send_counts = np.bincount(
        owner_ranks, minlength=comm.size
    )  # minlength arg is for the case where a rank owns no particles in the slab
    rec_counts = np.empty_like(send_counts)  # MPI malloc

    comm.Alltoall(sendbuf=send_counts, recvbuf=rec_counts)  # Alltoall is high-performance (not alltoall)

    redistribution_map = RedistributionMap(
        send_order=send_order,
        send_counts=send_counts,
        rec_counts=rec_counts,
    )

    return redistribution_map, mask


def redistribute_data(
    local_data: np.ndarray,
    redistribution_map: RedistributionMap,
    comm: Comm,
) -> np.ndarray:
    """
    Consumes the RedistributionMap and redistributes particle-level data from ranks' dataset slabs to the other ranks based on the global rank-halo allocation (from generate_rank_halo_assignments()). Returns:

    - received_data: ndarray of the rank's owned data across the slabs

    A single Alltoallv is used where possible; its counts and displacements are C ints, so if any rank would send or
    receive more than MPI_MAX_COUNT elements, every rank instead exchanges point-to-point messages of at most
    MAX_MESSAGE_BYTES each (see exchange_in_messages()).
    """
    if comm is None:  # early return for serial case
        return local_data[redistribution_map.send_order]

    from mpi4py import MPI  # cannot import mpi4py at module-level for serial compatibility
    from mpi4py.util.dtlib import from_numpy_dtype

    ordered_data = local_data[redistribution_map.send_order]

    if comm.size == 1:
        return ordered_data

    n_cols = (
        ordered_data.shape[1] if ordered_data.ndim == 2 else 1
    )  # for 3D columns (pos, vel); slightly inelegant but len() crashes on empty data

    # every rank must take the same path, so agree on the largest buffer any rank sends or receives
    largest = max(redistribution_map.send_counts.sum(), redistribution_map.rec_counts.sum()) * n_cols
    if comm.allreduce(int(largest), op=MPI.MAX) > MPI_MAX_COUNT:
        return exchange_in_messages(
            ordered_data=ordered_data,
            send_counts=redistribution_map.send_counts,
            rec_counts=redistribution_map.rec_counts,
            comm=comm,
        )

    # displacements for MPI to know where to write memory to
    send_displacements = np.zeros(shape=comm.size, dtype=INDEX)
    send_displacements[1:] = np.cumsum(redistribution_map.send_counts[:-1])
    rec_displacements = np.zeros(comm.size, dtype=INDEX)
    rec_displacements[1:] = np.cumsum(redistribution_map.rec_counts[:-1])

    send_counts = redistribution_map.send_counts * n_cols
    rec_counts = redistribution_map.rec_counts * n_cols
    send_displacements = send_displacements * n_cols
    rec_displacements = rec_displacements * n_cols

    received_data = np.empty(rec_counts.sum(), dtype=ordered_data.dtype)  # MPI malloc
    ordered_data = ordered_data.ravel()  # .ravel returns a view into memory where possible, .flatten always copies
    mpi_dtype = from_numpy_dtype(
        dtype=ordered_data.dtype
    )  # mpi4py requires its own dtype (and thankfully provides a helper)

    comm.Alltoallv(
        [ordered_data, send_counts, send_displacements, mpi_dtype],
        [received_data, rec_counts, rec_displacements, mpi_dtype],
    )

    if local_data.ndim > 1:
        return np.reshape(
            received_data, shape=(-1, local_data.shape[1])
        )  # -1 means np infers the number of rows from received_data
    return received_data
