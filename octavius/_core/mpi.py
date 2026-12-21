"""

MPI functions: redistribution between ranks and HPC-safe wrappers around the MPI library.

"""

# type checking
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from mpi4py.MPI import Comm

# default library
from dataclasses import dataclass

# other packages
import numpy as np

# internal imports
from .datasets import INDEX

# FIXME: alternate way of doing the mini-messages that doesn't require hardcoding stuff like this
INT32_LIM = 2**31 - 1
MPI_MAX_COUNT = 2**31 - 1  # MPI counts and displacements are C ints (MPI-4 large counts are not always available)
MAX_MESSAGE_BYTES = 2**30  # message size in redistribute_data()'s large-count fallback
REDISTRIBUTION_TAG = 7301  # MPI tag for the large-count fallback's messages


def guarded_Alltoallv(
    sendbuf: np.ndarray,
    send_counts: np.ndarray,
    send_offsets: np.ndarray,
    recvbuf: np.ndarray,
    recv_counts: np.ndarray,
    recv_offsets: np.ndarray,
    comm: Comm,
    max_bytes: int = 2**30,  # 1 GB
) -> None:
    """
    Safe MPI.Alltoallv which breaks up arrays exceeding `max_bytes` into mini-messages exchanged via
    a P2P hypercube instead. `mpi4py` will crash if there is an integer overflow, so this function won't
    let byte problems through.

    Credits
    -------

    Thank to Kyle Oman (Durham University) for providing a reference implementation of this done by the `SOAP`
    devs through their `virgo` package, developed by John Helly at Durham.

    https://github.com/jchelly/VirgoDC/blob/a38fc9974c98130569d018324aaf44f1b92df046/python/virgo/mpi/parallel_sort.py
    """
    from mpi4py import MPI
    from mpi4py.util.dtlib import from_numpy_dtype

    my_rank = comm.Get_rank()
    n_ranks = comm.Get_size()

    # verify our dtypes match, then change to an MPI-compatible dtype
    assert sendbuf.dtype == recvbuf.dtype, "dtype mismatch in guarded_Alltoallv!"

    # 3D columns need massaging with a contiguous dtype
    n_cols = (
        sendbuf.shape[1] if sendbuf.ndim == 2 else 1
    )  # for 3D columns (pos, vel); slightly inelegant but len() crashes on empty data

    mpi_dtype = from_numpy_dtype(sendbuf.dtype)
    mpi_dtype = mpi_dtype.Create_contiguous(n_cols).Commit() if n_cols > 1 else mpi_dtype

    # if there's no overflow risk, use Alltoallv
    largest = max(send_counts.sum(), recv_counts.sum())
    if comm.allreduce(largest, op=MPI.MAX) < (INT32_LIM):
        comm.Alltoallv(
            [sendbuf, send_counts, send_offsets, mpi_dtype],
            [recvbuf, recv_counts, recv_offsets, mpi_dtype],
        )
        if n_cols > 1:
            mpi_dtype.Free()
        return

    # mini-message P2P hypercube
    chunks_per_msg = max(1, max_bytes // mpi_dtype.extent)
    n_rounds = 1 << (comm.size - 1).bit_length()  # (in base-2) each rank does this many P2P exchange rounds

    for rnd in range(n_rounds):
        partner = my_rank ^ rnd

        if partner < n_ranks:
            # what this rank still has left to send to its partner
            send_offset = send_offsets[partner]
            recv_offset = recv_offsets[partner]
            left_to_send = send_counts[partner]
            left_to_recv = recv_counts[partner]

            # loop over chunks
            while left_to_send > 0 or left_to_recv > 0:
                send_number = min((left_to_send, chunks_per_msg))
                recv_number = min((left_to_recv, chunks_per_msg))

                # the message itself
                send_buf_spec = [sendbuf[send_offset : send_offset + send_number], mpi_dtype]
                recv_buf_spec = [recvbuf[recv_offset : recv_offset + recv_number], mpi_dtype]
                comm.Sendrecv(send_buf_spec, partner, 0, recv_buf_spec, partner, 0)

                # increment loop
                left_to_send -= send_number
                left_to_recv -= recv_number
                send_offset += send_number
                recv_offset += recv_number

    if n_cols > 1:
        mpi_dtype.Free()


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
