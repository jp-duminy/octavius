"""

Checks the MPI wrappers work.

Currently only tries Alltoallv (the only wrapper).

"""

# type checking
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from mpi4py.MPI import Comm

# other packages
import numpy as np
from mpi4py import MPI
from mpi4py.util.dtlib import from_numpy_dtype

# internal imports
from octavius._core import mpi
from octavius._core.datasets import INDEX


def default_alltoallv(sendbuf: np.ndarray, send_counts: np.ndarray, recv_counts: np.ndarray, comm: Comm) -> np.ndarray:
    """
    Just the normal MPI.Alltoallv implementation for a reference array.
    """
    row_size = int(np.prod(sendbuf.shape[1:]))
    send_element_counts = send_counts * row_size
    recv_element_counts = recv_counts * row_size
    recvbuf = np.empty(recv_element_counts.sum(), dtype=sendbuf.dtype)
    element_type = from_numpy_dtype(sendbuf.dtype)

    comm.Alltoallv(
        [sendbuf.ravel(), send_element_counts, _contiguous_offsets(send_element_counts), element_type],
        [recvbuf, recv_element_counts, _contiguous_offsets(recv_element_counts), element_type],
    )
    return recvbuf


def check_guarded_Alltoallv(row_shape: tuple[int, ...], comm: Comm, use_guarded: bool = True) -> None:
    """
    Tests the guarded_Alltoallv function by comparing the default version and the
    """
    # generate some random offsets and scramble them
    rng = np.random.default_rng(seed=2317434)
    send_counts = rng.integers(0, 50, size=comm.size, dtype=INDEX)
    send_counts[(comm.rank + 1) % comm.size] = 0
    recv_counts = np.empty_like(send_counts)
    comm.Alltoall(send_counts, recv_counts)

    # then try alltoallv on the random data
    sendbuf = rng.random((send_counts.sum(), *row_shape))
    expected = default_alltoallv(sendbuf, send_counts, recv_counts, comm)

    # now the guarded version
    recvbuf = np.empty((recv_counts.sum(), *row_shape), dtype=sendbuf.dtype)
    original_limit = mpi.INT32_LIM
    # the bool flag lets us compare default vs guarded with and without the mini-messages
    if use_guarded:
        mpi.INT32_LIM = 0

    mpi.guarded_Alltoallv(
        sendbuf=sendbuf,
        send_counts=send_counts,
        send_offsets=_contiguous_offsets(send_counts),
        recvbuf=recvbuf,
        recv_counts=recv_counts,
        recv_offsets=_contiguous_offsets(recv_counts),
        comm=comm,
        max_bytes=64,
    )
    mpi.INT32_LIM = original_limit

    np.testing.assert_array_equal(
        recvbuf.ravel(), expected, err_msg="guarded_Alltoallv failed: output does not match default MPI version"
    )


def _contiguous_offsets(counts: np.ndarray) -> np.ndarray:
    """
    Helper offset function.
    """
    offsets = np.zeros(len(counts), dtype=INDEX)
    np.cumsum(counts[:-1], out=offsets[1:])
    return offsets


if __name__ == "__main__":
    comm = MPI.COMM_WORLD

    for row_shape in [(), (3,)]:  # compare 1D and 3D cols across both toggles of the guarded wrapper
        for use_guarded in [False, True]:
            check_guarded_Alltoallv(row_shape=row_shape, use_guarded=use_guarded, comm=comm)
            comm.Barrier()
            if comm.rank == 0:
                path_name = "guarded" if use_guarded else "default"
                print(f"success: row_dimensions = {row_shape}, type = {path_name}, n_ranks = {comm.size}")
