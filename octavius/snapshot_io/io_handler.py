"""

Contains the IOHandler, which interfaces with the snapshots directly.

"""

# default libraries
from pathlib import Path
from typing import Any

# other packages
import h5py
import numpy as np

# internal imports
from ..data_management.parallel_reading import split_slab


class IOHandler:
    """
    The `IOHandler` interfaces with a snapshot's HDF5 file. It does the actual HDF5 moving work, but is agnostic
    to format specifics and file quirks. It is the engine of the `SnapshotReader`, which tells it about HDF5 group/dataset
    names, ptypes, then does units and MPI.
    """

    def __init__(self, snapshot_path: Path, n_io_chunks: int) -> None:
        self.snapshot_path = snapshot_path
        self.n_io_chunks = n_io_chunks

    def read_slab(
        self,
        group: str,
        name: str,
        slab: slice,
        column: int | None = None,
        dtype: np.dtype | type | None = None,
    ) -> np.ndarray:
        """
        Reads and returns an array corresponding to the requested `slab` of a HDF5 dataset (goes `group` -> `name`).
        """
        with h5py.File(self.snapshot_path, "r") as snapshot:
            return _read_slab(snapshot[group][name], slab, self.n_io_chunks, column=column, dtype=dtype)

    def read_attributes(self, group: str, name: str | None = None) -> dict[str, Any]:
        """
        Returns a dict of group/dataset attrs.
        """
        with h5py.File(self.snapshot_path, "r") as snapshot:
            return dict(snapshot[_hdf5_path(group, name)].attrs)

    def has_path(self, group: str, name: str | None = None) -> bool:
        """
        Returns a `bool` indicating whether the snapshot has a group/dataset path.
        """
        with h5py.File(self.snapshot_path, "r") as snapshot:
            return _hdf5_path(group, name) in snapshot

    def dataset_shape(self, group: str, name: str) -> tuple[int, int]:
        """
        Returns the shape of a dataset.
        """
        with h5py.File(self.snapshot_path, "r") as snapshot:
            return snapshot[group][name].shape

    def dataset_names(self, group: str) -> list[str]:
        """
        Returns a list of names of all datasets in the group.
        """
        with h5py.File(self.snapshot_path, "r") as snapshot:
            return list(snapshot[group]) if group in snapshot else []


def _read_slab(
    hdf5_dataset: h5py.Dataset,
    slab: slice,
    n_io_chunks: int,
    column: int | None = None,
    dtype: np.dtype | type | None = None,
) -> np.ndarray:
    """
    Reads the `slab` of the requested `hdf5_dataset` in contiguous `n_io_chunks` chunks. Optionally, the `column` argument will
    slice out that column from the dataset: this is for metallicity or any multidimensional arrays where we only need one site.

    This uses h5py's lower-level `read_direct` which transports the contiguous HDF5 dataset straight into a numpy array.

    Returns the full extracted dataset.
    """
    n_rows = slab.stop - slab.start
    col_shape = () if column is not None else hdf5_dataset.shape[1:]
    target_dtype = hdf5_dataset.dtype if dtype is None else dtype
    values = np.empty((n_rows,) + col_shape, dtype=target_dtype)  # malloc here, fill in loop

    # np.s_ is a poorly-named but useful helper for making slices (required for h5py read_direct())
    destination = values if column is None else values.reshape(-1, 1)  # make 2D for column-specified datasets
    for chunk in split_slab(slab, n_io_chunks):
        slab_pos = np.s_[chunk.start - slab.start : chunk.stop - slab.start]
        if column is None:
            source_selection, destination_selection = np.s_[chunk], slab_pos
        else:
            source_selection = np.s_[chunk, column : column + 1]
            destination_selection = np.s_[slab_pos, 0:1]

        hdf5_dataset.read_direct(destination, source_sel=source_selection, dest_sel=destination_selection)

    return values


def _hdf5_path(group: str, name: str | None) -> str:
    """
    Helper for joining group & dataset names.
    """
    return group if name is None else f"{group}/{name}"
