"""

(Will) Contains the IOHandler, which interfaces with the snapshots directly.

"""

# other packages
import h5py
import numpy as np

# internal imports
from ..data_management.parallel_reading import split_slab


def read_rows(
    hdf5_dataset: h5py.Dataset,
    rows: slice,
    n_io_chunks: int,
    column: int | None = None,
    dtype: np.dtype | type | None = None,
) -> np.ndarray:
    """
    Reads the `rows` of the requested `hdf5_dataset` in contiguous `n_io_chunks` chunks. Optionally, the `column` argument will
    slice out that column from the dataset: this is for metallicity or any multidimensional arrays where we only need one site.

    This uses h5py's lower-level `read_direct` which transports the contiguous HDF5 dataset straight into a numpy array.

    Returns the full extracted dataset.
    """
    n_rows = rows.stop - rows.start
    col_shape = () if column is not None else hdf5_dataset.shape[1:]
    target_dtype = hdf5_dataset.dtype if dtype is None else dtype
    values = np.empty((n_rows,) + col_shape, dtype=target_dtype)  # malloc here, fill in loop

    # np.s_ is a poorly-named but useful helper for making slices (required for h5py read_direct())
    destination = values if column is None else values.reshape(-1, 1)  # make 2D for column-specified datasets
    for chunk in split_slab(rows, n_io_chunks):
        local_rows = np.s_[chunk.start - rows.start : chunk.stop - rows.start]
        if column is None:
            source_selection, destination_selection = np.s_[chunk], local_rows
        else:
            source_selection = np.s_[chunk, column : column + 1]
            destination_selection = np.s_[local_rows, 0:1]

        hdf5_dataset.read_direct(destination, source_sel=source_selection, dest_sel=destination_selection)

    return values
