"""

Tests for the snapshot reordering machinery.

"""

# default libraries
from pathlib import Path
import shutil

# other packages
import h5py
import numpy as np

# internal imports
from octavius import load_catalogue, build_analyser
from octavius.snapshot_io.reordering import order_particles, revert_snapshot


def test_reordered_snapshot(mock_catalogue: h5py.File, tmp_path: Path) -> None:
    """
    Tests whether the new/old snapshot match to a T, and that the reordering doesn't introduce any
    weird unexpected groups or datasets.
    """
    catalogue = load_catalogue(Path(mock_catalogue.filename))
    analyser = build_analyser(catalogue)
    new_path = analyser.reorder_snapshot(reordered_path=tmp_path / "reordered.hdf5")

    with h5py.File(analyser._reader.snapshot_path, "r") as old_file, h5py.File(new_path, "r") as new_file:
        assert set(new_file) == set(old_file) | {"octavius"}  # no random extra data

        for ptype, hdf5_group in analyser._reader.inverse_ptype_map.items():
            order = new_file[f"octavius/{ptype}/order"][:]
            assert set(new_file[hdf5_group]) == set(old_file[hdf5_group])

            for name, old_dataset in old_file[hdf5_group].items():
                new_dataset = new_file[hdf5_group][name]
                assert new_dataset.dtype == old_dataset.dtype  # for disc space concerns
                # check the new dataset corresponds to the old dataset reordered in memory
                new = new_dataset[:]
                old = old_dataset[:]
                assert np.array_equal(new, old[order])
                assert np.array_equal(old[order], new)

    catalogue.close()


# TODO: move this onto analyser when refactor allows
def test_reverted_snapshot(mock_catalogue: h5py.File, tmp_path: Path) -> None:
    """
    Tests that reordering, then reverting, the snapshot produces the exact same snapshot down to
    byte precision (not even roundoff error).
    """
    catalogue = load_catalogue(Path(mock_catalogue.filename))
    analyser = build_analyser(catalogue)
    reordered_path = analyser.reorder_snapshot(reordered_path=tmp_path / "reordered.hdf5")
    reverted_path = revert_snapshot(reordered_path, output_path=tmp_path / "reverted.hdf5")
    catalogue.close()

    with h5py.File(analyser._reader.snapshot_path, "r") as original, h5py.File(reverted_path, "r") as reverted:
        # ensure all names are identical
        original_names, reverted_names = [], []
        original.visit(original_names.append)
        reverted.visit(reverted_names.append)
        assert original_names == reverted_names

        for name in original_names:
            # ensure identicality of the attrs
            assert original[name].attrs.keys() == reverted[name].attrs.keys()
            for key, value in original[name].attrs.items():
                assert np.array_equal(value, reverted[name].attrs[key])

            # test identicality of arrays to the bytes: absolutely cannot modify the original snapshot going through the loop
            if isinstance(original[name], h5py.Dataset):
                assert original[name].dtype == reverted[name].dtype
                assert original[name][:].tobytes() == reverted[name][:].tobytes()


def test_replace_snapshot(mock_catalogue: h5py.File, tmp_path: Path) -> None:
    """
    Specific test for the `replace` argument, making sure nothing is gone.
    """
    catalogue = load_catalogue(Path(mock_catalogue.filename))
    original_path = build_analyser(catalogue)._reader.snapshot_path
    # have to make a copy otherwise other tests crash
    snapshot_path = Path(shutil.copy(original_path, tmp_path / "snapshot.hdf5"))

    new_path = build_analyser(catalogue, snapshot_path=snapshot_path).reorder_snapshot(replace=True)
    catalogue.close()

    assert list(tmp_path.iterdir()) == [snapshot_path]
    assert new_path == snapshot_path.resolve()

    with h5py.File(new_path, "r") as reordered:  # little check to make sure our group is there
        assert "octavius" in reordered


def test_group_ordering(mock_catalogue: h5py.File) -> None:
    """
    In the new order we expect the particles to live on disc in contiguous slices corresponding
    to their groups, so this just verifies that.
    """
    halo_membership = mock_catalogue["halo_data/membership"]
    field_haloes = np.flatnonzero(halo_membership["depth"][:] == 0)
    mock_fname = Path(mock_catalogue.filename)

    catalogue = load_catalogue(mock_fname)

    for ptype in ("gas", "star", "dm", "bh"):
        n_particles = np.max(halo_membership[f"{ptype}_indices"][:]) + 15  # add some random particles
        ordering = order_particles(catalogue, ptype, n_particles)

        # make sure the ordering we're writing to the file drops nothing
        assert np.array_equal(np.sort(ordering.order), np.arange(n_particles))

        groups = [(halo_membership, field_haloes, ordering.halo_starts)]
        galaxy_membership = mock_catalogue["galaxy_data/membership"]
        if f"{ptype}_indices" in galaxy_membership:
            groups.append((galaxy_membership, np.arange(catalogue.n_galaxies), ordering.galaxy_starts))

        # make sure the slices are consistent with the expected ordering
        for membership, group_indices, starts in groups:
            indices, offsets = membership[f"{ptype}_indices"][:], membership[f"{ptype}_offsets"][:]
            for group_index, start in zip(group_indices, starts, strict=True):
                expected = indices[offsets[group_index] : offsets[group_index + 1]]
                in_slice = ordering.order[start : start + len(expected)]
                assert np.array_equal(np.sort(in_slice), np.sort(expected))

    catalogue.close()
