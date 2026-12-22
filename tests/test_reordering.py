"""

Tests for the snapshot reordering machinery.

"""

# default libraries
from pathlib import Path

# other packages
import h5py
import numpy as np

# internal imports
from octavius import load_catalogue
from octavius.snapshot_io.reordering import order_particles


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
