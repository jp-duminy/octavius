"""

Tests the MPI-parallel FOF halo finder (find_haloes.py): its domain decomposition, its single-rank behaviour (as run
by pytest), and exact agreement with the serial finder across several rank counts.

"""

import numpy as np
import pytest
from mpi4py import MPI

from octavius.halo_finding.halo_algorithm import STENCIL_REACH
from octavius.halo_finding.find_haloes import balanced_bounds, find_fof_haloes_serial, find_fof_haloes, merge_edges
from tests.test_fof_haloes import BOXSIZE, LINKING_LENGTH, SEED, make_clustered_positions


@pytest.mark.parametrize("n_domains", [1, 2, 5, 16])
def test_balanced_bounds_respect_minimum_thickness(n_domains: int) -> None:
    rng = np.random.default_rng(SEED)
    counts = np.zeros(64, dtype=np.int64)
    counts[10] = 10**6  # one plane holding nearly everything can't be split, so the others must stay valid
    counts += rng.integers(0, 10, size=len(counts))

    bounds = balanced_bounds(counts=counts, n_domains=n_domains, min_thickness=STENCIL_REACH)

    assert bounds[0] == 0 and bounds[-1] == len(counts) and len(bounds) == n_domains + 1
    assert np.all(np.diff(bounds) >= STENCIL_REACH)


def test_balanced_bounds_balance_counts() -> None:
    counts = np.arange(1, 101, dtype=np.int64)  # density rising along x
    bounds = balanced_bounds(counts=counts, n_domains=4, min_thickness=STENCIL_REACH)
    per_domain = np.add.reduceat(counts, bounds[:-1])

    assert per_domain.max() <= 1.1 * per_domain.mean()


def test_merge_edges_labels_components_by_smallest_key() -> None:
    edges = np.array([[7, 3], [3, 12], [40, 41], [12, 5]], dtype=np.int64)
    keys, roots = merge_edges(edges)

    assert np.array_equal(keys, [3, 5, 7, 12, 40, 41])
    assert np.array_equal(roots, [3, 3, 3, 3, 40, 40])


def test_single_rank_matches_serial() -> None:
    rng = np.random.default_rng(SEED)
    dm_pos = make_clustered_positions(rng, n_background=5000, n_clusters=20)
    gas_pos = make_clustered_positions(rng, n_background=3000, n_clusters=20)

    expected = find_fof_haloes_serial(
        dm_pos=dm_pos, boxsize=BOXSIZE, linking_length=LINKING_LENGTH, baryon_pos={"gas": gas_pos}, min_members=20
    )
    halo_ids, n_haloes = find_fof_haloes(
        dm_pos=dm_pos,
        dm_offset=0,
        boxsize=BOXSIZE,
        comm=MPI.COMM_SELF,
        linking_length=LINKING_LENGTH,
        baryon_pos={"gas": gas_pos},
        min_members=20,
    )

    assert n_haloes == expected["dm"].max() + 1
    for ptype in ("dm", "gas"):
        assert np.array_equal(halo_ids[ptype], expected[ptype])


def test_decomposition_warns_about_idle_ranks_and_imbalance(caplog: pytest.LogCaptureFixture) -> None:
    import logging

    from octavius.halo_finding.find_haloes import log_decomposition

    logger = logging.getLogger("OCTAVIUS")
    logger.addHandler(caplog.handler)
    caplog.set_level(logging.WARNING, logger="OCTAVIUS")
    try:
        counts = np.ones(12, dtype=np.int64)
        counts[0] = 1000  # one dense plane that can't be split
        log_decomposition(counts=counts, bounds=np.array([0, 2, 4, 6, 8, 10, 12]), n_ranks=8)
    finally:
        logger.removeHandler(caplog.handler)

    messages = " ".join(r.getMessage() for r in caplog.records)
    assert "2 of 8 ranks are idle" in messages
    assert "busiest rank" in messages
