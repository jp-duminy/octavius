"""

FOF union-finding functions.

"""

import numpy as np
from numba import njit


@njit(cache=True)
def find_root(parent: np.ndarray, idx: int) -> int:
    """
    One-pass path-compressed root find; returns the parent ID.

    Tarjan, van Leeuwen (1984), doi: 10.1145/62.2160
    """
    while parent[idx] != idx:
        parent[idx] = parent[parent[idx]]
        idx = parent[idx]

    return idx


@njit(cache=True)
def union(parent: np.ndarray, rank: np.ndarray, idx_i: int, idx_j: int) -> None:
    """
    Union by rank, implemented from textbook pseudocode; mutates rank array in place.

    Introduction to Algorithms (third ed), MIT; ISBN 978-0-262-03384-8
    """
    root_i = find_root(parent=parent, idx=idx_i)
    root_j = find_root(parent=parent, idx=idx_j)

    if root_i == root_j:
        return

    if rank[root_i] < rank[root_j]:  # root_i must always be the higher rank
        root_i, root_j = root_j, root_i

    parent[root_j] = root_i

    if rank[root_i] == rank[root_j]:
        rank[root_i] += 1  # promote
