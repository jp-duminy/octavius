"""

Functions for handling periodic boundary conditions.

"""

import numpy as np
from numba import njit


@njit(cache=True)
def unwrap_positions(positions: np.ndarray, centre: np.ndarray, boxsize: float) -> None:
    """
    In-place PBC unwrapping by anchoring a group of positions to `centre`.
    """
    half_box = boxsize * 0.5
    n_particles = len(positions)

    for axis in range(3):
        for i in range(n_particles):
            delta = positions[i, axis] - centre[axis]

            if delta > half_box:
                positions[i, axis] -= boxsize

            elif delta < -half_box:
                positions[i, axis] += boxsize
