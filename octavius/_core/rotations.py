"""

For rotating galaxies/haloes.

"""

from .arithmetic import guarded_divide

import numpy as np
from scipy.spatial.transform import Rotation


def build_rotation_matrices(angular_momenta: np.ndarray, orientation: str | np.ndarray) -> np.ndarray:
    """
    Creates rotation matrices which can be used to rotate galaxies/haloes. Current primary use is
    for photometry.
    """
    n_galaxies = len(angular_momenta)

    # if passed an explicit array, just repeat the same
    if isinstance(orientation, np.ndarray):
        return np.tile(orientation.astype(np.float64), (n_galaxies, 1, 1))

    # z is default viewing axis so align the axis of rotation accordingly
    if orientation == "face-on":
        target_axis = [0, 0, 1]
    elif orientation == "side-on":
        target_axis = [1, 0, 0]
    else:
        raise ValueError(f"{orientation} is not currently supported; check typo?")

    # linalg
    magnitudes = np.linalg.norm(angular_momenta, axis=1)
    unit_vectors = guarded_divide(angular_momenta, magnitudes[:, np.newaxis])
    rotation_matrices = np.empty((n_galaxies, 3, 3), dtype=np.float64)

    for galaxy_idx, unit_vector in enumerate(unit_vectors):
        if np.any(np.isnan(unit_vector)):  # edge case: no angular momentum
            rotation_matrices[galaxy_idx] = np.eye(3)
        else:
            rotation_matrices[galaxy_idx] = Rotation.align_vectors([target_axis], [unit_vector])[0].as_matrix()

    return rotation_matrices
