"""

Zoom simulation background particles.

"""

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from .analyser import OctaviusAnalyser

# other packages
import numpy as np
from scipy.spatial import KDTree

# internal imports
from .._core.datasets import INDEX
from ..log import get_logger

logger = get_logger()


def count_background_particles(
    analyser: OctaviusAnalyser,
    halo_indices: int | list[int] | np.ndarray | None = None,
    radius: str = "r200c",
    hdf5_group: str = "PartType2",
) -> int | np.ndarray:
    """
    Counts the low-resolution background particles of a zoom simulation within a radius of each halo's centre (the
    one its radii were measured from, set by halo_centre), to find haloes contaminated by them. Octavius does not
    otherwise read these particles.

    Parameters
    ----------
    halo_indices: int or list[int] or np.ndarray, optional
        The index (or indices) into the Octavius catalogue of the halo(es); all haloes if not given.
    radius: str, optional
        The catalogue radius to count within (default: ``r200c``), e.g. ``r500c`` or ``r200m``.
    hdf5_group: str, optional
        The snapshot particle group holding the background particles (default: ``PartType2``).

    Returns
    -------
    counts: int or np.ndarray
        The number of background particles within the radius of each halo, or -1 where the halo has no such
        radius (e.g. no r200c). A single integer if halo_indices is a single integer.

    AI-generated: claude-opus-5-5
    """
    haloes = analyser._collections.get("haloes")
    if haloes is None:
        raise KeyError("'haloes' are not present in the catalogue.")

    # catalogues made before centre_pos was stored used the minimum potential as the centre
    centre_name = "centre_pos" if "centre_pos" in haloes.keys() else "minpot_pos"
    missing = [name for name in (centre_name, radius) if name not in haloes.keys()]
    if missing:
        raise KeyError(f"The catalogue is missing {missing}.")

    single_halo = halo_indices is not None and np.ndim(halo_indices) == 0
    if halo_indices is None:
        indices = np.arange(len(haloes), dtype=INDEX)
    else:
        indices = np.atleast_1d(np.asarray(halo_indices, dtype=INDEX))
    if np.any(indices < 0) or np.any(indices >= len(haloes)):
        raise IndexError(f"Halo indices must lie in [0, {len(haloes)}).")

    # catalogue values in code units (comoving kpc), as are the positions read below
    centres = haloes.get_dataset(centre_name)[indices].astype(np.float64)
    radii = haloes.get_dataset(radius)[indices].astype(np.float64)
    has_radius = np.isfinite(radii) & (radii > 0)

    counts = np.where(has_radius, 0, -1).astype(INDEX)
    background_pos = analyser._reader.read_unmapped_dataset(hdf5_group=hdf5_group, dataset="pos")
    logger.info(f"Counting {len(background_pos):,} {hdf5_group} particles within {radius} of {len(indices):,} haloes.")

    if len(background_pos) > 0 and np.any(has_radius):
        boxsize = analyser._reader.simulation_attributes.boxsize
        tree = KDTree(np.mod(background_pos, boxsize) % boxsize, boxsize=boxsize)  # second mod catches x == box
        counts[has_radius] = tree.query_ball_point(
            np.mod(centres[has_radius], boxsize) % boxsize, r=radii[has_radius], return_length=True
        )

    if single_halo:
        return int(counts[0])

    return counts
