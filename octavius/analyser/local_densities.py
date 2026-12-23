from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from .analyser import OctaviusAnalyser

# other packages
import numpy as np
from scipy.sparse import csr_array
from scipy.spatial import KDTree

# internal imports
from .._core.datasets import INDEX
from .stages import StageResult


def compute_local_densities(
    analyser: OctaviusAnalyser, group_indices: list[int] | np.ndarray, radii: list[float], group_type: str
) -> StageResult:
    """
    The local density routine. Look at all group positions in the catalogue, then build a KDTree and query the
    positions to get neighbours within the requested `radii`. Some linear algebra on the adjacency matrix gets us
    both the masses and number densities within the `radii`.
    """
    if group_type not in analyser._collections:
        raise KeyError(f"Group type '{group_type}' is not present in the catalogue.")
    group_indices = np.asarray(group_indices, dtype=INDEX)

    data = analyser._collections[group_type]._data["properties"]
    columns = {}

    if group_type == "haloes":
        positions = data["core/minpot_pos"][:] if "core/minpot_pos" in data else data["core/com_pos_total"][:]
        masses = data["core/mass_total"][:]
    else:
        positions = data["core/com_pos_baryon"][:]
        masses = data["core/mass_baryon"][:]

    n_groups = len(masses)

    r_max = np.max(radii)
    tree = KDTree(data=positions, boxsize=analyser._catalogue.sim_info("boxsize", to_units="kpc"))
    sdm = tree.sparse_distance_matrix(
        other=tree, max_distance=r_max, output_type="coo_array"
    )  # if your scipy is pre-1.18, use "coo_matrix"
    vol_prefactor = 4.0 / 3.0 * np.pi

    for radius in radii:
        in_range = (
            sdm.data <= radius
        )  # NOTE: the matrix does include self-distance 0 as we passed other=tree ^, I verified this manually with test data
        valid_array = np.ones(in_range.sum())
        adj = csr_array(
            arg1=(valid_array, (sdm.row[in_range], sdm.col[in_range])), shape=(n_groups, n_groups)
        )  # unhelpful argument name

        volume = vol_prefactor * radius**3
        local_mass_density = (adj @ masses / volume)[
            group_indices
        ]  # adjacency matrix algebra gets the quantities in a vectorised way
        local_number_density = (adj @ np.ones(shape=n_groups) / volume)[group_indices]

        columns[f"local_mass_density_{radius:.0f}kpc"] = local_mass_density
        columns[f"local_number_density_{radius:.0f}kpc"] = local_number_density

    result = StageResult(
        group_type=group_type,
        group_indices=group_indices,
        columns=columns,
    )

    return result
