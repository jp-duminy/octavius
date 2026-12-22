from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from .analyser import OctaviusAnalyser

# other packages
import astropy.units as u
import numpy as np

# internal imports
from .._core import DATASET_REGISTRY
from .._core.datasets import INDEX
from .group_selection import select_group
from ..snapshot_io.dataset_selections import RankSelection
from ..snapshot_io.reordering import OCTAVIUS_GROUP_NAME


def read_particle_data(
    analyser: OctaviusAnalyser,
    name: str,
    ptype: str,
    group_index: int | list[int] | np.ndarray,
    group_type: str = "galaxies",
    to_units: str | None = None,
    to_physical: bool = False,
) -> np.ndarray | tuple[np.ndarray, np.ndarray]:
    """
    Reads a particle quantity from the raw snapshot for the members of one or more groups. Values are returned in
    Octavius code units (h factors removed) unless converted with to_units.

    Parameters
    ----------
    name: str
        The Octavius name of the particle quantity (e.g. ``mass``, ``sfr``, ``metallicity``, ``temperature``).
    ptype: str
        The particle type to read: ``star``, ``gas``, ``dm`` or ``bh``.
    group_index: int or list[int] or np.ndarray
        The index (or indices) into the Octavius catalogue of the group(s) to read particles for.
    group_type: str, optional
        The type of group the indices are specified for: ``galaxies`` (default) or ``haloes``.
    to_units: str, optional
        Target units to convert the quantity to.
    to_physical: bool, optional
        Apply conversion to physical (default: code units, which may be comoving).

    Returns
    -------
    values: np.ndarray
        If group_index is a single integer, the particle values of that group.
    values, offsets: tuple[np.ndarray, np.ndarray]
        If group_index is a list or array, the particle values of all the groups concatenated in the order given,
        and the offsets such that ``values[offsets[i] : offsets[i + 1]]`` belongs to ``group_index[i]``.
    """
    reader = analyser._reader

    if group_type not in analyser._collections:
        raise KeyError(f"Group type '{group_type}' is not present in the catalogue.")
    if f"{ptype}_indices" not in analyser._collections[group_type]._data["membership"]:
        raise KeyError(f"No {ptype} membership for {group_type} in the catalogue.")
    if not reader.has_dataset(ptype=ptype, dataset=name):
        raise KeyError(reader.missing_dataset_message(ptype=ptype, dataset=name))

    single_group = np.ndim(group_index) == 0
    group_indices = np.atleast_1d(np.asarray(group_index, dtype=INDEX))
    n_groups = len(analyser._collections[group_type])
    if np.any(group_indices < 0) or np.any(group_indices >= n_groups):
        raise IndexError(f"Group indices must lie in [0, {n_groups}) for {group_type}.")

    selections: list[RankSelection] = [select_group(analyser, group_type, group, [ptype]) for group in group_indices]
    group_values = [reader.read_dataset(ptype, name, selection) for selection in selections]

    # if the snapshot is reordered, unorder the particles
    if analyser._catalogue_set_order:
        for position, selection in enumerate(selections):
            original_indices = reader.handler.read_slab(
                f"{OCTAVIUS_GROUP_NAME}/{ptype}", "order", selection.slabs[ptype]
            )
            if selection.masks is not None:  # subhaloes
                original_indices = original_indices[selection.masks[ptype]]
            group_values[position] = group_values[position][np.argsort(original_indices)]

    offsets = np.zeros(len(group_indices) + 1, dtype=INDEX)
    offsets[1:] = np.cumsum([len(values) for values in group_values])

    no_particles = reader.read_dataset(ptype, name, slice(0, 0))  # so an empty list of groups gives an empty array
    values = np.concatenate([no_particles, *group_values])

    if to_physical:
        values *= reader.simulation_attributes.scale_factor ** DATASET_REGISTRY[name].a_exponent
    if to_units is not None:
        values *= DATASET_REGISTRY[name].unit.to(u.Unit(to_units))

    return values if single_group else (values, offsets)
