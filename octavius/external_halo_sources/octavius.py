"""

This is for the reordered snapshot, where we write the hierarchy into the snapshot in an agnostic form.
This can be generated from any other halo source once the pipeline has been run.

Look how lightweight it gets!

"""

# type checking
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from mpi4py.MPI import Comm

# other packages
import numpy as np

# internal imports
from .halo_data_structures import HaloSource, HaloAssignments, SubhaloInformation
from ..log import get_logger
from ..snapshot_io.reordering import OCTAVIUS_GROUP_NAME
from .._core.datasets import INDEX

logger = get_logger()


class OctaviusHaloSource(HaloSource):
    """
    Our very own `HaloSource`, for reordered snapshots.
    """

    def _read_hierarchy(self, name: str) -> np.ndarray:
        group = f"{OCTAVIUS_GROUP_NAME}/halo_data/membership"
        n_rows = self.reader.handler.dataset_shape(group, name)[0]
        return self.reader.handler.read_slab(group, name, slice(0, n_rows))

    def _read_ids(self, name: str, slabs: dict[str, slice]) -> dict[str, np.ndarray]:
        return {
            ptype: self.reader.handler.read_slab(f"{OCTAVIUS_GROUP_NAME}/{ptype}", name, slabs[ptype])
            for ptype in sorted(self.reader.available_ptypes)
        }

    def read_halo_ids(self, ptypes: list[str]) -> HaloAssignments:
        """
        Returns a HaloAssignments dataclass containing the assignments written into the hierarchy
        group in the snapshot by the analyser.
        """
        whole_snapshot = {ptype: slice(0, self.reader.particle_counts[ptype]) for ptype in ptypes}
        is_field = self._read_hierarchy("depth") == 0
        n_field_haloes = np.count_nonzero(is_field)
        logger.info(f"Octavius: {n_field_haloes:,} field haloes, {np.count_nonzero(~is_field):,} subhaloes.")

        return HaloAssignments(
            field_ids=self._read_ids("HaloID", slabs=whole_snapshot),
            n_field_haloes=n_field_haloes,
            original_field_ids=self._read_hierarchy("original_ids")[is_field],
        )

    def read_subhalo_info(self) -> SubhaloInformation:
        """
        Returns a SubhaloInformation dataclass containing subhalo-level arrays from the reordered snap.
        """
        depth = self._read_hierarchy("depth")
        is_field = depth == 0
        is_sub = ~is_field

        # the indices in the snap are for the catalogue, so convert them to the internal convention
        row_to_halo_id = np.cumsum(is_field) - 1
        row_to_subhalo_id = np.cumsum(is_sub) - 1
        parent_rows = self._read_hierarchy("parent_halo_index")[is_sub]
        field_rows = self._read_hierarchy("field_halo_index")[is_sub]

        return SubhaloInformation(
            host_field_ids=row_to_halo_id[field_rows],
            parent_index=np.where(is_field[parent_rows], -1, row_to_subhalo_id[parent_rows]),
            depth=depth[is_sub],
            global_index=np.arange(np.count_nonzero(is_sub), dtype=INDEX),
            original_sub_ids=self._read_hierarchy("original_ids")[is_sub],
        )

    def distribute_field_ids(
        self, slabs: dict[str, slice], comm: Comm | None, global_ids: dict[str, np.ndarray] | None = None
    ) -> dict[str, np.ndarray]:
        return self._read_ids("HaloID", slabs=slabs)

    def distribute_sub_ids(
        self, slabs: dict[str, slice], comm: Comm | None, global_subhalo_ids: dict[str, np.ndarray] | None = None
    ) -> dict[str, np.ndarray]:
        return self._read_ids("SubhaloID", slabs=slabs)
