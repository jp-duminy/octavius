"""

Contains the stage-chaining methods for the AnalysisPlan, which is based on idiomatic polars using
a LazyFrame where you chain methods then call collect() at the end for an optimised query. I thought that
was really quite impressive so have taken heavy inspiration to build this.

"""

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from .analyser import OctaviusAnalyser

# default libraries
from collections.abc import Callable
from dataclasses import dataclass, field, replace
from functools import partial

# other packages
import h5py
import numpy as np

# internal imports
from ..aggregate_properties import run_core_properties, run_ptype_specific_properties, run_sz_properties
from ..data_management import resolve_dependencies
from ..photometry import run_photometry
from .stages import StageResult, run_stages

from ..log import get_logger

logger = get_logger()

# as the pipeline version lives in an internal dictionary, this module one will have to do
STAGE_CALLABLES = {
    "properties_core": run_core_properties,
    "properties_ptype_specific": run_ptype_specific_properties,
    "photometry": run_photometry,
    "properties_sz": run_sz_properties,
}


@dataclass(frozen=True, slots=True)
class AnalysisPlan:
    """
    A chain of Octavius analysis routines to execute. This uses the pipeline's optimisation for reduced
    IO costs and supports out-of-core streaming.

    If you pass a stage
    """

    analyser: OctaviusAnalyser
    group_indices: list[int] | np.ndarray
    group_type: str
    stages: dict[str, Callable] = field(default_factory=dict)

    def core_properties(self) -> AnalysisPlan:
        """
        Adds the core properties routine to the plan.
        """
        return self._add_stage("properties_core")

    def ptype_specific_properties(self) -> AnalysisPlan:
        """
        Adds the particle type specific properties routine to the plan.
        """
        return self._add_stage("properties_ptype_specific")

    def photometry(self, keep_spectra: bool = False, orientation: str | np.ndarray | None = None) -> AnalysisPlan:
        """
        Adds the photometry routine to the plan.
        """
        return self._add_stage("photometry", keep_spectra=keep_spectra, orientation=orientation)

    def sz_properties(self) -> AnalysisPlan:
        """
        Adds the Sunyaev-Zel'dovich properties routine to the plan.
        """
        return self._add_stage("properties_sz")

    def _add_stage(self, name: str, **options) -> AnalysisPlan:
        """
        Adds a stage (routine) to the plan.
        """
        all_stages = self.analyser._internals.stages
        if self.group_type not in self.analyser._collections:
            raise KeyError(f"Group type '{self.group_type}' is not present in the catalogue.")
        if self.group_type not in all_stages[name].applies_to:
            raise ValueError(f"'{name}' does not run on {self.group_type}.")

        # if we can't pull the dependencies out of the catalogue, rerun them for their data
        stages = dict(self.stages)  # make copy
        data = self.analyser._collections[self.group_type]._data
        for stage in resolve_dependencies(all_stages, requested=[name]):
            if stage.name != name and stage.name not in stages and f"properties/{stage.label}" not in data:
                logger.info(f"'{name}' needs '{stage.name}', which is not in the catalogue: adding it to the plan.")
                stages[stage.name] = STAGE_CALLABLES[stage.name]

        stages[name] = partial(STAGE_CALLABLES[name], **options)
        return replace(self, stages=stages)

    def run(self) -> StageResult:
        """
        Runs the routines present in the `AnalysisPlan`. This method is the only way of executing the routines on the plan.
        Call it once you have chained all the routines you want together. If you have enabled parallelism when building the analyser,
        all the results will be gathered onto the root rank.

        Returns
        -------
        result: StageResult
            The StageResult containing all of the datassets from the routines, in addition to any extra datasets
            from dependent routines your selection needed which were not already in the catalogue.
        """
        result = run_stages(self.analyser, self.stages, self.group_indices, self.group_type)

        # HACK: photometry wavelengths array as before
        if self.analyser.is_root and "photometry" in self.stages:
            with h5py.File(self.analyser._config.photometry_table_path, "r") as table:
                result.columns["wavelengths"] = table["ssp/wavelengths"][:]

        return result
