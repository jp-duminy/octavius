"""

For writing the analyser results to disc so they can be reaccessed later. This also lets reruns of the
analyser keep writing into the file so whilst playing around with the config you can store lots of different
results.

"""

# type checking
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from functools import partial
    from .analyser import OctaviusAnalyser

# default libraries
from datetime import datetime, timezone
from pathlib import Path

# other packages
import h5py

# internal imports
from ..data_management import write_config
from ..version import __version__
from .stages import StageResult


def write_results(
    result: StageResult, analyser: OctaviusAnalyser, stages: dict[str, partial], output_path: Path, run_name: str
) -> None:
    """
    Writes a `StageResult` into a HDF5 file. This will use `run_name` to make a new group so new results don't
    overwrite the old ones, letting multiple runs be stored when playing around with various results.
    """
    catalogue = analyser._catalogue
    output_columns = analyser._internals.output_columns

    with h5py.File(output_path, "a") as results_file:
        run = results_file.create_group(run_name)
        run.attrs["group_type"] = result.group_type
        run.attrs["octavius_version"] = __version__
        run.attrs["timestamp"] = datetime.now(timezone.utc).isoformat()
        run.attrs["catalogue_name"] = catalogue._cat.name
        run.attrs["catalogue_timestamp"] = catalogue.timestamp
        run.attrs["snapshot_path"] = str(analyser._reader.snapshot_path)
        config_group = run.create_group("config_parameters")
        write_config(config_group=config_group, config=analyser._config)

        for stage_name, stage in stages.items():
            stage_group = run.create_group(f"stages/{stage_name}")
            for (
                option,
                value,
            ) in stage.keywords.items():  # see comment in methods.py, but functools.partial makes this possible
                stage_group.attrs[option] = "None" if value is None else value

        run.create_dataset("group_indices", data=result.group_indices, compression=1)
        columns = run.create_group("columns")
        for name, values in result.columns.items():
            dataset = columns.create_dataset(name, data=values, compression=1)
            if name in output_columns:
                dataset.attrs["unit"] = output_columns[name].unit
                dataset.attrs["a_exp"] = output_columns[name].a_exp
                dataset.attrs["description"] = output_columns[name].description


def load_results(result_path: Path | str, run_name: str = "results") -> StageResult:
    """
    Loads the result(s) stored in an `OctaviusAnalyser` output HDF5 file. This is NOT for the
    pipeline catalogues (see `load_catalogue()` for that feature).

    Parameters
    ----------
    result_path: pathlib.Path or str
        The path to the result file
    run_name: str
        If you are storing multiple results in the file, specify which result you want.


    Returns
    -------
    result: StageResult
        The HDF5 group as a `StageResult` object to warm your heart.

    """
    result_path = Path(result_path)

    with h5py.File(result_path, "r") as results_file:
        run = results_file[run_name]
        result = StageResult(
            group_type=run.attrs["group_type"],
            group_indices=run["group_indices"][:],
            columns={name: dataset[:] for name, dataset in run["columns"].items()},
        )

    return result
