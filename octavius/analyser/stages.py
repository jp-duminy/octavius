"""

Machinery for the OctaviusAnalyser to handle the analysis routines.

"""

# type checking
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from .analyser import OctaviusAnalyser
    from mpi4py.MPI import Comm

# default libraries
from collections.abc import Callable
from dataclasses import dataclass

# other packages
import numpy as np

# internal imports
from .._core.datasets import INDEX
from ..data_management import (
    GroupStore,
    ParticleStore,
    SimulationData,
    load_stage_columns,
    release_stage_columns,
    resolve_dependencies,
)
from ..log import get_logger
from .group_selection import select_group

logger = get_logger()


@dataclass(frozen=True, slots=True)
class StageResult:
    """
    Contains the outputs of a single pipeline stage as produced by runs through the `OctaviusAnalyser`.

    Attributes
    ----------
    group_type: str
        The type of group the result belongs to.
    group_indices: np.ndarray
        Indices into the catalogue for the groups.
    columns: dict[str, np.ndarray]
        The output columns.
    """

    group_type: str
    group_indices: np.ndarray
    columns: dict[str, np.ndarray]

    def __getitem__(self, key: str) -> np.ndarray:

        if not self.columns:
            raise RuntimeError(
                "With parallelism enabled, results are only held on the root rank (rank 0), so only access results by "
                "checking 'if analyser.is_root:' first."
            )
        return self.columns[key]

    def __len__(self) -> int:
        return len(self.group_indices)

    def keys(self) -> list[str]:
        return list(self.columns.keys())


def run_stages(
    analyser: OctaviusAnalyser,
    stages: dict[str, Callable],
    group_indices: list[int] | np.ndarray,
    group_type: str,
) -> StageResult | None:
    """
    Runs pipeline stages sequentially.
    """
    config, comm = analyser._config, analyser._comm
    rank = comm.Get_rank() if comm is not None else 0
    n_ranks = comm.Get_size() if comm is not None else 1
    membership = analyser._collections[group_type]._data["membership"]

    group_indices = np.asarray(group_indices, dtype=INDEX)  # users can pass a list
    ptypes = [
        ptype
        for ptype in analyser._internals.group_types[group_type]["ptypes"]
        if config.process_ptypes.get(ptype, True) and f"{ptype}_lengths" in membership
    ]  # this is playing it rather safe

    # determine ideal ordering and resolve dependencies
    lengths = {ptype: membership[f"{ptype}_lengths"][:][group_indices].astype(INDEX) for ptype in ptypes}
    catalogue_columns = read_catalogue_columns(analyser, stages, group_indices, group_type)
    ordered_stages = resolve_dependencies(analyser._internals.stages, requested=list(stages))
    stages_to_run = [stage for stage in ordered_stages if stage.name in stages]

    # split groups between ranks, then chunk the work if it's too large depending omn what the user wanted
    group_sizes = sum(lengths.values())
    shares = get_rank_splits(group_sizes=group_sizes, n_ranks=n_ranks)
    chunks = get_chunks(group_sizes=group_sizes, share=shares[rank], particles_per_chunk=config.particles_per_chunk)

    results: list[dict[str, np.ndarray]] = []

    # chunk the groups
    for chunk_number, chunk in enumerate(chunks, start=1):
        logger.debug(f"Chunk {chunk_number} / {len(chunks)}: {chunk.stop - chunk.start:,} {group_type}.")
        selections = [select_group(analyser, group_type, group, ptypes) for group in group_indices[chunk]]
        simulation_data = build_chunk(analyser, group_type, chunk, lengths, catalogue_columns)

        # same loop as execute_pipeline()
        for stage_index, stage in enumerate(stages_to_run):
            load_stage_columns(simulation_data.particles, analyser._reader, stage, config, selections)
            stages[stage.name](simulation_data, config)
            release_stage_columns(simulation_data.particles, stage_index, stages_to_run)

        results.append(
            {
                name: values
                for name, values in simulation_data.groups[group_type].columns.items()
                if name not in catalogue_columns and not name.startswith("_")  # _ marks the pipeline's internal columns
            }
        )

    # concat the chunks into a final result (0 is for if the rank has no chunks)
    columns = {name: np.concatenate([result[name] for result in results]) for name in results[0]} if results else {}
    if comm is not None:
        columns = gather_results(columns=columns, shares=shares, comm=comm)

    return StageResult(group_type=group_type, group_indices=group_indices, columns=columns)


def read_catalogue_columns(
    analyser: OctaviusAnalyser, stages: dict[str, Callable], group_indices: np.ndarray, group_type: str
) -> dict[str, np.ndarray]:
    """
    Returns a dict of arrays for group-level data we might need from the catalogue as a prerequisite when
    a user wants a stage which has dependencies.
    """
    data = analyser._collections[group_type]._data
    columns: dict[str, np.ndarray] = {}

    for stage in resolve_dependencies(analyser._internals.stages, requested=list(stages)):
        if stage.name in stages:
            continue
        for name, dataset in data[f"properties/{stage.label}"].items():
            columns[name] = dataset[:][group_indices]

    return columns


# TODO: make this use the rank-balancing rules
def get_rank_splits(group_sizes: np.ndarray, n_ranks: int) -> list[slice]:
    """
    Splits groups between MPI ranks. Returns:

    - shares: list of slices for ranks to use
    """
    midpoints = np.cumsum(group_sizes) - 0.5 * group_sizes  # a group goes to the rank which its midpoint falls in
    edges = np.arange(1, n_ranks) * (np.sum(group_sizes) / n_ranks)
    boundaries = [0, *np.searchsorted(midpoints, edges).tolist(), len(group_sizes)]
    shares = [slice(start, stop) for start, stop in zip(boundaries[:-1], boundaries[1:])]

    return shares


def get_chunks(group_sizes: np.ndarray, share: slice, particles_per_chunk: int) -> list[slice]:
    """
    Takes the sizes of the groups and splits them up into chunks if they are large. Returns:

    - `chunks`: a list of index slices into the catalogue
    """
    chunks: list[slice] = []
    start, chunk_size = share.start, 0

    for position in range(share.start, share.stop):
        if position > start and chunk_size + group_sizes[position] > particles_per_chunk:
            chunks.append(slice(start, position))
            start, chunk_size = position, 0
        chunk_size += group_sizes[position]

    if share.stop > share.start:
        chunks.append(slice(start, share.stop))

    return chunks


def build_chunk(
    analyser: OctaviusAnalyser,
    group_type: str,
    chunk: slice,
    lengths: dict[str, np.ndarray],
    catalogue_columns: dict[str, np.ndarray],
) -> SimulationData:
    """
    Builds the old faithful `SimulationData` object for a single chunk of groups. This is for the chunked, out-of-core
    streaming of groups through the analyser routines.
    """
    n_groups = chunk.stop - chunk.start
    group_config = analyser._internals.group_types[group_type]

    # group store IDs are a single arange
    group_store = GroupStore(
        group_ids=np.arange(n_groups, dtype=INDEX), group_key=group_config["key"], kind=group_config["kind"]
    )
    for name, values in catalogue_columns.items():
        group_store[name] = values[chunk]

    # build the dict of particlestores; this is really easy from the file layout
    particles: dict[str, ParticleStore] = {}
    for ptype, ptype_lengths in lengths.items():
        offsets = np.zeros(n_groups + 1, dtype=INDEX)
        np.cumsum(ptype_lengths[chunk], out=offsets[1:])
        n_particles = offsets[-1]

        is_baryonic = ptype in analyser._internals.baryonic_ptypes
        particles[ptype] = ParticleStore(ptype=ptype, n_particles=n_particles, is_baryonic=is_baryonic)
        group_store.csr_membership[ptype] = (offsets, np.arange(n_particles, dtype=INDEX))  # already in group order

    return SimulationData(
        simulation=analyser._reader.simulation_attributes,
        constants=analyser._constants,
        particles=particles,
        groups={group_type: group_store},
    )


def gather_results(columns: dict[str, np.ndarray], shares: list[slice], comm: Comm) -> dict[str, np.ndarray]:
    """
    Gathers the results from across rank onto rank 0 which can produce the `RankResult` or write to the file.
    """
    rank = comm.Get_rank()
    group_counts = np.array([share.stop - share.start for share in shares], dtype=INDEX)

    # so, in theory, I expect we'll have people using MPI with ranks > groups at some point
    # so run a quick gather of shapes and dtypes to figure out buffers
    layouts = comm.allgather({name: (values.dtype, values.shape[1:]) for name, values in columns.items()})
    layout = next((rank_layout for rank_layout in layouts if rank_layout), {})

    gathered: dict[str, np.ndarray] = {}
    for name, (dtype, row_shape) in layout.items():
        sendbuf = np.ascontiguousarray(columns.get(name, np.empty((0, *row_shape), dtype=dtype)))
        recvbuf = None

        if rank == 0:
            gathered[name] = np.empty((np.sum(group_counts), *row_shape), dtype=dtype)
            value_counts = group_counts * int(np.prod(row_shape))  # prod returns a float which will crash MPI
            recvbuf = [gathered[name], value_counts.tolist()]

        comm.Gatherv(sendbuf, recvbuf, root=0)

    return gathered
