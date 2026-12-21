(adding-a-new-snapshot-reader)=
# Add a New Simulation

If you want Octavius to support a new type of simulation, adding this is simple. You will need to implement a `SnapshotReader` class in the `snapshot_io/snapshot_readers_base.py` file. The idea is these classes contain all the snapshot-specific terminology and parse it into the agnostic codebase language. This process should be relatively straightforward, as you can use the existing readers as a template; it is more tedious than complex. You may wish to consult the [parallelism documentation](../features/parallelism.md) to understand how the read-in works.

Let's work through a reader which reads the esoteric Gilgamesh snapshots.

```python
class GilgameshReader(SnapshotReader):  # inherit SnapshotReader
    """
    Snapshot reader for Gilgamesh-style snapshots.
    """

    ptype_map: dict[str, str] = {  # map the snapshot particle names to Octavius ptypes
        "PartType0": "gas",
        ...
    }

    dataset_map: dict[str, str] = {  # map any datasets you want to load to Octavius names
        "pos": "Coordinates",
        ...
    }

    dataset_map_overrides: dict[tuple[str, str], str] = {}  # if a common column (e.g. mass) has a different name for a ptype (e.g. dynamical/subgrid mass for black holes)

    id_map: dict[str, str] = {  # must add halo/particle ID map as this is used by generics
        "HaloID": "Halo_ID",
        "particle_id": "PID",
    }

    def __init__(self, snapshot_path: Path, constants: OctaviusConstants, precision: str, n_io_chunks: int):

        super().__init__(snapshot_path=snapshot_path, constants=constants, precision, n_io_chunks)
        ...  # add any simulation-specific init needs
```

:::{tip}
If your snapshot obeys the SWIFT or GADGET format, further `SwiftReader` and `GadgetReader` base classes are provided. You can inherit these readers to skip having to implement some the further steps below.
:::

The `SnapshotReader` is an abstract base class equipped with some methods which work across all readers once the maps are defined; this includes the MPI methods. If any simulation-specific additions need to be made, you can simply user the `super()` method and expand the functions accordingly. There are two methods which must always be implemented:

```python

@abstractmethod
def read_header(self) -> SimulationAttributes:
    """
    Read header attributes and, where necessary, convert units; must create 
    a SimulationAttributes dataclass.
    """
    ...

@abstractmethod
def _unit_conversion_factor(self, dataset: str, hdf5_group: str, hdf5_name: str) -> float:
    """
    Snapshot-specific unit conversion factors.
    """
    ...

@abstractmethod
def read_halo_ids(self, ptype: str, slab: slice = slice(None)) -> np.ndarray:
    """
    Reads snapshot-assigned HaloIDs and maps them to a continuous 0-indexed 
    array with a sentinel value of -1.
    """
    ...

```

:::{note}
`read_halo_ids()` should only apply to halo IDs stored in the snapshot HDF5. If these do not exist, you can simply raise an error and document users need an external catalogue.
:::

The inherited methods will handle MPI parallelism for you, as will the pipeline. This logic is in `data_management/parallel_reading.py`. 

Simulation-specific formats are abstract and as such it is not possible to provide a unified guide. It is easiest to refer to the existing code to see the various overrides and quirks in the implemented subclasses. Please refer to `DATASET_REGISTRY` in `_core/datasets.py` for information on how to parse the datasets. If your simulation format does not fit the existing generics, please [open an issue](https://github.com/jp-duminy/octavius/issues).

Finally, all we need to do is update the existing `build_reader()` method to return our new reader. At the bottom of `snapshot_readers.py`, you will find a dictionary to map the configuration file entry to your reader, where you should make a new entry.

```python
READER_MAP: dict[str, type[SnapshotReader]] = {
    ...
    "GILGAMESH": GilgameshReader,
    ...
}
```

If you have implemented the generics successfully, Octavius will now support your simulation.

:::{warning}
The codebase uses SPH conventions such as kernels and smoothing lengths entirely. Please [open an issue](https://github.com/jp-duminy/octavius/issues) if this does not work for your simulation.
:::
