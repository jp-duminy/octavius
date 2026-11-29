(adding-a-new-halo-catalogue-source)=
# Add a New Halo Catalogue

External halo catalogues are supported by Octavius through a few abstractions which let the pipeline support them in the agnostic format. As with snapshot readers, it is recommended to refer to the existing code as a reference for implementing a new source. Octavius supports both catalogues which only contain field haloes, and catalogues with subhalo information: the properties computed for haloes will always be fully-inclusive. 

In a similar vein to the snapshot readers, you must parse the catalogue using generic methods on an inherited abstract base class named `HaloSource`. The two dataclasses of relevance here are `HaloAssignments` and `SubhaloInformation`; all are defined in `external_halo_sources/halo_data_structures.py`. In this case, it can be harder to fit a catalogue-specific format into the generic abstractions. Suppose we want to support the esoteric Gilgamesh halo catalogues:

:::{note}
The `field_ids` and `sub_ids` on `HaloAssignments` should refer to the top-level field halo ID assignment and the deepest-level subhalo ID assignment respectively. The other fields exist to fill in the hierarchy, which will be done for you by the pipeline.
:::

```python
class GilgameshHaloSource(HaloSource):  # inherit HaloSource
    """
    Parser for Gilgamesh halo catalogues.
    """

    def read_halo_ids(self, ptypes: list[str]) -> HaloAssignments:
        """
        Reads particles in raw snapshot their HaloIDs based on the conventions and quirks of the source implementation; returns a HaloAssignments dataclass.
        """
        pass

    def distribute_field_ids(  # if writing a snapshot ID parser, can return None
        self,
        slabs: dict[str, slice],
        comm: Comm | None,
        global_ids: dict[str, np.ndarray] | None = None,
    ) -> dict[str, np.ndarray]:
        """
        Distributes field halo IDs to other ranks.
        """
        pass

    def read_subhalo_info(self) -> SubhaloInformation | None:
        """
        Reads subhalo information from the source, if this exists.
        """
        pass

    def distribute_sub_ids(  # if writing a snapshot ID parser, can return None
        self,
        slabs: dict[str, slice],
        comm: Comm | None,
        global_subhalo_ids: dict[str, np.ndarray] | None = None,
    ) -> dict[str, np.ndarray]:
        """
        Distributes subhalo IDs to other ranks.
        """
        pass


```

Implementing these methods is too catalogue-specific to provide a generic guide. However, the existing halo sources may be a useful reference.

By default rank 0 reads every HaloID with `read_halo_ids()` and the distribute methods hand them out. A source which is too large for one rank (such as the built-in `FOF` finder) can instead set `collective = True` and implement `read_local_halo_ids(ptypes, slabs, comm)`, which every rank calls to return the HaloIDs of its own slabs and the total number of haloes; `analyse_snapshot()` then never gathers the HaloIDs on rank 0. Collective sources cannot carry subhalo information. Once you are satisfied with your parser, all you need to do is add it to the `build_halo_source()` function:

```python
def build_halo_source(config: OctaviusConfig, reader: SnapshotReader) -> HaloSource:
    """
    Builds a HaloSource depending on config specification.
    """
    ...
    elif config.halo_id_source == "GILGAMESH":
        from .gilgamesh import GilgameshHaloSource  # avoid circular import
        logger.info("Using GILGAMESH-assigned halo IDs.")
        return GilgameshHaloSource(
            catalogue_path=config.halo_catalogue_path
        )
    ...
```

If you have implemented the generics successfully, Octavius will now support your halo catalogue.
