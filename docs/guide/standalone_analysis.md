# OctaviusAnalyser
Octavius includes functionality for rerunning analysis routines from the pipeline on groups in its catalogues.

:::{warning}
This method is designed for targeted analysis of subsets of the catalogue; when in the territory of thousands of groups, you should simply rerun the pipeline. The `OctaviusAnalyser` takes full advantage of threaded parallelism, but not MPI.
:::

:::{note}
The standalone analyser will return datasets in the default catalogue format. This format can be accessed with the `get_units()` and `is_comoving()` methods on `galaxies` or `haloes`.
:::

## The OctaviusAnalyser

The `OctaviusAnalyser` is able to call pipeline stages by reconstructing the necessary data structures from the catalogue. It can be created with the `build_analyser()` method from an `OctaviusCatalogue` object, optionally with an `OctaviusConfig` object. You may also optionally override the snapshot path stored in the config.

```python
from pathlib import Path
import octavius as oc

catalogue_path = Path("/path/to/catalogue.hdf5")
config_path = Path("/path/to/config.yaml")

config = oc.OctaviusConfig.from_yaml(config_path)  # or type manually
catalogue = oc.load_catalogue(catalogue_path)
analyser = oc.build_analyser(catalogue=catalogue, config=config)
```

If no config is given, the analyser uses the config stored in the catalogue (the one used to create it), and logs that it has done so. This is the simplest way to analyse a catalogue consistently with how it was made:

```python
catalogue = oc.load_catalogue(catalogue_path)
analyser = oc.build_analyser(catalogue=catalogue)  # uses the catalogue's config

# if the snapshot has moved since the catalogue was made (e.g. to another machine), give its new location
analyser = oc.build_analyser(catalogue=catalogue, snapshot_path=Path("/new/path/to/snapshot.hdf5"))
```

When the stored config is used:

- If the snapshot cannot be found at `snapshot_path`, an error is raised asking for its location.
- If the photometry table cannot be found, the photometry stage is turned off with a warning.
- `cores_per_rank` is reduced to the number of threads available, if the catalogue was made on a larger machine.

The stored config can also be loaded directly with `OctaviusConfig.from_catalogue()`, which accepts overrides in the same way as `from_yaml()`.

:::{warning}
If you provide a config, you should ensure the `OctaviusCatalogue` and the config snapshot (under `snapshot_path`) are consistent. `build_analyser()` accepts an optional `snapshot_path` argument for safety.
:::

:::{tip}
When being run in standalone mode, stages which depend on other stages' outputs will need to load those outputs from the catalogue; if they are not present, an error will be raised. It is therefore best to always create catalogues with as much information as possible.
:::

## Setup

The analyser currently supports three standalone stages:

- `properties_core`
- `properties_ptype_specific`
- `photometry`

And one standalone computation:

- `local_densities`

You will need to specify the catalogue indices of the groups of interest via `group_indices`. The groups must all be of the same group type, which is specified by `group_type`. The analyser will return a `StageResult` dataclass, from which the dataset columns can be accessed.

```python
analyser = oc.build_analyser(snapshot_path=snapshot_path, catalogue=catalogue, config=config)
galaxies_of_interest = [0, 1, 3, 22, 47]  # or array
haloes_of_interest = [1, 3]

galaxy_core_properties = analyser.compute_core_properties(group_indices=galaxies_of_interest, group_type="galaxies")
halo_ptype_properties = analyser.compute_ptype_specific_properties(group_indices=haloes_of_interest, group_type="haloes")

galaxy_kappa_rot = galaxy_core_properties["kappa_rot_baryon"]
hot_halo_gas_mass = halo_ptype_properties["mass_gas_hot"]
```
