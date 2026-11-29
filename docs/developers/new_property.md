(adding-a-new-stage)=
# Add a New Property

Let's work through adding a new stage named `new_stage` to the pipeline, which outputs `new_quantity` for both haloes and galaxies, and `gal_quantity` for galaxies only.

Firstly, the stage and its inputs & outputs must be declared in `internals.yaml` according to the following syntax under `stages`:

```yaml
new_stage:  # the name which appears on the internals dataclass
    label: new_stage  # the name which appears in the HDF5 file
    applies_to: [haloes, galaxies]  # which groups it applies to
    requires: [properties_core]  # which existing pipeline stage it requires output from
    needs_particle_columns:  # which datasets it needs
        all: [pos]  # for all particles
        star: [metallicity]
        gas: [rho, helium_fraction]
    outputs:  # dataset names which appear under the stage in the HDF5 file
    - columns: ["new_quantity_{ptype}"]
        over: {ptype: [gas, star, dm, bh]}  # auto-expands into new_quantity_star, ...
      - columns: ["new_quantity_{combined}"]
        over: {combined: [baryon, total]}  # separate syntax for baryon/total
    - columns: ["gal_quantity_{ptype}"]
        over: {ptype: [gas, star, bh]}
        applies_to: [galaxies]  # declare this quantity only applies to galaxies
      - columns: ["gal_quantity_{combined}"]
        over: {combined: [baryon]}
        applies_to: [galaxies]
```

:::{tip}
The `over` field is shorthand for 'iterate over', and saves you having to type out each individual dataset name.
:::

Then, in the `output_columns` section, we must declare how the columns are stored:

```yaml
  new_quantity_{ptype}:
    over:        {ptype: [gas, star, dm, bh, total, baryon]}  # which particle types it appears for
    dtype:       float64  # the datatype to store on disc
    unit:        "kpc"  # the units
    a_exp:       1  # the scale-factor exponent
    description: "A new quantity."  # description

  gal_quantity_{ptype}:
    over:        {ptype: [gas, star, bh, baryon]}
    dtype:       float64
    unit:        ""  # for dimensionless
    a_exp:       0
    description: "A new galaxy quantity."
```

Once this is declared, a few things can happen automatically:

- The datasets will automatically appear in the HDF5 file if this stage is run
- The autoloader will load the necessary particle data for you
- Dependency resolution means the new stage will always be run at the most memory-efficient time
- If a user enabled `new_stage` but `properties_core`, which we declared it needs, is disabled, `properties_core` will be re-enabled
- The metadata will automatically appear on the datasets
- If we declared output columns in `internals.yaml` but did not assign them to `new_stage`, nor any stage, the pipeline will raise
- If the outputs of the stage do not appear in the `GroupStore` being written, the pipeline will warn
- If another stage already computes one of the columns, the pipeline will raise

This means when this stage is run, the `SimulationData` dataclass will have already stored the requisite columns on each `ParticleStore`. The only thing we need to do now is code up the stage. Once the necessary physics is written, you must define a top-level function to execute the routine. This function must take `SimulationData` and the `config` as its arguments, and modify `SimulationData` in-place.

```python
def run_new_stage(simulation_data: SimulationData, config: OctaviusConfig) -> None:
    """
    Top-level executor for new_stage.
    """
    ...
```

The general principle is the top-level executor simply takes what it needs from the containers and config, then calls the routine by passing the necessary parameters to functions. This keeps the code aligned with the [single-responsibility principle](https://en.wikipedia.org/wiki/Single-responsibility_principle). 

In practice, function signatures can sometimes get long. This is because `numba` does not allow you to pass dataclasses directly to functions, so you will usually have to pass them in one-by-one from the dataclasses. This has led to the general codebase convention of using keyword arguments where possible.
s
`run_new_stage()` can then be exported to `run_octavius.py`, where it should be inserted into the `stage_dispatch` dictionary defined before the stages run. You should insert the function followed by its stage name. If done successfully, the stage should now run and appear in the catalogues.
