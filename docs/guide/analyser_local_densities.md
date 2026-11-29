(usage-local-densities)=
# Local Densities

The `OctaviusAnalyser` provides a method called `compute_local_densities()` for spatial queries of the local mass and number densities of groups at the specified `radii`, which should be in comoving $\mathrm{kpc}$. This will construct a [k-d tree](https://en.wikipedia.org/wiki/K-d_tree) over the centre positions of groups belonging to the specified `group_type`, and return:

- `local_mass_density_{radius}kpc`: the local mass density in $M_\odot \, \mathrm{kpc}^{-3}$ for each $\mathrm{kpc}$ `radius` in `radii`.

- `local_number_density_{radius}kpc`: the local number density in $\mathrm{kpc}^{-3}$ for each $\mathrm{kpc}$ `radius` in `radii`.

```python
analyser = oc.build_analyser(catalogue=catalogue, config=config)
galaxies_of_interest = [0, 1, 3, 22, 47]  # or array

local_result = analyser.compute_local_densities(
    group_indices=galaxies_of_interest, 
    radii=[300, 1000, 3000], 
    group_type="galaxies"
)

local_mass_densities = local_result["local_mass_density_1000kpc"]
```
