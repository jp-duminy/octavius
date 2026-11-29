(usage-photometry)=
# Photometry and Spectra

Standalone photometry provides enhanced functionality over the pipeline version:

- Galaxy SEDs can be obtained directly
- Galaxies can be rotated

Rotations can be applied using the `orientation` parameter. `face-on` or `side-on` shorthands can be used; alternatively, you can pass a bespoke rotation matrix. The requested rotation is applied to all galaxies. To return spectra, you can enable the `keep_spectra` flag (increases memory footprint). This will cause `spectra`, `spectra_nodust`, and `wavelengths` to appear in the result dataclass: these have units of $L_\odot \, Hz^{-1}$ and $\AA$ respectively.

```python
analyser = oc.build_analyser(catalogue=catalogue, config=config)
galaxies_of_interest = [0, 1, 3, 22, 47]  # or array

side_on_result = analyser.compute_photometry(
    group_indices=galaxies_of_interest, orientation="side-on", keep_spectra=True
)
side_on_spectra = side_on_result["spectra"]

# rotate 90 degrees about the x-axis
from scipy.spatial.transform import Rotation
rotation_matrix = Rotation.from_rotvec(np.pi / 2 * np.array([1, 0, 0])).as_matrix()

rotated_result = analyser.compute_photometry(
    group_indices=galaxies_of_interest, orientation=rotation_matrix, keep_spectra=True
)
rotated_spectra = rotated_result["spectra"]
```

:::{note}
Line-of-sight extinction is computed along the axis specified by `viewing_axis` in the config. If using `face-on` or `side-on` shorthands, the axis will be adjusted automatically. 
:::

## Updating Config Parameters

A convenience method on the analyser, `update_config()`, is provided to update the stored OctaviusConfig between runs. This enables you to rerun the analysis with different config parameters.

```python
analyser = oc.build_analyser(catalogue=catalogue, config=config)
galaxies_of_interest = [0, 1, 3, 22, 47]  # or array

analyser.update_config(extinction_law="COMPOSITE")
composite_properties = analyser.compute_photometry(
    group_indices=galaxies_of_interest,
)

analyser.update_config(extinction_law="CARDELLI")
cardelli_properties = analyser.compute_photometry(
    group_indices=galaxies_of_interest,
)
```
