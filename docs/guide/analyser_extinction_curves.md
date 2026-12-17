# Extinction Curves

For snapshots with dust grain-size bins (e.g. KIARA) and `extinction_law: GRAIN_BINS`, `compute_extinction_curves()` returns the extinction curve of each galaxy's dust: the opacity of its grain mixture, with each grain-size bin weighted by the galaxy's dust mass in it. This is the dust's extinction law, independent of where the dust lies relative to the stars; the attenuation of the galaxy's starlight, which also depends on that geometry, comes from the spectra above.

The result contains `extinction_curve` ($A_\lambda / A_V$, normalised at 5500 $\AA$), `kappa_ext` and `kappa_abs` (extinction and absorption per gram of dust, in $\mathrm{cm^2 \, g^{-1}}$), `R_V`, the dust mass in each bin (`grain_masses`, in $M_\odot$) with the bins' radii (`grain_radii`, in micron) and materials (`grain_materials`: `carbonaceous`, `amorphous_carbon` if the snapshot tracks the aromatic share of the carbon dust, then `silicate`), the aromatic share of each galaxy's carbon dust (`aromatic_fraction`, 1 if not tracked), and `wavelengths` (in $\AA$, by default those of the photometry table).

```python
analyser.update_config(extinction_law="GRAIN_BINS")
curves = analyser.compute_extinction_curves(group_indices=galaxies_of_interest)

wavelengths = curves["wavelengths"]
A_lambda_over_A_V = curves["extinction_curve"]  # (n_galaxies, n_wavelengths)
R_V = curves["R_V"]
```
