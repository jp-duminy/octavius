# Photometry

Octavius includes a full photometry pipeline which can compute absolute and apparent magnitudes in all [FSPS](https://python-fsps.readthedocs.io/en/latest/)-supported bands with dust extinction. The routine is as follows:

- Partition the galaxy into cells sized by the maximum smoothing length
- Compute the dust extinction to each star along the line of sight
- Attenuate the spectra with the user-desired extinction law specified in the configuration file
- Sum the spectra of the stars in each galaxy
- Apply the desired bandpasses

:::{note}
Octavius accounts for dust but does not do full radiative transfer, which should be delegated to a tool like `powderday`.
:::

The [standalone analyser](../guide/standalone_analysis.md) enhances the functionality of photometry, allowing you to rotate galaxies and directly access their SEDs. Please refer to the {ref}`photometry section <usage-photometry>` for more information.

## FSPS Data File

The photometry pipeline requires a bespoke HDF5 data file known as the photometry table which is generated via `FSPS`. Octavius ships with a table for a Chabrier (2003) IMF with nebular emission, which is used unless `photometry_table_path` is set, so photometry works without installing `FSPS`. Generating your own table requires `FSPS` (`pip install "octavius[photometry]"`, plus the FSPS data files). The provided method `generate_photometry_table()` includes basic access to the choice of IMF (`default: Chabrier`) and whether to use nebular emission (`default: True`); for full control over the parameters, an `fsps.StellarPopulation` can be passed directly to the provided `generate_photometry_table_from_sp()` method. Any invalid parameter choices will raise an error. 

The `oversample` argument appears on both methods and exists to oversample in `[age, metallicity]` by the specified factors from the native `FSPS` ranges. Star particles will be interpolated onto the table, so the oversampling improves the accuracy of the interpolation through increased granularity. However, the caveat is this will increase the filesize of the data file by the product of the specified factors. As this table is generated once independently of the pipeline, the oversampling is set to `[2, 2]` by default, which produces a file of around `81 MB`.

:::{tip}
The photometry table contains metadata in its top-level attributes, which can be accessed via `h5py`; its FSPS version, spectral library and IMF are logged when it is read.
:::

## Configuring Photometry

Photometry includes the most user-configured parameters of the other stages in the configuration file. Functionality is included to:

- Specify a threshold age for stars below which to create sub-bins to improve the accuracy of their spectra
- Control the extinction law
- Apply cosmic extinction
- Increase the granularity of the interpolated approximation of the kernel LOS integral
- Control the type of kernel used

Standalone photometry allows you to:

- Rotate galaxies
- Return SEDs

Please see the {ref}`configuration documentation <photometry-parameters>` for more information.

## Extinction from Grain-Size Bins

For simulations that follow dust grain sizes (e.g. KIARA, with 10 silicate and 10 carbonaceous grain-size bins), setting `extinction_law: GRAIN_BINS` computes the extinction to each star from the snapshot's own grains, with no assumed extinction curve. The optical depth to a star is

$$\tau_\lambda = \sum_k \Sigma_k \, \kappa_k(\lambda), \qquad \kappa_k(\lambda) = \frac{3\,Q_{\rm ext}(a_k, \lambda)}{4\,\rho\,a_k},$$

where $\Sigma_k$ is the dust mass column of bin $k$ in front of the star and $\kappa_k$ its mass opacity.

- Each bin is a single grain radius $a_k$, as in the simulation, and $\rho$ is the simulation's grain density; both are read from the snapshot.
- The efficiencies $Q$ are B. T. Draine's for graphite (Draine & Lee 1984; Laor & Draine 1993) and smoothed astronomical silicate (Weingartner & Draine 2001), shipped with Octavius. Carbonaceous grains are treated as graphite, which gives the 2175 Å bump.
- Each star's dust acts as a screen: scattered light is lost from the line of sight, and none is scattered back into it. `luminosity_fir` counts only the absorbed light.

## Galaxy Outputs

Magnitudes:

- `mag_app_{band}`: apparent magnitudes in the specified band with dust extinction
- `mag_app_nodust_{band}`: apparent magnitudes in the specified band (no dust extinction)
- `mag_abs_{band}`: absolute magnitudes in the specified band with dust extinction
- `mag_abs_nodust_{band}`: absolute magnitudes in the specified band (no dust extinction)

Where apparent magnitudes are computed with the luminosity distance. At redshift zero snapshots, the apparent magnitudes are equal to absolute.

Others:

- `luminosity_fir`: the far-infrared luminosity
- `beta`: the UV spectral slope $\beta$ with dust extinction
- `beta_nodust`: the UV spectral slope $\beta$ (no dust extinction)

If running standalone photometry, three new datasets will exist if you enable the `keep_spectra` flag:

- `spectra`: SEDs in $L_\odot \, Hz^{-1}$ with dust extinction
- `spectra_nodust`: SEDs in $L_\odot \, Hz^{-1}$ (no dust extinction)
- `wavelengths`: the corresponding wavelengths in $\AA$
