# SZ Maps and Mock SZ Observations

Every halo in an Octavius catalogue has the integrated Compton Y of its gas within each $r_{\Delta c}$ (the `properties_sz` stage; see {ref}`SZ properties <sz-properties>`). For individual haloes, Octavius can also make thermal and kinetic Sunyaev-Zel'dovich (SZ) maps, turn them into SZ images at any frequency, and observe them with mock (sub-)millimetre telescopes. This follows [pymsz](https://github.com/weiguangcui/pymsz) by Weiguang Cui: the maps reimplement pymsz's `TT_model` and `TK_model` on Octavius's gas reading, and the SZ spectra, bandpasses and telescope are pymsz's code, included in Octavius (`octavius.sz.pymsz`) with his permission. If you use them, please cite pymsz.

The maps are non-relativistic: pymsz's SZpack models (relativistic tSZ and kSZ) are not included.

## Installation

The maps, images and telescope need no extra packages. Only primary-CMB realisations computed with CAMB (`cmb="camb"`) need the optional extra:

```bash
pip install "octavius[sz]"
```

A CMB power spectrum can also be given as a CAMB-style text file or as `(ell, C_ell)` arrays.

## Making the maps

```python
import octavius as oc

catalogue = oc.load_catalogue("octavius_snap_151.hdf5")
analyser = oc.build_analyser(catalogue=catalogue)

maps = analyser.sz_maps(halo_index=4, n_pixels=500, radius_factor=3, redshift=0.1)
maps.compton_y               # Compton y, indexed [y, x]
maps.y_weighted_temperature  # keV
maps.kinetic_b               # tau v_los / c, > 0 for gas moving towards the observer
maps.optical_depth           # tau
maps.pixel_kpc, maps.pixel_arcsec
maps.integrated_y(radius_kpc=maps.r500)  # cylindrical Y in Mpc^2
```

Octavius reads the gas within `radius_factor` $\times\, r_{500c}$ of the halo's minimum potential (or only the halo's own gas, with `region="halo"`), and each particle contributes $\sigma_T N_e k T_e / m_e c^2$ to $y$, $\sigma_T N_e v_{\rm los}/c$ to $b$ and $\sigma_T N_e$ to $\tau$, spread over the pixels with the projected SPH kernel (`kernel_type`) and divided by the pixel area. $N_e$ uses the snapshot's electron abundance where it has one (SIMBA, TNG, SWIFT-KIARA), and fully ionised hydrogen and helium otherwise.

The options:

- `n_pixels`, `radius_factor`: the image has `n_pixels` per side and spans `radius_factor` $\times\, r_{500c}$ either side of the centre, unless `pixel_arcsec` sets the pixel size at the observed `redshift` (the snapshot's by default; angular sizes need a redshift above 0).
- `axis`: the line of sight, `"x"`, `"y"`, `"z"`, three rotation angles in degrees, or a rotation matrix, as in pymsz.
- `depth_factor`: keep only the gas within `depth_factor` $\times\, r_{500c}$ of the centre along the line of sight.
- `subtract_bulk_velocity`: subtract the mass-weighted velocity of the gas within $r_{500c}$ before making the kSZ map (default), leaving the internal motions.
- `exclude_star_forming`, `exclude_winds`: leave out star-forming gas or decoupled wind particles.

## SZ images and FITS files

```python
images = maps.sz_maps([90, 150, 220], unit="uK")        # tSZ + kSZ, shape (3, n_pixels, n_pixels)
images = maps.thermal.sz_maps([90, 150, 220], unit="MJy/sr")
maps.write_fits("halo4_sz.fits", freqs=[90, 150, 220], unit="uK")
```

The units are `MJy/sr`, `Jy/pixel`, `K` and `uK` (CMB temperature), and `Dn` (photon occupation number). `maps.thermal` and `maps.kinetic` select one component. Without `freqs`, `write_fits` writes the Compton-y map, with the other maps as extensions.

## Mock telescope observations

```python
from octavius.sz import Telescope

telescope = Telescope.preset("SPT-3G")
observation = telescope.observe(maps, cmb="camb", seed=1)
observation["f150"]            # the 150 GHz map in uK_CMB
observation.write_fits("halo4_spt3g.fits")
```

The telescope integrates the SZ spectrum over each band, adds the primary CMB and any foregrounds, applies the beam, pointing jitter and map-making transfer function, pixelises, applies calibration errors and adds white and 1/f noise. The presets are Planck, SPT-SZ, SPT-3G, ACT DR6, SO-LAT, CMB-S4 and FYST (CCAT); Planck, SPT and ACT use their measured bandpasses, which ship with Octavius (`octavius.sz.bandpasses`). Custom telescopes are built from `Band` objects. See the docstrings of `Telescope`, `Band` and `Telescope.observe` for all the options, and [Mock SZ Observations](../examples/sz_observations.md) for a complete example.
