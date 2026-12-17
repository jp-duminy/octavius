# Changelog

All notable changes to Octavius are recorded here, starting from v0.9.3.1. The format follows [Keep a Changelog](https://keepachangelog.com/en/1.1.0/). Entries give the pull request (#) that brought each change in, with the date it was merged.

## Unreleased

### Changes to existing results and interfaces

- **The quintic kernel is now normalised.** Its normalisation was 81/(359π) instead of 9/(40π), so it integrated to 1.0028 rather than 1, and the dust columns of the photometry with `kernel_type: QUINTIC` were 0.28% too high. The default cubic kernel is unchanged.
- **New catalogue column:** `Y{factor}c` for haloes, from the new `properties_sz` stage (on by default).

### Two-phase dust in photometry (#46), 2026-12-17

- **New option `dust_phases: TWO_PHASE`** (with `extinction_law: GRAIN_BINS`): the dust of each gas particle in KIARA's subgrid ISM is split between cold clouds, which only remove the light they cover, and the warm phase, as in KIARA-RT. New options `clouds_per_particle` and `cloud_wavelength_points`. The default, `UNIFORM`, is unchanged.
- **Amorphous carbon in `GRAIN_BINS`:** when the snapshot tracks the aromatic share of the carbon dust (KIARA's `DustAromaticFractions`), only that share is treated as graphite, which carries the 2175 Å bump; the rest is amorphous carbon, which has no bump (Mie efficiencies from the Zubko et al. 1996 optical constants, added to the bundled optics table). Without it, all the carbon is graphite, as before. `compute_extinction_curves()` also returns `grain_materials` and each galaxy's `aromatic_fraction`.
- **New option `wind_extinction`:** `false` leaves the dust of decoupled wind particles out of the extinction, with any extinction law. The default, `true`, is unchanged.
- **SWIFT reader:** datasets stored in physical units ("Value stored as physical", e.g. `SubgridDensities`) are no longer converted as if they were comoving. No dataset read before is affected.

### SZ maps and mock SZ observations, after pymsz

- **`OctaviusAnalyser.sz_maps()`** makes the Compton-y, y-weighted temperature, kinetic SZ ($\tau v_{\rm los}/c$) and optical depth maps of a halo, following pymsz's `TT_model` and `TK_model` (Weiguang Cui), with a numba projection. The returned `SZMaps` give SZ images at any frequency and write FITS files.
- **Mock SZ telescopes:** pymsz's SZ spectra, measured bandpasses and `Telescope` (Planck, SPT-SZ, SPT-3G, ACT DR6, SO, CMB-S4 and FYST presets) are included in `octavius.sz`, with Weiguang Cui's permission. The optional `sz` extra installs CAMB for CMB realisations.
- **`properties_sz` stage:** `Y{factor}c`, the integrated Compton Y within each `r{factor}c`.
- The SWIFT-KIARA reader now reads `ElectronAbundance`.
- **Documentation:** a new [SZ Maps](docs/guide/sz.md) page in the Analyser section, and a [Mock SZ Observations](docs/examples/sz_observations.md) example (`examples/sz_cluster.py`).

## [v0.9.4]

### Changes to existing results and interfaces

Changes that alter the catalogue's values, its format or the Python API:

- **Dust attenuation in photometry is 3–5% weaker** with the existing extinction laws (`COMPOSITE`, `CALZETTI`, etc.). A_V, which is in magnitudes, was used as an optical depth, which over-attenuated every star by 8.6% in magnitudes. Galaxies' extinction drops by about 0.03 mag in V and 0.04 mag in the FUV, and `luminosity_fir` by about 2%. (#41)
- **`luminosity_fir`** now counts only the starlight absorbed by dust. With the new `GRAIN_BINS` law, light scattered out of the line of sight no longer counts; the existing curves are unaffected. (#41)
- **`OctaviusAnalyser.get_particle_data()`:** the `group_indices` argument is renamed `group_index`, to match `get_particle_indices()`. (#42)
- **Catalogue compression** is now byte shuffle plus gzip level 1 (it was gzip level 4). Files are about half the size and compress about twice as fast. Older catalogues still read normally. (#37)
- **Photometry tables** are no longer checked against the Octavius version that made them. The log instead gives each table's FSPS version, spectral library and IMF. (#42)
- **New catalogue columns:**
  - `L_radio_sf`, `L_radio_agn` for galaxies and haloes (#39);
  - `Lx_{emin}_{emax}keV`, `temperature_xray_weighted` and `temperature_spectroscopic_like` for haloes (#40).
- **New configuration sections:** `radio` (#39) and `xray` (#40).
- **New configuration options** for zoom simulations: `fof6d.linking_length_ckpc`, `fof_haloes.halo_linking_length_ckpc` and `halo_centre: SHRINKING_SPHERE` (see Zoom simulation support below).
- **New halo catalogue columns** `centre_pos` and `centre_vel`, and the analyser method **`OctaviusAnalyser.count_background_particles()`** (see Zoom simulation support below).

### Zoom simulation support

- **Linking lengths in comoving kpc:** `fof6d.linking_length_ckpc` and `fof_haloes.halo_linking_length_ckpc` override `b` and `halo_b`. Zooms need them, because the mean interparticle separation Octavius derives from the box size and particle count is many times the high-resolution spacing (about 23 times for a 300-Project cluster zoom). Left blank, behaviour is unchanged.
- **Shrinking-sphere halo centres** (`halo_centre: SHRINKING_SPHERE`, Power et al. 2003): starting from the centre of mass, the centre of mass of the members within a sphere shrunk by 5% per step, until fewer than max(10, 1% of members) remain. It finds a halo's main clump, so it is not pulled towards a massive neighbour, as the minimum of the snapshot potential (which includes the neighbour's potential) is, nor left between the clumps of a merging pair, as the centre of mass is. For a 300-Project cluster zoom at z = 0, the haloes without an r200c dropped from 1136 (`MIN_POT`) and 532 (`COM`) to 127. `MIN_POT` stays the default.
- **`centre_pos` and `centre_vel`:** the centre used for each halo's radii, virial quantities and kinematics, whichever `halo_centre` is.
- **`OctaviusAnalyser.count_background_particles()`** returns, for each halo, the number of low-resolution background particles (`PartType2` by default) within `r200c`, or another catalogue radius, of its centre, and -1 for haloes without that radius. Octavius otherwise does not read these particles, so this finds the haloes they contaminate. Snapshot readers gain `read_unmapped_dataset()` for particle groups that are not mapped to an Octavius ptype.
- **Documentation:** a new [Zooms](docs/guide/analyser_zooms.md) page in the Analyser section, with the recommended settings for zoom simulations.

**Fixed**
- The mock snapshots used by the tests depended on which tests had generated snapshots before them (they shared one random number stream), so adding a test could make an unrelated one fail; here `test_nans[SIMBA-C]` found a galaxy with no V-band flux. Each mock snapshot is now the same whatever ran first.

### Docs page reorganisation, bundled photometry table and catalogue access (#42), 2026-11-29

- **Photometry out of the box:** a Chabrier (2003) IMF photometry table now ships with Octavius (31 MB; FSPS 0.5.0, C3K library, nebular emission, 159 filters) and is used when `photometry_table_path` is left blank. FSPS (the `photometry` extra) is now only needed to make new tables.
- **`get_particle_indices()`** accepts several groups at once, returning the concatenated indices and offsets, like `get_particle_data()`.
- **Documentation:** a reworked landing page and Getting Started pages, covering the feature list, a benchmark, memory figures and MPI guidance; and a reorganised sidebar, with the developer guide and the standalone analysis guide split into separate pages.
- **Mock X-ray observations** use the APEC emissivity table shipped with Octavius (identical to yt's) instead of downloading it, so they no longer need internet access for it. `pooch` is no longer part of the `xray` extra.

**Fixed**
- `generate_test_catalogue()` failed for everyone: it looked for the config template in the repository root, and then rejected its own lowered `min_dm_per_halo`.
- The grain-size bin columns are read only when `extinction_law` is `GRAIN_BINS`. Without that, snapshots lacking them logged warnings on every rank, and KIARA runs read them needlessly. Stages can now declare optional columns that depend on a config option (`config_particle_columns` in `internals.yaml`).

### Dust extinction from grain-size bins (#41), 2026-11-28

- **New `extinction_law: GRAIN_BINS`** for simulations that follow grain sizes, such as KIARA (10 silicate and 10 carbonaceous bins). Each star's optical depth comes from the line-of-sight dust mass column in each bin and that bin's opacity, with no assumed extinction curve.
  - **Grain optics:** Draine's for graphite and smoothed astronomical silicate, shipped in `octavius/data` (0.25 MB).
  - **Bins:** single sizes with the simulation's grain density, read from the snapshot.
  - **Validation:** an MRN size distribution placed in KIARA-like bins reproduces the Milky Way curve to 15%, 2175 Å bump included.
- **`OctaviusAnalyser.compute_extinction_curves()`** returns the extinction curve of each galaxy's dust: A_λ/A_V, the extinction and absorption opacities, R_V, and the dust mass in each bin.
- **KIARA reader:** the dust mass in each grain-size bin, and the bins' radii and grain density.
- **Fixed:** A_V in magnitudes is now converted to optical depth (see *Changes to existing results*).

### X-ray properties and mock X-ray observations (#40), 2026-11-28

**Catalogue X-ray properties of every halo's hot gas.** These need no extra packages and add about 0.4 s on SIMBA-C m100n1024 (1.1 million haloes).
- **`Lx_{emin}_{emax}keV`:** rest-frame luminosity in each band of the new `lx_bands` option (in erg/s), for fully ionised gas.
  - The emissivities are APEC 3.0.9, from yt's `apec_emissivity_v3.h5`, shipped in `octavius/data` (0.8 MB).
  - Bands are integrated and interpolated exactly as yt does, matching yt to 1e-10, so they are consistent with pyXSIM's mock photons.
- **`temperature_xray_weighted`:** weighted by the luminosity in the first band.
- **`temperature_spectroscopic_like`:** Mazzotta et al. (2004), over hot gas above `xray_tsl_temperature_min` (0.5 keV).
- **The emitting gas** is the hot (> 2e5 K), diffuse (< 0.01 m_p cm⁻³), non-star-forming gas, excluding wind particles where the snapshot has wind delay times.
- **New options:** `xray_temperature_min`, `xray_density_max`, `xray_solar_metallicity` and `xray_tsl_temperature_min`.

**Mock X-ray observations through moxha** (Fred Jennings), included in Octavius in `octavius/xray/moxha` with his permission. Users are asked to cite Jennings & Davé (2023), MNRAS, 526, 1367.
- **Reading a halo's gas:** `OctaviusAnalyser.get_xray_gas()` reads the gas within a multiple of r500c of a halo, or only the halo's own gas, through the snapshot readers, so it works for every simulation format. `OctaviusAnalyser.xray_observation()` returns a moxha `Observation`, ready for photon generation and an observation with any SOXS instrument.
- **Wind delay times:** new particle column `wind_delay_time` (SWIFT-KIARA `DecouplingDelayTimes`, SIMBA `DelayTime`). It is optional; snapshots without it have no winds.
- **Spectral fits without threeML or XSPEC:** TBabs × APEC from SOXS, folded through the instrument response exactly as SOXS simulates spectra.
  - The best fit maximises the C-statistic; posteriors come from emcee.
  - Over 100 noisy spectra, the 68% intervals contain the true values 69% of the time.
- **Per-annulus results** in `FitRadialSpectra`: kT, abundance and norm as before, plus:
  - the electron density n_e;
  - the X-ray luminosity in each of `lx_bands`, in the rest or observed frame (new option `lx_frame`);
  - the C-statistic and posterior samples.
- **New `fit_spectra` options:** `abund` fixes the abundance, and `min_counts_per_bin` sets the grouping. The default grouping is now 25 counts per bin (moxha used 500).
- **Faster annulus search:** `PostProcess.generate_annuli` tests candidate annuli in memory and writes files only for the accepted ones, with identical results. A halo takes minutes instead of over an hour.
- **Installation:** optional extras `octavius[xray]` (mock observations) and `octavius[xray-fitting]` (fits and tessellated maps). A missing package gives an error naming the extra to install. SOXS downloads its own instrument files, and yt's APEC table is fetched with a checksum.
- **Example and docs:** `examples/xray_cluster.py`, a complete mock analysis of one cluster, and a new guide page on X-ray observations.
- **Not included:** moxha's `profilefits` (hydrostatic masses, scaling relations, stacked profiles) and its Caesar halo reader, which stay in moxha's repository.

**Fixed in moxha's post-processing:**
- hot-pixel cleaning, which removed every event in an annulus, with its boxes centred half a pixel off;
- a divide-by-zero for empty annuli;
- the full-band images that `PostProcess` reads but `ObservePhotons` no longer writes;
- astropy 8's positional redshift arguments;
- diagnostic plots of empty images;
- a numpy 2 incompatibility when saving the pixel radii.

### Radio luminosities (#39), 2026-11-28

**Added**
- **1.4 GHz radio luminosities** of galaxies and haloes, following Thomas et al. (2021), in W/Hz:
  - `L_radio_sf`: emission from star formation (Condon 1992), proportional to the rate of forming stars above 5 Msun.
  - `L_radio_agn`: core emission of black holes with jets (Körding et al. 2008), summed over each group's black holes with M_BH > `jet_bh_mass_min` (1e8 Msun) and 0 < f_Edd < `jet_fedd_max` (0.02). It uses the instantaneous accretion rate.
- **New `radio` configuration section:**
  - `sfr_massive_star_fraction`: 0.290 for a Chabrier IMF;
  - `jet_bh_mass_min`;
  - `jet_fedd_max`.

### Compression, logging and snapshot particle reading (#37), 2026-11-06

**Added**
- **`OctaviusAnalyser.get_particle_data()`** reads a particle quantity for one or more groups straight from the snapshot, through the format-agnostic readers, with optional unit and physical conversion.
- **Element mass fractions** as particle quantities, `fraction_<symbol>` (e.g. `fraction_O`), for SWIFT, SIMBA, SIMBA-C (Chem5 order) and TNG.
- **`OctaviusConfig.from_catalogue()`:** `build_analyser()` uses the config stored in the catalogue when none is given.
- **End-of-run summary:**
  - the total numbers of galaxies, haloes and subhaloes;
  - peak memory (largest rank and summed over ranks; Linux and macOS);
  - the time spent writing and compressing the catalogue.

**Changed**
- **Catalogue compression:** byte shuffle plus gzip level 1 instead of gzip level 4. On m100n1024 this halves both the compression time (69 s to 30 s) and the file size (2.4 GB to 1.3 GB).
- **Group counts in the logs:** stage log messages no longer show group counts that were really rank 0's alone. Each rank's counts go to the per-rank logs at debug level.
- **Example 2 (advanced catalogue usage)** reads particle data through `get_particle_data()` and computes the SFR-weighted oxygen mass fraction it describes.

**Fixed**
- Reading particles of groups that share particles (e.g. a halo and its subhalo) shifted values silently.
- `build_analyser()` gives a clear error when the snapshot can't be found.

### Lightcones (#36), 2026-11-06

Based on Chris Lovell's SIMBA lightcone code.

**Added**
- **Lightcones from catalogues:** `build_lightcone()`, `load_lightcone()` and the `octavius lightcone` command. They stack randomly transformed box replicas into square or circular fields of galaxies or haloes.
  - Each comoving-distance shell is filled from the nearest snapshot, and the box is tiled along and across the line of sight, so fields can be wider than the box.
  - The output carries RA/Dec, distance, cosmological and observed redshifts (with optional redshift-space offsets), and the source catalogue and row of each object, plus any requested catalogue properties with their units.
- **`viewing_axis` option:** look along the box's x, y or z axis. The default stays random, so existing seeds reproduce the same lightcones.
- **Box reuse:** each shell's volume in box volumes is stored, with a warning when objects repeat.
- **`GroupCollection.get_attributes()`** gives a dataset's unit, scale-factor exponent and description.

### Catalogue writing speed-up (#35), 2026-10-27

**Changed**
- **Faster membership writing:** ranks now exchange membership indices so that each writes one contiguous block per dataset, instead of writing one group at a time in turn. Writing on s50n512 drops from about 55 s to 10 s at 16 ranks, and from 145 s to 13 s at 96 ranks. The catalogue is identical.

**Fixed**
- The "Located N galaxies" message under MPI reported only rank 0's galaxies.

### Built-in FOF halo finder (#34), 2026-10-27

**Added**
- **FOF halo finding** (`halo_id_source: FOF`) for snapshots without halo IDs: periodic 3D friends-of-friends on dark matter, MPI-parallel over slabs of the box. Halo IDs are identical at any number of ranks.
  - Baryons join the halo of their nearest dark matter particle. `halo_attach_ptypes` chooses which particle types are attached.
  - Configured with `halo_b` and `min_dm_per_halo`.
- **Saving halo IDs:**
  - `write_halo_ids` saves FOF halo IDs into the snapshot in the format's own convention, never overwriting IDs not written by Octavius.
  - `halo_id_source: SNAP_OR_FOF` uses the snapshot's halo IDs when present and runs FOF otherwise.
  - `min_dm_per_halo_to_store` sets the smallest halo saved, so later runs can lower `min_dm_per_halo`.
- **Sanity checks:** FOF warns of percolation (one halo holding over half the dark matter) and of badly unbalanced slabs.
- **Timing:** the run summary lists the time spent on halo IDs, with a per-step breakdown for FOF.

**Changed**
- **Duplicate warnings:** warnings that every rank logs identically (e.g. skipped stages) appear once in the terminal, not once per rank.

**Fixed**
- The serial path (without mpi4py) broke every halo source except `SNAPSHOT`.
- Runs without gas particles no longer fail in galaxy finding.

## [0.9.3.1] - 2026-10-24

Bug fixes over v0.9.3 (#33). Changes before this version are not recorded here.
