"""

Thermal and kinetic SZ maps of a cluster, its SZ images at several frequencies, and a mock SPT-3G observation of it
(after pymsz by Weiguang Cui), giving the integrated Compton Y, a radial Compton-y profile and the observed maps with
the instrument noise and, optionally, the primary CMB. Tested on the most massive halo of SIMBA m100n1024 at z = 0
(M500 = 6.6e14 Msun, 11.6 million gas particles), observed at z = 0.3: 10 seconds and 3 GB on one node.

Steps:
  1. Octavius reads the cluster's gas from the snapshot and projects it into Compton-y, y-weighted temperature, kSZ
     (tau v_los / c) and optical depth maps.
  2. The maps give the cylindrical Y within r500c (to compare with the catalogue's spherical Y500c, if the catalogue
     was made with the properties_sz stage) and a radial Compton-y profile.
  3. The maps become tSZ + kSZ images at the chosen frequencies, written to a FITS file with the Compton-y map.
  4. A mock telescope observes them: bandpass integration, primary CMB, beam, map-making filter, calibration errors,
     and white and 1/f noise.

Needs no extra packages; only a CAMB realisation of the primary CMB (CMB = "camb") needs pip install "octavius[sz]".

Usage: python sz_cluster.py

"""

import os

import numpy as np
import octavius as oc
from octavius.sz import Telescope

######################################################
####################  Edit these  ####################
######################################################

CATALOGUE = "/path/to/catalogue.hdf5"  # an Octavius catalogue with r500c (500 in virial_factors)
OUT = "./sz_mocks"  # output directory (FITS files)
HALO = None  # catalogue index of the cluster; None takes the most massive halo
REDSHIFT = 0.3  # redshift at which the cluster is observed (angular sizes); None uses the snapshot's
N_PIXELS = 256  # pixels per side
RADIUS_FACTOR = 3  # the image spans this many r500c either side of the centre (and the gas read)
AXIS = "z"  # line of sight: "x", "y", "z", or rotation angles [alpha, beta, gamma] in degrees

FREQS = [90, 150, 220]  # GHz, frequencies of the SZ images
IMAGE_UNIT = "uK"  # MJy/sr, Jy/pixel, K, uK (CMB temperature) or Dn

TELESCOPE = "SPT-3G"  # Planck, SPT-SZ, SPT-3G, ACT-DR6, SO-LAT, CMB-S4 or FYST
CMB = None  # None (no primary CMB), "camb" (needs octavius[sz]), or a CAMB-style C_ell file
SEED = 1  # random seed of the CMB, gains and noise

######################################################

OUT = os.path.abspath(OUT)
os.makedirs(OUT, exist_ok=True)

catalogue = oc.load_catalogue(CATALOGUE)
analyser = oc.build_analyser(catalogue=catalogue)
if HALO is None:
    HALO = int(np.argmax(catalogue.haloes.get_dataset("mass_total")))

# 1. the maps; region="sphere" reads all gas within RADIUS_FACTOR * r500c, including that of neighbouring haloes
#    (region="halo" reads only the halo's own particles, which is quicker in a very large snapshot)
maps = analyser.sz_maps(
    halo_index=HALO,
    n_pixels=N_PIXELS,
    radius_factor=RADIUS_FACTOR,
    redshift=REDSHIFT,
    axis=AXIS,
    exclude_winds=True,  # decoupled wind particles are not part of the hot gas
)
print(
    f"Halo {HALO}: r500c = {maps.r500:.0f} kpc, {maps.n_particles} gas particles, pixels {maps.pixel_kpc:.1f} kpc"
    f" = {maps.pixel_arcsec:.1f} arcsec at z = {maps.redshift:g}"
)
print(f"   peak Compton y {maps.compton_y.max():.2e}, peak |b| (kSZ) {np.abs(maps.kinetic_b).max():.2e}")

# 2. integrated Y and the radial profile
cylindrical_y500 = maps.integrated_y(radius_kpc=maps.r500)  # Mpc^2
print(f"   cylindrical Y(< r500c) = {cylindrical_y500:.3e} Mpc^2", end="")
if "Y500c" in catalogue.haloes.keys():
    print(f"; catalogue (spherical) Y500c = {catalogue.haloes.get_dataset('Y500c')[HALO]:.3e} Mpc^2")
else:
    print()

pixel_centres = (np.arange(N_PIXELS) - (N_PIXELS - 1) / 2) * maps.pixel_kpc
radius = np.hypot(*np.meshgrid(pixel_centres, pixel_centres)) / maps.r500
edges = np.linspace(0, RADIUS_FACTOR, 2 * RADIUS_FACTOR + 1)
print("   r/r500c     mean y     y-weighted kT (keV)")
for inner, outer in zip(edges[:-1], edges[1:]):
    annulus = (radius >= inner) & (radius < outer)
    y_annulus = maps.compton_y[annulus]
    temperature = np.sum(y_annulus * maps.y_weighted_temperature[annulus]) / max(np.sum(y_annulus), 1e-300)
    print(f"   {inner:3.1f}-{outer:3.1f}   {y_annulus.mean():9.2e}   {temperature:8.2f}")

# 3. SZ images (tSZ + kSZ; maps.thermal or maps.kinetic for one component) and the FITS file
images = maps.sz_maps(FREQS, unit=IMAGE_UNIT)  # shape (len(FREQS), N_PIXELS, N_PIXELS)
for freq, image in zip(FREQS, images):
    print(f"   {freq:4g} GHz: central {IMAGE_UNIT} {image[N_PIXELS // 2, N_PIXELS // 2]:+.1f}")
maps.write_fits(f"{OUT}/halo{HALO}_sz.fits", freqs=FREQS, unit=IMAGE_UNIT, overwrite=True)
maps.write_fits(f"{OUT}/halo{HALO}_compton_y.fits", overwrite=True)  # y, with kT_y, b and tau as extensions

# 4. the mock observation, in uK_CMB per band
telescope = Telescope.preset(TELESCOPE)
observation = telescope.observe(maps, cmb=CMB, seed=SEED)
print(f"   {TELESCOPE}: band, central value, noise rms (uK_CMB)")
for k, band in enumerate(observation.bands):
    observed = observation[k]
    centre = observed[observed.shape[0] // 2, observed.shape[1] // 2]
    noise = np.std(observation.noise[k]) if observation.noise is not None else 0.0
    print(f"   {band.name:>6}: {centre:+8.1f}   {noise:6.1f}")
observation.write_fits(f"{OUT}/halo{HALO}_{TELESCOPE}.fits", overwrite=True)
print(f"FITS files in {OUT}")
