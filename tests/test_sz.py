"""

Tests the SZ maps of haloes (octavius/sz), the mock telescope included from pymsz, and the integrated Compton Y
columns of the catalogue.

"""

from pathlib import Path

import astropy.io.fits as fits
import numpy as np
import h5py

from octavius import load_catalogue, build_analyser
from octavius.analyser.halo_gas import read_halo_gas
from octavius.aggregate_properties.properties_sz import compton_y_per_particle, sum_within_apertures
from octavius.photometry.photometry_helpers import build_interpolation_table
from octavius.sz import Band, SZMaps, Telescope
from octavius.sz.pymsz import bandpasses
from octavius.sz.pymsz.sz_spectra import TCMB
from octavius.sz.pymsz.telescope import SkyMaps
from octavius.sz.sz_maps import electron_numbers, project_onto_grid, rotation_matrix


def test_project_onto_grid() -> None:
    """
    The projection conserves each particle's weights when its kernel lies on the grid, puts a particle smaller than
    a pixel into its own pixel, and loses the part of a kernel that hangs off the grid.

    AI-generated: claude-opus-5-5
    """
    kernel_table = build_interpolation_table(n_bins=1000, kernel_type=0)
    n_pixels, pixel_size = 20, 1.0  # the grid spans -10 to 10

    image_x = np.array([0.3, -4.0, 2.2, 9.9])
    image_y = np.array([0.1, 3.0, -6.6, 0.0])
    smoothing_lengths = np.array([3.0, 1.7, 0.2, 2.0])  # the third lies between pixel centres, the fourth on the edge
    weights = np.array([[1.0, 2.0], [3.0, 4.0], [5.0, 6.0], [7.0, 8.0]])

    maps = project_onto_grid(
        image_x=image_x,
        image_y=image_y,
        smoothing_lengths=smoothing_lengths,
        weights=weights,
        n_pixels=n_pixels,
        pixel_size=pixel_size,
        kernel_table=kernel_table,
        n_chunks=2,
    )

    assert maps.shape == (2, n_pixels, n_pixels)

    # the first three particles are fully on the grid; about half of the fourth hangs off it
    total = maps[0].sum()
    assert 9.0 + 0.3 * 7.0 < total < 9.0 + 0.7 * 7.0

    # without the edge particle, the weights are conserved exactly
    maps = project_onto_grid(
        image_x=image_x[:3],
        image_y=image_y[:3],
        smoothing_lengths=smoothing_lengths[:3],
        weights=weights[:3],
        n_pixels=n_pixels,
        pixel_size=pixel_size,
        kernel_table=kernel_table,
        n_chunks=1,
    )
    np.testing.assert_allclose(maps.sum(axis=(1, 2)), weights[:3].sum(axis=0))

    # the small particle at (2.2, -6.6) is in the pixel of row 3 (y from -7 to -6), column 12 (x from 2 to 3)
    np.testing.assert_allclose(maps[0, 3, 12], 5.0)


def test_electron_numbers() -> None:
    """
    Fully ionised hydrogen and helium give X + Y/2 electrons per proton mass; otherwise n_e / n_H per hydrogen atom.

    AI-generated: claude-opus-5-5
    """
    proton_mass = 1.67262192369e-24  # g, as in pymsz's sz_spectra
    masses = np.array([1.0, 2.0])  # in units of one gram per "solar mass" below
    helium = np.array([0.24, 0.3])
    metals = np.array([0.0, 0.02])
    hydrogen = 1.0 - helium - metals

    ionised = electron_numbers(
        masses=masses, metallicities=metals, helium_fractions=helium, electron_abundances=None, solar_mass_g=1.0
    )
    np.testing.assert_allclose(ionised * proton_mass, masses * (hydrogen + helium / 2))

    neutral_ish = electron_numbers(
        masses=masses,
        metallicities=metals,
        helium_fractions=helium,
        electron_abundances=np.array([0.1, 1.2]),
        solar_mass_g=1.0,
    )
    np.testing.assert_allclose(neutral_ish * proton_mass, masses * hydrogen * np.array([0.1, 1.2]))


def _uniform_maps(compton_y: float, kinetic_b: float, n_pixels: int = 8) -> SZMaps:
    """
    SZ maps of uniform y and b on an n_pixels x n_pixels grid of 10 arcsec pixels.
    """
    shape = (n_pixels, n_pixels)
    return SZMaps(
        compton_y=np.full(shape, compton_y),
        y_weighted_temperature=np.full(shape, 5.0),
        kinetic_b=np.full(shape, kinetic_b),
        optical_depth=np.full(shape, 1e-3),
        pixel_kpc=10.0,
        pixel_arcsec=10.0,
        redshift=0.1,
        snapshot_redshift=0.1,
        halo_index=0,
        centre=np.zeros(3),
        r500=1000.0,
        rotation=np.eye(3),
        bulk_velocity=np.zeros(3),
    )


def test_sz_images() -> None:
    """
    The kSZ is Delta T = T_CMB b at every frequency; the tSZ is Delta T = -2 y T_CMB at low frequency and vanishes
    near 217.5 GHz.

    AI-generated: claude-opus-5-5
    """
    maps = _uniform_maps(compton_y=1e-4, kinetic_b=-2e-5)

    kinetic = maps.kinetic.sz_maps([30.0, 150.0, 350.0], unit="uK")
    np.testing.assert_allclose(kinetic, -2e-5 * TCMB * 1e6)

    thermal = maps.thermal.sz_maps([1.0, 217.5], unit="uK")
    np.testing.assert_allclose(thermal[0], -2e-4 * TCMB * 1e6, rtol=1e-3)
    assert np.all(np.abs(thermal[1]) < 1e-3 * np.abs(thermal[0]))

    total = maps.sz_maps([30.0, 150.0], unit="MJy/sr")
    np.testing.assert_allclose(total, maps.thermal.sz_maps([30.0, 150.0]) + maps.kinetic.sz_maps([30.0, 150.0]))

    # Y within a radius is the sum of y over the pixels whose centres lie inside it, in Mpc^2
    np.testing.assert_allclose(maps.integrated_y(radius_kpc=1000.0), 64 * 1e-4 * 100.0 * 1e-6)


def test_telescope_without_noise() -> None:
    """
    A noiseless observation through a monochromatic band without a beam returns the SZ image at that frequency.

    AI-generated: claude-opus-5-5
    """
    maps = _uniform_maps(compton_y=1e-4, kinetic_b=3e-5)
    telescope = Telescope([Band(150.0)])

    observation = telescope.observe(maps, noise=False, calibration=False)
    np.testing.assert_allclose(observation.maps[0], maps.sz_maps(150.0, unit="uK")[0], rtol=1e-6)

    # a measured bandpass shipped with Octavius
    planck = Telescope.preset("Planck", bands=["HFI143"])
    assert planck["HFI143"].bandpass_name == "Planck/HFI143"


def test_sum_within_apertures() -> None:
    """
    Sums the particle values within each aperture radius of each group; NaN radii give NaN.

    AI-generated: claude-opus-5-5
    """
    values = np.array([1.0, 2.0, 4.0, 8.0])
    radii = np.array([0.5, 1.5, 2.5, 0.1])  # CSR-aligned: group 0 has particles 0-2, group 1 particle 3
    offsets = np.array([0, 3, 4])
    idx_sorted = np.array([0, 1, 2, 3])
    apertures = np.array([[1.0, 2.0], [np.nan, 1.0]])

    sums = sum_within_apertures(
        values=values, radii=radii, apertures=apertures, offsets=offsets, idx_sorted=idx_sorted, n_groups=2
    )
    np.testing.assert_array_equal(sums, [[1.0, 3.0], [np.nan, 8.0]])


def test_sz_maps_and_catalogue_y(mock_catalogue: h5py.File, reordered_snapshot: Path) -> None:
    """
    The map of a halo's own gas holds the total Compton Y of its particles, and the catalogue's Y500c is the Y of the
    halo's gas within r500c of its centre.

    AI-generated: claude-opus-5-5
    """
    cat = load_catalogue(Path(mock_catalogue.filename))
    analyser = build_analyser(catalogue=cat, snapshot_path=reordered_snapshot)
    reader = analyser._reader
    constants = analyser._constants
    scale_factor = reader.simulation_attributes.scale_factor

    gas = read_halo_gas(
        analyser,
        halo_index=0,
        radius_factor=5.0,
        region="halo",
        gas_columns=["pos", "mass", "temperature", "metallicity", "helium_fraction", "smoothing_length"]
        + (
            ["electron_abundance"]
            if "electron_abundance" in reader.dataset_map
            and reader.has_dataset(ptype="gas", dataset="electron_abundance")
            else []
        ),
        read_other_matter=False,
        purpose="testing",
    )
    if gas.n_particles == 0 or not np.isfinite(gas.r500):  # nothing to map, or no r500c (too few particles)
        cat.close()
        return

    columns = gas.columns
    particle_y = compton_y_per_particle(
        masses=columns["mass"],
        temperatures=columns["temperature"],
        metallicities=columns["metallicity"],
        helium_fractions=columns["helium_fraction"],
        electron_abundances=columns.get("electron_abundance"),
        solar_mass_g=constants.M_SUN_G,
    )

    # a grid wide enough for all the halo's gas
    extent = np.max(np.abs(columns["pos"] - gas.centre) + columns["smoothing_length"][:, None])
    radius_factor = 1.01 * extent / gas.r500
    maps = analyser.sz_maps(halo_index=0, n_pixels=64, radius_factor=radius_factor, region="halo")
    np.testing.assert_allclose(maps.integrated_y(radius_kpc=2 * extent), particle_y.sum(), rtol=1e-6)

    boxsize = reader.simulation_attributes.boxsize * scale_factor
    offsets = columns["pos"] - cat.haloes.get_dataset("centre_pos")[0] * scale_factor
    offsets -= boxsize * np.round(offsets / boxsize)
    distances = np.sqrt(np.sum(offsets**2, axis=1))
    within = distances <= gas.r500
    np.testing.assert_allclose(cat.haloes.get_dataset("Y500c")[0], particle_y[within].sum(), rtol=1e-6)

    cat.close()


def test_rotation_matrix() -> None:
    """
    Each line of sight gives an orthogonal matrix that puts that axis along the third (line-of-sight) image axis; a
    rotation matrix is passed through, and zero rotation angles give the identity.

    AI-generated: claude-opus-5-5
    """
    for axis_index, axis in enumerate(["x", "y", "z"]):
        rotation = rotation_matrix(axis)
        np.testing.assert_allclose(rotation @ rotation.T, np.eye(3), atol=1e-12)
        np.testing.assert_allclose(np.abs((np.eye(3)[axis_index] @ rotation)[2]), 1.0)

    rotation = rotation_matrix([30.0, 45.0, 60.0])
    np.testing.assert_allclose(rotation @ rotation.T, np.eye(3), atol=1e-12)
    np.testing.assert_allclose(np.linalg.det(rotation), 1.0)
    np.testing.assert_allclose(rotation_matrix([0.0, 0.0, 0.0]), np.eye(3), atol=1e-12)
    np.testing.assert_array_equal(rotation_matrix(rotation), rotation)


def test_write_fits_and_sky_maps(tmp_path: Path) -> None:
    """
    The FITS files hold the Compton-y map (with the other maps as extensions) or the SZ images at the given
    frequencies; SkyMaps reads the images back and interpolates between their frequencies.

    AI-generated: claude-opus-5-5
    """
    maps = _uniform_maps(compton_y=1e-4, kinetic_b=2e-5)

    maps.write_fits(str(tmp_path / "compton_y.fits"))
    with fits.open(tmp_path / "compton_y.fits") as hdus:
        np.testing.assert_allclose(hdus[0].data, maps.compton_y, rtol=1e-6)
        np.testing.assert_allclose(hdus["TEY"].data, maps.y_weighted_temperature, rtol=1e-6)
        np.testing.assert_allclose(hdus["BSZ"].data, maps.kinetic_b, rtol=1e-6)
        np.testing.assert_allclose(hdus["TAU"].data, maps.optical_depth, rtol=1e-6)

    freqs = [70.0, 90.0, 150.0, 220.0, 280.0, 350.0]  # at least 6, or SkyMaps warns that its interpolation is coarse
    cube_path = str(tmp_path / "sz_cube.fits")
    maps.write_fits(cube_path, freqs=freqs, unit="uK")
    np.testing.assert_allclose(fits.getdata(cube_path), maps.sz_maps(freqs, unit="uK"), rtol=1e-6)

    sky = SkyMaps.from_fits(cube_path)
    np.testing.assert_allclose(sky.sz_maps([150.0], unit="uK"), maps.sz_maps([150.0], unit="uK"), rtol=1e-5)
    # between nodes 60 GHz apart, the spline in x is good to a few per cent
    np.testing.assert_allclose(sky.sz_maps([120.0], unit="uK"), maps.sz_maps([120.0], unit="uK"), rtol=5e-2)


def test_telescope_noise_cmb_and_fits(tmp_path: Path) -> None:
    """
    A mock observation is the gain times the band-averaged, beamed and filtered sky (SZ plus CMB) plus the noise, on
    the telescope's pixels; the white noise has the band's depth (uK-arcmin over the pixel size), two telescopes
    with the same CMB seed see the same CMB, and the FITS file holds the maps and their components.

    AI-generated: claude-opus-5-5
    """
    maps = _uniform_maps(compton_y=1e-4, kinetic_b=2e-5, n_pixels=96)
    ell = np.arange(2.0, 8000.0)
    cmb_spectrum = (ell, 1e3 / (ell * (ell + 1.0)))  # C_ell in uK^2
    telescope = Telescope([Band(150.0, fwhm=1.0, noise=10.0)], pixel=0.5, transfer=("scan", 300.0))

    observation = telescope.observe(maps, cmb=cmb_spectrum, seed=3, cmb_seed=7)
    assert observation.maps.shape == (1, 32, 32)  # 96 pixels of 10 arcsec in pixels of 0.5 arcmin
    np.testing.assert_allclose(
        observation.maps, observation.gains[:, None, None] * (observation.sz + observation.cmb) + observation.noise
    )
    np.testing.assert_allclose(np.std(observation.noise), 10.0 / 0.5, rtol=0.15)

    other = Telescope([Band(150.0, fwhm=1.0, noise=30.0)], pixel=0.5, transfer=("scan", 300.0))
    other = other.observe(maps, cmb=cmb_spectrum, seed=4, cmb_seed=7)
    np.testing.assert_allclose(other.cmb, observation.cmb)

    observation.write_fits(str(tmp_path / "observation.fits"))
    with fits.open(tmp_path / "observation.fits") as hdus:
        np.testing.assert_allclose(hdus[0].data, observation.maps, rtol=1e-6)
        np.testing.assert_allclose(hdus["NOISE"].data, observation.noise, rtol=1e-6)
        assert hdus["SZTRUE"].data.shape == (1, 96, 96)


def test_presets_and_bandpasses() -> None:
    """
    Every telescope preset builds, and every bandpass shipped with Octavius loads with a peak response of 1 on
    non-decreasing frequencies, as do the ACT systematic and statistical variants and a coadd of bandpasses.

    AI-generated: claude-opus-5-5
    """
    for name in Telescope.list_presets():
        telescope = Telescope.preset(name)
        assert len(telescope) > 0
        assert len(repr(telescope)) > 0

    for name in bandpasses.available():
        bandpass = bandpasses.load(name)
        assert np.all(np.diff(bandpass.nu) >= 0.0) and bandpass.nu[0] > 0.0  # Planck HFI857 repeats a frequency
        np.testing.assert_allclose(bandpass.response.max(), 1.0, rtol=1e-6)

    for variant in ["lower", "upper", 3]:
        bandpass = bandpasses.load("ACT-DR6/pa5_f090", variant=variant)
        np.testing.assert_allclose(bandpass.response.max(), 1.0, rtol=1e-6)
    assert bandpasses.frequency_shift_uncertainty("ACT-DR6/pa5_f090") > 0.0

    nu, response = bandpasses.combine([bandpasses.load("SPT-3G/f150"), bandpasses.load("ACT-DR6/pa5_f150")])
    assert np.all(np.diff(nu) > 0.0)
    np.testing.assert_allclose(response.max(), 1.0)
