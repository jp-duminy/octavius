"""

Tests whether the photometry functions correctly recover known values.

"""

# default libraries
from pathlib import Path

# other packages
import h5py
import numpy as np

# internal imports
from octavius import build_analyser, load_catalogue
from octavius.data_management import OctaviusConstants
from octavius.data_management.data_structures import ParticleStore
from octavius.utils.generate_snapshots import generate_swift_snapshot
from octavius.photometry.photometry_helpers import extinct_madau
from octavius.photometry.dust_curves import (
    atten_calzetti,
    atten_conroy,
    atten_power_law,
    extinct_cardelli,
    extinct_lmc,
    extinct_smc,
    NORMALISATION,
)
from octavius.photometry.photometry_helpers import (
    build_interpolation_table,
    interpolate_ssp,
    _cubic_kernel,
    _quintic_kernel,
    DUST_CURVE_IDX,
)
from octavius.photometry.photometry_computations import (
    compute_column_densities,
    compute_two_phase_columns,
    compute_metal_column_densities,
    apply_extinction_law,
    _compute_star_transmission,
)
from octavius.photometry.grain_optics import (
    galaxy_extinction_curves,
    grain_bin_materials,
    grain_opacities,
    mie_efficiencies,
    write_amorphous_carbon_table,
)
from octavius.photometry.properties_photometry import (
    _prepare_grain_bins,
    _prepare_two_phase,
    remove_wind_dust,
    two_phase_cloud_terms,
)
from tests.test_snapshot_readers import make_reader, read_all

WAVELENGTHS = np.linspace(900, 30000, 500)


def test_dust_curves() -> None:
    """
    Tests the extinction laws from dust_curves.py
    """
    curves = {
        "CALZETTI": atten_calzetti(wavelengths=WAVELENGTHS),
        "CONROY": atten_conroy(wavelengths=WAVELENGTHS),
        "POWER_LAW": atten_power_law(wavelengths=WAVELENGTHS),
        "CARDELLI": extinct_cardelli(wavelengths=WAVELENGTHS),
        "SMC": extinct_smc(wavelengths=WAVELENGTHS),
        "LMC": extinct_lmc(wavelengths=WAVELENGTHS),
    }

    for name, tau in curves.items():
        assert np.all(np.isfinite(tau)), f"test_dust_curves failed: non-finite values in dust curve {name}."
        assert np.all(tau >= 0.0), f"test_dust_curves failed: negative optical depth in dust curve {name}."

    # quick check on the normalisation, NOTE: I hand checked these before reducing the tolerance
    for name, func in [
        ("CALZETTI", atten_calzetti),
        ("CONROY", atten_conroy),
        ("POWER_LAW", atten_power_law),
    ]:  # alpha is defaulted to 1.0 so we get away with the generic
        tau_norm = func(wavelengths=np.array([NORMALISATION]))
        np.testing.assert_allclose(
            tau_norm, 1.0, rtol=2e-3, err_msg=f"test_dust_curves failed: {name} is not properly normalised."
        )


def test_kernel_table() -> None:
    """
    Verify the kernel values are in increasing order, zero at the edge, and their integrands sum to one.
    """
    for kernel_type in [0, 1]:  # cubic, quintic
        n_bins = 1000
        table = build_interpolation_table(n_bins=n_bins, kernel_type=kernel_type)

        label = "CUBIC" if kernel_type == 0 else "QUINTIC"

        assert np.all(table >= 0.0), f"test_kernel_table failed: {label} has negative kernel weight."
        assert table[-1] == 0.0, f"test_kernel_table failed: {label} is not zero at its edge."
        assert np.all(np.diff(table) <= 0.0), f"test_kernel_table failed: {label} is not in increasing order."

        # verify our numba trapezoid rule agrees with np.trapezoid
        bin_width = 1.0 / n_bins
        b_values = np.arange(n_bins + 1, dtype=np.float64) * bin_width
        volume_integral = 2.0 * np.pi * np.trapezoid(b_values * table, b_values)

        q_vals = np.linspace(0, 1, 10000)
        if kernel_type == 0:
            w_vals = np.array([_cubic_kernel(q) for q in q_vals])
        else:
            w_vals = np.array([_quintic_kernel(q) for q in q_vals])
        volume_integral_3d = 4.0 * np.pi * np.trapezoid(q_vals**2 * w_vals, q_vals)

        np.testing.assert_allclose(
            volume_integral,
            volume_integral_3d,
            rtol=1e-2,
            err_msg=f"test_kernel_table failed: {label} projected and volume integrals disagree.",
        )
        np.testing.assert_allclose(
            volume_integral_3d, 1.0, rtol=1e-3, err_msg=f"test_kernel_table failed: {label} is not normalised."
        )


def test_extinction_law_selection() -> None:
    """
    Verifies apply_extinction_law selects the correct dust curve based on sSFR and metallicity.
    """

    # give each dust curve constant values (for identification purposes)
    dust_curves = np.empty(shape=(len(DUST_CURVE_IDX), len(WAVELENGTHS)), dtype=np.float64)
    for idx in DUST_CURVE_IDX.values():
        dust_curves[idx] = float(idx + 1)

    out_curve = np.empty(len(WAVELENGTHS), dtype=np.float64)

    # log ssfr > 0 is calzetti regime
    apply_extinction_law(
        out_curve=out_curve,
        log_ssfr=0.1,
        log_Z_solar=-1.0,
        dust_curves=dust_curves,
        dust_law=DUST_CURVE_IDX["COMPOSITE"],
    )
    expected_calzetti = float(DUST_CURVE_IDX["CALZETTI"] + 1)
    assert np.allclose(out_curve, expected_calzetti), "test_extinction_law_selection failed: expected calzetti branch."

    # log ssfr < -1 is MW regime (expect cardelli)
    apply_extinction_law(
        out_curve=out_curve,
        log_ssfr=-11.5,
        log_Z_solar=0.0,
        dust_curves=dust_curves,
        dust_law=DUST_CURVE_IDX["COMPOSITE"],
    )
    expected_cardelli = float(DUST_CURVE_IDX["CARDELLI"] + 1)
    assert np.allclose(out_curve, expected_cardelli), "test_extinction_law_selection failed: expected cardelli branch."

    # for a single law we should have no mixing
    for law_name, law_idx in DUST_CURVE_IDX.items():
        if law_name in ("MIX_CALZ_MW", "COMPOSITE"):
            continue
        apply_extinction_law(
            out_curve=out_curve,
            log_ssfr=-10.0,
            log_Z_solar=0.0,
            dust_curves=dust_curves,
            dust_law=law_idx,
        )
        expected = float(law_idx + 1)
        assert np.allclose(out_curve, expected), (
            "test_extinction_law_selection failed: did not correctly select a single law."
        )

    # request composite but add low metallicity, should get some SMC mixing in there
    apply_extinction_law(
        out_curve=out_curve,
        log_ssfr=-11.5,
        log_Z_solar=-3.0,  # well below -2, so Z_weight = 0 -> pure SMC
        dust_curves=dust_curves,
        dust_law=DUST_CURVE_IDX["COMPOSITE"],
    )
    expected_smc = float(DUST_CURVE_IDX["SMC"] + 1)
    assert np.allclose(out_curve, expected_smc), (
        "test_extinction_law_selection failed: expected SMC mixing for metal-poor galaxies."
    )

    # by contrast the calzetti/mw mixing should not apply any SMC mixing
    apply_extinction_law(
        out_curve=out_curve,
        log_ssfr=0.1,
        log_Z_solar=-3.0,
        dust_curves=dust_curves,
        dust_law=DUST_CURVE_IDX["MIX_CALZ_MW"],
    )
    assert np.allclose(out_curve, expected_calzetti), (
        "test_extinction_law_selection failed: mix_calz_mw should not do any SMC mixing."
    )


def test_ssp_interpolation() -> None:
    """
    Tests photometry helper interpolate_ssp().
    """
    # generate a synthetic ssp table (so we don't do the big fsps call)
    n_Z, n_age, n_wave = 3, 4, 5
    age_grid = np.array([6.0, 7.0, 8.0, 9.0])
    Z_grid = np.array([-4.0, -3.0, -2.0])
    spectra = np.arange(n_Z * n_age * n_wave, dtype=np.float64).reshape(n_Z, n_age, n_wave)
    mass_remaining = np.linspace(0.1, 1.0, n_Z * n_age).reshape(n_Z, n_age)

    out_spectrum = np.empty(n_wave, dtype=np.float64)

    # verify the interpolation is exact if you put in the actual grid points
    for i_Z in range(n_Z):
        for i_age in range(n_age):
            m_rem = interpolate_ssp(
                log_age=age_grid[i_age],
                log_Z=Z_grid[i_Z],
                age_grid=age_grid,
                Z_grid=Z_grid,
                spectra=spectra,
                mass_remaining=mass_remaining,
                out_spectrum=out_spectrum,
            )
            np.testing.assert_allclose(
                out_spectrum,
                spectra[i_Z, i_age],
                rtol=1e-12,
                err_msg="test_ssp_interpolation failed: does not recover exact spectra on grid points.",
            )
            np.testing.assert_allclose(
                m_rem,
                mass_remaining[i_Z, i_age],
                rtol=1e-12,
                err_msg="test_ssp_interpolation failed: does not recover exact mass remaining on grid points.",
            )

    # verify interpolated points actually fall between the two values between which they are interpolated
    mid_age = 0.5 * (age_grid[1] + age_grid[2])
    mid_Z = 0.5 * (Z_grid[0] + Z_grid[1])
    interpolate_ssp(
        log_age=mid_age,
        log_Z=mid_Z,
        age_grid=age_grid,
        Z_grid=Z_grid,
        spectra=spectra,
        mass_remaining=mass_remaining,
        out_spectrum=out_spectrum,
    )
    edges = spectra[:2, 1:3, :]  # edges within which we are interpolating. NOTE: hardcoded to the 3, 4, 5 above
    assert np.all(out_spectrum >= edges.min(axis=(0, 1))), (
        "test_ssp_interpolation failed: spectrum values are below interpolation range."
    )
    assert np.all(out_spectrum <= edges.max(axis=(0, 1))), (
        "test_ssp_interpolation failed: spectrum values are above interpolation range."
    )


def test_metal_column_density() -> None:
    """
    Verifies metal column density: analytic b=0 case, zero behind star, zero beyond smoothing length.
    """
    kernel_table = build_interpolation_table(n_bins=1000, kernel_type=0)
    los_axis = 2
    boxsize = 1000.0
    gal_centre = np.array([500.0, 500.0, 500.0])
    h = 10.0
    neighbour_offsets = np.array([(dx, dy) for dx in range(-1, 2) for dy in range(-1, 2)], dtype=np.int64)

    gas_mass = np.array([1.0])
    gas_metallicity = np.array([0.02])  # the galaxies and cosmology course solar metallicity
    smoothing_lengths = np.array([h])

    # gas directly in front of star so the analytic formula is nice and easy
    star_pos = np.array([[500.0, 500.0, 500.0]])  # remember observer is at -infinity
    gas_pos = np.array([[500.0, 500.0, 495.0]])

    Z_col = compute_metal_column_densities(
        star_pos=star_pos,
        gas_pos=gas_pos,
        gas_mass=gas_mass,
        gas_metallicity=gas_metallicity,
        smoothing_lengths=smoothing_lengths,
        neighbour_offsets=neighbour_offsets,
        gal_centre=gal_centre,
        kernel_table=kernel_table,
        los_axis=los_axis,
        boxsize=boxsize,
    )
    expected = gas_mass[0] * gas_metallicity[0] * kernel_table[0] / h**2
    np.testing.assert_allclose(
        Z_col[0], expected, rtol=1e-10, err_msg="test_metal_column_density failed: analytic result does not match."
    )

    # put some gas particles behind the star so should not attenuate it
    gas_pos_behind = np.array([[500.0, 500.0, 505.0]])
    Z_col_behind = compute_metal_column_densities(
        star_pos=star_pos,
        gas_pos=gas_pos_behind,
        gas_mass=gas_mass,
        gas_metallicity=gas_metallicity,
        smoothing_lengths=smoothing_lengths,
        neighbour_offsets=neighbour_offsets,
        gal_centre=gal_centre,
        kernel_table=kernel_table,
        los_axis=los_axis,
        boxsize=boxsize,
    )
    assert Z_col_behind[0] == 0.0, "test_metal_column_density failed: gas behind star should not attenuate its light"

    # gas beyond one smoothing length should be kernel weighted to zero
    gas_pos_far = np.array([[500.0 + h + 1.0, 500.0, 495.0]])
    Z_col_far = compute_metal_column_densities(
        star_pos=star_pos,
        gas_pos=gas_pos_far,
        gas_mass=gas_mass,
        gas_metallicity=gas_metallicity,
        smoothing_lengths=smoothing_lengths,
        neighbour_offsets=neighbour_offsets,
        gal_centre=gal_centre,
        kernel_table=kernel_table,
        los_axis=los_axis,
        boxsize=boxsize,
    )
    assert Z_col_far[0] == 0.0, (
        "test_metal_column_density failed: gas beyond smoothing length should contribute zero via kernel weighting."
    )


def test_madau() -> None:
    """
    Tests photometry helper extinct_madau by verifying its output against the Caesar equivalent provided by synphot. Also verifies its result is physically sensible (at redshift zero, Madau term is ones).
    """
    test_redshift = 3
    test_wavelengths = np.linspace(500, 7000, 30)  # in observer frame

    # print(repr(vals)) where vals is the output of synphot's ExtinctionCurve.value from its etau_madau method on test_wavelengths with test_redshift
    synphot_vals = np.array(
        [
            0.34793921,
            0.1935625,
            0.11392457,
            0.07147155,
            0.04805771,
            0.03485828,
            0.02750745,
            0.02387668,
            0.02311123,
            0.02535915,
            0.03215376,
            0.04815082,
            0.08727324,
            0.19670177,
            0.56782333,
            0.60376266,
            0.64316617,
            0.75053057,
            0.71035254,
            0.66755994,
            1.0,
            1.0,
            1.0,
            1.0,
            1.0,
            1.0,
            1.0,
            1.0,
            1.0,
            1.0,
        ]
    )

    result = extinct_madau(wavelengths=test_wavelengths, redshift=test_redshift)
    np.testing.assert_allclose(result, synphot_vals, rtol=1e-6, err_msg="test_madau failed.")

    at_redshift_zero = extinct_madau(wavelengths=test_wavelengths, redshift=0)
    np.testing.assert_array_equal(at_redshift_zero, np.ones_like(test_wavelengths), err_msg="test_madau failed.")


def test_grain_bin_columns() -> None:
    """
    Verifies that several columns at once (as for grain-size bins) each match the single metal column.

    AI-generated: claude-opus-5-5
    """
    kernel_table = build_interpolation_table(n_bins=1000, kernel_type=0)
    neighbour_offsets = np.array([(dx, dy) for dx in range(-1, 2) for dy in range(-1, 2)], dtype=np.int64)
    star_pos = np.array([[500.0, 500.0, 500.0], [503.0, 501.0, 500.0]])
    gas_pos = np.array([[500.0, 500.0, 495.0], [502.0, 499.0, 490.0]])
    gas_mass = np.array([1.0, 2.0])
    gas_metallicity = np.array([0.02, 0.01])
    smoothing_lengths = np.array([10.0, 8.0])
    geometry = dict(
        star_pos=star_pos,
        gas_pos=gas_pos,
        smoothing_lengths=smoothing_lengths,
        neighbour_offsets=neighbour_offsets,
        gal_centre=np.array([500.0, 500.0, 500.0]),
        kernel_table=kernel_table,
        los_axis=2,
        boxsize=1000.0,
    )

    Z_col = compute_metal_column_densities(gas_mass=gas_mass, gas_metallicity=gas_metallicity, **geometry)

    # two columns: the metal mass, and three times it
    metal_mass = gas_mass * gas_metallicity
    columns = compute_column_densities(gas_column_masses=np.stack((metal_mass, 3.0 * metal_mass), axis=1), **geometry)

    np.testing.assert_allclose(columns[:, 0], Z_col, rtol=1e-12)
    np.testing.assert_allclose(columns[:, 1], 3.0 * Z_col, rtol=1e-12)


def test_grain_opacities() -> None:
    """
    Checks grain opacities against Draine's tabulated efficiencies, and that an MRN size distribution placed in
    single-size bins gives an extinction curve close to the Milky Way's.

    AI-generated: claude-opus-5-5
    """
    # graphite, a = 0.1 micron (a table radius), lambda = 0.5623 micron (a table wavelength): Q_abs = 1.519, Q_sca = 1.726
    kappa_ext, kappa_abs = grain_opacities(
        radii_micron=np.array([0.1]),
        materials=["carbonaceous"],
        grain_density=2.4,
        wavelengths_angstrom=np.array([5623.0]),
    )
    mass_per_area = 4.0 * 2.4 * 0.1e-4 / 3.0  # g/cm^2 per unit efficiency
    np.testing.assert_allclose(kappa_abs[0, 0], 1.519 / mass_per_area, rtol=1e-3)
    np.testing.assert_allclose(kappa_ext[0, 0], (1.519 + 1.726) / mass_per_area, rtol=1e-3)

    # MRN: dn/da ~ a^-3.5 from 0.005 to 0.25 micron, in 10 single-size bins from 0.001 to 1 micron (as in KIARA)
    radii = 10 ** np.linspace(-3, 0, 10)
    bin_edges = radii[:, None] * 10 ** np.array([-1.0 / 6.0, 1.0 / 6.0])
    lower = np.clip(bin_edges[:, 0], 0.005, 0.25)
    upper = np.clip(bin_edges[:, 1], 0.005, 0.25)
    mrn_mass = upper**0.5 - lower**0.5  # mass in each bin: integral of a^3 a^-3.5 da
    bin_masses = np.concatenate((0.35 * mrn_mass, 0.65 * mrn_mass))  # about 1/3 of the mass in carbon

    wavelengths = np.array([1500.0, 2175.0, 3650.0, 4400.0, 5500.0, 9000.0, 22000.0])
    kappa_ext, _ = grain_opacities(
        radii_micron=np.concatenate((radii, radii)),
        materials=["carbonaceous"] * 10 + ["silicate"] * 10,
        grain_density=2.4,
        wavelengths_angstrom=wavelengths,
    )
    curve = bin_masses @ kappa_ext
    curve /= curve[4]  # A_lambda / A_V

    np.testing.assert_allclose(
        curve, extinct_cardelli(wavelengths=wavelengths), rtol=0.15, atol=0.05
    )  # MRN is low in the NIR
    assert curve[1] > curve[2], "test_grain_opacities failed: no 2175 Angstrom bump from the graphite grains."


def test_mie_efficiencies() -> None:
    """
    Checks the Mie calculation against Bohren & Huffman's test sphere (m = 1.55, x = 2 pi 0.525 / 0.6328:
    Q_ext = Q_sca = 3.10543) and the small-grain limit Q_abs = 4 x Im[(m^2 - 1) / (m^2 + 2)].

    AI-generated: claude-opus-5-5
    """
    q_ext, q_sca = mie_efficiencies(1.55 + 0.0j, 2.0 * np.pi * 0.525 / 0.6328)
    np.testing.assert_allclose([q_ext, q_sca], [3.10543, 3.10543], rtol=1e-5)

    index = 1.5 + 0.1j
    q_ext, q_sca = mie_efficiencies(index, 0.01)
    np.testing.assert_allclose(q_ext - q_sca, 4.0 * 0.01 * ((index**2 - 1) / (index**2 + 2)).imag, rtol=1e-3)


def test_grain_bin_materials() -> None:
    """
    Checks the split of the carbon dust into aromatic (graphite) and amorphous carbon, and that amorphous carbon
    gives no 2175 Angstrom bump.

    AI-generated: claude-opus-5-5
    """
    carbon = np.array([[1.0, 2.0], [3.0, 4.0]])  # two particles, two bins
    silicate = np.array([[5.0, 6.0], [7.0, 8.0]])

    # without the aromatic share, all the carbon is graphite
    grain_masses, materials = grain_bin_materials(carbon, silicate)
    np.testing.assert_array_equal(grain_masses, [[1.0, 2.0, 5.0, 6.0], [3.0, 4.0, 7.0, 8.0]])
    assert materials == ["carbonaceous"] * 2 + ["silicate"] * 2

    grain_masses, materials = grain_bin_materials(carbon, silicate, aromatic_fraction=np.array([1.0, 0.25]))
    np.testing.assert_allclose(grain_masses, [[1.0, 2.0, 0.0, 0.0, 5.0, 6.0], [0.75, 1.0, 2.25, 3.0, 7.0, 8.0]])
    assert materials == ["carbonaceous"] * 2 + ["amorphous_carbon"] * 2 + ["silicate"] * 2

    # 0.005 micron grains: graphite rises about fivefold from 1500 to 2175 A, amorphous carbon (whose broad, weak
    # feature lies near 2700 A) only by a few per cent
    wavelengths = np.array([1500.0, 2175.0])
    kappa_ext, _ = grain_opacities(
        radii_micron=np.array([0.005, 0.005]),
        materials=["carbonaceous", "amorphous_carbon"],
        grain_density=2.4,
        wavelengths_angstrom=wavelengths,
    )
    graphite_rise, amorphous_rise = kappa_ext[:, 1] / kappa_ext[:, 0]
    assert graphite_rise > 3.0, "test_grain_bin_materials failed: no 2175 Angstrom bump from graphite."
    assert amorphous_rise < 1.5, "test_grain_bin_materials failed: 2175 Angstrom bump from amorphous carbon."


def test_star_transmission() -> None:
    """
    Checks the transmitted and absorbed fractions of starlight through a dust screen.

    AI-generated: claude-opus-5-5
    """
    columns = np.array([2.0, 0.5])
    opacities_ext = np.array([[0.1, 1.0], [0.4, 2.0]])  # two columns, two wavelengths
    opacities_abs = 0.5 * opacities_ext  # albedo of one half
    transmission = np.empty(2)
    absorbed_fraction = np.empty(2)

    _compute_star_transmission(
        columns=columns,
        opacities_ext=opacities_ext,
        opacities_abs=opacities_abs,
        cloud_log_transmission=np.zeros(0),
        cloud_interp_idx=np.zeros(2, dtype=np.int64),
        cloud_interp_weight=np.zeros(2),
        out_transmission=transmission,
        out_absorbed_fraction=absorbed_fraction,
    )

    tau = np.array([2.0 * 0.1 + 0.5 * 0.4, 2.0 * 1.0 + 0.5 * 2.0])
    np.testing.assert_allclose(transmission, np.exp(-tau), rtol=1e-12)
    np.testing.assert_allclose(absorbed_fraction, 0.5 * (1.0 - np.exp(-tau)), rtol=1e-12)


def test_galaxy_extinction_curves() -> None:
    """
    Checks that a galaxy's dust opacity is its bins' opacities weighted by its dust mass in each bin.

    AI-generated: claude-opus-5-5
    """
    kappa_ext = np.array([[1.0, 2.0, 3.0], [10.0, 20.0, 30.0]])  # two bins, three wavelengths
    kappa_abs = 0.5 * kappa_ext

    # galaxy 0: two gas particles, all dust in bin 0; galaxy 1: one particle, 1:3 in bins 0 and 1; galaxy 2: no dust
    grain_masses = np.array([[1.0, 0.0], [2.0, 0.0], [1.0, 3.0], [0.0, 0.0]])
    offsets = np.array([0, 2, 3, 4])

    galaxy_kappa_ext, galaxy_kappa_abs, galaxy_grain_masses = galaxy_extinction_curves(
        grain_masses=grain_masses, offsets=offsets, kappa_ext=kappa_ext, kappa_abs=kappa_abs
    )

    np.testing.assert_allclose(galaxy_grain_masses, [[3.0, 0.0], [1.0, 3.0], [0.0, 0.0]])
    np.testing.assert_allclose(galaxy_kappa_ext[0], kappa_ext[0])
    np.testing.assert_allclose(galaxy_kappa_ext[1], 0.25 * kappa_ext[0] + 0.75 * kappa_ext[1])
    np.testing.assert_allclose(galaxy_kappa_abs[1], 0.5 * galaxy_kappa_ext[1])
    assert np.all(np.isnan(galaxy_kappa_ext[2])), (
        "test_galaxy_extinction_curves failed: a dustless galaxy should be NaN."
    )


def test_bundled_photometry_table() -> None:
    """
    Without a photometry_table_path, photometry uses the Chabrier table shipped with Octavius, read as float64.
    """
    from pathlib import Path

    from octavius.data_management.conventions import OctaviusConfig
    from octavius.photometry.photometry_tables import DEFAULT_PHOTOMETRY_TABLE, read_photometry_table

    config_path = Path(__file__).parent.parent / "octavius" / "config.yaml"
    config = OctaviusConfig.from_yaml(config_path=config_path, cores_per_rank=1, photometry_table_path=None)
    assert config.photometry_table_path == DEFAULT_PHOTOMETRY_TABLE
    assert DEFAULT_PHOTOMETRY_TABLE.exists()

    table = read_photometry_table(DEFAULT_PHOTOMETRY_TABLE)
    assert table.spectra.dtype == np.float64
    assert table.spectra.shape == (len(table.metallicities), len(table.ages), len(table.wavelengths))
    assert {"sdss_r", "v", "galex_fuv", "2mass_ks"} <= set(table.filters)


def test_grain_bin_columns_only_with_grain_bins() -> None:
    """
    The grain-size bin columns are optional photometry columns only when extinction_law is GRAIN_BINS.

    AI-generated: claude-opus-5-5
    """
    from dataclasses import replace
    from pathlib import Path

    from octavius.data_management.conventions import OctaviusConfig
    from octavius.data_management.pipeline_management import load_internals, stage_optional_columns
    from octavius.run_octavius import INTERNALS_PATH

    config_path = Path(__file__).parent.parent / "octavius" / "config.yaml"
    config = OctaviusConfig.from_yaml(config_path=config_path, cores_per_rank=1, photometry_table_path=None)
    internals = load_internals(internals_filepath=INTERNALS_PATH, config=config)
    photometry = internals.stages["photometry"]
    grain_columns = {"dust_masses_carbonaceous", "dust_masses_silicate", "dust_aromatic_fraction"}

    assert not grain_columns & stage_optional_columns(photometry, config)["gas"]
    grain_config = replace(config, extinction_law="GRAIN_BINS")
    assert grain_columns <= stage_optional_columns(photometry, grain_config)["gas"]


def test_two_phase_cloud_limits() -> None:
    """
    Checks the two-phase dust against its limits: optically thin clouds give the uniform optical depth (the warm and
    cloud parts add to kappa Sigma_p per mean chord, whatever f_c), and thick clouds remove only the light they cover.

    AI-generated: claude-opus-5-5
    """
    grain_masses = np.array([[1.0, 2.0], [3.0, 0.5]])  # two particles, two bins
    cold_fraction = np.array([0.8, 0.3])
    covering = np.array([0.2, 0.5])
    radius = np.array([0.4, 1.3])
    opacities = np.array([[1.0, 4.0], [2.0, 0.5]]) * 1e-9  # thin: tau << 1
    area = np.pi * radius**2
    sigma_p = grain_masses / area[:, None]  # mean dust column of each particle, per bin

    warm, cloud_columns = two_phase_cloud_terms(
        grain_masses, cold_fraction, covering, radius, opacities, 0.5 * opacities
    )
    tau_uniform = sigma_p @ opacities
    tau_warm = (warm / area[:, None]) @ opacities
    tau_clouds = -cloud_columns[:, :2] / area[:, None]
    np.testing.assert_allclose(tau_warm + tau_clouds, tau_uniform, rtol=1e-5)
    np.testing.assert_allclose(cloud_columns[:, 2:], 0.5 * cloud_columns[:, :2], rtol=1e-6)  # albedo one half

    # thick clouds: log T per chord is log(1 - C), at every wavelength
    _, cloud_columns = two_phase_cloud_terms(grain_masses, cold_fraction, covering, radius, opacities * 1e12, opacities)
    np.testing.assert_allclose(cloud_columns[:, :2] / area[:, None], np.log(1.0 - covering)[:, None] * np.ones(2))


def test_two_phase_columns() -> None:
    """
    Checks that the two-phase columns are the uniform columns, and that the cloud term is the kernel-weighted sum of
    the particles' cloud columns (only of the particles with clouds).

    AI-generated: claude-opus-5-5
    """
    kernel_table = build_interpolation_table(n_bins=1000, kernel_type=0)
    neighbour_offsets = np.array([(dx, dy) for dx in range(-1, 2) for dy in range(-1, 2)], dtype=np.int64)
    geometry = dict(
        smoothing_lengths=np.array([10.0, 8.0, 9.0]),
        neighbour_offsets=neighbour_offsets,
        gal_centre=np.array([500.0, 500.0, 500.0]),
        kernel_table=kernel_table,
        los_axis=2,
        boxsize=1000.0,
    )
    star_pos = np.array([[500.0, 500.0, 500.0], [503.0, 501.0, 500.0]])
    gas_pos = np.array([[500.0, 500.0, 495.0], [502.0, 499.0, 490.0], [501.0, 500.0, 480.0]])
    masses = np.array([[1.0, 0.5], [2.0, 1.0], [0.3, 0.2]])
    cloud_index = np.array([1, -1, 0], dtype=np.int64)  # particle 1 has no clouds
    cloud_columns = np.array([[-0.2, -0.4, -0.1], [-1.0, -3.0, -0.5]], dtype=np.float32)

    columns, clouds = compute_two_phase_columns(
        star_pos=star_pos.copy(),
        gas_pos=gas_pos.copy(),
        gas_column_masses=masses,
        gas_cloud_index=cloud_index,
        cloud_columns=cloud_columns,
        **geometry,
    )
    uniform = compute_column_densities(
        star_pos=star_pos.copy(), gas_pos=gas_pos.copy(), gas_column_masses=masses, **geometry
    )
    np.testing.assert_allclose(columns, uniform, rtol=1e-12)

    # the cloud term as a column of the cloud columns themselves (zero for particle 1)
    as_masses = np.zeros((3, 3))
    as_masses[0] = cloud_columns[1]
    as_masses[2] = cloud_columns[0]
    expected = compute_column_densities(
        star_pos=star_pos.copy(), gas_pos=gas_pos.copy(), gas_column_masses=as_masses, **geometry
    )
    np.testing.assert_allclose(clouds, expected, rtol=1e-6)


def test_star_transmission_clouds() -> None:
    """
    Checks the cloud term in the transmission: interpolated in wavelength and added to the warm optical depth.

    AI-generated: claude-opus-5-5
    """
    columns = np.array([1.0])
    opacities_ext = np.array([[0.2, 0.4, 0.6]])  # one column, three wavelengths
    opacities_abs = 0.5 * opacities_ext
    clouds = np.array([-1.0, -3.0, -0.25, -0.75])  # two cloud wavelengths: extinction, then absorption
    interp_idx = np.array([0, 0, 0], dtype=np.int64)
    interp_weight = np.array([0.0, 0.5, 1.0])
    transmission = np.empty(3)
    absorbed = np.empty(3)

    _compute_star_transmission(
        columns=columns,
        opacities_ext=opacities_ext,
        opacities_abs=opacities_abs,
        cloud_log_transmission=clouds,
        cloud_interp_idx=interp_idx,
        cloud_interp_weight=interp_weight,
        out_transmission=transmission,
        out_absorbed_fraction=absorbed,
    )

    tau_ext = opacities_ext[0] + np.array([1.0, 2.0, 3.0])
    tau_abs = opacities_abs[0] + np.array([0.25, 0.5, 0.75])
    np.testing.assert_allclose(transmission, np.exp(-tau_ext), rtol=1e-12)
    np.testing.assert_allclose(absorbed, (1.0 - np.exp(-tau_ext)) * tau_abs / tau_ext, rtol=1e-12)

    # clouds alone, with no warm dust in front of the star
    _compute_star_transmission(
        columns=np.zeros(1),
        opacities_ext=opacities_ext,
        opacities_abs=opacities_abs,
        cloud_log_transmission=clouds,
        cloud_interp_idx=interp_idx,
        cloud_interp_weight=interp_weight,
        out_transmission=transmission,
        out_absorbed_fraction=absorbed,
    )
    np.testing.assert_allclose(transmission, np.exp(-np.array([1.0, 2.0, 3.0])), rtol=1e-12)


def test_remove_wind_dust() -> None:
    """
    Checks that only the wind particles lose their dust, in every grain-size bin, and that the input is unchanged.

    AI-generated: claude-opus-5-5
    """
    grain_masses = np.array([[1.0, 2.0], [3.0, 4.0], [5.0, 6.0]])
    is_wind = np.array([False, True, False])

    without_winds = remove_wind_dust(dust=grain_masses, is_wind=is_wind)

    np.testing.assert_array_equal(without_winds, [[1.0, 2.0], [0.0, 0.0], [5.0, 6.0]])
    np.testing.assert_array_equal(grain_masses[1], [3.0, 4.0])


def test_grain_bins_on_mock_catalogue(mock_catalogue: h5py.File, reordered_snapshot: Path) -> None:
    """
    Runs the GRAIN_BINS photometry stage of the mock SWIFT-KIARA catalogue with uniform dust, two-phase dust and
    without the wind dust, and its extinction curves. The mock galaxies hold no gas (it is far below the dense-gas
    threshold), so this checks that every option runs through the stage, and that galaxies without dust come out
    unattenuated, with NaN extinction curves; test_prepare_grain_bins_and_two_phase checks the dust itself.

    AI-generated: claude-opus-5-5
    """
    cat = load_catalogue(Path(mock_catalogue.filename))
    analyser = build_analyser(catalogue=cat, snapshot_path=reordered_snapshot)
    sim = analyser._reader.simulation_attributes
    if sim.dust_grain_radii is None:  # only the KIARA snapshot has grain bins
        cat.close()
        return

    galaxies = np.arange(len(cat.galaxies))
    for options in [
        {"dust_phases": "UNIFORM", "wind_extinction": True},
        {"dust_phases": "TWO_PHASE", "wind_extinction": True},
        {"dust_phases": "UNIFORM", "wind_extinction": False},
    ]:
        analyser.update_config(extinction_law="GRAIN_BINS", **options)
        result = analyser.compute_photometry(group_indices=galaxies)
        assert np.all(np.isfinite(result.columns["mag_abs_v"]))
        assert np.all(result.columns["mag_abs_v"] >= result.columns["mag_abs_nodust_v"] - 1e-6)

    wavelengths = np.array([1500.0, 2175.0, 4400.0, 5500.0])
    result = analyser.compute_extinction_curves(group_indices=galaxies, wavelengths=wavelengths)
    n_bins = len(sim.dust_grain_radii)
    assert result.columns["extinction_curve"].shape == (len(galaxies), len(wavelengths))
    assert (
        list(result.columns["grain_materials"])
        == ["carbonaceous"] * n_bins + ["amorphous_carbon"] * n_bins + ["silicate"] * n_bins
    )  # the snapshot tracks the aromatic share
    np.testing.assert_array_equal(result.columns["grain_radii"], np.tile(sim.dust_grain_radii, 3))
    no_dust = result.columns["grain_masses"].sum(axis=1) == 0.0
    assert np.all(np.isnan(result.columns["extinction_curve"][no_dust]))

    cat.close()


def test_prepare_grain_bins_and_two_phase(tmp_path: Path) -> None:
    """
    From the gas of a mock KIARA snapshot: the grain bins split each particle's carbon dust into graphite (its
    aromatic share) and amorphous carbon, followed by the silicate; the two-phase dust keeps all the dust of particles
    outside the subgrid ISM in the uniform phase and moves part of the rest into clouds.

    AI-generated: claude-opus-5-5
    """
    snapshot_path = tmp_path / "snapshot.hdf5"
    generate_swift_snapshot(path=snapshot_path, model="KIARA")
    reader = make_reader(snapshot_path=snapshot_path, sim_type="SWIFT-KIARA")
    sim = reader.simulation_attributes
    n_bins = len(sim.dust_grain_radii)

    gas = ParticleStore(ptype="gas", n_particles=reader.particle_counts["gas"], is_baryonic=True)
    for column in [
        "mass",
        "rho",
        "dust_masses_carbonaceous",
        "dust_masses_silicate",
        "dust_aromatic_fraction",
        "subgrid_cold_fraction",
        "subgrid_density",
    ]:
        gas[column] = read_all(reader=reader, ptype="gas", dataset=column)

    wavelengths = np.geomspace(1000.0, 20000.0, 50)
    constants = OctaviusConstants()
    grain_masses, opacities_ext, opacities_abs, materials = _prepare_grain_bins(
        gas=gas, sim=sim, wavelengths=wavelengths, constants=constants
    )

    assert list(materials) == ["carbonaceous"] * n_bins + ["amorphous_carbon"] * n_bins + ["silicate"] * n_bins
    carbon, aromatic = gas["dust_masses_carbonaceous"], gas["dust_aromatic_fraction"][:, None]
    np.testing.assert_allclose(grain_masses[:, :n_bins], aromatic * carbon, rtol=1e-5)
    np.testing.assert_allclose(grain_masses[:, n_bins : 2 * n_bins], (1.0 - aromatic) * carbon, rtol=1e-5)
    np.testing.assert_allclose(grain_masses[:, 2 * n_bins :], gas["dust_masses_silicate"], rtol=1e-6)
    assert opacities_ext.shape == opacities_abs.shape == (3 * n_bins, len(wavelengths))
    assert np.all(opacities_ext >= opacities_abs) and np.all(opacities_abs > 0.0)

    warm, cloud_index, cloud_columns, interp_idx, interp_weight = _prepare_two_phase(
        gas=gas,
        sim=sim,
        grain_masses=grain_masses,
        grain_materials=materials,
        wavelengths=wavelengths,
        constants=constants,
        clouds_per_particle=1.0,
        n_cloud_wavelengths=16,
    )

    outside = gas["subgrid_cold_fraction"] == 0.0  # half the mock gas is outside the subgrid ISM
    assert outside.any() and (~outside).any()
    assert np.all(cloud_index[outside] == -1)
    np.testing.assert_array_equal(np.sort(cloud_index[~outside]), np.arange((~outside).sum()))
    np.testing.assert_array_equal(warm[outside], grain_masses[outside])
    assert np.all(warm[~outside].sum(axis=1) < grain_masses[~outside].sum(axis=1))
    assert cloud_columns.shape == ((~outside).sum(), 2 * 16) and np.all(np.isfinite(cloud_columns))
    assert np.all((interp_idx >= 0) & (interp_idx <= 14)) and np.all((interp_weight >= 0.0) & (interp_weight <= 1.0))


def test_write_amorphous_carbon_table(tmp_path: Path) -> None:
    """
    Adds amorphous carbon to a grain optics table from optical constants in optool's .lnk format: on the table's radii
    up to the largest one asked for and on its wavelengths within those of the constants, with the Mie efficiencies of
    each (radius, wavelength) pair. A second call replaces the group.

    AI-generated: claude-opus-5-5
    """
    lnk_path = tmp_path / "carbon.lnk"
    lnk_path.write_text("# test constants\n3 1.8\n2.0 2.0 0.6\n0.1 1.5 0.5\n0.5 1.8 0.6\n")  # unsorted on purpose

    table_path = tmp_path / "optics.hdf5"
    with h5py.File(table_path, "w") as f:
        f.create_dataset("graphite/radii_micron", data=[0.01, 0.1, 1.0, 5.0])
        f.create_dataset("graphite/wavelengths_micron", data=[0.05, 0.2, 1.0, 3.0])

    for _ in range(2):
        write_amorphous_carbon_table(lnk_path=lnk_path, table_path=table_path, max_radius_micron=1.0)

    with h5py.File(table_path, "r") as f:
        group = f["amorphous_carbon"]
        np.testing.assert_array_equal(group["radii_micron"][:], [0.01, 0.1, 1.0])
        np.testing.assert_array_equal(group["wavelengths_micron"][:], [0.2, 1.0])
        q_abs, q_sca = group["q_abs"][:], group["q_sca"][:]

    # at 1 micron the constants are interpolated in log wavelength between 0.5 and 2 micron (halfway): n = 1.9, k = 0.6
    q_ext, q_sca_expected = mie_efficiencies(complex(1.9, 0.6), 2.0 * np.pi * 0.1 / 1.0)
    np.testing.assert_allclose(q_sca[1, 1], q_sca_expected, rtol=1e-5)  # stored float32
    np.testing.assert_allclose(q_abs[1, 1], q_ext - q_sca_expected, rtol=1e-5)
