"""

Configuration file for pytest. Please see https://docs.pytest.org/en/stable/reference/ for more information.

This is for automated CI/CD (did your commit break anything in the analysis?). Please see the validation folder for a more rigorous testing suite (validation_suite.py), which has methods for verifying catalogue correctedness.

"""

# default libraries
from pathlib import Path
from collections.abc import Generator

# testing
import pytest

# other packages
import h5py
import numpy as np

# internal imports
from octavius.run_octavius import analyse_snapshot, generate_config
from octavius.data_management.conventions import OctaviusConfig
from octavius.utils.generate_snapshots import generate_simba_snapshot, generate_swift_snapshot, generate_tng_snapshot
from octavius.analyser.analyser import build_analyser, OctaviusAnalyser
from octavius.utils.loader import load_catalogue, OctaviusCatalogue

CONFIG_PATH = Path(__file__).parent.parent / "octavius" / "config.yaml"
PHOTOMETRY_TABLE_PATH = Path(__file__).parent / "data" / "test_photometry_table.hdf5"
INTERNALS_PATH = Path(__file__).parent.parent / "octavius" / "internals.yaml"

FORMATS = ["SIMBA", "SIMBA-C", "SWIFT-KIARA", "SWIFT-EAGLE", "SWIFT-COLIBRE", "TNG"]


@pytest.fixture(scope="session", params=FORMATS)
def mock_catalogue(
    request: pytest.FixtureRequest, tmp_path_factory: pytest.TempPathFactory
) -> Generator[h5py.File, None, None]:
    """
    Generates the mock catalogue for testing (uses a tiny test snapshot).
    """
    tmp_dir = tmp_path_factory.mktemp("pipeline")
    tmp_snap = tmp_dir / "test_snapshot.hdf5"
    tmp_halo_cat = tmp_dir / "test_halo_catalogue.hdf5"
    sim_type = request.param
    generate_config(output_dir=tmp_dir)  # testing this standalone method
    tmp_config = tmp_dir / "octavius_config.yaml"
    assert tmp_config.exists()

    if sim_type in ("SIMBA", "SIMBA-C"):
        generate_simba_snapshot(path=tmp_snap)
    elif "SWIFT" in sim_type:
        model = sim_type.split(sep="-")[1]  # slightly hacky
        generate_swift_snapshot(path=tmp_snap, model=model)
    elif sim_type == "TNG":
        generate_tng_snapshot(path=tmp_snap, subfind_path=tmp_halo_cat)

    config = OctaviusConfig.from_yaml(  # changed fields here so more code gets tested
        config_path=CONFIG_PATH,
        simulation_type=sim_type,
        snapshot_path=tmp_snap,
        output_dir=tmp_dir,
        cores_per_rank=1,
        halo_id_source="SUBFIND" if sim_type == "TNG" else "SNAPSHOT",
        subhalo_override=True,
        halo_catalogue_path=tmp_halo_cat if sim_type == "TNG" else None,
        photometry_table_path=PHOTOMETRY_TABLE_PATH,
        bands=["v"],  # the test table only has the V filter to reduce filesize
        min_dm_per_halo=0,
        min_stars_per_galaxy=2,  # these parameter choices are just so it runs
        b=1.5,
        distribute_halo_hydrogen=True,
        velocity_factor=5,
        compress_catalogue=False,
    )

    output_path = analyse_snapshot(config=config)
    assert output_path.exists()

    cat = load_catalogue(catalogue_path=output_path)  # check a catalogue object is constructable
    assert isinstance(cat, OctaviusCatalogue)
    reordered_path = tmp_dir / "reordered_snapshot.hdf5"
    build_analyser(catalogue=cat, config=config).reorder_snapshot(reordered_path=reordered_path)
    analyser = build_analyser(catalogue=cat, config=config, snapshot_path=reordered_path)

    result_c = analyser.compute_core_properties(group_type="haloes", group_indices=np.arange(cat.n_haloes))
    np.testing.assert_allclose(result_c["mass_total"], cat.haloes.get_dataset("mass_total"), rtol=1e-6)

    result_c = analyser.compute_core_properties(group_type="haloes", group_indices=[0])
    assert len(result_c.columns) > 0

    result_pt = analyser.compute_ptype_specific_properties(group_type="haloes", group_indices=[0])
    assert len(result_pt.columns) > 0

    result_phot = analyser.compute_photometry(group_indices=[0], keep_spectra=True, orientation="side-on")
    assert len(result_phot.columns) > 0

    result_local = analyser.compute_local_densities(group_indices=[0], radii=[300, 1000, 3000], group_type="galaxies")
    assert len(result_local.columns) > 0

    cat.close()
    assert isinstance(analyser, OctaviusAnalyser)

    catalogue = h5py.File(output_path, "r")
    yield catalogue  # use yield not return, otherwise you'll run into issues with closing the catalogue
    catalogue.close()


# little extra fixture for the analyser: a tmp reordered snapshot
@pytest.fixture(scope="session")
def reordered_snapshot(mock_catalogue: h5py.File) -> Path:
    return Path(mock_catalogue.filename).parent / "reordered_snapshot.hdf5"
