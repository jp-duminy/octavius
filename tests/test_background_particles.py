"""
Tests counting the low-resolution background particles of zoom simulations around haloes with the analyser.

AI-generated: claude-opus-5-5
"""

from pathlib import Path

import h5py
import numpy as np

from octavius import build_analyser, load_catalogue
from octavius.data_management.conventions import OctaviusConfig
from octavius.run_octavius import analyse_snapshot
from octavius.utils.generate_snapshots import generate_swift_snapshot

CONFIG_PATH = Path(__file__).parent.parent / "octavius" / "config.yaml"


def make_catalogue(tmp_path: Path) -> tuple[Path, Path]:
    """
    A mock KIARA snapshot and its catalogue, with only the core properties (which give minpot_pos and r200c).

    AI-generated: claude-opus-5-5
    """
    snapshot_path = tmp_path / "snapshot.hdf5"
    generate_swift_snapshot(path=snapshot_path, model="KIARA")
    config = OctaviusConfig.from_yaml(
        config_path=CONFIG_PATH,
        simulation_type="SWIFT-KIARA",
        snapshot_path=snapshot_path,
        output_dir=tmp_path,
        cores_per_rank=1,
        halo_id_source="SNAPSHOT",
        min_dm_per_halo=0,
        photometry_table_path=None,
        compress_catalogue=False,
        stages={
            "find_galaxies": False,
            "properties_core": True,
            "properties_ptype_specific": False,
            "properties_local_environment": False,
            "photometry": False,
        },
    )
    return snapshot_path, analyse_snapshot(config=config)


def test_count_background_particles(tmp_path: Path) -> None:
    """
    Background particles planted inside and outside one halo's radius are counted correctly; without any background
    particles every halo with the radius has a count of 0, and haloes without it (NaN, as r200c in the mock
    snapshot) get -1.

    AI-generated: claude-opus-5-5
    """
    snapshot_path, catalogue_path = make_catalogue(tmp_path)
    catalogue = load_catalogue(catalogue_path=catalogue_path)
    analyser = build_analyser(catalogue=catalogue)

    centres = catalogue.haloes.get_dataset("centre_pos")
    radius = catalogue.haloes.get_dataset("r200m")  # finite in the mock snapshot, unlike r200c
    r200c = catalogue.haloes.get_dataset("r200c")

    # no PartType2 in the snapshot yet
    has_r200c = np.isfinite(r200c) & (r200c > 0)
    np.testing.assert_array_equal(analyser.count_background_particles(), np.where(has_r200c, 0, -1))
    np.testing.assert_array_equal(analyser.count_background_particles(radius="r200m"), np.zeros(len(radius)))

    # plant 3 background particles inside one halo's r200m and 2 outside it (in code units, comoving kpc)
    halo = 0
    directions = np.array([[1, 0, 0], [0, 1, 0], [0, 0, 1], [-1, 0, 0], [0, -1, 0]], dtype=np.float64)
    distances = radius[halo] * np.array([0.1, 0.5, 0.9, 1.5, 3.0])
    boxsize = analyser._reader.simulation_attributes.boxsize
    planted = np.mod(centres[halo] + directions * distances[:, None], boxsize)
    code_units_per_snapshot_unit = analyser._reader._unit_conversion_factor("pos", "PartType1", "Coordinates")
    analyser._reader.handler.close()

    with h5py.File(snapshot_path, "r+") as f:
        coordinates = f["PartType1/Coordinates"]
        background = f.create_group("PartType2")
        background.create_dataset("Coordinates", data=planted / code_units_per_snapshot_unit)
        for key, value in coordinates.attrs.items():
            background["Coordinates"].attrs[key] = value

    analyser = build_analyser(catalogue=catalogue)

    assert analyser.count_background_particles(halo_indices=halo, radius="r200m") == 3
    np.testing.assert_array_equal(
        analyser.count_background_particles(halo_indices=[halo, halo], radius="r200m"), [3, 3]
    )
    assert analyser.count_background_particles(halo_indices=halo, radius="r200c") == (3 if has_r200c[halo] else -1)
