from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from .analyser import OctaviusAnalyser

# other packages
import numpy as np

# internal imports
from ..log import get_logger
from ..xray import XrayGas, convert_to_physical, read_columns_within_radius
from .group_selection import select_group

logger = get_logger()


def read_halo_gas(
    analyser: OctaviusAnalyser,
    halo_index: int,
    radius_factor: float,
    region: str,
    gas_columns: list[str],
    read_other_matter: bool,
    purpose: str,
) -> XrayGas:
    """
    Reads gas_columns of the gas around a halo in physical units (see get_xray_gas() for radius_factor and region),
    and the positions and masses of the other particle types in the same region if read_other_matter.

    AI-generated: claude-opus-5-5
    """
    haloes = analyser._collections.get("haloes")
    if haloes is None:
        raise KeyError("'haloes' are not present in the catalogue.")
    if halo_index < 0 or halo_index >= len(haloes):
        raise IndexError(f"Halo index must lie in [0, {len(haloes)}).")

    available = haloes.keys()
    missing = [name for name in ("minpot_pos", "r500c", "m500c") if name not in available]
    if missing:
        raise KeyError(f"The catalogue is missing {missing}; r500c and m500c need 500 in virial_factors.")
    if region not in ("sphere", "halo"):
        raise ValueError(f"region must be 'sphere' or 'halo', not '{region}'.")

    reader = analyser._reader
    simulation = reader.simulation_attributes
    scale_factor = simulation.scale_factor

    # catalogue values in code units (comoving kpc)
    centre = haloes.get_dataset("minpot_pos")[halo_index].astype(np.float64)
    r500 = float(haloes.get_dataset("r500c")[halo_index])
    m500 = float(haloes.get_dataset("m500c")[halo_index])
    region_radius = radius_factor * r500 if region == "sphere" else 0.0

    def read_region(ptype: str, columns: list[str]) -> dict[str, np.ndarray]:
        if region == "sphere":
            data = read_columns_within_radius(reader, ptype, columns, centre, region_radius)
        else:
            data = reader.read_datasets(ptype, columns, select_group(analyser, "haloes", halo_index, [ptype]))
        convert_to_physical(data, reader, centre)
        return data

    columns = read_region("gas", gas_columns)
    logger.info(f"Read {len(columns['pos']):,} gas particles for {purpose} of halo {halo_index}.")

    other_matter: dict[str, dict[str, np.ndarray]] = {}
    if read_other_matter:
        for ptype in reader.available_ptypes:
            if ptype != "gas" and analyser._config.process_ptypes.get(ptype, True):
                other_matter[ptype] = read_region(ptype, ["pos", "mass"])

    return XrayGas(
        columns=columns,
        other_matter=other_matter,
        halo_index=int(halo_index),
        centre=centre * scale_factor,
        r500=r500 * scale_factor,
        m500=m500,
        region_radius=region_radius * scale_factor,
        redshift=simulation.redshift,
        h=simulation.h,
        omega_matter=simulation.omega_matter,
        omega_lambda=simulation.omega_lambda,
    )
