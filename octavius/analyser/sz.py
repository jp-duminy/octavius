"""

Sunyaev-Zel'dovich gas reader.

"""

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from .analyser import OctaviusAnalyser
    from ..xray import XrayGas

# other packages
import numpy as np

# internal imports
from ..sz import OPTIONAL_SZ_GAS_COLUMNS, SZ_GAS_COLUMNS
from .halo_gas import read_halo_gas


def read_sz_gas(analyser: OctaviusAnalyser, halo_index: int, radius_factor: float, region: str) -> XrayGas:
    """
    SZ and XR share this same logic. This just calls the `read_halo_gas` function for the SZ columns.
    """
    reader = analyser._reader

    # check the reader's maps first, since has_dataset warns about quantities the reader doesn't define at all
    optional = [
        name
        for name in OPTIONAL_SZ_GAS_COLUMNS
        if (name in reader.dataset_map or ("gas", name) in reader.derived_columns)
        and reader.has_dataset(ptype="gas", dataset=name)
    ]

    gas = read_halo_gas(
        analyser,
        halo_index=halo_index,
        radius_factor=radius_factor,
        region=region,
        gas_columns=SZ_GAS_COLUMNS + optional,
        read_other_matter=False,
        purpose="SZ maps",
    )
    if not np.isfinite(gas.r500) or gas.r500 <= 0:
        raise ValueError(f"Halo {halo_index} has no r500c, which sets the size of its SZ maps.")

    return gas
