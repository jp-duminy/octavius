from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from .analyser import OctaviusAnalyser
    from ..xray import XrayGas
    from ..xray.moxha.observations import Observation

# internal imports
from ..xray import readable_xray_columns
from ..xray.xray_observations import build_xray_observation
from .halo_gas import read_halo_gas


def read_xray_gas(analyser: OctaviusAnalyser, halo_index: int, radius_factor: float, region: str) -> XrayGas:
    return read_halo_gas(
        analyser,
        halo_index=halo_index,
        radius_factor=radius_factor,
        region=region,
        gas_columns=readable_xray_columns(reader=analyser._reader),
        read_other_matter=True,
        purpose="X-ray observations",
    )


def observe_halo(
    analyser: OctaviusAnalyser,
    halo_index: int,
    radius_factor: float,
    region: str,
    make_grad_fields: bool,
    observation_kwargs: dict,
) -> Observation:
    snapshot_path = analyser._reader.snapshot_path
    snapshot_digits = "".join(character for character in snapshot_path.stem.split("_")[-1] if character.isdigit())
    observation_kwargs.setdefault("box_path", str(snapshot_path))
    observation_kwargs.setdefault("snap_num", int(snapshot_digits) if snapshot_digits else 0)

    gas = read_xray_gas(analyser, halo_index=halo_index, radius_factor=radius_factor, region=region)
    observation = build_xray_observation(
        gas=gas, make_grad_fields=make_grad_fields, observation_kwargs=observation_kwargs
    )

    # the luminosity bands and frame for the spectral fits, from the config's xray section
    observation.lx_bands = analyser._config.lx_bands
    observation.lx_frame = analyser._config.lx_frame

    return observation
