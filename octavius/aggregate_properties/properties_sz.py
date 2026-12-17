"""

Thermal Sunyaev-Zel'dovich properties of haloes: the integrated Compton Y within each spherical overdensity radius
r{factor}c,

    Y_{factor}c = sigma_T / (m_e c^2) * sum over the halo's gas within r{factor}c of N_e k T_e   (physical Mpc^2),

the D_A^2-scaled Y of observations, for spherical apertures. N_e is the particle's number of electrons, from the
snapshot's electron abundance where it has one and for fully ionised hydrogen and helium otherwise, as in the SZ maps
(octavius/sz). The radii are measured from the halo centre of the virial quantities (centre_pos).

"""

# type checking (semantic)
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from ..data_management import SimulationData, OctaviusConfig

# other packages
import numpy as np
from numba import njit, prange

# internal imports
from ..log import get_logger
from ..sz.pymsz.sz_spectra import KB_KEV, KPC, ME_KEV, SIGMA_T
from ..sz.sz_maps import electron_numbers
from .aggregate_computations import compute_radii

logger = get_logger()

MPC_CM = 1.0e3 * KPC


def run_sz_properties(simulation_data: SimulationData, config: OctaviusConfig) -> None:
    """
    Top-level executor for the SZ properties of haloes.

    AI-generated: claude-opus-5-5
    """
    if "haloes" not in simulation_data.groups or "gas" not in simulation_data.particles:
        logger.info("Skipping SZ properties: no haloes or no gas.")
        return

    haloes = simulation_data.groups["haloes"]
    gas = simulation_data.particles["gas"]
    logger.info("Running SZ properties for haloes.")

    gas_offsets, gas_idx = haloes.get_particle_csr(ptype="gas")
    factors = [int(factor) for factor in config.virial_factors]

    y_per_particle = compton_y_per_particle(
        masses=gas["mass"],
        temperatures=gas["temperature"],
        metallicities=gas["metallicity"],
        helium_fractions=gas["helium_fraction"],
        electron_abundances=gas["electron_abundance"] if "electron_abundance" in gas else None,  # absent: ionised
        solar_mass_g=simulation_data.constants.M_SUN_G,
    )
    radii = compute_radii(
        positions=gas["pos"],
        ref_pos=haloes["centre_pos"],
        offsets=gas_offsets,
        idx_sorted=gas_idx,
        n_groups=haloes.n_groups,
        boxsize=simulation_data.simulation.boxsize,
    )
    apertures = np.column_stack([haloes[f"r{factor}c"] for factor in factors])

    integrated_y = sum_within_apertures(
        values=y_per_particle,
        radii=radii,
        apertures=apertures,
        offsets=gas_offsets,
        idx_sorted=gas_idx,
        n_groups=haloes.n_groups,
    )
    haloes.write_batch(results={f"Y{factor}c": integrated_y[:, f] for f, factor in enumerate(factors)})


def compton_y_per_particle(
    masses: np.ndarray,
    temperatures: np.ndarray,
    metallicities: np.ndarray,
    helium_fractions: np.ndarray,
    electron_abundances: np.ndarray | None,
    solar_mass_g: float,
) -> np.ndarray:
    """
    Returns each gas particle's integrated Compton y, sigma_T N_e k T / (m_e c^2), in physical Mpc^2 (masses in Msun,
    temperatures in K).

    AI-generated: claude-opus-5-5
    """
    n_electrons = electron_numbers(
        masses=masses,
        metallicities=metallicities,
        helium_fractions=helium_fractions,
        electron_abundances=electron_abundances,
        solar_mass_g=solar_mass_g,
    )
    return SIGMA_T * n_electrons * (temperatures * KB_KEV / ME_KEV) / MPC_CM**2


@njit(cache=True, parallel=True)
def sum_within_apertures(
    values: np.ndarray,
    radii: np.ndarray,
    apertures: np.ndarray,
    offsets: np.ndarray,
    idx_sorted: np.ndarray,
    n_groups: int,
) -> np.ndarray:
    """
    Sums the particle values within each of a group's aperture radii (n_groups, n_apertures; NaN gives NaN). radii are
    CSR-aligned, as from compute_radii(). Returns an (n_groups, n_apertures) array.

    AI-generated: claude-opus-5-5
    """
    n_apertures = apertures.shape[1]
    result = np.zeros((n_groups, n_apertures))

    for g in prange(n_groups):
        for a in range(n_apertures):
            if not np.isfinite(apertures[g, a]):
                result[g, a] = np.nan
                continue
            total = 0.0
            for idx in range(offsets[g], offsets[g + 1]):
                if radii[idx] <= apertures[g, a]:
                    total += values[idx_sorted[idx]]
            result[g, a] = total

    return result
