"""

Extinction curves for KIARA.

"""

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from .analyser import OctaviusAnalyser

# other packages
import h5py
import numpy as np

# internal imports
from .._core.datasets import INDEX
from ..photometry.grain_optics import galaxy_extinction_curves, grain_bin_materials, grain_opacities
from .particle_data import read_particle_data
from .stages import StageResult


def compute_extinction_curves(
    analyser: OctaviusAnalyser, group_indices: list[int] | np.ndarray, wavelengths: np.ndarray | None = None
) -> StageResult:
    """
    Computes the extinction curve of the dust in each galaxy from the snapshot's grain-size bins: the opacity of
    the galaxy's grain mixture, weighting each bin by the galaxy's dust mass in it. This is the dust's extinction
    law, independent of where the dust lies relative to the stars. Only available with ``extinction_law:
    GRAIN_BINS``.

    Parameters
    ----------
    group_indices: list[int]
        The indices into the Octavius catalogue of the galaxies to run on.
    wavelengths: np.ndarray, optional
        Rest-frame wavelengths in Angstrom. Defaults to those of the photometry table, as for the spectra.

    Returns
    -------
    result: StageResult
        Columns, aligned to group_indices (NaN for galaxies without dust in the bins):

        - ``extinction_curve``: (n_galaxies, n_wavelengths) A_lambda / A_V, normalised at 5500 Angstrom
        - ``kappa_ext``, ``kappa_abs``: (n_galaxies, n_wavelengths) extinction and absorption per gram of dust,
            in cm^2/g
        - ``R_V``: (n_galaxies) A_V / (A_B - A_V), with A_B at 4400 Angstrom
        - ``grain_masses``: (n_galaxies, n_bins) dust mass per bin in Msun: carbonaceous bins (graphite; then
            amorphous carbon when the snapshot tracks the aromatic share of the carbon dust), then silicate
        - ``grain_radii``: (n_bins) radius of each bin in micron
        - ``grain_materials``: (n_bins) material of each bin: 'carbonaceous', 'amorphous_carbon' or 'silicate'
        - ``aromatic_fraction``: (n_galaxies) aromatic (graphite) share of the carbon dust, 1 if not tracked
        - ``wavelengths``: (n_wavelengths) in Angstrom

    AI-generated: claude-opus-5-5
    """
    if analyser._config.extinction_law != "GRAIN_BINS":
        raise ValueError(
            "Extinction curves are computed from the snapshot's grain-size bins: set extinction_law to GRAIN_BINS "
            "(e.g. analyser.update_config(extinction_law='GRAIN_BINS'))."
        )

    sim = analyser._reader.simulation_attributes
    if sim.dust_grain_radii is None or sim.dust_grain_density is None:
        raise ValueError("This snapshot has no dust grain-size bins.")

    group_indices = np.asarray(group_indices, dtype=INDEX)

    if wavelengths is None:
        with h5py.File(analyser._config.photometry_table_path, "r") as table:
            wavelengths = table["ssp/wavelengths"][:]
    wavelengths = np.asarray(wavelengths, dtype=np.float64)

    carbon_masses, offsets = read_particle_data(analyser, "dust_masses_carbonaceous", "gas", group_indices)
    silicate_masses, _ = read_particle_data(analyser, "dust_masses_silicate", "gas", group_indices)
    aromatic_fraction = None
    if analyser._reader.has_dataset("gas", "dust_aromatic_fraction"):
        aromatic_fraction, _ = read_particle_data(analyser, "dust_aromatic_fraction", "gas", group_indices)

    grain_masses, materials = grain_bin_materials(
        carbon_masses=carbon_masses.astype(np.float64),
        silicate_masses=silicate_masses.astype(np.float64),
        aromatic_fraction=aromatic_fraction,
    )

    # opacities at the requested wavelengths, plus B (4400 A) and V (5500 A) for the normalisation and R_V
    radii = sim.dust_grain_radii
    n_radii = len(radii)
    bin_radii = np.tile(radii, len(materials) // n_radii)
    kappa_ext, kappa_abs = grain_opacities(
        radii_micron=bin_radii,
        materials=materials,
        grain_density=sim.dust_grain_density,
        wavelengths_angstrom=np.concatenate((wavelengths, [4400.0, 5500.0])),
    )
    galaxy_kappa_ext, galaxy_kappa_abs, galaxy_grain_masses = galaxy_extinction_curves(
        grain_masses=grain_masses, offsets=offsets, kappa_ext=kappa_ext, kappa_abs=kappa_abs
    )

    kappa_b = galaxy_kappa_ext[:, -2]
    kappa_v = galaxy_kappa_ext[:, -1]

    # aromatic share of each galaxy's carbon dust (1 when the snapshot does not track it)
    is_carbon = np.array([material != "silicate" for material in materials])
    carbon = galaxy_grain_masses[:, is_carbon].sum(axis=1)
    aromatic = galaxy_grain_masses[:, np.array(materials) == "carbonaceous"].sum(axis=1)
    with np.errstate(invalid="ignore", divide="ignore"):
        aromatic_fraction = np.where(carbon > 0.0, aromatic / carbon, np.nan)

    columns = {
        "extinction_curve": galaxy_kappa_ext[:, :-2] / kappa_v[:, None],
        "kappa_ext": galaxy_kappa_ext[:, :-2],
        "kappa_abs": galaxy_kappa_abs[:, :-2],
        "R_V": kappa_v / (kappa_b - kappa_v),
        "grain_masses": galaxy_grain_masses,
        "grain_radii": bin_radii,
        "grain_materials": np.array(materials),
        "aromatic_fraction": aromatic_fraction,
        "wavelengths": wavelengths,
    }

    return StageResult(group_type="galaxies", group_indices=group_indices, columns=columns)
