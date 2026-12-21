"""

This module contains the internal code dataset names with their respective units and dtypes. This is
to make our lives easier when it comes to dtype handling and avoiding unit errors.

"""

from dataclasses import dataclass

import astropy.units as u
import numpy as np

from .elements import ELEMENT_SYMBOLS, element_fraction_name


# -- non-configurable dtypes --

ID = np.int64  # next-gen boxes have billions of particles so 64-bit is safest (also AHF halo IDs)
INDEX = np.int64
MEMBERS = np.int32  # NOTE: up this if there are ever haloes with >2bil particles
PTYPE_CODE = np.int8

TOTALS = np.float64  # avoid catastrophic float error buildup


@dataclass(frozen=True, slots=True)
class CodeField:
    """
    Contains information for an internal dataset.

    - unit
    - a_exponent (scale factor)
    - dtype
    """

    unit: u.UnitBase
    a_exponent: int = 0
    dtype: type[np.floating] = np.float64


@dataclass(frozen=True, slots=True)
class DatasetRegistry:
    """
    Contains all the internal datasets represented as `CodeField` objects, making their unit, scale factor dependence, and
    dtype easily accessible. Key internal code fields like you would a dictionary.
    """

    code_fields: dict[str, CodeField]

    def __getitem__(self, name: str) -> CodeField:

        if name not in self.code_fields:
            raise KeyError(f"'{name}' is unknown (check /_core/datasets.py)")

        return self.code_fields[name]


DATASET_REGISTRY = DatasetRegistry(
    {
        "pos": CodeField(unit=u.kpc, a_exponent=1),
        "vel": CodeField(unit=u.km / u.s),
        "potential": CodeField(unit=u.km**2 / u.s**2),
        "mass": CodeField(unit=u.M_sun),
        "mass_HI": CodeField(unit=u.M_sun),
        "mass_H2": CodeField(unit=u.M_sun),
        "dust_mass": CodeField(unit=u.M_sun),
        "dust_masses_carbonaceous": CodeField(unit=u.M_sun, dtype=np.float32),
        "dust_masses_silicate": CodeField(unit=u.M_sun, dtype=np.float32),
        "dust_aromatic_fraction": CodeField(unit=u.dimensionless_unscaled, dtype=np.float32),
        "dust_mass_fractions": CodeField(unit=u.dimensionless_unscaled),
        "subgrid_cold_fraction": CodeField(unit=u.dimensionless_unscaled),
        "subgrid_density": CodeField(unit=u.g / u.cm**3),
        "species_HI": CodeField(unit=u.dimensionless_unscaled),
        "species_H2": CodeField(unit=u.dimensionless_unscaled),
        "HI_abundance": CodeField(unit=u.dimensionless_unscaled),
        "H2_fraction": CodeField(unit=u.dimensionless_unscaled),
        "internal_energy": CodeField(unit=u.cm**2 / u.s**2),
        "temperature": CodeField(unit=u.K),
        "metallicity": CodeField(unit=u.dimensionless_unscaled),
        "age": CodeField(unit=u.Gyr),
        "rho": CodeField(unit=u.g / u.cm**3),
        "helium_fraction": CodeField(unit=u.dimensionless_unscaled),
        "electron_abundance": CodeField(unit=u.dimensionless_unscaled),
        "sfr": CodeField(unit=u.M_sun / u.yr),
        "bhmass": CodeField(unit=u.M_sun),
        "bhmdot": CodeField(unit=u.M_sun / u.yr),
        "smoothing_length": CodeField(unit=u.kpc, a_exponent=1),
        "wind_delay_time": CodeField(unit=u.Gyr),
        **{
            element_fraction_name(symbol): CodeField(unit=u.dimensionless_unscaled)
            for symbol in set(ELEMENT_SYMBOLS.values())
        },
    }
)
