"""

HPC-safe arithmetic helper functions (primarily avoiding div-by-zero errors or numerical stability problems).

"""

import numpy as np


def guarded_divide(numerator: np.ndarray, denominator: np.ndarray, fill_value: float = np.nan) -> np.ndarray:
    """
    Performs standard division, but returns `fill_value` where the denominator is zero. For avoiding
    divide-by-zero errors.
    """
    with np.errstate(divide="ignore", invalid="ignore"):
        return np.divide(
            numerator,
            denominator,
            out=np.full_like(numerator, fill_value=fill_value, dtype=np.float64),
            where=denominator != 0,
        )


def guarded_arcsin(values: np.ndarray) -> np.ndarray:
    """
    Wrapper around np.arcsin which replicates the behaviour of np.arctan2 to return 0.0 for NaN/inf propagation.
    """
    with np.errstate(invalid="ignore"):
        return np.arcsin(
            np.clip(values, -1.0, 1.0), out=np.zeros_like(values, dtype=np.float64), where=np.isfinite(values)
        )
