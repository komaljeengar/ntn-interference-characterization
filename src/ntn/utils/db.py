"""Decibel and power helpers."""

from __future__ import annotations

import numpy as np
from numpy.typing import ArrayLike


def db10(x: ArrayLike) -> np.ndarray | float:
    """Power ratio to dB, 10 log10(x). Zero maps to -inf without a warning."""
    with np.errstate(divide="ignore"):
        return 10.0 * np.log10(np.asarray(x, dtype=float))


def lin10(x_db: ArrayLike) -> np.ndarray | float:
    """dB to linear power ratio, 10^(x/10)."""
    return 10.0 ** (np.asarray(x_db, dtype=float) / 10.0)


def power(x: ArrayLike) -> float:
    """Mean power of a (complex) sequence, (1/N) sum |x[n]|^2."""
    x = np.asarray(x)
    return float(np.mean(np.abs(x) ** 2))
