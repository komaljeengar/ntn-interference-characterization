"""Amplitude-domain statistics of a preprocessed (zero-mean, unit-power) frame."""

from __future__ import annotations

import numpy as np
from scipy import stats

NAMES = (
    "amp_mean",
    "amp_var",
    "amp_skew",
    "amp_kurt",
    "i_rms",
    "q_rms",
    "i_skew",
    "q_skew",
    "i_kurt",
    "q_kurt",
    "papr_db",
    "crest_factor",
)


def statistical_features(x: np.ndarray) -> np.ndarray:
    """Statistics of |x|, I and Q, shape (N, 12).

    The overall RMS of |x| is 1 by construction (unit-power normalisation), so the
    RMS features are taken per quadrature: I/Q power imbalance survives normalisation.
    PAPR = max|x|^2 / mean|x|^2 (dB); crest factor = max|x| / rms(x).
    Kurtosis uses the Pearson definition (Gaussian = 3).
    """
    a = np.abs(x)
    i, q = x.real, x.imag
    p_mean = np.mean(a**2, axis=1)
    return np.column_stack(
        [
            a.mean(axis=1),
            a.var(axis=1),
            stats.skew(a, axis=1),
            stats.kurtosis(a, axis=1, fisher=False),
            np.sqrt(np.mean(i**2, axis=1)),
            np.sqrt(np.mean(q**2, axis=1)),
            stats.skew(i, axis=1),
            stats.skew(q, axis=1),
            stats.kurtosis(i, axis=1, fisher=False),
            stats.kurtosis(q, axis=1, fisher=False),
            10 * np.log10(np.max(a**2, axis=1) / p_mean),
            np.max(a, axis=1) / np.sqrt(p_mean),
        ]
    )
