"""Noise-floor estimation from the noise-only guard bands.

All interferers are band-limited to +-2.0 MHz and the NTN signal occupies
|f - f_c| <= 0.42 MHz, so the Welch bins with |f| >= 2.1 MHz contain only receiver noise
(plus the far stop-band leakage of in-band components).

Guard-band estimator: the Welch PSD estimate is unbiased for white noise, E[P_k] = N0, so the
arithmetic mean over the guard bins is an unbiased estimate of N0.

Spectrogram-quantile estimator (alternative): each spectrogram cell of complex Gaussian
noise is exponentially distributed (chi-square with 2 degrees of freedom, scaled), so its
q-quantile is -ln(1 - q) N0. Taking the q = 0.1 quantile of all cells and dividing by
-ln(0.9) = 0.1054 gives an estimate that is robust to the cells occupied by signal or
interference (the "bias correction for the chi-square periodogram").
"""

from __future__ import annotations

import numpy as np

GUARD_HZ = 2.1e6


def noise_floor_guard(f: np.ndarray, psd: np.ndarray, guard_hz: float = GUARD_HZ) -> float:
    """N0 (power per Hz) as the mean Welch PSD over |f| >= ``guard_hz``."""
    return float(np.mean(psd[np.abs(f) >= guard_hz]))


def noise_floor_quantile(spec: np.ndarray, q: float = 0.1) -> float:
    """N0 from the q-quantile of exponentially distributed spectrogram cells: Q_q / -ln(1 - q)."""
    return float(np.quantile(spec, q) / -np.log(1.0 - q))
