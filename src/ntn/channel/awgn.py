"""Additive white Gaussian noise, equivalent to MATLAB ``awgn``."""

from __future__ import annotations

import numpy as np

from ntn.utils.db import power


def complex_noise(n: int, noise_power: float, rng: np.random.Generator) -> np.ndarray:
    """Circularly-symmetric complex Gaussian noise with E[|n|^2] = ``noise_power``.

    Each quadrature has variance noise_power / 2.
    """
    return np.sqrt(noise_power / 2.0) * (rng.standard_normal(n) + 1j * rng.standard_normal(n))


def awgn(
    x: np.ndarray,
    snr_db: float,
    measured: bool = True,
    rng: np.random.Generator | None = None,
    signal_power: float = 1.0,
    exact_power: bool = False,
    return_noise: bool = False,
) -> np.ndarray | tuple[np.ndarray, np.ndarray]:
    """Add complex white Gaussian noise at a per-sample (wideband) SNR.

    Parameters
    ----------
    x : ndarray of complex
        Input signal.
    snr_db : float
        Target SNR = P_s / P_n in dB, both powers per sample over the full sample rate.
    measured : bool
        If True, P_s is measured from ``x`` (MATLAB ``'measured'``); otherwise
        ``signal_power`` is assumed (MATLAB default assumes 0 dBW).
    rng : numpy.random.Generator, optional
        Random source.
    signal_power : float
        Assumed signal power when ``measured`` is False.
    exact_power : bool
        Rescale the drawn noise so that its sample power equals P_n exactly
        (removes the chi-square fluctuation of a finite realisation).
    return_noise : bool
        Also return the noise sequence.

    Returns
    -------
    y : ndarray
        ``x + n`` with P_n = P_s / 10^(SNR/10).
    n : ndarray, optional
        The noise that was added.
    """
    rng = rng if rng is not None else np.random.default_rng()
    x = np.asarray(x, dtype=complex)
    p_s = power(x) if measured else float(signal_power)
    p_n = p_s / 10.0 ** (snr_db / 10.0)
    n = complex_noise(len(x), p_n, rng)
    if exact_power:
        n *= np.sqrt(p_n / power(n))
    y = x + n
    return (y, n) if return_noise else y
