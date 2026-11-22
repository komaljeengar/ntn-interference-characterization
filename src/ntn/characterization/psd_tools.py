"""PSD and spectrogram helpers for the characterization stage (raw received frame, no
normalisation, so estimated powers are absolute)."""

from __future__ import annotations

import numpy as np
from scipy import signal

WELCH_NPERSEG = 128
SPEC_NPERSEG = 64
SPEC_NOVERLAP = 48


def welch_psd(
    x: np.ndarray, fs: float, nperseg: int = WELCH_NPERSEG
) -> tuple[np.ndarray, np.ndarray]:
    """Two-sided Welch PSD (Hann, 50 % overlap, no detrending), ascending frequency.

    With ``scaling="density"``, sum_k P_k df equals the mean power of a white input, so
    integrating the PSD over frequency gives power directly.
    """
    f, p = signal.welch(
        x,
        fs=fs,
        window="hann",
        nperseg=nperseg,
        noverlap=nperseg // 2,
        return_onesided=False,
        detrend=False,
        scaling="density",
    )
    return np.fft.fftshift(f), np.fft.fftshift(p)


def spectrogram_psd(x: np.ndarray, fs: float) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Two-sided power spectrogram (64-point Hann, hop 16), density units, ascending frequency."""
    f, t, s = signal.spectrogram(
        x,
        fs=fs,
        window="hann",
        nperseg=SPEC_NPERSEG,
        noverlap=SPEC_NOVERLAP,
        return_onesided=False,
        detrend=False,
        scaling="density",
        mode="psd",
    )
    return np.fft.fftshift(f), t, np.fft.fftshift(s, axes=0)


def welch_effective_segments(n: int, nperseg: int = WELCH_NPERSEG) -> float:
    """Equivalent number of independent averages of a 50 %-overlap Hann Welch estimate.

    K segments overlapping by 50 % with a Hann window give a variance reduction of about
    K / (1 + 2 rho^2) with rho = 0.167 the Hann overlap correlation (Welch, 1967).
    """
    k = (n - nperseg) // (nperseg // 2) + 1
    return k / (1 + 2 * 0.167**2)
