"""Frame preprocessing shared by the classical features and the deep-learning inputs.

1. DC removal:              x <- x - mean(x)
2. Unit-power normalisation: x <- x / sqrt(mean |x|^2), so a classifier cannot use the
   absolute received level (which depends on fading and on the SNR/SIR draw).
3. Hann window before FFT-based features (applied inside the PSD/spectrogram helpers).
"""

from __future__ import annotations

import numpy as np
from scipy import signal

NTN_HALF_BW_HZ = 421_875.0  # Rs (1 + beta) / 2 for Rs = 625 kHz, beta = 0.35


def preprocess(iq: np.ndarray) -> np.ndarray:
    """DC removal and unit-power normalisation of a batch, shape (N, L) or (L,)."""
    x = np.asarray(iq, dtype=np.complex128)
    x = x - x.mean(axis=-1, keepdims=True)
    p = np.mean(np.abs(x) ** 2, axis=-1, keepdims=True)
    return x / np.sqrt(np.maximum(p, 1e-30))


def welch_psd(x: np.ndarray, fs: float, nperseg: int = 128) -> tuple[np.ndarray, np.ndarray]:
    """Two-sided Welch PSD (Hann, 50 % overlap, no detrending), centred with fftshift.

    Returns
    -------
    f : ndarray, shape (nperseg,)
        Frequencies in Hz, ascending.
    p : ndarray, shape (N, nperseg)
        PSD in linear units per Hz.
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
        axis=-1,
    )
    return np.fft.fftshift(f), np.fft.fftshift(p, axes=-1)


def spectrogram(
    x: np.ndarray, fs: float, nperseg: int = 64, noverlap: int = 48
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Two-sided power spectrogram |STFT|^2 (Hann), frequency axis centred.

    Returns f (Hz), t (s) and S with shape (N, nperseg, n_times).
    """
    f, t, s = signal.spectrogram(
        x,
        fs=fs,
        window="hann",
        nperseg=nperseg,
        noverlap=noverlap,
        return_onesided=False,
        detrend=False,
        scaling="density",
        mode="psd",
        axis=-1,
    )
    return np.fft.fftshift(f), t, np.fft.fftshift(s, axes=-2)
