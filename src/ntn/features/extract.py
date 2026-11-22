"""Batch feature extraction: one 84-dimensional vector per frame."""

from __future__ import annotations

import numpy as np

from ntn.features import cumulants, spectral, statistical, timefreq
from ntn.features.preprocess import preprocess, spectrogram, welch_psd

FEATURE_NAMES: tuple[str, ...] = (
    statistical.NAMES + cumulants.NAMES + spectral.NAMES + timefreq.NAMES
)
FEATURE_GROUPS: dict[str, str] = {
    **{n: "statistical" for n in statistical.NAMES},
    **{n: "cumulant" for n in cumulants.NAMES},
    **{n: "spectral" for n in spectral.NAMES},
    **{n: "time-frequency" for n in timefreq.NAMES},
}


def extract_features(iq: np.ndarray, fs: float, batch: int = 2000) -> np.ndarray:
    """Features for frames ``iq`` of shape (N, L); returns float32 (N, len(FEATURE_NAMES))."""
    iq = np.atleast_2d(iq)
    out = np.empty((len(iq), len(FEATURE_NAMES)), dtype=np.float32)
    for a in range(0, len(iq), batch):
        x = preprocess(iq[a : a + batch])
        f_w, psd = welch_psd(x, fs)
        f_s, _, s = spectrogram(x, fs)
        out[a : a + batch] = np.hstack(
            [
                statistical.statistical_features(x),
                cumulants.cumulant_features(x),
                spectral.spectral_features(f_w, psd),
                timefreq.timefreq_features(f_s, s),
            ]
        )
    return out
