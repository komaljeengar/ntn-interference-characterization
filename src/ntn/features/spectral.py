"""Spectral-shape features from the two-sided Welch PSD (128 bins, 39 kHz resolution)."""

from __future__ import annotations

import numpy as np

from ntn.features.preprocess import NTN_HALF_BW_HZ

N_BANDS = 32
SCALAR_NAMES = (
    "spec_entropy",
    "spec_centroid_mhz",
    "spec_spread_mhz",
    "spec_flatness",
    "spec_shape_kurt",
    "occ_bw99_mhz",
    "psd_peak_to_median_db",
    "psd_n_peaks",
    "ntn_band_ratio_db",
    "guard_band_frac",
)
NAMES = SCALAR_NAMES + tuple(f"logpsd_band{k:02d}" for k in range(N_BANDS))


def spectral_features(f: np.ndarray, psd: np.ndarray, guard_hz: float = 2.0e6) -> np.ndarray:
    """Spectral features, shape (N, 10 + 32).

    With p_k = PSD_k / sum PSD (a distribution over frequency):
    * entropy H = -sum p log p / log K (1 for a flat spectrum),
    * centroid c = sum f p, spread s = sqrt(sum (f - c)^2 p),
    * flatness = geometric mean / arithmetic mean of the PSD,
    * shape kurtosis = sum (f - c)^4 p / s^4,
    * 99 % occupied bandwidth: span between the 0.5 % and 99.5 % points of the cumulative power,
    * peak-to-median ratio (dB) and the number of local PSD maxima more than 10 dB above the median,
    * NTN band ratio: power in |f| <= Rs(1+beta)/2 over the power outside it (dB),
    * guard-band fraction: power share in |f| > 2 MHz (noise-only for every class),
    * 32 equal-width bands of log10 power share (the coarse spectrum shape).
    """
    n, k = psd.shape
    p = psd / psd.sum(axis=1, keepdims=True)
    f_mhz = f / 1e6
    entropy = -np.sum(p * np.log(p + 1e-300), axis=1) / np.log(k)
    centroid = p @ f_mhz
    spread = np.sqrt(np.sum(p * (f_mhz[None, :] - centroid[:, None]) ** 2, axis=1))
    flatness = np.exp(np.mean(np.log(psd + 1e-300), axis=1)) / psd.mean(axis=1)
    shape_kurt = np.sum(p * (f_mhz[None, :] - centroid[:, None]) ** 4, axis=1) / spread**4

    cdf = np.cumsum(p, axis=1)
    lo = f_mhz[np.argmax(cdf >= 0.005, axis=1)]
    hi = f_mhz[np.argmax(cdf >= 0.995, axis=1)]

    db = 10 * np.log10(psd + 1e-300)
    med = np.median(db, axis=1, keepdims=True)
    peak_to_median = db.max(axis=1) - med[:, 0]
    is_peak = (db[:, 1:-1] > db[:, :-2]) & (db[:, 1:-1] >= db[:, 2:]) & (db[:, 1:-1] > med + 10)
    n_peaks = is_peak.sum(axis=1)

    in_band = np.abs(f) <= NTN_HALF_BW_HZ
    ratio = 10 * np.log10(p[:, in_band].sum(axis=1) / np.maximum(p[:, ~in_band].sum(axis=1), 1e-12))
    guard = p[:, np.abs(f) > guard_hz].sum(axis=1)

    bands = np.log10(p.reshape(n, N_BANDS, k // N_BANDS).sum(axis=2) + 1e-12)
    scalars = np.column_stack(
        [
            entropy,
            centroid,
            spread,
            flatness,
            shape_kurt,
            hi - lo,
            peak_to_median,
            n_peaks,
            ratio,
            guard,
        ]
    )
    return np.hstack([scalars, bands])
