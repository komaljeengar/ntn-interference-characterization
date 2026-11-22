"""Time-frequency features from the spectrogram (64-point Hann STFT, hop 16)."""

from __future__ import annotations

import numpy as np

N_SUBBANDS = 8
SCALAR_NAMES = (
    "tf_power_cv",
    "tf_power_max_min_db",
    "tf_duty",
    "tf_power_kurt",
    "tf_entropy",
    "tf_peak_freq_std_mhz",
    "tf_sk_max",
    "tf_sk_mean",
)
NAMES = (
    SCALAR_NAMES
    + tuple(f"tf_sub{k}_mean" for k in range(N_SUBBANDS))
    + tuple(f"tf_sub{k}_cv" for k in range(N_SUBBANDS))
)


def timefreq_features(f: np.ndarray, s: np.ndarray) -> np.ndarray:
    """Burstiness, hopping and sub-band dynamics, shape (N, 8 + 16).

    With S[f, t] the spectrogram and P(t) = sum_f S[f, t]:
    * power CV = std(P) / mean(P) (burstiness); max/min short-time power ratio (dB);
    * duty estimate: fraction of times with P(t) above the midpoint (in dB) between its
      10th and 90th percentiles; kurtosis of P(t);
    * spectrogram entropy of S / sum S, normalised by log(number of cells);
    * hopping indicator: std over time of the per-time peak frequency (MHz);
    * spectral kurtosis SK(f) = E_t[S^2] / E_t[S]^2 - 2 (0 for stationary Gaussian noise,
      large for intermittent narrow components), reported as max and mean over f;
    * for 8 equal sub-bands: mean share of total energy and coefficient of variation over time.
    """
    n, nf, nt = s.shape
    pt = s.sum(axis=1)
    pt_db = 10 * np.log10(pt + 1e-300)
    cv = pt.std(axis=1) / pt.mean(axis=1)
    max_min = pt_db.max(axis=1) - pt_db.min(axis=1)
    p10, p90 = np.percentile(pt_db, [10, 90], axis=1)
    duty = np.mean(pt_db > ((p10 + p90) / 2)[:, None], axis=1)
    centred = pt - pt.mean(axis=1, keepdims=True)
    kurt = np.mean(centred**4, axis=1) / np.maximum(np.mean(centred**2, axis=1) ** 2, 1e-300)

    q = s.reshape(n, -1)
    q = q / q.sum(axis=1, keepdims=True)
    entropy = -np.sum(q * np.log(q + 1e-300), axis=1) / np.log(q.shape[1])

    peak_f = f[np.argmax(s, axis=1)] / 1e6
    peak_std = peak_f.std(axis=1)

    sk = np.mean(s**2, axis=2) / np.maximum(np.mean(s, axis=2) ** 2, 1e-300) - 2.0
    sub = s.reshape(n, N_SUBBANDS, nf // N_SUBBANDS, nt).sum(axis=2)
    share = sub / np.maximum(sub.sum(axis=1, keepdims=True), 1e-300)
    sub_mean = share.mean(axis=2)
    sub_cv = sub.std(axis=2) / np.maximum(sub.mean(axis=2), 1e-300)

    scalars = np.column_stack(
        [cv, max_min, duty, kurt, entropy, peak_std, sk.max(axis=1), sk.mean(axis=1)]
    )
    return np.hstack([scalars, sub_mean, sub_cv])
