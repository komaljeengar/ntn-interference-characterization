"""Estimator A: class-aware spectral estimation of signal, interference and noise power.

Received-PSD model on the Welch grid (bin width df = fs / 128 = 39 kHz):

    P(f) = S T(f - f0) + N0 + I(f),

with T the RRC power-spectrum template normalised so that sum_k T_k df = 1 (S is then the
wideband signal power), N0 the white-noise density and I(f) >= 0 the interference PSD.

Steps:
1. N0 from the guard bands (|f| >= 2.1 MHz), see ``noise_floor``.
2. Coarse carrier offset f0: grid search over +-60 kHz minimising the least-squares misfit
   of S T(f - f0) + N0 to the PSD inside +-0.6 MHz.
3. Co-channel background (all strategies except "peak"): interference detected on both sides just
   outside the NTN band (a wide interferer covering the band) is interpolated linearly across
   the band, i_bg(f). It is rejected if it lies significantly above the measured in-band PSD
   (non-flat interferers such as hopping GFSK, or far side-lobes of a strong source).
4. Start value of S: with an accepted background, least squares over all in-band bins of
   P - N0 - i_bg; otherwise a robust start, because interference only adds power: per-bin
   signal estimates s_k = (P_k - N0) / T_k are biased upwards where interference sits, so the
   25th percentile over the main lobe seeds S.
5. Alternating refinement (3 iterations):
   a. interference mask from the excess P / (S T + N0 + i_bg) with a class-dependent strategy;
   b. S re-fitted by least squares on the in-band bins outside the mask:
      S = sum T (P - N0 - i_bg) / sum T^2;
   c. I(f) = i_bg(f) + mask(f) max(P - S T - N0 - i_bg, 0), I = sum I(f) df.
4. Wideband powers S, I, N = N0 fs and in-band (matched-filter-weighted) powers
       S_ib = sps S,  N_ib = N0 fs,  I_ib = sum_k I_k |H(f_k - f0)|^2 df,
   with |H(f)|^2 = sps RC(f) the RRC matched-filter power response (peak sps), which matches
   the in-band truth definition of Phase 2 (signal on the Es scale, noise and interference
   as mean matched-filter output power).

Masks: the excess threshold is 1 + z sigma_w with sigma_w = 1 / sqrt(K_eff) the relative
standard deviation of the Welch estimate (K_eff about 14 for a 1024-sample frame).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np
from scipy import ndimage

from ntn.characterization.noise_floor import noise_floor_guard
from ntn.characterization.psd_tools import (
    spectrogram_psd,
    welch_effective_segments,
    welch_psd,
)
from ntn.classes import CLASS_KEYS
from ntn.config import SignalConfig
from ntn.signals.rrc import rrc_power_spectrum
from ntn.utils.db import db10

STRATEGY_BY_CLASS = {
    "clean": "none",
    "wifi": "tf",
    "bt": "tf",
    "lte": "band",
    "nb": "peak",
    "wb": "band",
    "mixed": "union",
    "strong": "strong",
}
F0_SEARCH_HZ = 60e3
F0_STEP_HZ = 1e3
FIT_SPAN_HZ = 0.6e6


@dataclass
class EstimatorParams:
    """Detection thresholds (multiples of the Welch relative std) tuned on the validation split."""

    z_band: float = 3.0
    z_peak: float = 3.0
    z_strong: float = 8.0
    tf_factor: float = 5.0  # spectrogram cell threshold (x model), exponential cells
    tf_min_neighbours: int = 3  # flagged cells in the 3x3 neighbourhood (incl. itself)
    tf_min_cells: int = 2  # flagged cells per frequency row for the row to enter the mask
    low_confidence: float = 0.6  # "clean" with lower confidence uses the generic mask
    n_iter: int = 3


@dataclass
class SpectralEstimate:
    """Output of Estimator A (linear powers and dB ratios)."""

    s: float
    i: float
    n: float
    s_ib: float
    i_ib: float
    n_ib: float
    f0_hz: float
    n0: float
    strategy: str
    f: np.ndarray = field(repr=False)
    psd: np.ndarray = field(repr=False)
    model_psd: np.ndarray = field(repr=False)
    mask: np.ndarray = field(repr=False)

    def ratios_db(self) -> dict[str, float]:
        """INR, SIR, SINR, SNR in dB (wideband and in-band); I = 0 gives INR = -inf."""
        return {
            "snr_est_db": float(db10(self.s / self.n)),
            "sir_est_db": float(db10(self.s / self.i)) if self.i > 0 else float("inf"),
            "inr_est_db": float(db10(self.i / self.n)),
            "sinr_est_db": float(db10(self.s / (self.i + self.n))),
            "snr_inband_est_db": float(db10(self.s_ib / self.n_ib)),
            "sir_inband_est_db": (
                float(db10(self.s_ib / self.i_ib)) if self.i_ib > 0 else float("inf")
            ),
            "inr_inband_est_db": float(db10(self.i_ib / self.n_ib)),
            "sinr_inband_est_db": float(db10(self.s_ib / (self.i_ib + self.n_ib))),
        }


def _template(f: np.ndarray, f0: float, sig: SignalConfig) -> tuple[np.ndarray, np.ndarray]:
    """Normalised template T (sum T df = 1) and the peak-1 RC power response at f - f0."""
    rc = rrc_power_spectrum(f - f0, sig.rrc_beta, sig.symbol_rate_hz)
    df = f[1] - f[0]
    return rc / (rc.sum() * df), rc


def _estimate_f0(f, p, n0, sig) -> float:
    """Grid search of f0 minimising sum (P - N0 - S T)^2 over |f| <= 0.6 MHz, S fitted per f0."""
    sel = np.abs(f) <= FIT_SPAN_HZ
    y = (p - n0)[sel]
    best, best_err = 0.0, np.inf
    for f0 in np.arange(-F0_SEARCH_HZ, F0_SEARCH_HZ + 1, F0_STEP_HZ):
        t, _ = _template(f, f0, sig)
        t = t[sel]
        s = max(float(t @ y / (t @ t)), 0.0)
        err = float(np.sum((y - s * t) ** 2))
        if err < best_err:
            best, best_err = f0, err
    return float(best)


def _smoothed_excess_mask(p, model, z, sigma_w, width: int = 5) -> np.ndarray:
    """Excess detection on a 5-bin moving average of P / model: averaging adjacent bins lowers
    the estimator spread (by about sqrt(width / 1.5), allowing for the Hann bin correlation), so
    weak but wide interference is detected."""
    r = ndimage.uniform_filter1d(p / model, width, mode="nearest")
    return r > 1 + z * sigma_w / np.sqrt(width / 1.5)


def _background(f, p, n0, rc, sigma_w, z) -> np.ndarray:
    """Interference PSD inside the NTN band interpolated from detected excess on both sides."""
    out_band = rc == 0
    det = _smoothed_excess_mask(p, np.full_like(p, n0), z, sigma_w) & out_band & (np.abs(f) < 2.0e6)
    idx = np.where(rc > 0)[0]
    lo, hi = idx[0], idx[-1]
    left = [k for k in range(lo - 3, lo) if k >= 0 and det[k]]
    right = [k for k in range(hi + 1, hi + 4) if k < len(p) and det[k]]
    bg = np.zeros_like(p)
    if len(left) >= 2 and len(right) >= 2:
        lv = max(float(np.mean(p[left] - n0)), 0.0)
        rv = max(float(np.mean(p[right] - n0)), 0.0)
        bg[lo : hi + 1] = np.interp(f[lo : hi + 1], [f[lo], f[hi]], [lv, rv])
    return bg


def _runs_filter(mask: np.ndarray, fill_gap: int = 2, min_run: int = 2) -> np.ndarray:
    """Contiguous-band mask: close gaps of up to ``fill_gap`` bins, drop runs < ``min_run`` bins."""
    m = ndimage.binary_closing(mask, structure=np.ones(fill_gap + 1)) | mask
    lab, n = ndimage.label(m)
    for k in range(1, n + 1):
        if np.sum(lab == k) < min_run:
            m[lab == k] = False
    return m


def _peak_mask(p, model, thr) -> np.ndarray:
    """Narrow spectral lines: local maxima above thr x model, widened by +-2 bins (Hann main lobe)."""
    r = p / model
    is_peak = np.zeros_like(r, dtype=bool)
    is_peak[1:-1] = (r[1:-1] > thr) & (p[1:-1] >= p[:-2]) & (p[1:-1] >= p[2:])
    return ndimage.binary_dilation(is_peak, structure=np.ones(5))


def _tf_mask(x, fs, f_welch, s_hat, f0, n0, sig, prm: EstimatorParams) -> np.ndarray:
    """Bursty/hopping components: flag spectrogram cells above tf_factor x model (cells are
    exponential, so P(false alarm) = exp(-tf_factor)), keep cells with enough flagged neighbours,
    then mark every Welch bin covered by a spectrogram row with >= tf_min_cells flagged cells."""
    fs_, _, spec = spectrogram_psd(x, fs)
    t_spec, _ = _template(fs_, f0, sig)
    model = (s_hat * t_spec + n0)[:, None]
    flag = spec > prm.tf_factor * model
    neigh = ndimage.convolve(flag.astype(int), np.ones((3, 3), int), mode="constant")
    flag &= neigh >= prm.tf_min_neighbours
    rows = flag.sum(axis=1) >= prm.tf_min_cells
    half = (fs_[1] - fs_[0]) / 2
    out = np.zeros_like(f_welch, dtype=bool)
    for fr in fs_[rows]:
        out |= np.abs(f_welch - fr) <= half
    return out


def estimate_powers(
    x: np.ndarray,
    sig: SignalConfig,
    class_key: str | None,
    confidence: float = 1.0,
    params: EstimatorParams | None = None,
) -> SpectralEstimate:
    """Estimate S, I and N of a received frame.

    Parameters
    ----------
    x : ndarray of complex
        Raw received frame (not normalised).
    sig : SignalConfig
        Waveform parameters (fs, sps, roll-off, symbol rate).
    class_key : str or None
        Predicted (or true) class key; None selects the class-agnostic generic mask.
    confidence : float
        Classifier confidence; a "clean" decision below ``low_confidence`` is not trusted.
    params : EstimatorParams, optional
        Thresholds.
    """
    prm = params or EstimatorParams()
    fs = sig.fs_hz
    f, p = welch_psd(x, fs)
    df = f[1] - f[0]
    sigma_w = 1.0 / np.sqrt(welch_effective_segments(len(x)))
    n0 = noise_floor_guard(f, p)
    f0 = _estimate_f0(f, p, n0, sig)
    t, rc = _template(f, f0, sig)
    in_band = rc > 0

    if class_key is None:
        strategy = "generic"
    else:
        strategy = STRATEGY_BY_CLASS[class_key]
        if strategy == "none" and confidence < prm.low_confidence:
            strategy = "generic"

    main = rc > 0.5
    s_floor = 1e-6 * float(np.mean(np.abs(x) ** 2))
    bg = np.zeros_like(p)
    if strategy in ("none", "peak"):
        s_hat = float(t[in_band] @ (p - n0)[in_band] / (t[in_band] @ t[in_band]))
    else:
        s_hat = float(np.quantile((p - n0)[main] / t[main], 0.25))
        if strategy in ("band", "strong", "generic", "union", "tf"):
            # Background accepted only if it never sits significantly above the measured PSD
            # (fewer than 30 % of main-lobe bins more than 2 sigma_w below it); a non-flat
            # interferer (hopping GFSK) or far side-lobes fail this test.
            cand = _background(f, p, n0, rc, sigma_w, prm.z_band)
            resid = (p - n0 - cand)[main]
            if cand.any() and np.mean(resid < -2 * sigma_w * p[main]) < 0.3:
                bg = cand
                # Least squares over all in-band bins averages the PSD fluctuation, so a signal
                # well below a covering interferer can still be resolved.
                s_hat = float(t[in_band] @ (p - n0 - bg)[in_band] / (t[in_band] @ t[in_band]))
    s_hat = max(s_hat, s_floor)
    mask = np.zeros_like(p, dtype=bool)
    for _ in range(prm.n_iter):
        model = s_hat * t + n0 + bg
        excess = p / model
        if strategy == "none":
            mask[:] = False
        elif strategy == "generic":
            mask = _smoothed_excess_mask(p, model, prm.z_band, sigma_w) | (
                excess > 1 + prm.z_band * sigma_w
            )
        elif strategy == "band":
            mask = _runs_filter(_smoothed_excess_mask(p, model, prm.z_band, sigma_w))
        elif strategy == "strong":
            mask = _runs_filter(_smoothed_excess_mask(p, model, prm.z_strong, sigma_w))
        elif strategy == "peak":
            mask = _peak_mask(p, model, 1 + prm.z_peak * sigma_w)
        elif strategy == "tf":
            mask = _tf_mask(x, fs, f, s_hat, f0, n0, sig, prm)
        elif strategy == "union":
            mask = (
                _runs_filter(_smoothed_excess_mask(p, model, prm.z_band, sigma_w))
                | _peak_mask(p, model, 1 + prm.z_peak * sigma_w)
                | _tf_mask(x, fs, f, s_hat, f0, n0, sig, prm)
            )
        else:
            raise ValueError(strategy)
        fit = in_band & ~mask
        if fit.sum() >= 4:
            s_hat = max(float(t[fit] @ (p - n0 - bg)[fit] / (t[fit] @ t[fit])), s_floor)

    model = s_hat * t + n0 + bg
    i_psd = bg + np.where(mask, np.maximum(p - model, 0.0), 0.0)
    i_wb = float(i_psd.sum() * df)
    i_ib = float(np.sum(i_psd * sig.sps * rc) * df)
    return SpectralEstimate(
        s=s_hat,
        i=i_wb,
        n=n0 * fs,
        s_ib=sig.sps * s_hat,
        i_ib=i_ib,
        n_ib=n0 * fs,
        f0_hz=f0,
        n0=n0,
        strategy=strategy,
        f=f,
        psd=p,
        model_psd=model,
        mask=mask,
    )


def estimate_batch(
    iq: np.ndarray,
    sig: SignalConfig,
    class_ids: np.ndarray | None,
    confidences: np.ndarray | None = None,
    params: EstimatorParams | None = None,
) -> list[dict[str, Any]]:
    """Estimator A on many frames; ``class_ids`` None means class-agnostic."""
    out = []
    for k, x in enumerate(iq):
        key = None if class_ids is None else CLASS_KEYS[int(class_ids[k])]
        conf = 1.0 if confidences is None else float(confidences[k])
        e = estimate_powers(x, sig, key, conf, params)
        out.append(
            {
                "s_est": e.s,
                "i_est": e.i,
                "n_est": e.n,
                "s_inband_est": e.s_ib,
                "i_inband_est": e.i_ib,
                "n_inband_est": e.n_ib,
                "f0_est_hz": e.f0_hz,
                "strategy": e.strategy,
                **e.ratios_db(),
            }
        )
    return out
