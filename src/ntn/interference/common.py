"""Shared helpers for interferer generation: spectrum context, placement, band limiting.

Every generator returns a frame of exactly ``ctx.n`` samples with unit mean power
over the whole frame (including any off periods of bursty sources), so that a
frame-level SIR target can be met by a single scale factor.
"""

from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache

import numpy as np
from scipy.signal import fftconvolve, firwin, kaiserord

from ntn.utils.db import power

PLACEMENTS: tuple[str, ...] = ("co-channel", "partial", "adjacent")

# Band-limit filter: passband to 1.90 MHz, at least 70 dB rejection from 2.00 MHz,
# which keeps the |f| > 2.0 MHz guard bands free of interference.
_BL_PASS_HZ = 1.90e6
_BL_STOP_HZ = 2.00e6
_BL_ATTEN_DB = 70.0


@dataclass(frozen=True)
class SpectrumContext:
    """Information an interferer generator needs about the frame and the NTN band.

    Attributes
    ----------
    fs : float
        Sample rate (Hz).
    n : int
        Frame length (samples).
    band_limit_hz : float
        All interference is kept inside +/- this frequency.
    ntn_center_hz : float
        Centre of the received NTN signal (Doppler + CFO).
    ntn_half_bw_hz : float
        Half of the NTN occupied bandwidth, Rs (1 + beta) / 2.
    pad : int
        Extra samples produced on each side and removed after band limiting.
    """

    fs: float
    n: int
    band_limit_hz: float
    ntn_center_hz: float
    ntn_half_bw_hz: float
    pad: int = 256

    @property
    def n_total(self) -> int:
        """Samples produced before cropping, n + 2 pad."""
        return self.n + 2 * self.pad

    def time(self) -> np.ndarray:
        """Time axis (s) of the padded sequence; t = 0 at the first kept sample."""
        return (np.arange(self.n_total) - self.pad) / self.fs


def band_overlap(center_hz: float, bw_hz: float, ctx: SpectrumContext) -> float:
    """Fraction of the NTN occupied band covered by [fc - B/2, fc + B/2] (0..1).

    A zero-bandwidth line counts as 1 inside the NTN band and 0 outside.
    """
    lo_n = ctx.ntn_center_hz - ctx.ntn_half_bw_hz
    hi_n = ctx.ntn_center_hz + ctx.ntn_half_bw_hz
    if bw_hz <= 0:
        return float(lo_n <= center_hz <= hi_n)
    lo, hi = center_hz - bw_hz / 2, center_hz + bw_hz / 2
    return float(max(0.0, min(hi, hi_n) - max(lo, lo_n)) / (hi_n - lo_n))


def place_center(
    bw_hz: float, ctx: SpectrumContext, rng: np.random.Generator, mode: str | None = None
) -> tuple[float, str]:
    """Draw an interferer centre frequency relative to the NTN band.

    With W the NTN half bandwidth, B the interferer bandwidth and d = |fc - f_ntn|:

    * co-channel : d <= |W - B/2|           (one band lies inside the other)
    * partial    : |W - B/2| < d < W + B/2  (edges overlap)
    * adjacent   : W + B/2 <= d <= W + B/2 + 0.5 MHz (no overlap)

    The interferer must also satisfy |fc| + B/2 <= band_limit. A mode that is
    infeasible for this bandwidth falls back to the next one
    (adjacent -> partial -> co-channel).

    Returns
    -------
    center_hz, placement : float, str
    """
    w = ctx.ntn_half_bw_hz
    f0 = ctx.ntn_center_hz
    max_abs = ctx.band_limit_hz - bw_hz / 2
    if max_abs < 0:
        raise ValueError("interferer bandwidth exceeds the allowed band")
    mode = mode or str(rng.choice(PLACEMENTS))
    order = list(PLACEMENTS[: PLACEMENTS.index(mode) + 1])[::-1]
    ranges = {
        "co-channel": (0.0, abs(w - bw_hz / 2)),
        "partial": (abs(w - bw_hz / 2), w + bw_hz / 2),
        "adjacent": (w + bw_hz / 2, w + bw_hz / 2 + 0.5e6),
    }
    for m in order:
        lo, hi = ranges[m]
        signs = [1.0, -1.0] if rng.random() < 0.5 else [-1.0, 1.0]
        for sign in signs:
            # Feasible |d| interval for this side: |f0 + sign d| <= max_abs.
            d_hi = min(hi, max_abs - sign * f0)
            if d_hi >= lo:
                d = rng.uniform(lo, d_hi)
                return float(f0 + sign * d), m
    return float(np.clip(f0, -max_abs, max_abs)), "co-channel"


def freq_shift(x: np.ndarray, f_hz: float, ctx: SpectrumContext) -> np.ndarray:
    """Multiply by exp(j 2 pi f t) on the padded time axis."""
    return x * np.exp(2j * np.pi * f_hz * ctx.time())


@lru_cache(maxsize=8)
def _band_limit_taps(fs: float, limit_hz: float) -> np.ndarray:
    scale = limit_hz / _BL_STOP_HZ
    pass_hz, stop_hz = _BL_PASS_HZ * scale, _BL_STOP_HZ * scale
    numtaps, beta = kaiserord(_BL_ATTEN_DB, (stop_hz - pass_hz) / (fs / 2))
    numtaps |= 1  # odd length -> integer group delay
    return firwin(numtaps, (pass_hz + stop_hz) / 2, window=("kaiser", beta), fs=fs)


def finalize(x_padded: np.ndarray, ctx: SpectrumContext) -> np.ndarray:
    """Band-limit to +/- band_limit, crop the padding and scale to unit frame power."""
    taps = _band_limit_taps(ctx.fs, ctx.band_limit_hz)
    y = fftconvolve(x_padded, taps, mode="same")[ctx.pad : ctx.pad + ctx.n]
    p = power(y)
    if p <= 0:
        raise ValueError("interferer has zero power inside the frame")
    return y / np.sqrt(p)


def qam_symbols(n: int, order: int, rng: np.random.Generator) -> np.ndarray:
    """Random square-QAM symbols (M = 4, 16, 64) with unit average energy."""
    m = int(np.sqrt(order))
    levels = 2 * np.arange(m) - (m - 1)
    i = rng.choice(levels, n)
    q = rng.choice(levels, n)
    return (i + 1j * q) / np.sqrt(2 * (order - 1) / 3)


def burst_layout(
    n: int, duty: float, n_bursts: int, rng: np.random.Generator, min_gap: int = 16
) -> list[tuple[int, int]]:
    """Non-overlapping (start, length) bursts inside [0, n) with total length ~ duty * n."""
    total_on = int(round(duty * n))
    if n_bursts == 1:
        start = int(rng.integers(0, n - total_on + 1))
        return [(start, total_on)]
    cuts = np.sort(rng.uniform(0.25, 0.75, n_bursts - 1))
    lengths = np.diff(np.concatenate([[0.0], cuts, [1.0]])) * total_on
    lengths = np.maximum(lengths.astype(int), 1)
    free = n - lengths.sum() - min_gap * (n_bursts - 1)
    gaps = np.diff(np.sort(rng.uniform(0, free, n_bursts + 1)))
    out, pos = [], int(rng.uniform(0, free - gaps.sum() + 1e-9))
    for k in range(n_bursts):
        pos += int(gaps[k]) + (min_gap if k else 0)
        out.append((pos, int(lengths[k])))
        pos += int(lengths[k])
    return out


def power_ramp(x: np.ndarray, ramp_len: int) -> np.ndarray:
    """Apply raised-cosine power-up/down ramps of ``ramp_len`` samples to a burst.

    Real transmitters ramp their output power at burst edges; an instantaneous
    switch would spread spectral splatter across the whole band.
    """
    r = min(ramp_len, len(x) // 2)
    if r <= 0:
        return x
    w = 0.5 * (1 - np.cos(np.pi * (np.arange(r) + 0.5) / r))
    y = x.copy()
    y[:r] *= w
    y[-r:] *= w[::-1]
    return y
