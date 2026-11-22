"""LTE-like interferer: real 1.4 MHz LTE downlink numerology, continuous transmission.

128-point FFT at 1.92 MSPS, subcarrier spacing 15 kHz, 72 active subcarriers
(k = +-1..+-36, DC null), normal cyclic prefix (10 samples for the first symbol of
each 0.5 ms slot, 9 for the other six). The signal is resampled to 5 MSPS with
``resample_poly(x, 125, 48)`` (5e6 / 1.92e6 = 125 / 48).
"""

from __future__ import annotations

from typing import Any

import numpy as np
from scipy.signal import resample_poly

from ntn.interference.common import (
    SpectrumContext,
    band_overlap,
    finalize,
    place_center,
    qam_symbols,
)

FS_LTE = 1.92e6
NFFT = 128
CP_LENGTHS = (10, 9, 9, 9, 9, 9, 9)  # one slot = 7 symbols = 960 samples
K_ACTIVE = np.concatenate([np.arange(1, 37), np.arange(-36, 0)])
BW_HZ = 72 * 15e3  # 1.08 MHz occupied


def lte_baseband(n_out: int, order: int, rng: np.random.Generator) -> np.ndarray:
    """Continuous LTE OFDM at 5 MSPS, ``n_out`` samples, starting at a random point of a slot."""
    n_need = int(np.ceil(n_out * 48 / 125)) + 2 * 960
    chunks = []
    total = 0
    while total < n_need:
        for cp in CP_LENGTHS:
            grid = np.zeros(NFFT, dtype=complex)
            grid[K_ACTIVE % NFFT] = qam_symbols(len(K_ACTIVE), order, rng)
            sym = np.fft.ifft(grid) * np.sqrt(NFFT)
            chunks.append(np.concatenate([sym[-cp:], sym]))
            total += NFFT + cp
    x = np.concatenate(chunks)
    y = resample_poly(x, 125, 48)
    # Skip the resampler transient and start at a random point inside the stream.
    start = int(rng.integers(600, len(y) - n_out - 600))
    return y[start : start + n_out]


def generate_lte(
    ctx: SpectrumContext, rng: np.random.Generator
) -> tuple[np.ndarray, dict[str, Any]]:
    """Generate a unit-power continuous LTE interferer frame."""
    order = int(rng.choice([4, 16, 64]))
    fc, placement = place_center(BW_HZ, ctx, rng)
    x = lte_baseband(ctx.n_total, order, rng) * np.exp(2j * np.pi * fc * ctx.time())
    meta = {
        "type": "lte",
        "subtype": f"lte1.4_{'qpsk' if order == 4 else f'{order}qam'}",
        "center_hz": fc,
        "bw_hz": BW_HZ,
        "duty_cycle": 1.0,
        "overlap_frac": band_overlap(fc, BW_HZ, ctx),
        "placement": placement,
    }
    return finalize(x, ctx), meta
