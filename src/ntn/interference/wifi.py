"""Wi-Fi-like interferer: bursty OFDM packets (bandwidth-scaled 802.11a/g numerology).

64-point FFT grid, 52 active subcarriers (k = +-1..+-26), cyclic prefix of 1/4 symbol.
The subcarrier spacing is chosen so that the occupied bandwidth 52 df lies in
U[1.5, 2.5] MHz, which fits a real 20 MHz Wi-Fi channel shape into the 5 MSPS band.
Each packet starts with a short-preamble-like segment of two symbol durations that
uses only every fourth subcarrier, so it repeats with period T/4.
"""

from __future__ import annotations

from typing import Any

import numpy as np

from ntn.interference.common import (
    SpectrumContext,
    band_overlap,
    burst_layout,
    finalize,
    place_center,
    power_ramp,
    qam_symbols,
)

_K_DATA = np.concatenate([np.arange(-26, 0), np.arange(1, 27)])  # 52 active subcarriers
_K_STF = np.array([k for k in _K_DATA if k % 4 == 0])  # +-4, ..., +-24
RAMP_S = 0.4e-6  # packet edge window


def _ofdm_burst(n_samples: int, df: float, fs: float, order: int, rng: np.random.Generator):
    """Synthesise one packet directly at the sample rate.

    Each OFDM symbol is x(t) = sum_k X_k exp(j 2 pi k df tau) evaluated for
    tau in [-T_cp, T); negative tau reproduces the cyclic prefix automatically
    because the sum is periodic in T = 1 / df.
    """
    t_sym = 1.0 / df
    t_cp = t_sym / 4
    t = np.arange(n_samples) / fs
    out = np.zeros(n_samples, dtype=complex)

    # Preamble: two symbol durations, every 4th subcarrier, period T/4.
    pre_end = 2 * t_sym
    m = t < pre_end
    x_stf = qam_symbols(len(_K_STF), 4, rng) * np.sqrt(len(_K_DATA) / len(_K_STF))
    out[m] = np.exp(2j * np.pi * df * np.outer(t[m], _K_STF)) @ x_stf

    # Data symbols of duration T + T_cp.
    idx = np.floor((t - pre_end) / (t_sym + t_cp)).astype(int)
    for s in np.unique(idx[~m]):
        sel = (idx == s) & ~m
        tau = t[sel] - pre_end - s * (t_sym + t_cp) - t_cp
        x_k = qam_symbols(len(_K_DATA), order, rng)
        out[sel] = np.exp(2j * np.pi * df * np.outer(tau, _K_DATA)) @ x_k
    return out


def generate_wifi(
    ctx: SpectrumContext, rng: np.random.Generator
) -> tuple[np.ndarray, dict[str, Any]]:
    """Generate a unit-power bursty OFDM interferer frame.

    Returns
    -------
    iq : ndarray of complex128
        ``ctx.n`` samples, unit mean power over the frame.
    meta : dict
        subtype, center_hz, bw_hz, duty_cycle, overlap_frac, placement, n_packets.
    """
    bw = rng.uniform(1.5e6, 2.5e6)
    df = bw / 52.0
    order = int(rng.choice([4, 16, 64]))
    fc, placement = place_center(bw, ctx, rng)
    duty = rng.uniform(0.2, 0.8)
    n_packets = 1 if duty > 0.5 or rng.random() < 0.5 else 2
    x = np.zeros(ctx.n_total, dtype=complex)
    layout = burst_layout(ctx.n, duty, n_packets, rng)
    for start, length in layout:
        a = ctx.pad + start
        burst = _ofdm_burst(length, df, ctx.fs, order, rng)
        x[a : a + length] = power_ramp(burst, int(round(RAMP_S * ctx.fs)))
    t = ctx.time()
    x *= np.exp(2j * np.pi * fc * t)
    meta = {
        "type": "wifi",
        "subtype": f"ofdm_{'qpsk' if order == 4 else f'{order}qam'}",
        "center_hz": fc,
        "bw_hz": bw,
        "duty_cycle": sum(length for _, length in layout) / ctx.n,
        "overlap_frac": band_overlap(fc, bw, ctx),
        "placement": placement,
        "n_packets": n_packets,
    }
    return finalize(x, ctx), meta
