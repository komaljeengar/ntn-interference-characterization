"""Narrowband interferer: CW tone, slow BPSK or narrow FM (occupied bandwidth <= 10 kHz).

All variants carry Wiener phase noise, phi[n] = phi[n-1] + N(0, 2 pi L / fs), where L is
the oscillator linewidth (Hz). With probability 0.8 the carrier lies inside the NTN
occupied band (co-channel); otherwise anywhere inside the allowed band.
"""

from __future__ import annotations

from typing import Any

import numpy as np

from ntn.interference.common import SpectrumContext, band_overlap, finalize

SUBTYPES = ("cw", "bpsk", "fm")


def _bpsk_amplitude(t: np.ndarray, rate: float, rng: np.random.Generator) -> np.ndarray:
    """Antipodal +-1 symbols with raised-cosine transitions over the last 25 % of each symbol."""
    t0 = t - t[0] + rng.uniform(0, 1 / rate)
    k = np.floor(t0 * rate).astype(int)
    sym = 2.0 * rng.integers(0, 2, k.max() + 2) - 1.0
    frac = t0 * rate - k
    ramp = np.clip((frac - 0.75) / 0.25, 0, 1)
    w = 0.5 * (1 - np.cos(np.pi * ramp))
    return (1 - w) * sym[k] + w * sym[k + 1]


def generate_nb(
    ctx: SpectrumContext, rng: np.random.Generator
) -> tuple[np.ndarray, dict[str, Any]]:
    """Generate a unit-power narrowband interferer frame."""
    subtype = str(rng.choice(SUBTYPES))
    t = ctx.time()
    linewidth = rng.uniform(1.0, 100.0)
    pn = np.cumsum(rng.normal(0, np.sqrt(2 * np.pi * linewidth / ctx.fs), ctx.n_total))

    if subtype == "cw":
        bw = 0.0
        mod = np.ones(ctx.n_total, dtype=complex)
    elif subtype == "bpsk":
        rate = rng.uniform(1e3, 5e3)
        bw = 2 * rate
        mod = _bpsk_amplitude(t, rate, rng).astype(complex)
    else:
        f_m = rng.uniform(0.5e3, 3e3)
        dev = rng.uniform(0.5e3, 2e3)
        bw = 2 * (dev + f_m)  # Carson's rule
        mod = np.exp(1j * (dev / f_m) * np.sin(2 * np.pi * f_m * t + rng.uniform(0, 2 * np.pi)))

    if rng.random() < 0.8:
        fc = ctx.ntn_center_hz + rng.uniform(-1, 1) * (ctx.ntn_half_bw_hz - bw / 2)
        placement = "co-channel"
    else:
        lim = ctx.band_limit_hz - 0.15e6
        fc = rng.uniform(-lim, lim)
        placement = "co-channel" if band_overlap(fc, bw, ctx) > 0 else "adjacent"

    x = mod * np.exp(1j * (2 * np.pi * fc * t + pn + rng.uniform(0, 2 * np.pi)))
    meta = {
        "type": "nb",
        "subtype": subtype,
        "center_hz": float(fc),
        "bw_hz": float(bw),
        "duty_cycle": 1.0,
        "overlap_frac": band_overlap(fc, bw, ctx),
        "placement": placement,
        "linewidth_hz": float(linewidth),
    }
    return finalize(x, ctx), meta
