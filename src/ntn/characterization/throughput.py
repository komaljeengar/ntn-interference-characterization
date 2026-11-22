"""Throughput and spectral efficiency from SINR and BER."""

from __future__ import annotations

import numpy as np
from numpy.typing import ArrayLike

from ntn.characterization.modcod import select_modcod

PACKET_BITS = 1024


def uncoded_throughput(
    ber: ArrayLike,
    bits_per_symbol: ArrayLike,
    symbol_rate_hz: float,
    packet_bits: int = PACKET_BITS,
) -> np.ndarray:
    """T = Rs log2(M) (1 - PER), PER = 1 - (1 - BER)^L (independent bit errors), in bit/s."""
    ber = np.clip(np.asarray(ber, dtype=float), 0.0, 1.0)
    per = 1.0 - (1.0 - ber) ** packet_bits
    return symbol_rate_hz * np.asarray(bits_per_symbol, dtype=float) * (1.0 - per)


def acm_throughput(sinr_db: ArrayLike, symbol_rate_hz: float) -> tuple[np.ndarray, np.ndarray]:
    """DVB-S2 ACM: T = Rs eta(MODCOD) for the best MODCOD with Es/N0_req <= SINR (bit/s)."""
    names, eta = select_modcod(sinr_db)
    return symbol_rate_hz * eta, names


def shannon_efficiency(sinr_db: ArrayLike) -> np.ndarray:
    """Shannon spectral efficiency log2(1 + SINR) in bit/s/Hz (per symbol at Nyquist signalling)."""
    return np.log2(1.0 + 10.0 ** (np.asarray(sinr_db, dtype=float) / 10.0))


def loss_percent(value: ArrayLike, baseline: ArrayLike) -> np.ndarray:
    """100 (1 - value / baseline); NaN where the baseline itself is zero (outage without interference)."""
    v = np.asarray(value, dtype=float)
    b = np.asarray(baseline, dtype=float)
    with np.errstate(divide="ignore", invalid="ignore"):
        return np.where(b > 0, 100.0 * (1.0 - v / b), np.nan)
