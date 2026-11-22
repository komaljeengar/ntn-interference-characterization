"""Theoretical and simulated bit error rate (BER) for Gray-coded QPSK and 16QAM."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from numpy.typing import ArrayLike
from scipy.special import erfc

from ntn.channel.awgn import complex_noise
from ntn.config import SignalConfig
from ntn.signals.modulation import bits_per_symbol, demap, map_bits, random_bits
from ntn.signals.rrc import matched_filter, rrc_taps, upsample_and_filter


def qfunc(x: ArrayLike) -> np.ndarray:
    """Gaussian tail probability Q(x) = 0.5 erfc(x / sqrt 2)."""
    return 0.5 * erfc(np.asarray(x, dtype=float) / np.sqrt(2.0))


def _esn0_linear(value_db: ArrayLike, scheme: str, kind: str) -> np.ndarray:
    v = 10.0 ** (np.asarray(value_db, dtype=float) / 10.0)
    if kind == "esn0":
        return v
    if kind == "ebn0":
        return v * bits_per_symbol(scheme)  # Es/N0 = log2(M) Eb/N0
    raise ValueError("kind must be 'ebn0' or 'esn0'")


def ber_theory(value_db: ArrayLike, scheme: str, kind: str = "ebn0") -> np.ndarray:
    """Exact AWGN bit error probability (equivalent of MATLAB ``berawgn``).

    Parameters
    ----------
    value_db : array_like
        Eb/N0 or Es/N0 in dB.
    scheme : {"qpsk", "16qam"}
        Gray-coded modulation.
    kind : {"ebn0", "esn0"}
        Meaning of ``value_db``.

    Notes
    -----
    QPSK:  Pb = Q(sqrt(2 Eb/N0)).
    16QAM: with a = sqrt(Es / (5 N0)) (half the minimum distance over the
    per-dimension noise standard deviation),
        Pb = [3 Q(a) + 2 Q(3a) - Q(5a)] / 4,
    obtained by averaging the error probabilities of the two Gray bits of each
    4-PAM axis.
    """
    esn0 = _esn0_linear(value_db, scheme, kind)
    if scheme.lower() == "qpsk":
        return qfunc(np.sqrt(esn0))  # 2 Eb/N0 = Es/N0 for QPSK
    a = np.sqrt(esn0 / 5.0)
    return (3 * qfunc(a) + 2 * qfunc(3 * a) - qfunc(5 * a)) / 4.0


def ber_theory_approx(value_db: ArrayLike, scheme: str, kind: str = "ebn0") -> np.ndarray:
    """Nearest-neighbour approximation; for 16QAM Pb ~ (3/4) Q(sqrt(Es / (5 N0)))."""
    esn0 = _esn0_linear(value_db, scheme, kind)
    if scheme.lower() == "qpsk":
        return qfunc(np.sqrt(esn0))
    return 0.75 * qfunc(np.sqrt(esn0 / 5.0))


@dataclass
class BerPoint:
    """Monte-Carlo BER result at one Eb/N0."""

    ebn0_db: float
    bits: int
    errors: int

    @property
    def ber(self) -> float:
        return self.errors / self.bits if self.bits else float("nan")

    def ci95(self) -> tuple[float, float]:
        """Wilson 95 % confidence interval of the BER."""
        n, k, z = self.bits, self.errors, 1.959964
        p = k / n
        centre = (p + z**2 / (2 * n)) / (1 + z**2 / n)
        half = z * np.sqrt(p * (1 - p) / n + z**2 / (4 * n**2)) / (1 + z**2 / n)
        return float(max(centre - half, 0.0)), float(centre + half)


def simulate_ber_awgn(
    scheme: str,
    ebn0_db: float,
    cfg: SignalConfig,
    rng: np.random.Generator,
    min_errors: int = 200,
    max_bits: int = 10_000_000,
    chunk_symbols: int = 100_000,
) -> BerPoint:
    """BER through the complete chain: map -> RRC -> AWGN -> matched filter -> demap.

    The transmit signal has unit power per sample, so the wideband noise power is
    P_n = sps / (Es/N0): after the unit-energy matched filter and the 1/sqrt(sps)
    rescaling, each symbol sample carries noise variance N0 = 1 / (Es/N0).
    Simulation stops after ``min_errors`` errors or ``max_bits`` bits.
    """
    k = bits_per_symbol(scheme)
    sps = cfg.sps
    taps = rrc_taps(cfg.rrc_beta, cfg.rrc_span_symbols, sps)
    delay = (len(taps) - 1) // 2
    esn0 = 10.0 ** (ebn0_db / 10.0) * k
    p_noise = sps / esn0

    bits_total = 0
    errors = 0
    while errors < min_errors and bits_total < max_bits:
        n_sym = min(chunk_symbols, (max_bits - bits_total) // k)
        tx_bits = random_bits(n_sym * k, rng)
        x = np.sqrt(sps) * upsample_and_filter(map_bits(tx_bits, scheme), taps, sps)
        r = x + complex_noise(len(x), p_noise, rng)
        y = matched_filter(r, taps) / np.sqrt(sps)
        rx_bits = demap(y[delay + sps * np.arange(n_sym)], scheme)
        errors += int(np.count_nonzero(rx_bits != tx_bits))
        bits_total += tx_bits.size
    return BerPoint(float(ebn0_db), bits_total, errors)


def genie_bit_errors(
    components: dict, label: dict, cfg: SignalConfig, edge: int = 48
) -> tuple[int, int]:
    """Bit errors of a genie-aided receiver on one rebuilt frame.

    Perfect knowledge is used for: the carrier rotation (Doppler + CFO + rate + phase), the
    fractional and integer timing offset, and the complex fading gain g[n] at each symbol
    instant (the gain drifts within a frame when K is small and the Doppler spread is large,
    so dividing by its frame mean would leave a residual phase error). Steps:
    de-rotate -> RRC matched filter -> advance by the fractional delay -> sample at
    d + k sps -> divide by g at that instant -> hard decision -> compare with the bits.

    Returns
    -------
    errors, bits : int
    """
    from ntn.channel.impairments import PhaseFrequencyOffset, fractional_delay

    burst = components["burst"]
    prm = components["channel_params"]
    rx = components["s"] + components["i"] + components["n"]
    n = len(rx)
    pfo = PhaseFrequencyOffset(
        prm["doppler_hz"] + prm["cfo_hz"],
        prm["phase_offset_deg"],
        cfg.fs_hz,
        prm["doppler_rate_hz_s"],
    )
    y = matched_filter(rx * np.conj(pfo.phasor(n)), burst.taps) / np.sqrt(cfg.sps)
    y = fractional_delay(y, -prm["timing_frac_samples"])
    d = prm["timing_int_samples"]
    # Output sample d + k sps carries payload symbol k (k may be negative: guard symbols).
    k = np.arange(-(d // cfg.sps) - 1, (n - d) // cfg.sps + 1)
    idx = d + k * cfg.sps
    keep = (idx >= edge) & (idx < n - edge)
    k, idx = k[keep], idx[keep]
    g = prm.get("gain_trace")
    g = g[idx] if g is not None else complex(prm["channel_gain_re"], prm["channel_gain_im"])
    sym = y[idx] / g
    bits_per = bits_per_symbol(burst.scheme)
    rx_bits = demap(sym, burst.scheme)
    sym_index = burst.guard_symbols + k
    tx_bits = burst.bits.reshape(-1, bits_per)[sym_index].ravel()
    return int(np.count_nonzero(rx_bits != tx_bits)), int(tx_bits.size)
