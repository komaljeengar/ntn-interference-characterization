"""Clean NTN downlink burst generator (bits -> Gray symbols -> RRC pulse shaping)."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from ntn.config import SignalConfig
from ntn.signals.modulation import bits_per_symbol, demap, map_bits, random_bits
from ntn.signals.rrc import matched_filter, rrc_taps, upsample_and_filter


@dataclass
class NTNBurst:
    """A clean, pulse-shaped NTN burst and everything needed to demodulate it.

    Attributes
    ----------
    samples : ndarray of complex128
        Pulse-shaped baseband samples, unit average power. Contains
        ``guard_symbols`` extra symbols on each side of the payload.
    symbols : ndarray of complex128
        All transmitted symbols (guard + payload + guard).
    bits : ndarray of uint8
        Bits mapped onto ``symbols``.
    scheme : str
        "qpsk" or "16qam".
    sps : int
        Samples per symbol.
    taps : ndarray of float
        RRC taps (unit energy).
    guard_symbols : int
        Number of extra symbols on each side.
    """

    samples: np.ndarray
    symbols: np.ndarray
    bits: np.ndarray
    scheme: str
    sps: int
    taps: np.ndarray
    guard_symbols: int

    @property
    def delay(self) -> int:
        """Index of the centre of symbol 0 in ``samples`` (RRC group delay)."""
        return (len(self.taps) - 1) // 2

    @property
    def payload_start(self) -> int:
        """Sample index where the first payload symbol is centred."""
        return self.delay + self.guard_symbols * self.sps


def generate_ntn_burst(
    n_symbols: int,
    scheme: str,
    cfg: SignalConfig,
    rng: np.random.Generator,
    guard_symbols: int | None = None,
) -> NTNBurst:
    """Generate a clean RRC-shaped NTN downlink burst.

    Parameters
    ----------
    n_symbols : int
        Number of payload symbols.
    scheme : {"qpsk", "16qam"}
        Modulation scheme.
    cfg : SignalConfig
        Waveform parameters (sps, RRC roll-off and span).
    rng : numpy.random.Generator
        Source of the random payload bits.
    guard_symbols : int, optional
        Extra symbols added on each side so that later cropping removes the
        filter transients. Defaults to ``cfg.guard_symbols``.

    Returns
    -------
    NTNBurst
        The burst; ``samples`` has unit average power, i.e. the transmit
        filter output is scaled by sqrt(sps) because each symbol (energy 1)
        is spread over ``sps`` samples by a unit-energy filter.
    """
    g = cfg.guard_symbols if guard_symbols is None else guard_symbols
    total = n_symbols + 2 * g
    bits = random_bits(total * bits_per_symbol(scheme), rng)
    symbols = map_bits(bits, scheme)
    taps = rrc_taps(cfg.rrc_beta, cfg.rrc_span_symbols, cfg.sps)
    samples = np.sqrt(cfg.sps) * upsample_and_filter(symbols, taps, cfg.sps)
    return NTNBurst(samples, symbols, bits, scheme.lower(), cfg.sps, taps, g)


def matched_filter_symbols(
    x: np.ndarray, taps: np.ndarray, sps: int, first_symbol_index: int, n_symbols: int
) -> np.ndarray:
    """Matched-filter ``x`` and sample it at the symbol instants.

    Parameters
    ----------
    x : ndarray of complex
        Received samples on the transmit scale (unit-power signal).
    taps : ndarray
        RRC taps used at the transmitter.
    sps : int
        Samples per symbol.
    first_symbol_index : int
        Sample index (in ``x``) at which the first wanted symbol is centred.
    n_symbols : int
        Number of symbols to extract.

    Returns
    -------
    ndarray of complex
        Symbol estimates on the unit-energy constellation scale. The 1/sqrt(sps)
        factor undoes the transmit scaling; the RRC*RRC cascade peak is 1.
    """
    y = matched_filter(x, taps) / np.sqrt(sps)
    idx = first_symbol_index + sps * np.arange(n_symbols)
    return y[idx]


def demodulate(
    x: np.ndarray, burst: NTNBurst, first_symbol_index: int, n_symbols: int
) -> np.ndarray:
    """Matched filter, symbol-rate sampling and hard-decision demapping."""
    sym = matched_filter_symbols(x, burst.taps, burst.sps, first_symbol_index, n_symbols)
    return demap(sym, burst.scheme)
