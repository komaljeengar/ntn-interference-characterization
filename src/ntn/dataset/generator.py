"""Frame generator with exact ground truth (Phase 2 core).

For one frame, with every random draw taken from ``default_rng(frame_seed)``:

1. impaired NTN component s = NTNChannel(RRC burst), noise-free; P_s = mean |s|^2;
2. unit-power interferer i_u for the class, scaled to P_i = P_s / 10^(SIR/10);
3. unit-power noise n_u (its sample power normalised to exactly 1), scaled to
   P_n = P_s / 10^(SNR/10);
4. rx = s + i + n, and the realised SNR/SIR/INR/SINR are measured from the components.

Wideband truths use per-sample powers over the full 5 MHz. In-band truths model a
receiver that tracks the NTN carrier: each component is de-rotated by the true
Doppler/CFO/rate phase and passed through the RRC matched filter h (unit energy).
The signal power is read at the true symbol instants (Es scale, sps P_s for a
unit-gain channel); noise and interference powers are the mean output power over the
frame interior. Hence SNR_inband ~ SNR + 10 log10(sps), i.e. Es/N0.
"""

from __future__ import annotations

from typing import Any

import numpy as np

from ntn.channel.awgn import complex_noise
from ntn.channel.impairments import PhaseFrequencyOffset, fractional_delay
from ntn.channel.ntn_channel import NTNChannel
from ntn.channel.platforms import PLATFORM_NAMES
from ntn.characterization.severity import severity_from_loss
from ntn.classes import CLASS_KEYS, CLASS_LABELS
from ntn.config import Config
from ntn.interference.common import SpectrumContext
from ntn.interference.mixer import draw_sir_db, flatten_meta, generate_interference
from ntn.signals.ntn_waveform import generate_ntn_burst
from ntn.signals.rrc import matched_filter
from ntn.utils.db import db10, power

EDGE = 48  # samples excluded at each frame edge when measuring in-band powers


def carrier_derotation(params: dict[str, Any], cfg: Config, n: int) -> np.ndarray:
    """exp(-j theta[n]) that removes the applied Doppler + CFO + rate + phase rotation."""
    pfo = PhaseFrequencyOffset(
        frequency_offset=params["doppler_hz"] + params["cfo_hz"],
        phase_offset=params["phase_offset_deg"],
        sample_rate=cfg.signal.fs_hz,
        frequency_rate=params["doppler_rate_hz_s"],
    )
    return np.conj(pfo.phasor(n))


def symbol_instant_indices(params: dict[str, Any], cfg: Config, n: int) -> np.ndarray:
    """Integer sample indices d + k sps (k integer) inside the frame interior.

    Symbol centres lie at d + mu + k sps (d, mu = integer and fractional timing offset);
    the caller advances the matched-filter output by mu before indexing.
    """
    sps = cfg.signal.sps
    d = params["timing_int_samples"] % sps
    idx = d + sps * np.arange(n // sps + 1)
    return idx[(idx >= EDGE) & (idx < n - EDGE)]


def inband_powers(
    s: np.ndarray, i: np.ndarray, n_: np.ndarray, taps: np.ndarray, params: dict, cfg: Config
) -> tuple[float, float, float]:
    """Matched-filter (in-band) powers of signal, interference and noise."""
    n = len(s)
    rot = carrier_derotation(params, cfg, n)
    ys = matched_filter(s * rot, taps)
    ys = fractional_delay(ys, -params["timing_frac_samples"])
    p_s = float(np.mean(np.abs(ys[symbol_instant_indices(params, cfg, n)]) ** 2))
    p_i = float(np.mean(np.abs(matched_filter(i * rot, taps)[EDGE:-EDGE]) ** 2))
    p_n = float(np.mean(np.abs(matched_filter(n_ * rot, taps)[EDGE:-EDGE]) ** 2))
    return p_s, p_i, p_n


def generate_frame(
    frame_seed: int,
    class_id: int,
    snr_db: float,
    cfg: Config,
    return_components: bool = False,
    sir_db: float | None = None,
    platform: str | None = None,
    modulation: str | None = None,
) -> tuple[np.ndarray, dict[str, Any]] | tuple[np.ndarray, dict[str, Any], dict[str, Any]]:
    """Generate one labelled frame deterministically from ``frame_seed``.

    Parameters
    ----------
    frame_seed : int
        Seed of the frame's private random generator.
    class_id : int
        0..7 (C1..C8).
    snr_db : float
        Target wideband SNR.
    cfg : Config
        Project configuration.
    return_components : bool
        Also return s, i, n, the transmitted burst and all parameters.
    sir_db : float, optional
        Override of the class SIR draw (used only for illustrative figures).
    platform : str, optional
        Fixed platform (used only for illustrative figures).
    modulation : str, optional
        Fixed NTN modulation (used only for the Monte-Carlo BER sweeps). The random draw is
        still consumed so that every other parameter of the frame is unchanged.

    Returns
    -------
    rx : ndarray of complex128
        Received frame s + i + n.
    label : dict
        One row of the label table (see ``DATASET_CARD.md``).
    components : dict, optional
        ``s, i, n, burst, channel_params, interference_meta``.
    """
    rng = np.random.default_rng(frame_seed)
    sig = cfg.signal
    key = CLASS_KEYS[class_id]
    n = sig.frame_len_samples

    scheme = str(rng.choice(sig.modulations))
    if modulation is not None:
        scheme = modulation
    plat = platform or str(rng.choice(PLATFORM_NAMES))
    burst = generate_ntn_burst(sig.frame_symbols, scheme, sig, rng)
    channel = NTNChannel(cfg, platform=plat)
    params = channel.sample_parameters(rng)
    s, params = channel(burst.samples, burst.payload_start, rng, params=params)
    p_s = power(s)

    sir_target = draw_sir_db(key, cfg.interference, rng)
    if sir_db is not None and key != "clean":
        sir_target = float(sir_db)
    ctx = SpectrumContext(
        fs=sig.fs_hz,
        n=n,
        band_limit_hz=cfg.interference.band_limit_hz,
        ntn_center_hz=params["doppler_hz"] + params["cfo_hz"],
        ntn_half_bw_hz=sig.occupied_bw_hz / 2,
    )
    i_unit, imeta = generate_interference(key, ctx, cfg.interference, rng)
    i = i_unit * np.sqrt(p_s / 10 ** (sir_target / 10)) if key != "clean" else i_unit

    n_unit = complex_noise(n, 1.0, rng)
    n_unit /= np.sqrt(power(n_unit))
    noise = n_unit * np.sqrt(p_s / 10 ** (snr_db / 10))
    rx = s + i + noise

    # Realised wideband powers and ratios, measured from the components.
    p_i, p_n = power(i), power(noise)
    taps = burst.taps
    p_s_ib, p_i_ib, p_n_ib = inband_powers(s, i, noise, taps, params, cfg)
    has_i = key != "clean"
    inr_ib_db = float(db10(p_i_ib / p_n_ib)) if has_i else float("-inf")
    loss_db = float(db10(1 + p_i_ib / p_n_ib)) if has_i else 0.0

    label: dict[str, Any] = {
        "seed": int(frame_seed),
        "class_id": int(class_id),
        "class_name": CLASS_LABELS[class_id],
        "class_key": key,
        "has_interference": has_i,
        "modulation": scheme,
        "platform": plat,
        "snr_db": float(snr_db),
        "snr_realized_db": float(db10(p_s / p_n)),
        "sir_target_db": sir_target,
        "sir_db": float(db10(p_s / p_i)) if has_i else float("inf"),
        "inr_db": float(db10(p_i / p_n)) if has_i else float("-inf"),
        "sinr_db": float(db10(p_s / (p_i + p_n))),
        "snr_inband_db": float(db10(p_s_ib / p_n_ib)),
        "sir_inband_db": float(db10(p_s_ib / p_i_ib)) if has_i else float("inf"),
        "inr_inband_db": inr_ib_db,
        "sinr_inband_db": float(db10(p_s_ib / (p_i_ib + p_n_ib))),
        "sinr_loss_db": loss_db,
        "severity_true": str(
            severity_from_loss(loss_db, cfg.severity.low_max_db, cfg.severity.moderate_max_db)
        ),
        "p_signal": p_s,
        "p_interf": p_i,
        "p_noise": p_n,
        "p_signal_inband": p_s_ib,
        "p_interf_inband": p_i_ib,
        "p_noise_inband": p_n_ib,
        **flatten_meta(imeta),
        "doppler_hz": params["doppler_hz"],
        "doppler_rate_hz_s": params["doppler_rate_hz_s"],
        "cfo_hz": params["cfo_hz"],
        "phase_offset_deg": params["phase_offset_deg"],
        "k_factor_db": params["k_factor_db"],
        "max_doppler_spread_hz": params["max_doppler_spread_hz"],
        "fading_power_db": params["fading_power_db"],
        "channel_gain_re": params["channel_gain_re"],
        "channel_gain_im": params["channel_gain_im"],
        "timing_offset_samples": params["timing_offset_samples"],
        "timing_int_samples": params["timing_int_samples"],
        "timing_frac_samples": params["timing_frac_samples"],
        "elevation_deg": params["elevation_deg"],
        "altitude_m": params["altitude_m"],
    }
    if not return_components:
        return rx, label
    components = {
        "s": s,
        "i": i,
        "n": noise,
        "burst": burst,
        "channel_params": params,
        "interference_meta": imeta,
    }
    return rx, label, components


def build_design(cfg: Config, frames_per_class: int) -> "pd.DataFrame":
    """Balanced frame design: (frame_id, seed, class_id, snr_db) for every frame.

    Each class gets ``frames_per_class`` frames spread over the SNR grid as evenly as
    possible: every level gets floor(F / L) frames and F mod L levels get one more.
    The levels receiving the extra frame rotate with the class id so that the SNR
    marginal of the whole dataset stays as flat as possible.
    """
    import pandas as pd

    from ntn.utils.seed import spawn_seeds

    grid = cfg.dataset.snr_grid_db
    n_lev = len(grid)
    base, extra = divmod(frames_per_class, n_lev)
    rows = []
    for c in range(len(CLASS_KEYS)):
        bonus = {(c * extra + j) % n_lev for j in range(extra)}
        for li, snr in enumerate(grid):
            rows += [(c, snr)] * (base + (li in bonus))
    design = pd.DataFrame(rows, columns=["class_id", "snr_db"])
    design.insert(0, "frame_id", np.arange(len(design)))
    design.insert(1, "seed", spawn_seeds(cfg.seed, len(design)))
    return design
