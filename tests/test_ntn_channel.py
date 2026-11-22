import numpy as np

from ntn.channel.ntn_channel import STAGE_NAMES, NTNChannel
from ntn.signals.ntn_waveform import generate_ntn_burst, matched_filter_symbols
from ntn.utils.db import db10, power


def test_channel_output_shape_and_params(cfg, rng):
    burst = generate_ntn_burst(cfg.signal.frame_symbols, "qpsk", cfg.signal, rng)
    ch = NTNChannel(cfg, platform="LEO")
    y, params, stages = ch(burst.samples, burst.payload_start, rng, snr_db=10.0, return_stages=True)
    assert y.shape == (cfg.signal.frame_len_samples,)
    assert set(stages) == set(STAGE_NAMES)
    assert abs(params["snr_measured_db"] - 10.0) < 1.0
    for key in ("doppler_hz", "cfo_hz", "k_factor_db", "timing_offset_samples", "elevation_deg"):
        assert key in params
    # Block fading: the gain barely changes inside a 204.8 us frame.
    assert params["fading_variation_db"] < 1.0


def test_unit_power_burst(cfg, rng):
    burst = generate_ntn_burst(4000, "16qam", cfg.signal, rng)
    core = burst.samples[burst.payload_start : burst.payload_start + 4000 * cfg.signal.sps]
    assert abs(db10(power(core))) < 0.2


def test_timing_only_channel_recovers_symbols(cfg, rng):
    """With only an integer timing offset, symbols are recovered at the shifted instants."""
    burst = generate_ntn_burst(cfg.signal.frame_symbols, "16qam", cfg.signal, rng)
    ch = NTNChannel(cfg, platform="GEO")
    params = ch.sample_parameters(rng)
    params.update(
        timing_int_samples=3,
        timing_frac_samples=0.0,
        doppler_hz=0.0,
        cfo_hz=0.0,
        doppler_rate_hz_s=0.0,
        phase_offset_deg=0.0,
        k_factor_db=300.0,
    )
    y, _ = ch(burst.samples, burst.payload_start, rng, params=params)
    sym = matched_filter_symbols(y, burst.taps, cfg.signal.sps, 3 + 8 * 10, 100)
    tx = burst.symbols[burst.guard_symbols + 10 : burst.guard_symbols + 110]
    assert np.max(np.abs(sym - tx)) < 0.02
