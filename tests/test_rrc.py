import numpy as np

from ntn.signals.rrc import isi_at_symbol_instants, isi_power_db, raised_cosine_cascade, rrc_taps


def test_rrc_length_and_energy(cfg):
    s = cfg.signal
    h = rrc_taps(s.rrc_beta, s.rrc_span_symbols, s.sps)
    assert len(h) == s.rrc_span_symbols * s.sps + 1
    assert np.isclose(np.sum(h**2), 1.0)
    assert np.allclose(h, h[::-1])


def test_rrc_singular_point_continuity():
    """beta = 0.25, sps = 8 puts a tap exactly at t = 1/(4 beta) = 1 symbol."""
    h = rrc_taps(0.25, 10, 8)
    c = len(h) // 2
    left, mid, right = h[c + 7], h[c + 8], h[c + 9]
    assert min(left, right) - 1e-3 <= mid <= max(left, right) + 1e-3


def test_cascade_is_zero_isi_for_long_span(cfg):
    """The RRC * RRC design is a Nyquist (zero-ISI) pulse: residual < 1e-3 once truncation is small."""
    s = cfg.signal
    assert isi_at_symbol_instants(s.rrc_beta, 32, s.sps) < 1e-3


def test_configured_span_residual_isi_is_negligible(cfg):
    """The 10-symbol span leaves only truncation ISI, more than 40 dB below the wanted symbol."""
    s = cfg.signal
    rc = raised_cosine_cascade(s.rrc_beta, s.rrc_span_symbols, s.sps)
    assert np.isclose(rc[len(rc) // 2], 1.0)
    assert isi_at_symbol_instants(s.rrc_beta, s.rrc_span_symbols, s.sps) < 1e-2
    assert isi_power_db(s.rrc_beta, s.rrc_span_symbols, s.sps) < -40.0
