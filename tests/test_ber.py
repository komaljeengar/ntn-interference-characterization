import numpy as np
import pytest

from ntn.characterization.ber import ber_theory, ber_theory_approx, simulate_ber_awgn


def test_theory_reference_values():
    # QPSK Eb/N0 = 9.6 dB -> about 1e-5; 16QAM approximation converges to exact at high SNR.
    assert 0.9e-5 < ber_theory(9.6, "qpsk") < 1.1e-5
    hi = ber_theory(14.0, "16qam")
    assert abs(ber_theory_approx(14.0, "16qam") - hi) / hi < 1e-3


@pytest.mark.parametrize(
    "scheme,ebn0", [("qpsk", 2.0), ("qpsk", 6.0), ("16qam", 4.0), ("16qam", 10.0)]
)
def test_simulated_ber_matches_theory(cfg, scheme, ebn0):
    rng = np.random.default_rng(7)
    pt = simulate_ber_awgn(scheme, ebn0, cfg.signal, rng, min_errors=400, max_bits=4_000_000)
    lo, hi = pt.ci95()
    th = float(ber_theory(ebn0, scheme))
    # Theory must lie inside a 99.9 % interval (widened Wilson 95 % interval).
    width = (hi - lo) / 2
    assert abs(pt.ber - th) < 1.7 * width + 1e-12
