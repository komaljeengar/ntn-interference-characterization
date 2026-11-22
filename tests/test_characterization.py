import numpy as np

from ntn.characterization.ber import genie_bit_errors
from ntn.characterization.ml_estimator import INR_FLOOR_DB, make_targets
from ntn.characterization.modcod import select_modcod
from ntn.characterization.noise_floor import noise_floor_guard, noise_floor_quantile
from ntn.characterization.power_estimation import estimate_powers
from ntn.characterization.psd_tools import spectrogram_psd, welch_psd
from ntn.characterization.throughput import loss_percent, shannon_efficiency, uncoded_throughput
from ntn.dataset.generator import generate_frame


def test_noise_floor_estimators_unbiased(rng):
    n0, fs = 2e-7, 5e6
    est_g, est_q = [], []
    for _ in range(200):
        w = np.sqrt(n0 * fs / 2) * (rng.standard_normal(1024) + 1j * rng.standard_normal(1024))
        f, p = welch_psd(w, fs)
        est_g.append(noise_floor_guard(f, p))
        est_q.append(noise_floor_quantile(spectrogram_psd(w, fs)[2]))
    assert abs(10 * np.log10(np.mean(est_g) / n0)) < 0.1
    assert abs(10 * np.log10(np.mean(est_q) / n0)) < 0.3


def test_estimator_a_on_clean_frame(cfg):
    errs = []
    for k in range(30):
        rx, lab = generate_frame(500 + k, 0, 10.0, cfg)
        e = estimate_powers(rx, cfg.signal, "clean").ratios_db()
        errs.append(e["snr_inband_est_db"] - lab["snr_inband_db"])
        assert e["inr_inband_est_db"] == -np.inf  # "clean" strategy reports no interference
    assert abs(np.median(errs)) < 1.0


def test_estimator_a_sees_wideband_jammer(cfg):
    rx, lab = generate_frame(77, 5, 10.0, cfg, sir_db=0.0)
    e = estimate_powers(rx, cfg.signal, "wb").ratios_db()
    assert abs(e["inr_inband_est_db"] - lab["inr_inband_db"]) < 3.0


def test_modcod_selection():
    names, eta = select_modcod([-5.0, -2.35, 1.0, 6.5, 20.0])
    assert names[0] == "outage" and eta[0] == 0
    assert names[1] == "QPSK 1/4"
    assert names[2] == "QPSK 1/2"
    assert names[3] == "QPSK 9/10"  # 1.789 bit/symbol beats 8PSK 3/5 (1.780) at 6.5 dB
    assert names[4] == "32APSK 9/10"


def test_throughput_and_efficiency():
    assert np.isclose(uncoded_throughput(0.0, 2, 625e3), 1.25e6)
    assert uncoded_throughput(1e-2, 2, 625e3) < 1e3  # PER ~ 1 for 1024-bit packets
    assert np.isclose(shannon_efficiency(0.0), 1.0)
    assert np.isnan(loss_percent(1.0, 0.0)) and np.isclose(loss_percent(50.0, 100.0), 50.0)


def test_genie_receiver_error_free_at_high_snr(cfg):
    errors = bits = 0
    for k in range(20):
        _, lab, comp = generate_frame(
            900 + k, 0, 30.0, cfg, return_components=True, modulation="16qam"
        )
        e, b = genie_bit_errors(comp, lab, cfg.signal)
        errors, bits = errors + e, bits + b
    assert errors == 0 and bits > 8000


def test_ml_targets_clip_clean_inr(cfg):
    import pandas as pd

    labs = pd.DataFrame([generate_frame(k, c, 0.0, cfg)[1] for k, c in ((1, 0), (2, 3))])
    t = make_targets(labs, np.array([1.0, 1.0]))
    assert t.inr_inband_db.iloc[0] == INR_FLOOR_DB
    assert np.isfinite(t.to_numpy()).all()
