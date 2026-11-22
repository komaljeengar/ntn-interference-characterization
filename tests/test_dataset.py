import numpy as np
import pandas as pd

from ntn.characterization.severity import inr_threshold_db, severity_from_loss, sinr_loss_db
from ntn.dataset.generator import build_design, generate_frame
from ntn.dataset.splits import stratified_split
from ntn.utils.db import db10, power


def test_frame_is_deterministic(cfg):
    a, la = generate_frame(123, 6, 4.0, cfg)
    b, lb = generate_frame(123, 6, 4.0, cfg)
    assert np.array_equal(a, b)
    assert la["interferer_types"] == lb["interferer_types"]


def test_realised_ratios_match_targets(cfg):
    for cid in range(8):
        for snr in (-20.0, 0.0, 20.0):
            rx, lab, comp = generate_frame(1000 + cid, cid, snr, cfg, return_components=True)
            assert np.allclose(rx, comp["s"] + comp["i"] + comp["n"])
            assert abs(lab["snr_realized_db"] - snr) < 1e-9
            if cid:
                assert abs(lab["sir_db"] - lab["sir_target_db"]) < 1e-9
                p_s, p_i, p_n = power(comp["s"]), power(comp["i"]), power(comp["n"])
                assert abs(lab["sinr_db"] - db10(p_s / (p_i + p_n))) < 1e-9
                assert (
                    abs(lab["sinr_loss_db"] - 10 * np.log10(1 + 10 ** (lab["inr_inband_db"] / 10)))
                    < 1e-9
                )


def test_clean_conventions_and_inband_snr(cfg):
    diffs = []
    for k in range(60):
        rx, lab = generate_frame(k, 0, 0.0, cfg)
        assert not lab["has_interference"]
        assert lab["sir_db"] == np.inf and lab["inr_db"] == -np.inf
        assert lab["p_interf"] == 0 and lab["severity_true"] == "Low"
        assert lab["interferer_types"] == ""
        diffs.append(lab["snr_inband_db"] - 10 * np.log10(cfg.signal.sps))
    # In-band SNR = Es/N0 = SNR + 10 log10(sps), up to the in-band noise realisation spread.
    assert abs(np.mean(diffs)) < 0.15


def test_severity_thresholds():
    assert abs(inr_threshold_db(2.0) - (-2.33)) < 0.01
    assert abs(inr_threshold_db(5.0) - 3.35) < 0.01
    assert list(severity_from_loss([0.0, 1.99, 2.0, 5.0, 5.01])) == [
        "Low",
        "Low",
        "Moderate",
        "Moderate",
        "High",
    ]
    assert sinr_loss_db(-np.inf) == 0.0


def test_balanced_design(cfg):
    d = build_design(cfg, 200)
    assert len(d) == 1600 and d.seed.is_unique
    cell = d.groupby(["class_id", "snr_db"]).size()
    assert cell.max() - cell.min() <= 1
    assert (d.groupby("class_id").size() == 200).all()


def test_stratified_split_disjoint():
    labels = pd.DataFrame(
        {
            "frame_id": np.arange(2100),
            "class_id": np.repeat(np.arange(8), 2100 // 8 + 1)[:2100],
            "snr_db": np.tile(np.arange(21), 100),
        }
    )
    s = stratified_split(labels, (0.7, 0.15, 0.15), 0)
    sets = [set(v) for v in s.values()]
    assert not (sets[0] & sets[1] or sets[0] & sets[2] or sets[1] & sets[2])
    assert len(sets[0] | sets[1] | sets[2]) == 2100
    assert abs(len(s["train"]) / 2100 - 0.7) < 0.02
