import numpy as np

from ntn.models.evaluate import evaluate_predictions


def test_perfect_and_band_metrics():
    y = np.repeat(np.arange(8), 21)
    snr = np.tile(np.arange(-20, 21, 2).astype(float), 8)
    m = evaluate_predictions(y, y, snr)
    assert m["accuracy"] == 1.0 and m["macro_f1"] == 1.0
    assert m["accuracy_low"] == m["accuracy_mid"] == m["accuracy_high"] == 1.0
    assert len(m["per_snr"]) == 21
    assert np.allclose(np.diag(m["confusion_normalized"]), 1.0)


def test_empty_band_is_nan():
    y = np.arange(8)
    m = evaluate_predictions(y, y, np.full(8, 0.0))
    assert np.isnan(m["accuracy_low"]) and np.isnan(m["accuracy_high"])
    assert m["accuracy_mid"] == 1.0
