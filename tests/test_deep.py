import numpy as np
import torch

from ntn.models.calibration import ece, fit_temperature, mcnemar, softmax
from ntn.models.cnn import SpectrogramCNN
from ntn.models.cnn_lstm import CNNLSTM
from ntn.models.torch_data import spectrogram_input


def test_spectrogram_input_shape_and_normalisation():
    rng = np.random.default_rng(0)
    iq = torch.from_numpy(
        (rng.standard_normal((3, 1024)) + 1j * rng.standard_normal((3, 1024))).astype(np.complex64)
    )
    x = spectrogram_input(iq)
    assert x.shape == (3, 1, 64, 64)
    body = x[:, 0, :, :61]
    assert torch.allclose(body.mean(dim=(1, 2)), torch.zeros(3), atol=1e-5)
    assert torch.allclose(body.std(dim=(1, 2)), torch.ones(3), atol=1e-3)
    assert torch.all(x[:, 0, :, 61:] == 0)


def test_spectrogram_input_scale_invariant_and_tone_position():
    t = np.arange(1024) / 5e6
    tone = np.exp(2j * np.pi * 1.25e6 * t).astype(np.complex64)[None, :]
    a = spectrogram_input(torch.from_numpy(tone))
    b = spectrogram_input(torch.from_numpy(10 * tone))
    assert torch.allclose(a, b, atol=1e-4)
    # +1.25 MHz sits 16 bins above the centre (bin width 5 MHz / 64 = 78.125 kHz).
    row = int(a[0, 0, :, :61].mean(dim=1).argmax())
    assert row == 32 + 16


def test_model_output_shapes():
    x = torch.randn(2, 1, 64, 64)
    for m in (SpectrogramCNN(), CNNLSTM()):
        m.eval()
        assert m(x).shape == (2, 8)


def test_ece_and_temperature():
    rng = np.random.default_rng(1)
    y = rng.integers(0, 8, 4000)
    logits = rng.standard_normal((4000, 8))
    logits[np.arange(4000), y] += 2.0
    p = softmax(logits)
    assert np.allclose(p.sum(1), 1)
    # With unit-variance Gaussian logits and a +2 offset on the true class, the Bayes
    # posterior is softmax(2 z); feeding 3 z is overconfident by 3/2, so T should be ~1.5.
    t = fit_temperature(3.0 * logits, y)
    assert abs(t - 1.5) < 0.1
    e_raw, _ = ece(softmax(3.0 * logits), y)
    e_cal, _ = ece(softmax(3.0 * logits / t), y)
    assert e_cal < e_raw


def test_mcnemar():
    y = np.zeros(100, dtype=int)
    a = np.zeros(100, dtype=int)
    b = np.zeros(100, dtype=int)
    b[:20] = 1  # A right & B wrong on 20 frames
    a[20:25] = 1  # A wrong & B right on 5
    r = mcnemar(y, a, b)
    assert r["a_right_b_wrong"] == 20 and r["a_wrong_b_right"] == 5
    assert abs(r["chi2"] - (14**2) / 25) < 1e-12
    assert r["p_value_chi2"] < 0.01
