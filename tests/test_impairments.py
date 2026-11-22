import numpy as np

from ntn.channel.impairments import PhaseFrequencyOffset, TimingOffset, fractional_delay


def test_cfo_tone_peaks_at_expected_bin():
    fs, n = 5e6, 4096
    f_off = 25 * fs / n  # exactly on bin 25
    pfo = PhaseFrequencyOffset(frequency_offset=f_off, sample_rate=fs)
    y = pfo(np.ones(n, dtype=complex))
    spec = np.abs(np.fft.fft(y))
    assert np.argmax(spec) == 25


def test_cfo_off_grid_and_negative():
    fs, n = 5e6, 8192
    f_off = -46_123.0
    y = PhaseFrequencyOffset(f_off, 0.0, fs)(np.ones(n, dtype=complex))
    f = np.fft.fftfreq(n, 1 / fs)
    assert abs(f[np.argmax(np.abs(np.fft.fft(y)))] - f_off) <= fs / n / 2


def test_frequency_rate_gives_linear_instantaneous_frequency():
    fs, n, rate = 1e3, 4000, 5.0
    y = PhaseFrequencyOffset(10.0, 0.0, fs, frequency_rate=rate)(np.ones(n, dtype=complex))
    inst_f = np.diff(np.unwrap(np.angle(y))) * fs / (2 * np.pi)
    t = (np.arange(n - 1) + 0.5) / fs
    assert np.allclose(inst_f, 10.0 + rate * t, atol=1e-6)


def test_fractional_delay_on_bandlimited_signal():
    n = 1024
    t = np.arange(n)
    f = 7 / n
    x = np.exp(2j * np.pi * f * t)
    y = fractional_delay(x, 3.37)
    assert np.allclose(y, np.exp(2j * np.pi * f * (t - 3.37)), atol=1e-9)


def test_timing_offset_integer_shift():
    x = np.zeros(400, dtype=complex)
    x[100] = 1.0
    y = TimingOffset(5, 0.0, 64)(x, ref_index=100)
    assert np.argmax(np.abs(y)) == 5
