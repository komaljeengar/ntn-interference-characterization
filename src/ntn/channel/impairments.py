"""Deterministic impairment blocks: frequency/phase offset and timing offset."""

from __future__ import annotations

import numpy as np


class PhaseFrequencyOffset:
    """Equivalent of MATLAB ``comm.PhaseFrequencyOffset`` with an added rate term.

    y[n] = x[n] exp(j (2 pi (f0 t + r t^2 / 2) + phi)),   t = (n + n0) / fs

    where f0 is the total frequency offset (Doppler + CFO), r the Doppler rate
    (a linear chirp of the instantaneous frequency f0 + r t) and phi the phase.

    Parameters
    ----------
    frequency_offset : float
        f0 in Hz.
    phase_offset : float
        phi in degrees (MATLAB convention).
    sample_rate : float
        fs in Hz.
    frequency_rate : float
        r in Hz/s.
    """

    def __init__(
        self,
        frequency_offset: float = 0.0,
        phase_offset: float = 0.0,
        sample_rate: float = 1.0,
        frequency_rate: float = 0.0,
    ) -> None:
        self.frequency_offset = float(frequency_offset)
        self.phase_offset = float(phase_offset)
        self.sample_rate = float(sample_rate)
        self.frequency_rate = float(frequency_rate)

    def phasor(self, n_samples: int, start_index: int = 0) -> np.ndarray:
        """The complex rotation exp(j theta[n]) applied to the signal."""
        t = (np.arange(n_samples) + start_index) / self.sample_rate
        theta = 2 * np.pi * (self.frequency_offset * t + 0.5 * self.frequency_rate * t**2)
        return np.exp(1j * (theta + np.deg2rad(self.phase_offset)))

    def __call__(self, x: np.ndarray, start_index: int = 0) -> np.ndarray:
        return np.asarray(x) * self.phasor(len(x), start_index)


def fractional_delay(x: np.ndarray, delay_samples: float) -> np.ndarray:
    """Delay a sequence by a (possibly non-integer) number of samples.

    Implemented in the frequency domain, X(f) exp(-j 2 pi f tau), which is exact
    for band-limited signals. The delay is circular, so callers keep enough
    guard samples at both ends and crop afterwards.
    """
    x = np.asarray(x, dtype=complex)
    if delay_samples == 0:
        return x.copy()
    f = np.fft.fftfreq(len(x))  # cycles per sample
    return np.fft.ifft(np.fft.fft(x) * np.exp(-2j * np.pi * f * delay_samples))


class TimingOffset:
    """Integer plus fractional sample delay followed by cropping to the frame length.

    The output frame is ``y[n] = x(ref_index + n - tau)``, tau = integer + fractional.
    With tau = 0 the first output sample is the centre of the symbol at
    ``ref_index``; a positive tau delays the symbol stream inside the frame.

    Parameters
    ----------
    integer_offset : int
        Integer part of the delay in samples (>= 0).
    fractional_offset : float
        Fractional part, 0 <= mu < 1.
    output_length : int
        Number of samples kept (the frame length).
    """

    def __init__(self, integer_offset: int, fractional_offset: float, output_length: int) -> None:
        if integer_offset < 0 or not 0.0 <= fractional_offset < 1.0:
            raise ValueError("require integer_offset >= 0 and 0 <= fractional_offset < 1")
        self.integer_offset = int(integer_offset)
        self.fractional_offset = float(fractional_offset)
        self.output_length = int(output_length)

    @property
    def total_delay(self) -> float:
        """tau = integer + fractional, in samples."""
        return self.integer_offset + self.fractional_offset

    def __call__(self, x: np.ndarray, ref_index: int) -> np.ndarray:
        if ref_index - self.total_delay < 0 or ref_index + self.output_length > len(x):
            raise ValueError("not enough guard samples around the frame for this delay")
        delayed = fractional_delay(x, self.total_delay)
        return delayed[ref_index : ref_index + self.output_length]
