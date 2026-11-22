"""Spectrogram inputs for the deep models, computed on the fly per batch.

Pipeline per frame (same preprocessing as the classical features):
DC removal -> unit-power normalisation -> two-sided STFT (Hann, n_fft = 64, hop = 16,
no centring: 61 time steps) -> fftshift along frequency -> 10 log10(|X|^2 + eps) ->
per-frame standardisation (zero mean, unit std) -> zero-pad the time axis to 64.
The result is a (1, 64, 64) image: frequency (rows, -fs/2 .. fs/2) by time (columns).
"""

from __future__ import annotations

import numpy as np
import torch
from torch.utils.data import DataLoader, TensorDataset

N_FFT = 64
HOP = 16
N_TIME = 64


def spectrogram_input(iq: torch.Tensor) -> torch.Tensor:
    """Convert a complex IQ batch (B, L) into normalised log-spectrograms (B, 1, 64, 64)."""
    x = iq.to(torch.complex64)
    x = x - x.mean(dim=1, keepdim=True)
    x = x / torch.sqrt(torch.mean(x.abs() ** 2, dim=1, keepdim=True).clamp_min(1e-30))
    window = torch.hann_window(N_FFT, dtype=torch.float32)
    s = torch.stft(
        x,
        n_fft=N_FFT,
        hop_length=HOP,
        window=window,
        center=False,
        onesided=False,
        return_complex=True,
    )  # (B, 64 freq, 61 time)
    s = torch.fft.fftshift(s, dim=1)
    db = 10.0 * torch.log10(s.abs() ** 2 + 1e-10)
    mu = db.mean(dim=(1, 2), keepdim=True)
    sd = db.std(dim=(1, 2), keepdim=True).clamp_min(1e-6)
    db = (db - mu) / sd
    pad = N_TIME - db.shape[-1]
    if pad > 0:
        db = torch.nn.functional.pad(db, (0, pad))  # zeros = the per-frame mean
    return db.unsqueeze(1)


def make_loader(
    iq: np.ndarray, y: np.ndarray, batch_size: int, shuffle: bool, seed: int = 0
) -> DataLoader:
    """DataLoader over raw IQ; spectrograms are built in ``batch_to_device``.

    ``num_workers = 0`` keeps the loader portable (Windows spawn semantics) and is
    fast enough because the STFT of a batch costs a few milliseconds.
    """
    ds = TensorDataset(
        torch.from_numpy(np.ascontiguousarray(iq).astype(np.complex64)),
        torch.from_numpy(np.asarray(y, dtype=np.int64)),
    )
    g = torch.Generator()
    g.manual_seed(seed)
    return DataLoader(ds, batch_size=batch_size, shuffle=shuffle, num_workers=0, generator=g)


def batch_to_device(iq: torch.Tensor, device: torch.device) -> torch.Tensor:
    """STFT on the CPU (complex support everywhere), then move the real image to ``device``."""
    return spectrogram_input(iq).to(device, non_blocking=True)


def select_device() -> torch.device:
    """CUDA if available, else Apple MPS, else CPU."""
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")
