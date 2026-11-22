"""CNN-LSTM classifier: frequency-only pooling CNN followed by a bidirectional LSTM over time."""

from __future__ import annotations

import torch
from torch import nn

from ntn.models.cnn import conv_block


class CNNLSTM(nn.Module):
    """Model how the spectrum evolves inside a frame (bursts, hops, sweeps).

    1. Three conv blocks pool along frequency only (2x1), keeping all 64 time steps:
       (B, 1, 64 f, 64 t) -> (B, 128, 8 f, 64 t).
    2. Each time step becomes a vector of 128 x 8 = 1024 values, projected to 256.
    3. A 2-layer bidirectional LSTM (hidden 128 per direction) reads the 64 steps.
    4. Additive attention pooling: a_t = softmax_t(w^T tanh(W h_t)), z = sum_t a_t h_t.
    5. Dropout and a linear layer give the 8 class logits.
    """

    def __init__(
        self, n_classes: int = 8, hidden: int = 128, layers: int = 2, dropout: float = 0.4
    ) -> None:
        super().__init__()
        self.features = nn.Sequential(
            conv_block(1, 32, (2, 1)),
            conv_block(32, 64, (2, 1)),
            conv_block(64, 128, (2, 1)),
        )
        self.proj = nn.Sequential(nn.Linear(128 * 8, 256), nn.ReLU(inplace=True))
        self.lstm = nn.LSTM(
            256,
            hidden,
            num_layers=layers,
            batch_first=True,
            bidirectional=True,
            dropout=0.2 if layers > 1 else 0.0,
        )
        self.att = nn.Sequential(nn.Linear(2 * hidden, 64), nn.Tanh(), nn.Linear(64, 1))
        self.head = nn.Sequential(nn.Dropout(dropout), nn.Linear(2 * hidden, n_classes))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        f = self.features(x)  # (B, C, F, T)
        b, c, fr, t = f.shape
        seq = f.permute(0, 3, 1, 2).reshape(b, t, c * fr)  # (B, T, C*F)
        h, _ = self.lstm(self.proj(seq))  # (B, T, 2H)
        a = torch.softmax(self.att(h), dim=1)  # (B, T, 1)
        z = (a * h).sum(dim=1)
        return self.head(z)
