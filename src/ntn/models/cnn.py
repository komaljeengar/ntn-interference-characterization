"""CNN classifier on 64 x 64 log-spectrograms."""

from __future__ import annotations

import torch
from torch import nn


def conv_block(c_in: int, c_out: int, pool: tuple[int, int]) -> nn.Sequential:
    """Conv 3x3 (same padding) -> BatchNorm -> ReLU -> MaxPool(pool)."""
    return nn.Sequential(
        nn.Conv2d(c_in, c_out, kernel_size=3, padding=1, bias=False),
        nn.BatchNorm2d(c_out),
        nn.ReLU(inplace=True),
        nn.MaxPool2d(pool),
    )


class SpectrogramCNN(nn.Module):
    """Four conv blocks (32-64-128-128 channels, 2x2 pooling) -> global average pooling
    -> dropout -> linear layer with 8 outputs (class logits).

    Input (B, 1, 64, 64) -> feature maps 32x32, 16x16, 8x8, 4x4 -> (B, 128) -> (B, 8).
    """

    def __init__(self, n_classes: int = 8, dropout: float = 0.4) -> None:
        super().__init__()
        self.features = nn.Sequential(
            conv_block(1, 32, (2, 2)),
            conv_block(32, 64, (2, 2)),
            conv_block(64, 128, (2, 2)),
            conv_block(128, 128, (2, 2)),
        )
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.head = nn.Sequential(nn.Flatten(), nn.Dropout(dropout), nn.Linear(128, n_classes))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.head(self.pool(self.features(x)))
