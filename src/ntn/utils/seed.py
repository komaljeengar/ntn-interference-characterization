"""Random-number-generator helpers for reproducible simulation."""

from __future__ import annotations

import random

import numpy as np


def make_rng(seed: int | np.random.Generator | None) -> np.random.Generator:
    """Return a NumPy ``Generator``; an existing generator is passed through unchanged."""
    if isinstance(seed, np.random.Generator):
        return seed
    return np.random.default_rng(seed)


def spawn_seeds(master_seed: int, n: int) -> np.ndarray:
    """Derive ``n`` independent 63-bit integer seeds from one master seed.

    Each seed is stored with its frame so that the frame can be reproduced on its own.
    """
    ss = np.random.SeedSequence(master_seed)
    return np.array(
        [c.generate_state(1, dtype=np.uint64)[0] >> np.uint64(1) for c in ss.spawn(n)],
        dtype=np.int64,
    )


def set_global_seed(seed: int) -> None:
    """Seed Python, NumPy's legacy global state and (if installed) PyTorch."""
    random.seed(seed)
    np.random.seed(seed % (2**32))
    try:
        import torch

        torch.manual_seed(seed)
    except ImportError:  # pragma: no cover - torch is a declared dependency
        pass
