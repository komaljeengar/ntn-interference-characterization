"""Shared pytest fixtures."""

from __future__ import annotations

import numpy as np
import pytest

from ntn.config import Config, load_config


@pytest.fixture(scope="session")
def cfg() -> Config:
    return load_config()


@pytest.fixture()
def rng() -> np.random.Generator:
    return np.random.default_rng(12345)
