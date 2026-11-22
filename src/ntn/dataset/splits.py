"""Stratified train/validation/test split by (class, SNR), shared by Phases 3-5."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from ntn.utils.io import load_json, save_json


def stratified_split(
    labels: pd.DataFrame, fractions: tuple[float, float, float], seed: int
) -> dict[str, list[int]]:
    """Split frame ids 70/15/15 (or ``fractions``) inside every (class_id, snr_db) cell.

    Within each cell the ids are shuffled with a fixed seed; the first
    round(f_train n) go to train, the next round(f_val n) to validation, the rest to test.
    """
    rng = np.random.default_rng(seed)
    out: dict[str, list[int]] = {"train": [], "val": [], "test": []}
    for _, grp in labels.groupby(["class_id", "snr_db"], sort=True):
        ids = rng.permutation(grp["frame_id"].to_numpy())
        n_tr = int(round(fractions[0] * len(ids)))
        n_va = int(round(fractions[1] * len(ids)))
        out["train"] += ids[:n_tr].tolist()
        out["val"] += ids[n_tr : n_tr + n_va].tolist()
        out["test"] += ids[n_tr + n_va :].tolist()
    return {k: sorted(int(i) for i in v) for k, v in out.items()}


def save_splits(path: Path, splits: dict[str, list[int]], seed: int, fractions) -> None:
    save_json(
        {
            "seed": seed,
            "fractions": list(fractions),
            "stratified_by": ["class_id", "snr_db"],
            **splits,
        },
        path,
    )


def load_splits(path: Path) -> dict[str, np.ndarray]:
    """Return ``{"train": ids, "val": ids, "test": ids}`` as integer arrays."""
    d = load_json(path)
    return {k: np.asarray(d[k], dtype=np.int64) for k in ("train", "val", "test")}
