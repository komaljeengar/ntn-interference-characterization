"""Dataset storage: HDF5 for IQ and core arrays, CSV for the full label table.

Conventions for C1 (no interference):
* HDF5: ``sir_db = +inf``, ``inr_db = -inf`` (and the in-band versions likewise).
* CSV:  those columns are empty (NaN) and ``has_interference = False``.
"""

from __future__ import annotations

import json
from pathlib import Path

import h5py
import numpy as np
import pandas as pd

from ntn.classes import CLASS_LABELS
from ntn.config import Config
from ntn.utils.io import ensure_dir

H5_NAME = "ntn_dataset_v1.h5"
LABELS_NAME = "labels.csv"
SPLITS_NAME = "splits.json"
INF_COLUMNS = ("sir_db", "inr_db", "sir_inband_db", "inr_inband_db", "sir_target_db")
H5_FLOAT_COLUMNS = (
    "snr_db",
    "sir_db",
    "inr_db",
    "sinr_db",
    "snr_inband_db",
    "sir_inband_db",
    "inr_inband_db",
    "sinr_inband_db",
    "sinr_loss_db",
)


def data_dir(root: Path, quick: bool) -> Path:
    """``data/`` for the full dataset, ``data/quick/`` for the reduced one."""
    return ensure_dir(root / "data" / ("quick" if quick else ""))


def save_dataset(out_dir: Path, iq: np.ndarray, labels: pd.DataFrame, cfg: Config) -> None:
    """Write ``ntn_dataset_v1.h5`` and ``labels.csv``.

    Parameters
    ----------
    out_dir : Path
        Destination directory.
    iq : ndarray, shape (N, frame_len)
        Received frames (stored as complex64).
    labels : DataFrame
        One row per frame, ordered by ``frame_id``.
    cfg : Config
        Stored verbatim as the YAML attribute ``config``.
    """
    out_dir = ensure_dir(out_dir)
    with h5py.File(out_dir / H5_NAME, "w") as f:
        f.create_dataset("iq", data=iq.astype(np.complex64))
        f.create_dataset("frame_id", data=labels["frame_id"].to_numpy(np.int64))
        f.create_dataset("seed", data=labels["seed"].to_numpy(np.int64))
        f.create_dataset("class_id", data=labels["class_id"].to_numpy(np.int8))
        for col in H5_FLOAT_COLUMNS:
            f.create_dataset(col, data=labels[col].to_numpy(np.float32))
        f.attrs["config"] = cfg.to_yaml()
        f.attrs["class_names"] = json.dumps(CLASS_LABELS)
        f.attrs["c1_convention"] = "sir_db=+inf, inr_db=-inf for frames without interference"

    csv = labels.copy()
    for col in INF_COLUMNS:
        csv[col] = csv[col].where(np.isfinite(csv[col]), np.nan)
    csv.to_csv(out_dir / LABELS_NAME, index=False, float_format="%.6g")


def load_labels(out_dir: Path) -> pd.DataFrame:
    """Read ``labels.csv`` (NaN for C1 SIR/INR columns)."""
    # Multi-source columns hold ';'-joined values for C7, so they are read as text.
    text_cols = {
        c: str
        for c in (
            "interferer_types",
            "interferer_subtypes",
            "interf_center_hz",
            "interf_bw_hz",
            "duty_cycle",
            "overlap_frac",
            "interf_placement",
            "interf_weights",
        )
    }
    df = pd.read_csv(out_dir / LABELS_NAME, keep_default_na=True, dtype=text_cols)
    for c in text_cols:
        df[c] = df[c].fillna("")
    return df


def load_iq(out_dir: Path, frame_ids: np.ndarray | None = None) -> np.ndarray:
    """Read IQ frames (all, or the given frame ids in the given order)."""
    with h5py.File(out_dir / H5_NAME, "r") as f:
        if frame_ids is None:
            return f["iq"][:]
        order = np.argsort(frame_ids)
        data = f["iq"][np.asarray(frame_ids)[order]]
        out = np.empty_like(data)
        out[order] = data
        return out
