"""Phase 3a: extract the classical feature vector for every frame.

Usage
-----
    python scripts/phase3_extract_features.py [--quick]

Writes ``data[/quick]/features_v1.npz`` with X, y, snr, frame_id, feature_names.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import numpy as np  # noqa: E402

from ntn.config import PROJECT_ROOT, RESULTS_ROOT, load_config  # noqa: E402
from ntn.dataset.storage import data_dir, load_iq, load_labels  # noqa: E402
from ntn.features.extract import FEATURE_GROUPS, FEATURE_NAMES, extract_features  # noqa: E402
from ntn.utils.io import ensure_dir, save_json  # noqa: E402
from ntn.utils.logging import get_logger  # noqa: E402
from ntn.utils.timing import Timer  # noqa: E402

log = get_logger("phase3-features")

FEATURES_NAME = "features_v1.npz"


def main() -> None:
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--config", type=Path, default=None)
    args = ap.parse_args()
    cfg = load_config(args.config)
    d = data_dir(PROJECT_ROOT, args.quick)
    labels = load_labels(d)
    iq = load_iq(d)
    log.info("Extracting %d features for %d frames", len(FEATURE_NAMES), len(iq))
    with Timer() as t:
        X = extract_features(iq, cfg.signal.fs_hz)
    if not np.isfinite(X).all():
        raise RuntimeError("non-finite feature values")
    np.savez(
        d / FEATURES_NAME,
        X=X,
        y=labels["class_id"].to_numpy(np.int64),
        snr=labels["snr_db"].to_numpy(np.float32),
        frame_id=labels["frame_id"].to_numpy(np.int64),
        feature_names=np.array(FEATURE_NAMES),
    )
    groups = {
        g: sum(1 for v in FEATURE_GROUPS.values() if v == g) for g in set(FEATURE_GROUPS.values())
    }
    info = {
        "n_frames": int(len(X)),
        "n_features": len(FEATURE_NAMES),
        "features_per_group": groups,
        "extraction_seconds": t.elapsed,
        "extraction_ms_per_frame": 1e3 * t.elapsed / len(X),
        "feature_names": list(FEATURE_NAMES),
    }
    out = ensure_dir(RESULTS_ROOT / "phase3" / "tables")
    save_json(info, out / ("feature_info_quick.json" if args.quick else "feature_info.json"))
    log.info(
        "Done in %.1f s (%.3f ms/frame) -> %s",
        t.elapsed,
        info["extraction_ms_per_frame"],
        d / FEATURES_NAME,
    )


if __name__ == "__main__":
    main()
