"""Phase 2: generate the eight-class labelled dataset, splits and dataset checks.

Usage
-----
    python scripts/phase2_generate_dataset.py --quick   # 200 frames per class -> data/quick/
    python scripts/phase2_generate_dataset.py           # 5000 frames per class -> data/
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from joblib import Parallel, delayed  # noqa: E402
from tqdm import tqdm  # noqa: E402

from ntn.classes import N_CLASSES  # noqa: E402
from ntn.config import PROJECT_ROOT, RESULTS_ROOT, Config, load_config  # noqa: E402
from ntn.dataset.generator import build_design, generate_frame  # noqa: E402
from ntn.dataset.splits import save_splits, stratified_split  # noqa: E402
from ntn.dataset.storage import SPLITS_NAME, data_dir, load_iq, save_dataset  # noqa: E402
from ntn.utils.io import ensure_dir, save_json  # noqa: E402
from ntn.utils.logging import get_logger  # noqa: E402
from ntn.utils.timing import Timer  # noqa: E402

log = get_logger("phase2")


def _generate_chunk(rows: list[tuple[int, int, int, float]], cfg: Config):
    iq = np.empty((len(rows), cfg.signal.frame_len_samples), dtype=np.complex64)
    labels = []
    for k, (fid, seed, cid, snr) in enumerate(rows):
        rx, lab = generate_frame(int(seed), int(cid), float(snr), cfg)
        iq[k] = rx
        labels.append({"frame_id": int(fid), **lab})
    return iq, labels


def generate_all(design: pd.DataFrame, cfg: Config, n_jobs: int, chunk: int = 250):
    rows = list(design[["frame_id", "seed", "class_id", "snr_db"]].itertuples(index=False))
    chunks = [rows[i : i + chunk] for i in range(0, len(rows), chunk)]
    results = Parallel(n_jobs=n_jobs, return_as="generator")(
        delayed(_generate_chunk)(c, cfg) for c in chunks
    )
    iq_parts, labels = [], []
    for iq, lab in tqdm(results, total=len(chunks), desc="chunks", unit="chunk"):
        iq_parts.append(iq)
        labels += lab
    return np.concatenate(iq_parts), pd.DataFrame(labels)


def run_checks(iq, labels, design, splits, cfg, out: Path, rng) -> dict:
    tol = cfg.dataset.tolerance_db
    has_i = labels["has_interference"].to_numpy()
    snr_err = np.abs(labels["snr_realized_db"] - labels["snr_db"])
    sir_err = np.abs(labels.loc[has_i, "sir_db"] - labels.loc[has_i, "sir_target_db"])
    counts = labels.groupby("class_id").size()
    cell = labels.groupby(["class_id", "snr_db"]).size()

    # Regeneration of random frames from their stored seed must be bit-identical.
    pick = rng.choice(len(labels), size=min(50, len(labels)), replace=False)
    stored = load_iq(out, labels["frame_id"].to_numpy()[pick])
    identical = 0
    for k, idx in enumerate(pick):
        row = labels.iloc[idx]
        rx, _ = generate_frame(int(row.seed), int(row.class_id), float(row.snr_db), cfg)
        identical += int(np.array_equal(rx.astype(np.complex64), stored[k]))

    c1 = labels[labels.class_id == 0]
    sets = {k: set(v) for k, v in splits.items()}
    all_ids = set(labels.frame_id)
    split_frac = {}
    for name, ids in splits.items():
        sub = labels[labels.frame_id.isin(ids)].groupby(["class_id", "snr_db"]).size()
        frac = (sub / cell).fillna(0.0)
        split_frac[name] = {"min": float(frac.min()), "max": float(frac.max()), "n": len(ids)}
    checks = {
        "n_frames": int(len(labels)),
        "frames_per_class": {int(k): int(v) for k, v in counts.items()},
        "class_balance_exact": bool(counts.nunique() == 1 and len(counts) == N_CLASSES),
        "snr_levels": len(cfg.dataset.snr_grid_db),
        "frames_per_class_per_snr_min": int(cell.min()),
        "frames_per_class_per_snr_max": int(cell.max()),
        "snr_abs_error_max_db": float(snr_err.max()),
        "sir_abs_error_max_db": float(sir_err.max()),
        "snr_within_tolerance_fraction": float((snr_err <= tol).mean()),
        "sir_within_tolerance_fraction": float((sir_err <= tol).mean()),
        "tolerance_db": tol,
        "reproduced_frames": int(len(pick)),
        "reproduced_bit_identical": identical,
        "iq_nan_count": int(np.isnan(iq).sum()),
        "iq_inf_count": int(np.isinf(iq).sum()),
        "seeds_unique": bool(labels.seed.is_unique),
        "c1_frames": int(len(c1)),
        "c1_has_interference_false": bool((~c1.has_interference).all()),
        "c1_sir_is_plus_inf": bool(np.isposinf(c1.sir_db).all()),
        "c1_inr_is_minus_inf": bool(np.isneginf(c1.inr_db).all()),
        "c1_p_interf_zero": bool((c1.p_interf == 0).all()),
        "c1_severity_low": bool((c1.severity_true == "Low").all()),
        "non_c1_all_finite_sir": bool(np.isfinite(labels.loc[has_i, "sir_db"]).all()),
        "strong_sir_range_db": [
            float(labels.loc[labels.class_id == 7, "sir_db"].min()),
            float(labels.loc[labels.class_id == 7, "sir_db"].max()),
        ],
        "other_sir_range_db": [
            float(labels.loc[labels.class_id.between(1, 6), "sir_db"].min()),
            float(labels.loc[labels.class_id.between(1, 6), "sir_db"].max()),
        ],
        "splits_disjoint": bool(
            not (
                sets["train"] & sets["val"]
                or sets["train"] & sets["test"]
                or sets["val"] & sets["test"]
            )
        ),
        "splits_cover_all": bool(sets["train"] | sets["val"] | sets["test"] == all_ids),
        "split_fraction_per_cell": split_frac,
        "design_matches_labels": bool(
            (
                design.set_index("frame_id")[["class_id", "snr_db"]].equals(
                    labels.set_index("frame_id")[["class_id", "snr_db"]]
                )
            )
        ),
    }
    checks["all_passed"] = bool(
        checks["class_balance_exact"]
        and checks["snr_within_tolerance_fraction"] == 1.0
        and checks["sir_within_tolerance_fraction"] == 1.0
        and identical == len(pick)
        and checks["iq_nan_count"] == 0
        and checks["iq_inf_count"] == 0
        and checks["seeds_unique"]
        and checks["c1_has_interference_false"]
        and checks["c1_sir_is_plus_inf"]
        and checks["c1_inr_is_minus_inf"]
        and checks["c1_p_interf_zero"]
        and checks["splits_disjoint"]
        and checks["splits_cover_all"]
        and checks["design_matches_labels"]
        and checks["frames_per_class_per_snr_max"] - checks["frames_per_class_per_snr_min"] <= 1
    )
    return checks


def main() -> None:
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--config", type=Path, default=None)
    ap.add_argument("--n-jobs", type=int, default=-1)
    args = ap.parse_args()

    cfg = load_config(args.config)
    fpc = cfg.dataset.frames_per_class_quick if args.quick else cfg.dataset.frames_per_class
    out = data_dir(PROJECT_ROOT, args.quick)
    res_dir = ensure_dir(RESULTS_ROOT / "phase2" / "tables")
    design = build_design(cfg, fpc)
    log.info("Generating %d frames (%d per class) -> %s", len(design), fpc, out)

    with Timer() as t_gen:
        iq, labels = generate_all(design, cfg, args.n_jobs)
    # Chunks are returned in submission order, so row k of ``iq`` is frame_id k.
    if not np.array_equal(labels["frame_id"].to_numpy(), np.arange(len(design))):
        raise RuntimeError("frame order mismatch between IQ and labels")
    log.info("Built in %.1f s (%.2f ms/frame)", t_gen.elapsed, 1e3 * t_gen.elapsed / len(design))

    save_dataset(out, iq, labels, cfg)
    splits = stratified_split(labels, cfg.dataset.split, cfg.seed)
    save_splits(out / SPLITS_NAME, splits, cfg.seed, cfg.dataset.split)

    checks = run_checks(iq, labels, design, splits, cfg, out, np.random.default_rng(cfg.seed + 2))
    checks["mode"] = "quick" if args.quick else "full"
    checks["generation_seconds"] = t_gen.elapsed
    name = "dataset_checks_quick.json" if args.quick else "dataset_checks.json"
    save_json(checks, res_dir / name)
    log.info(
        "SNR max |err| %.2e dB, SIR max |err| %.2e dB, reproduced %d/%d identical",
        checks["snr_abs_error_max_db"],
        checks["sir_abs_error_max_db"],
        checks["reproduced_bit_identical"],
        checks["reproduced_frames"],
    )
    log.info("All dataset checks passed: %s", checks["all_passed"])


if __name__ == "__main__":
    main()
