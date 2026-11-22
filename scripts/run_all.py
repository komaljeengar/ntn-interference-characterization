"""Reproduce the whole project from scratch: dataset, features, models, figures and reports.

Usage
-----
    python scripts/run_all.py --quick   # small dataset, end to end in a few minutes;
                                        # outputs go to results_quick/ (full results untouched)
    python scripts/run_all.py --full    # complete run (deep models dominate: about 35 min on
                                        # Apple MPS, longer on CPU only)

Each step runs as its own Python process. This keeps XGBoost and PyTorch, whose OpenMP runtimes
cannot share a process on macOS, apart, and it mirrors how the steps are run by hand.
"""

from __future__ import annotations

import argparse
import os
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def steps(quick: bool) -> list[list[str]]:
    q = ["--quick"] if quick else []
    return [
        ["scripts/phase1_signal_chain.py", *q],
        ["scripts/phase2_generate_dataset.py", *q],
        ["scripts/phase2_visualize_dataset.py", *q],
        ["scripts/phase3_extract_features.py", *q],
        ["scripts/phase3_train_classical.py", *q],
        ["scripts/phase4_train_deep.py", *q] + ([] if quick else ["--seeds", "3"]),
        ["scripts/phase4_compare_all.py", *q],
        ["scripts/phase5_characterize.py", *q],
        ["scripts/phase5_link_impact.py", *q],
        ["scripts/build_final_report.py"],
    ]


def main() -> None:
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    mode = ap.add_mutually_exclusive_group(required=True)
    mode.add_argument("--quick", action="store_true")
    mode.add_argument("--full", action="store_true")
    ap.add_argument(
        "--results-root",
        type=Path,
        default=None,
        help="output directory (default: results_quick/ for --quick, results/ for --full)",
    )
    args = ap.parse_args()

    env = dict(os.environ)
    root = args.results_root or (ROOT / ("results_quick" if args.quick else "results"))
    env["NTN_RESULTS_ROOT"] = str(Path(root).resolve())
    print(f"Results root: {env['NTN_RESULTS_ROOT']}")
    t_all = time.perf_counter()
    for cmd in steps(args.quick):
        t0 = time.perf_counter()
        print(f"\n=== {' '.join(cmd)} ===", flush=True)
        r = subprocess.run([sys.executable, *cmd], cwd=ROOT, env=env)
        if r.returncode != 0:
            sys.exit(f"Step failed ({r.returncode}): {' '.join(cmd)}")
        print(f"=== done in {time.perf_counter() - t0:.0f} s ===", flush=True)
    print(f"\nAll steps finished in {(time.perf_counter() - t_all) / 60:.1f} min")


if __name__ == "__main__":
    main()
