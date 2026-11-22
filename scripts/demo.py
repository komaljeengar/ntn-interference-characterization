"""Live characterization demo on one frame.

Usage
-----
    python scripts/demo.py --frame-id 8615                  # a frame of the test split
    python scripts/demo.py --class wifi --snr 5 --sir 0      # a fresh scenario
    python scripts/demo.py --class strong --snr 10 --platform LEO --seed 42

Prints the characterization report next to the ground truth and saves the report-card figure
to ``results/phase5/demo/``.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import numpy as np  # noqa: E402

from ntn.characterization.ber import ber_theory  # noqa: E402
from ntn.characterization.engine import Characterizer  # noqa: E402
from ntn.characterization.throughput import acm_throughput, loss_percent  # noqa: E402
from ntn.classes import CLASS_KEYS  # noqa: E402
from ntn.config import PROJECT_ROOT, RESULTS_ROOT, load_config  # noqa: E402
from ntn.dataset.generator import generate_frame  # noqa: E402
from ntn.dataset.splits import load_splits  # noqa: E402
from ntn.dataset.storage import SPLITS_NAME, data_dir, load_iq, load_labels  # noqa: E402
from ntn.utils.io import ensure_dir, load_json  # noqa: E402
from ntn.viz.report_card import report_card  # noqa: E402
from ntn.viz.style import apply_style, save_figure  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument("--frame-id", type=int, help="frame of the dataset (test split recommended)")
    ap.add_argument("--class", dest="cls", choices=CLASS_KEYS, help="class of a fresh scenario")
    ap.add_argument("--snr", type=float, default=10.0, help="wideband SNR (dB) of a fresh scenario")
    ap.add_argument(
        "--sir", type=float, default=None, help="wideband SIR (dB); default: class range"
    )
    ap.add_argument("--platform", choices=("LEO", "MEO", "GEO", "HAPS", "UAV"), default=None)
    ap.add_argument("--seed", type=int, default=2024)
    args = ap.parse_args()
    if (args.frame_id is None) == (args.cls is None):
        ap.error("give either --frame-id or --class")

    cfg = load_config()
    apply_style()
    if args.frame_id is not None:
        d = data_dir(PROJECT_ROOT, False)
        lab = load_labels(d).set_index("frame_id").loc[args.frame_id].to_dict()
        if args.frame_id not in set(load_splits(d / SPLITS_NAME)["test"]):
            print("Note: this frame is not in the test split; the classifier may have seen it.")
        iq = load_iq(d, np.array([args.frame_id]))[0].astype(complex)
        name = f"frame_{args.frame_id}"
    else:
        iq, lab = generate_frame(
            args.seed,
            CLASS_KEYS.index(args.cls),
            args.snr,
            cfg,
            sir_db=args.sir,
            platform=args.platform,
        )
        name = f"{args.cls}_snr{args.snr:g}_sir{'class' if args.sir is None else f'{args.sir:g}'}_seed{args.seed}"

    primary = load_json(RESULTS_ROOT / "phase5" / "tables" / "p5_primary_estimator.json")[
        "primary_estimator"
    ]
    char = Characterizer(
        cfg,
        RESULTS_ROOT / "phase3" / "models" / "XGBoost.joblib",
        RESULTS_ROOT / "phase5" / "models" / "estimator_b.joblib",
        primary=primary,
    )
    res = char.characterize(iq, modulation=lab["modulation"])

    inr_t = lab["inr_inband_db"] if np.isfinite(lab["inr_inband_db"]) else -np.inf
    t_acm, names = acm_throughput(lab["sinr_inband_db"], cfg.signal.symbol_rate_hz)
    t_base, _ = acm_throughput(lab["snr_inband_db"], cfg.signal.symbol_rate_hz)
    truth = {
        "class_name": lab["class_name"],
        "inr_inband_db": inr_t,
        "sinr_inband_db": lab["sinr_inband_db"],
        "snr_inband_db": lab["snr_inband_db"],
        "i_db": 10 * np.log10(lab["p_interf"]) if lab["p_interf"] > 0 else -np.inf,
        "ber": float(ber_theory(lab["sinr_inband_db"], lab["modulation"], kind="esn0")),
        "modcod": str(names[0]),
        "tput_loss": float(loss_percent(t_acm[0], t_base[0])),
        "severity_true": lab["severity_true"],
    }

    print("=" * 78)
    print(f"NTN interference characterization: {name}")
    print("=" * 78)
    print(res.summary())
    print("-" * 78)
    print(
        f"Ground truth        : {lab['class_name']} ({lab.get('interferer_subtypes') or 'none'}), "
        f"platform {lab['platform']}, {lab['modulation'].upper()}"
    )
    print(
        f"                      in-band INR {inr_t:.1f} dB, SINR {lab['sinr_inband_db']:.1f} dB, "
        f"SNR {lab['snr_inband_db']:.1f} dB, severity {lab['severity_true']}"
    )
    out = ensure_dir(RESULTS_ROOT / "phase5" / "demo")
    fig = report_card(iq, res, cfg.signal.fs_hz, truth, f"Demo: {name}")
    save_figure(fig, out, f"report_card_{name}")
    print(f"Report card saved to {out / f'report_card_{name}.png'}")


if __name__ == "__main__":
    main()
