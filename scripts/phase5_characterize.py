"""Phase 5a: identification + interference power / INR / SINR estimation against ground truth.

Estimator A (class-aware spectral) is run with the predicted class (XGBoost, the deployed
pipeline), with the oracle class and class-agnostic; Estimator B is the feature regressor.
Everything runs on the Phase 2 test split; the validation split is used only to choose the
primary estimator. No PyTorch is imported (XGBoost and PyTorch cannot share a process on macOS).

Usage
-----
    python scripts/phase5_characterize.py [--quick]
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import joblib  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from joblib import Parallel, delayed  # noqa: E402
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch  # noqa: E402

from ntn.characterization.engine import Characterizer  # noqa: E402
from ntn.characterization.ml_estimator import (  # noqa: E402
    INR_FLOOR_DB,
    MLEstimator,
    make_targets,
    out_of_fold_proba,
    stack_inputs,
)
from ntn.characterization.power_estimation import EstimatorParams, estimate_batch  # noqa: E402
from ntn.classes import CLASS_LABELS, N_CLASSES  # noqa: E402
from ntn.config import PROJECT_ROOT, RESULTS_ROOT, Config, load_config  # noqa: E402
from ntn.dataset.splits import load_splits  # noqa: E402
from ntn.dataset.storage import SPLITS_NAME, data_dir, load_iq, load_labels  # noqa: E402
from ntn.utils.io import ensure_dir, load_json, save_json  # noqa: E402
from ntn.utils.logging import get_logger  # noqa: E402
from ntn.utils.timing import Timer  # noqa: E402
from ntn.viz.report_card import report_card  # noqa: E402
from ntn.viz.style import OKABE_ITO, apply_style, save_figure  # noqa: E402

log = get_logger("phase5")
CLASS_COLORS = OKABE_ITO + ["#999999"]
VARIANTS = {
    "A_pred": "A, predicted class",
    "A_oracle": "A, oracle class",
    "A_agnostic": "A, class-agnostic",
    "B": "B, regressor",
}
SNR_GROUPS = [(-20, -14), (-12, -6), (-4, 2), (4, 10), (12, 20)]
I_FLOOR_REL_DB = -40.0  # estimated interference below P_tot - 40 dB is reported as that floor


def to_markdown(df: pd.DataFrame, floatfmt: str = ".3g") -> str:
    cols = [str(c) for c in df.columns]

    def fmt(v):
        return format(float(v), floatfmt) if isinstance(v, (float, np.floating)) else str(v)

    lines = ["| " + " | ".join(cols) + " |", "|" + "|".join("---" for _ in cols) + "|"]
    lines += ["| " + " | ".join(fmt(v) for v in row) + " |" for row in df.itertuples(index=False)]
    return "\n".join(lines) + "\n"


def save_table(df, out, name):
    df.to_csv(out / f"{name}.csv", index=False)
    (out / f"{name}.md").write_text(to_markdown(df), encoding="utf-8")


def run_estimator_a(iq, sig, class_ids, conf, n_jobs=-1, chunk=300):
    """Estimator A over many frames in parallel; ``class_ids`` None -> class-agnostic."""
    idx = [slice(a, a + chunk) for a in range(0, len(iq), chunk)]
    parts = Parallel(n_jobs=n_jobs)(
        delayed(estimate_batch)(
            iq[s],
            sig,
            None if class_ids is None else class_ids[s],
            None if conf is None else conf[s],
            EstimatorParams(),
        )
        for s in idx
    )
    return pd.DataFrame([r for p in parts for r in p])


def truth_frame(lab: pd.DataFrame, p_tot: np.ndarray) -> pd.DataFrame:
    inr = lab.inr_inband_db.to_numpy(float)
    return pd.DataFrame(
        {
            "i_db_true": 10 * np.log10(np.where(lab.p_interf > 0, lab.p_interf, np.nan)),
            "inr_ib_true": np.maximum(np.where(np.isfinite(inr), inr, INR_FLOOR_DB), INR_FLOOR_DB),
            "sinr_ib_true": lab.sinr_inband_db.to_numpy(float),
            "snr_ib_true": lab.snr_inband_db.to_numpy(float),
            "p_total": p_tot,
        }
    )


def a_to_common(est: pd.DataFrame, p_tot: np.ndarray, prefix: str) -> pd.DataFrame:
    """Estimator A output in the common comparison units."""
    i_floor = p_tot * 10 ** (I_FLOOR_REL_DB / 10)
    return pd.DataFrame(
        {
            f"{prefix}_i_db": 10 * np.log10(np.maximum(est.i_est.to_numpy(), i_floor)),
            f"{prefix}_inr_ib": np.maximum(est.inr_inband_est_db.to_numpy(), INR_FLOOR_DB),
            f"{prefix}_sinr_ib": est.sinr_inband_est_db.to_numpy(),
            f"{prefix}_snr_ib": est.snr_inband_est_db.to_numpy(),
            f"{prefix}_strategy": est.strategy.to_numpy(),
        }
    )


def b_to_common(pred: pd.DataFrame, p_tot: np.ndarray) -> pd.DataFrame:
    return pd.DataFrame(
        {
            "B_i_db": 10 * np.log10(p_tot) + pred.i_frac_db.to_numpy(),
            "B_inr_ib": np.maximum(pred.inr_inband_db.to_numpy(), INR_FLOOR_DB),
            "B_sinr_ib": pred.sinr_inband_db.to_numpy(),
            "B_snr_ib": pred.snr_inband_db.to_numpy(),
        }
    )


def err_metrics(est: np.ndarray, true: np.ndarray) -> dict:
    m = np.isfinite(est) & np.isfinite(true)
    e, t = est[m] - true[m], true[m]
    ss_tot = np.sum((t - t.mean()) ** 2)
    return {
        "n": int(m.sum()),
        "mae_db": float(np.mean(np.abs(e))),
        "rmse_db": float(np.sqrt(np.mean(e**2))),
        "bias_db": float(np.mean(e)),
        "median_abs_db": float(np.median(np.abs(e))),
        "r2": float(1 - np.sum(e**2) / ss_tot) if ss_tot > 0 else float("nan"),
        "within_1db_pct": float(100 * np.mean(np.abs(e) <= 1)),
        "within_3db_pct": float(100 * np.mean(np.abs(e) <= 3)),
    }


QUANTITIES = {
    "i_power": ("i_db", "i_db_true", "has_i"),
    "inr_inband": ("inr_ib", "inr_ib_true", "all"),
    "sinr_inband": ("sinr_ib", "sinr_ib_true", "all"),
}


def accuracy_table(res: pd.DataFrame) -> pd.DataFrame:
    rows = []
    groups = [("all", np.ones(len(res), bool))]
    groups += [(CLASS_LABELS[c], (res.class_id == c).to_numpy()) for c in range(N_CLASSES)]
    groups += [
        (f"SNR {lo:+d}..{hi:+d} dB", res.snr_db.between(lo, hi).to_numpy()) for lo, hi in SNR_GROUPS
    ]
    for q, (col, tcol, scope) in QUANTITIES.items():
        for v in VARIANTS:
            for gname, gmask in groups:
                m = gmask & (res.has_interference.to_numpy() if scope == "has_i" else True)
                if m.sum() == 0:
                    continue
                rows.append(
                    {
                        "quantity": q,
                        "estimator": v,
                        "group": gname,
                        **err_metrics(
                            res.loc[m, f"{v}_{col}"].to_numpy(float),
                            res.loc[m, tcol].to_numpy(float),
                        ),
                    }
                )
    return pd.DataFrame(rows)


def truth_for_card(row, sig) -> dict:
    """Ground-truth values for the report-card table (link quantities from the true SINR)."""
    from ntn.characterization.ber import ber_theory
    from ntn.characterization.throughput import acm_throughput, loss_percent

    t_acm, names = acm_throughput(row.sinr_inband_db, sig.symbol_rate_hz)
    t_base, _ = acm_throughput(row.snr_inband_db, sig.symbol_rate_hz)
    return {
        "class_name": row.class_name,
        "inr_inband_db": row.inr_inband_db if np.isfinite(row.inr_inband_db) else -np.inf,
        "sinr_inband_db": row.sinr_inband_db,
        "snr_inband_db": row.snr_inband_db,
        "i_db": 10 * np.log10(row.p_interf) if row.p_interf > 0 else -np.inf,
        "ber": float(ber_theory(row.sinr_inband_db, row.modulation, kind="esn0")),
        "modcod": str(names[0]),
        "tput_loss": float(loss_percent(t_acm[0], t_base[0])),
        "severity_true": row.severity_true,
    }


# ---------------------------------------------------------------------------------------
# Figures
# ---------------------------------------------------------------------------------------


def fig_scatter(res, col, tcol, scope, title, unit_label, name, out, lims):
    sub = res[res.has_interference] if scope == "has_i" else res
    fig, axs = plt.subplots(1, 2, figsize=(14, 6.3), layout="constrained")
    for ax, v in zip(axs, ("A_pred", "B")):
        for c in range(N_CLASSES):
            s = sub[sub.class_id == c]
            if len(s):
                ax.scatter(
                    s[tcol],
                    s[f"{v}_{col}"],
                    s=4,
                    alpha=0.35,
                    color=CLASS_COLORS[c],
                    label=CLASS_LABELS[c],
                    rasterized=True,
                )
        ax.plot(lims, lims, "k-", lw=1, label="y = x")
        ax.plot(lims, np.array(lims) + 3, "k:", lw=0.8)
        ax.plot(lims, np.array(lims) - 3, "k:", lw=0.8, label="±3 dB")
        m = err_metrics(sub[f"{v}_{col}"].to_numpy(float), sub[tcol].to_numpy(float))
        ax.text(
            0.02,
            0.98,
            f"MAE {m['mae_db']:.2f} dB\nRMSE {m['rmse_db']:.2f} dB\n"
            f"bias {m['bias_db']:+.2f} dB\nR² {m['r2']:.3f}\nwithin ±3 dB {m['within_3db_pct']:.1f} %",
            transform=ax.transAxes,
            va="top",
            fontsize=9,
            bbox=dict(fc="white", ec="0.7", alpha=0.9),
        )
        ax.set_xlim(lims)
        ax.set_ylim(lims)
        ax.set_aspect("equal")
        ax.set_xlabel(f"True {unit_label}")
        ax.set_ylabel(f"Estimated {unit_label}")
        ax.set_title(f"Estimator {VARIANTS[v]}")
    axs[1].legend(loc="lower right", fontsize=7.5, markerscale=3)
    fig.suptitle(title)
    save_figure(fig, out, name)


def fig_error_vs_snr(res, out):
    fig, axs = plt.subplots(2, N_CLASSES, figsize=(26, 8.5), sharey="row", layout="constrained")
    labels = [f"{lo}..{hi}" for lo, hi in SNR_GROUPS]
    for r, (col, tcol, lab) in enumerate(
        (
            ("inr_ib", "inr_ib_true", "In-band INR error (dB)"),
            ("sinr_ib", "sinr_ib_true", "In-band SINR error (dB)"),
        )
    ):
        for c in range(N_CLASSES):
            ax = axs[r, c]
            s = res[res.class_id == c]
            data = [
                (
                    s.loc[s.snr_db.between(lo, hi), f"A_pred_{col}"]
                    - s.loc[s.snr_db.between(lo, hi), tcol]
                ).to_numpy()
                for lo, hi in SNR_GROUPS
            ]
            bp = ax.boxplot(data, showfliers=False, patch_artist=True, widths=0.6)
            for p in bp["boxes"]:
                p.set_facecolor(CLASS_COLORS[c])
                p.set_alpha(0.6)
            for med in bp["medians"]:
                med.set_color("k")
            ax.axhline(0, color="0.3", lw=0.8)
            ax.set_xticks(range(1, 6), labels, rotation=45, fontsize=8)
            if r == 0:
                ax.set_title(CLASS_LABELS[c])
            if c == 0:
                ax.set_ylabel(lab)
            if r == 1:
                ax.set_xlabel("SNR group (dB)")
    fig.suptitle(
        "Estimation error vs SNR per class, Estimator A with predicted class "
        "(boxes: quartiles, whiskers 1.5 IQR, outliers hidden)"
    )
    save_figure(fig, out, "p5_fig04_error_vs_snr_per_class")


def fig_cdf(res, out):
    fig, axs = plt.subplots(1, 3, figsize=(17, 5), layout="constrained")
    cols = {
        "A_pred": OKABE_ITO[0],
        "A_oracle": OKABE_ITO[2],
        "A_agnostic": OKABE_ITO[3],
        "B": OKABE_ITO[1],
    }
    for ax, (q, (col, tcol, scope)) in zip(axs, QUANTITIES.items()):
        sub = res[res.has_interference] if scope == "has_i" else res
        for v, c in cols.items():
            e = np.sort(np.abs(sub[f"{v}_{col}"] - sub[tcol]).to_numpy())
            ax.plot(e, np.arange(1, len(e) + 1) / len(e) * 100, color=c, label=VARIANTS[v])
        ax.set_xscale("symlog", linthresh=1)
        ax.set_xlim(0, 60)
        ax.axvline(1, color="0.6", ls=":")
        ax.axvline(3, color="0.6", ls=":")
        ax.set_xlabel("|Estimation error| (dB)")
        ax.set_ylabel("Frames (%)")
        ax.set_title(
            {
                "i_power": "Interference power (C2-C8)",
                "inr_inband": "In-band INR",
                "sinr_inband": "In-band SINR",
            }[q]
        )
        ax.legend(loc="lower right")
    fig.suptitle(
        "Cumulative distribution of the absolute estimation error (test set; dotted: 1 and 3 dB)"
    )
    save_figure(fig, out, "p5_fig05_error_cdf")


def fig_mae_bars(acc, out):
    fig, axs = plt.subplots(1, 3, figsize=(19, 5.2), layout="constrained")
    cols = {
        "A_pred": OKABE_ITO[0],
        "A_oracle": OKABE_ITO[2],
        "A_agnostic": OKABE_ITO[3],
        "B": OKABE_ITO[1],
    }
    names = [CLASS_LABELS[c] for c in range(N_CLASSES)]
    for ax, q in zip(axs, QUANTITIES):
        x = np.arange(N_CLASSES)
        for k, (v, c) in enumerate(cols.items()):
            s = acc[(acc.quantity == q) & (acc.estimator == v)].set_index("group").reindex(names)
            ax.bar(x + (k - 1.5) * 0.2, s.mae_db.to_numpy(), width=0.2, color=c, label=VARIANTS[v])
        ax.set_xticks(x, [n.replace(" ", "\n", 1) for n in names], fontsize=8)
        ax.set_ylabel("MAE (dB)")
        ax.set_title(
            {
                "i_power": "Interference power",
                "inr_inband": "In-band INR",
                "sinr_inband": "In-band SINR",
            }[q]
        )
    axs[0].legend(loc="upper left", fontsize=8)
    fig.suptitle(
        "Mean absolute error per class for each estimator variant "
        "(oracle vs predicted class shows the value of classification)"
    )
    save_figure(fig, out, "p5_fig06_mae_per_class_by_estimator")


def fig_error_propagation(res, out):
    fig, axs = plt.subplots(1, 2, figsize=(15, 5.2), layout="constrained")
    e = (res.A_pred_sinr_ib - res.sinr_ib_true).abs()
    ok = res.pred_class == res.class_id
    data_ok = [e[(res.class_id == c) & ok].to_numpy() for c in range(N_CLASSES)]
    data_bad = [e[(res.class_id == c) & ~ok].to_numpy() for c in range(N_CLASSES)]
    x = np.arange(N_CLASSES)
    for d, off, col, lab in (
        (data_ok, -0.2, OKABE_ITO[2], "correctly classified"),
        (data_bad, 0.2, OKABE_ITO[1], "misclassified"),
    ):
        bp = axs[0].boxplot(
            [v if len(v) else [np.nan] for v in d],
            positions=x + off,
            widths=0.35,
            showfliers=False,
            patch_artist=True,
        )
        for p in bp["boxes"]:
            p.set_facecolor(col)
            p.set_alpha(0.6)
        axs[0].plot([], [], "s", color=col, label=lab)
    axs[0].set_xticks(
        x, [CLASS_LABELS[c].replace(" ", "\n", 1) for c in range(N_CLASSES)], fontsize=8
    )
    axs[0].set_ylabel("|SINR error| (dB), Estimator A")
    axs[0].set_title("In-band SINR error by true class")
    axs[0].legend()
    for lab, mask, col in (("correct", ok, OKABE_ITO[2]), ("misclassified", ~ok, OKABE_ITO[1])):
        v = np.sort(e[mask].to_numpy())
        axs[1].plot(
            v,
            np.arange(1, len(v) + 1) / len(v) * 100,
            color=col,
            label=f"{lab} (n={mask.sum()}, MAE {v.mean():.2f} dB)",
        )
    eo = np.sort((res.A_oracle_sinr_ib - res.sinr_ib_true).abs().to_numpy())
    axs[1].plot(
        eo,
        np.arange(1, len(eo) + 1) / len(eo) * 100,
        color=OKABE_ITO[0],
        ls="--",
        label=f"oracle class, all frames (MAE {eo.mean():.2f} dB)",
    )
    axs[1].set_xscale("symlog", linthresh=1)
    axs[1].set_xlim(0, 60)
    axs[1].set_xlabel("|SINR error| (dB)")
    axs[1].set_ylabel("Frames (%)")
    axs[1].set_title("Error CDF: correct vs misclassified")
    axs[1].legend(loc="lower right")
    fig.suptitle("Error propagation from identification to SINR estimation (test set)")
    save_figure(fig, out, "p5_fig15_error_propagation")


def fig_pipeline(example: dict, out):
    fig, ax = plt.subplots(figsize=(17, 3.3))
    ax.set_xlim(0, 17)
    ax.set_ylim(1.2, 3.75)
    ax.axis("off")
    stages = [
        ("Received frame\n1024 IQ samples\n(204.8 µs)", example["frame"], OKABE_ITO[5]),
        ("Preprocess +\n84 features", example["features"], OKABE_ITO[2]),
        ("Identification\nXGBoost", example["ident"], OKABE_ITO[4]),
        ("Noise floor\n(guard bands)", example["noise"], OKABE_ITO[0]),
        ("Signal fit +\ninterference mask", example["powers"], OKABE_ITO[0]),
        ("INR / SINR\n(in-band)", example["ratios"], OKABE_ITO[0]),
        ("Link impact\nBER, ACM, SE", example["link"], OKABE_ITO[3]),
        ("Severity", example["severity"], OKABE_ITO[1]),
    ]
    w = 1.85
    for k, (txt, val, col) in enumerate(stages):
        x = 0.15 + k * 2.1
        ax.add_patch(
            FancyBboxPatch(
                (x, 2.2),
                w,
                1.4,
                boxstyle="round,pad=0.03,rounding_size=0.12",
                fc=col + "22",
                ec=col,
                lw=1.5,
            )
        )
        ax.text(x + w / 2, 2.9, txt, ha="center", va="center", fontsize=8.6)
        ax.text(
            x + w / 2,
            1.95,
            val,
            ha="center",
            va="top",
            fontsize=7.8,
            color="0.15",
            bbox=dict(fc="white", ec="0.75", boxstyle="round,pad=0.25"),
        )
        if k < len(stages) - 1:
            ax.add_patch(
                FancyArrowPatch(
                    (x + w, 2.9), (x + 2.1, 2.9), arrowstyle="-|>", mutation_scale=11, color="0.3"
                )
            )
    ax.set_title(
        f"End-to-end characterization pipeline with values for test frame {example['frame_id']} "
        f"(true: {example['truth']})",
        fontsize=11,
    )
    save_figure(fig, out, "p5_fig17_pipeline_example")


# ---------------------------------------------------------------------------------------


def main() -> None:
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--config", type=Path, default=None)
    args = ap.parse_args()
    cfg: Config = load_config(args.config)
    apply_style()
    root = RESULTS_ROOT / "phase5"
    fig_dir, tab_dir, mdl_dir = (ensure_dir(root / s) for s in ("figures", "tables", "models"))
    p3m = RESULTS_ROOT / "phase3" / "models"

    d = data_dir(PROJECT_ROOT, args.quick)
    labels = load_labels(d)
    splits = load_splits(d / SPLITS_NAME)
    z = np.load(d / "features_v1.npz")
    X_all, y_all = z["X"], z["y"]
    tr, va, te = splits["train"], splits["val"], splits["test"]
    iq_va, iq_te = load_iq(d, va), load_iq(d, te)
    sig = cfg.signal

    # 1. Identification (XGBoost probabilities exported in Phase 3).
    proba_va = np.load(p3m / "XGBoost_val_proba.npy")
    proba_te = np.load(p3m / "XGBoost_test_proba.npy")
    pred_va, pred_te = proba_va.argmax(1), proba_te.argmax(1)
    conf_te = proba_te.max(1)
    log.info("Identification accuracy on test: %.4f", np.mean(pred_te == y_all[te]))

    # 2. Estimator A variants.
    timers = {}
    with Timer() as t:
        a_pred = run_estimator_a(iq_te, sig, pred_te, conf_te)
    timers["A_pred_ms_per_frame"] = 1e3 * t.elapsed / len(te)
    a_oracle = run_estimator_a(iq_te, sig, y_all[te], None)
    a_agn = run_estimator_a(iq_te, sig, None, None)
    a_pred_va = run_estimator_a(iq_va, sig, pred_va, proba_va.max(1))
    log.info("Estimator A done (%.2f ms/frame per worker batch)", timers["A_pred_ms_per_frame"])

    # 3. Estimator B.
    p_tot = {
        k: np.mean(np.abs(load_iq(d, ids)) ** 2, axis=1) if k == "train" else None
        for k, ids in (("train", tr),)
    }
    p_tot["val"] = np.mean(np.abs(iq_va) ** 2, axis=1)
    p_tot["test"] = np.mean(np.abs(iq_te) ** 2, axis=1)
    oof_path = mdl_dir / "xgb_oof_train_proba.npy"
    if oof_path.exists() and len(np.load(oof_path)) == len(tr):
        oof = np.load(oof_path)
    else:
        best = load_json(RESULTS_ROOT / "phase3" / "tables" / "p3_metrics_XGBoost.json")[
            "best_params"
        ]
        log.info("Out-of-fold class probabilities on train (5 folds)")
        oof = out_of_fold_proba(
            X_all[tr],
            y_all[tr],
            {k: best[k] for k in ("max_depth", "learning_rate", "n_estimators")},
            cfg.seed,
        )
        np.save(oof_path, oof)
    lab_tr, lab_va, lab_te = labels.iloc[tr], labels.iloc[va], labels.iloc[te]
    Y_tr, Y_va = make_targets(lab_tr, p_tot["train"]), make_targets(lab_va, p_tot["val"])
    reg = MLEstimator.fit(
        stack_inputs(X_all[tr], oof), Y_tr, stack_inputs(X_all[va], proba_va), Y_va, cfg.seed
    )
    joblib.dump(reg, mdl_dir / "estimator_b.joblib")
    b_te = reg.predict(stack_inputs(X_all[te], proba_te))
    b_va = reg.predict(stack_inputs(X_all[va], proba_va))
    log.info("Estimator B trained")

    # 4. Results tables.
    def assemble(lab, ptot, pred, conf, parts):
        base = lab[
            [
                "frame_id",
                "class_id",
                "class_name",
                "snr_db",
                "sir_db",
                "has_interference",
                "modulation",
                "platform",
                "interferer_types",
                "interferer_subtypes",
                "inr_inband_db",
                "sinr_inband_db",
                "snr_inband_db",
                "sinr_loss_db",
                "severity_true",
                "p_signal",
                "p_interf",
                "p_noise",
            ]
        ].reset_index(drop=True)
        out = pd.concat([base, truth_frame(lab.reset_index(drop=True), ptot)], axis=1)
        out["pred_class"] = pred
        out["pred_class_name"] = [CLASS_LABELS[int(c)] for c in pred]
        out["confidence"] = conf
        for p in parts:
            out = pd.concat([out, p.reset_index(drop=True)], axis=1)
        return out

    res = assemble(
        lab_te,
        p_tot["test"],
        pred_te,
        conf_te,
        [
            a_to_common(a_pred, p_tot["test"], "A_pred"),
            a_to_common(a_oracle, p_tot["test"], "A_oracle"),
            a_to_common(a_agn, p_tot["test"], "A_agnostic"),
            b_to_common(b_te, p_tot["test"]),
        ],
    )
    top3 = np.argsort(proba_te, axis=1)[:, ::-1][:, :3]
    res["top3"] = [
        "; ".join(f"{CLASS_LABELS[k]} {100 * proba_te[i, k]:.1f}%" for k in row)
        for i, row in enumerate(top3)
    ]
    res_va = assemble(
        lab_va,
        p_tot["val"],
        pred_va,
        proba_va.max(1),
        [a_to_common(a_pred_va, p_tot["val"], "A_pred"), b_to_common(b_va, p_tot["val"])],
    )

    # Primary estimator for the link-impact stage: lower validation in-band SINR MAE.
    val_mae = {
        v: err_metrics(res_va[f"{v}_sinr_ib"].to_numpy(), res_va.sinr_ib_true.to_numpy())["mae_db"]
        for v in ("A_pred", "B")
    }
    val_mae_inr = {
        v: err_metrics(res_va[f"{v}_inr_ib"].to_numpy(), res_va.inr_ib_true.to_numpy())["mae_db"]
        for v in ("A_pred", "B")
    }
    primary = min(val_mae, key=val_mae.get)
    save_json(
        {
            "primary_estimator": primary,
            "selected_by": "validation in-band SINR MAE",
            "val_sinr_mae_db": val_mae,
            "val_inr_mae_db": val_mae_inr,
            "identification_accuracy_test": float(np.mean(pred_te == y_all[te])),
            **timers,
        },
        tab_dir / "p5_primary_estimator.json",
    )
    log.info("Primary estimator: %s (val SINR MAE %s)", primary, val_mae)
    res.to_csv(tab_dir / "p5_characterization_results.csv", index=False, float_format="%.5g")

    acc = accuracy_table(res)
    save_table(acc, tab_dir, "p5_table_estimation_accuracy")
    summary = acc[acc.group == "all"][
        [
            "quantity",
            "estimator",
            "n",
            "mae_db",
            "rmse_db",
            "bias_db",
            "r2",
            "within_1db_pct",
            "within_3db_pct",
        ]
    ]
    save_table(summary, tab_dir, "p5_table_estimation_summary")

    # 5. Figures.
    fig_scatter(
        res,
        "i_db",
        "i_db_true",
        "has_i",
        "Estimated vs true interference power (wideband, C2-C8, test set)",
        "interference power (dB, linear units = frame power)",
        "p5_fig01_interference_power_scatter",
        fig_dir,
        (-35, 25),
    )
    fig_scatter(
        res,
        "inr_ib",
        "inr_ib_true",
        "all",
        "Estimated vs true in-band INR (floor -30 dB; C1 true value = floor)",
        "in-band INR (dB)",
        "p5_fig02_inr_scatter",
        fig_dir,
        (-32, 50),
    )
    fig_scatter(
        res,
        "sinr_ib",
        "sinr_ib_true",
        "all",
        "Estimated vs true in-band SINR (Es/(I+N0) after the matched filter)",
        "in-band SINR (dB)",
        "p5_fig03_sinr_scatter",
        fig_dir,
        (-35, 35),
    )
    fig_error_vs_snr(res, fig_dir)
    fig_cdf(res, fig_dir)
    fig_mae_bars(acc, fig_dir)
    fig_error_propagation(res, fig_dir)

    # 6. Report cards (one test frame per class at SNR +10 dB) and the pipeline example.
    char = Characterizer(
        cfg, p3m / "XGBoost.joblib", mdl_dir / "estimator_b.joblib", primary=primary
    )
    rng = np.random.default_rng(cfg.seed)
    example = None
    for c in range(N_CLASSES):
        # Frames at +10 dB (or the nearest SNR present, for the small quick split).
        in_class = res[res.class_id == c]
        snr_pick = in_class.snr_db.iloc[(in_class.snr_db - 10).abs().argmin()]
        cand = in_class.index[in_class.snr_db == snr_pick].to_numpy()
        k = int(rng.choice(cand))
        row = res.loc[k]
        r = char.characterize(iq_te[k], modulation=row.modulation)
        truth = truth_for_card(row, sig)
        fig = report_card(
            iq_te[k],
            r,
            sig.fs_hz,
            truth,
            f"Report card, test frame {int(row.frame_id)} ({row.class_name}, SNR {row.snr_db:+.0f} dB)",
        )
        save_figure(fig, fig_dir, f"p5_fig16_report_card_c{c + 1}")
        if c == 1:
            example = {
                "frame_id": int(row.frame_id),
                "frame": f"SNR {row.snr_db:+.0f} dB\nmod {row.modulation.upper()}",
                "features": "84-dim vector\n(0.2 ms)",
                "ident": f"{r.class_name.split(' ', 1)[1]}\n{100 * r.confidence:.1f} %",
                "noise": f"N0 -> N = {10 * np.log10(r.n_power):.1f} dB",
                "powers": f"S {10 * np.log10(r.s_power):.1f} dB\nI {10 * np.log10(max(r.i_power, 1e-30)):.1f} dB",
                "ratios": f"INR {r.inr_inband_db:.1f} dB\nSINR {r.sinr_inband_db:.1f} dB",
                "link": f"BER {r.ber:.1e}\n{r.acm_modcod}",
                "severity": f"{r.severity}\n(loss {r.sinr_loss_db:.1f} dB)",
                "truth": f"{row.class_name}, INR {row.inr_inband_db:.1f} dB, SINR {row.sinr_inband_db:.1f} dB, "
                f"{row.severity_true}",
            }
    fig_pipeline(example, fig_dir)
    log.info("Done")


if __name__ == "__main__":
    main()
