"""Phase 3b: tune, train and evaluate KNN, SVM, Random Forest and XGBoost on the features.

Usage
-----
    python scripts/phase3_train_classical.py [--quick] [--models KNN SVM RF XGBoost]

Hyperparameters are selected on the validation split; the test split is used once at the end.
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import joblib  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from sklearn.manifold import TSNE  # noqa: E402
from sklearn.metrics import f1_score  # noqa: E402
from sklearn.preprocessing import StandardScaler  # noqa: E402

from ntn.classes import CLASS_LABELS, N_CLASSES  # noqa: E402
from ntn.config import PROJECT_ROOT, RESULTS_ROOT, load_config  # noqa: E402
from ntn.dataset.splits import load_splits  # noqa: E402
from ntn.dataset.storage import SPLITS_NAME, data_dir  # noqa: E402
from ntn.features.extract import FEATURE_GROUPS  # noqa: E402
from ntn.models.classical import MODEL_NAMES, TUNERS, TuningResult  # noqa: E402
from ntn.models.evaluate import evaluate_predictions, per_class_report, per_snr_frame  # noqa: E402
from ntn.utils.io import ensure_dir, load_json, save_json  # noqa: E402
from ntn.utils.logging import get_logger  # noqa: E402
from ntn.viz.ml_plots import (  # noqa: E402
    MODEL_COLORS,
    plot_class_f1_heatmap,
    plot_confusion,
    plot_metric_vs_snr,
)
from ntn.viz.style import OKABE_ITO, apply_style, save_figure  # noqa: E402

log = get_logger("phase3")
CLASS_COLORS = OKABE_ITO + ["#999999"]


def to_markdown(df: pd.DataFrame, floatfmt: str = ".4g") -> str:
    cols = [str(c) for c in df.columns]

    def fmt(v):
        return format(float(v), floatfmt) if isinstance(v, (float, np.floating)) else str(v)

    lines = ["| " + " | ".join(cols) + " |", "|" + "|".join("---" for _ in cols) + "|"]
    lines += ["| " + " | ".join(fmt(v) for v in row) + " |" for row in df.itertuples(index=False)]
    return "\n".join(lines) + "\n"


def save_table(df: pd.DataFrame, out: Path, name: str) -> None:
    df.to_csv(out / f"{name}.csv", index=False)
    (out / f"{name}.md").write_text(to_markdown(df), encoding="utf-8")


def load_data(quick: bool):
    d = data_dir(PROJECT_ROOT, quick)
    z = np.load(d / "features_v1.npz", allow_pickle=False)
    splits = load_splits(d / SPLITS_NAME)
    fid = z["frame_id"]
    if not np.array_equal(fid, np.arange(len(fid))):
        raise RuntimeError("features must be ordered by frame_id")
    parts = {k: (z["X"][ids], z["y"][ids], z["snr"][ids], ids) for k, ids in splits.items()}
    return parts, [str(n) for n in z["feature_names"]]


# ---------------------------------------------------------------------------------------
# Figures
# ---------------------------------------------------------------------------------------


def _feature_note(name: str) -> str:
    """Group name, plus the frequency range for the 32 log-PSD band features."""
    if name.startswith("logpsd_band"):
        k = int(name[-2:])
        lo = -2.5 + 5.0 * k / 32
        return f"spectral, {lo:+.2f} to {lo + 5.0 / 32:+.2f} MHz"
    return FEATURE_GROUPS[name]


def fig_feature_distributions(X, y, names, importance, out):
    top = np.argsort(importance)[::-1][:10]
    fig, axs = plt.subplots(2, 5, figsize=(18, 7.5))
    for ax, j in zip(axs.ravel(), top):
        data = [X[y == c, j] for c in range(N_CLASSES)]
        bp = ax.boxplot(data, showfliers=False, patch_artist=True, widths=0.6)
        for patch, col in zip(bp["boxes"], CLASS_COLORS):
            patch.set_facecolor(col)
            patch.set_alpha(0.75)
        for med in bp["medians"]:
            med.set_color("black")
        ax.set_xticks(range(1, N_CLASSES + 1), [f"C{c + 1}" for c in range(N_CLASSES)], fontsize=8)
        ax.set_title(f"{names[j]}\n({_feature_note(names[j])})", fontsize=9.5)
        ax.set_ylabel("Feature value")
    fig.suptitle(
        "Per-class distributions of the 10 most important features (RF impurity), "
        "training set, all SNRs (whiskers 1.5 IQR, no outliers)"
    )
    fig.tight_layout()
    save_figure(fig, out, "p3_fig01_feature_distributions")


def fig_correlation(X, names, out):
    c = np.corrcoef(X, rowvar=False)
    fig, ax = plt.subplots(figsize=(14, 12.5))
    im = ax.imshow(c, cmap="RdBu_r", vmin=-1, vmax=1)
    ax.set_xticks(range(len(names)), names, rotation=90, fontsize=5)
    ax.set_yticks(range(len(names)), names, fontsize=5)
    ax.grid(False)
    bounds = np.cumsum(
        pd.Series([FEATURE_GROUPS[n] for n in names])
        .value_counts(sort=False)
        .reindex(["statistical", "cumulant", "spectral", "time-frequency"])
        .values
    )
    for b in bounds[:-1]:
        ax.axhline(b - 0.5, color="k", lw=0.8)
        ax.axvline(b - 0.5, color="k", lw=0.8)
    plt.colorbar(im, ax=ax, shrink=0.8).set_label("Pearson correlation")
    ax.set_title(
        "Feature correlation matrix (training set); black lines separate the groups: "
        "statistical | cumulant | spectral | time-frequency"
    )
    save_figure(fig, out, "p3_fig02_feature_correlation")


def fig_tsne(X_tr, X_te, y_te, snr_te, seed, out):
    scaler = StandardScaler().fit(X_tr)
    rng = np.random.default_rng(seed)
    fig, axs = plt.subplots(1, 2, figsize=(15, 6.8))
    for ax, (title, mask) in zip(
        axs,
        [
            ("Test set, SNR ≥ +10 dB", snr_te >= 10),
            ("Test set, all SNRs", np.ones_like(snr_te, bool)),
        ],
    ):
        idx = np.where(mask)[0]
        if len(idx) > 3000:
            idx = np.sort(rng.choice(idx, 3000, replace=False))
        emb = TSNE(n_components=2, perplexity=30, init="pca", random_state=seed).fit_transform(
            scaler.transform(X_te[idx])
        )
        for c in range(N_CLASSES):
            m = y_te[idx] == c
            ax.scatter(
                emb[m, 0], emb[m, 1], s=5, alpha=0.7, color=CLASS_COLORS[c], label=CLASS_LABELS[c]
            )
        ax.set_title(f"{title} ({len(idx)} frames)")
        ax.set_xlabel("t-SNE dimension 1")
        ax.set_ylabel("t-SNE dimension 2")
    axs[1].legend(loc="center left", bbox_to_anchor=(1.0, 0.5), markerscale=3)
    fig.suptitle("t-SNE embedding of the standardised feature vectors")
    fig.tight_layout()
    save_figure(fig, out, "p3_fig03_tsne")


def fig_importance(rf, xgb, names, out):
    fig, axs = plt.subplots(1, 2, figsize=(15, 7))
    imp_rf = rf.named_steps["clf"].feature_importances_
    booster = xgb.named_steps["clf"].get_booster()
    gain = booster.get_score(importance_type="gain")
    imp_xgb = np.array([gain.get(f"f{i}", 0.0) for i in range(len(names))])
    imp_xgb = imp_xgb / imp_xgb.sum()
    for ax, imp, title, col in (
        (axs[0], imp_rf, "Random Forest (mean impurity decrease)", OKABE_ITO[2]),
        (axs[1], imp_xgb, "XGBoost (normalised total gain)", OKABE_ITO[0]),
    ):
        top = np.argsort(imp)[::-1][:20][::-1]
        ax.barh([f"{names[j]} ({FEATURE_GROUPS[names[j]][:4]}.)" for j in top], imp[top], color=col)
        ax.set_xlabel("Relative importance")
        ax.set_title(title)
    fig.suptitle("Top-20 feature importances")
    fig.tight_layout()
    save_figure(fig, out, "p3_fig08_feature_importance")
    return imp_rf, imp_xgb


def fig_hyperparams(results: dict[str, TuningResult], out):
    fig, axs = plt.subplots(2, 2, figsize=(13, 9.5))
    knn = pd.DataFrame(results["KNN"].search)
    axs[0, 0].plot(knn.n_neighbors, 100 * knn.val_accuracy, marker="o", color=MODEL_COLORS["KNN"])
    axs[0, 0].set_xlabel("k (number of neighbours)")
    axs[0, 0].set_ylabel("Validation accuracy (%)")
    axs[0, 0].set_title("KNN (distance weighting)")

    def heat(ax, df, row, col, title, note=""):
        piv = df.pivot_table(index=row, columns=col, values="val_accuracy")
        im = ax.imshow(100 * piv.values, cmap="viridis", aspect="auto")
        ax.set_xticks(range(piv.shape[1]), [str(c) for c in piv.columns])
        ax.set_yticks(range(piv.shape[0]), [str(r) for r in piv.index])
        ax.set_xlabel(col)
        ax.set_ylabel(row)
        ax.set_title(title + note)
        ax.grid(False)
        for (i, j), v in np.ndenumerate(100 * piv.values):
            ax.text(
                j,
                i,
                f"{v:.2f}",
                ha="center",
                va="center",
                fontsize=9,
                color=(
                    "white"
                    if v < np.nanmax(100 * piv.values) - 0.5 * np.ptp(100 * piv.values)
                    else "black"
                ),
            )
        plt.colorbar(im, ax=ax).set_label("Validation accuracy (%)")

    svm = pd.DataFrame(results["SVM"].search)
    svm["gamma"] = [str(r["gamma"]) for r in results["SVM"].search]
    heat(axs[0, 1], svm, "C", "gamma", "SVM (RBF)", "\n(grid on train subsample)")
    rf = pd.DataFrame(results["RF"].search)
    # max_depth=None (unlimited) must stay a visible row label, not a missing value.
    rf["max_depth"] = [str(r["max_depth"]) for r in results["RF"].search]
    heat(axs[1, 0], rf, "max_depth", "min_samples_leaf", "Random Forest (400 trees)")
    heat(
        axs[1, 1],
        pd.DataFrame(results["XGBoost"].search),
        "max_depth",
        "learning_rate",
        "XGBoost (early stopping on val)",
    )
    fig.suptitle("Hyperparameter search (validation accuracy)")
    fig.tight_layout()
    save_figure(fig, out, "p3_fig10_hyperparameter_search")


def model_size(name: str, model) -> tuple[float, str]:
    """Trainable state of a fitted classical model, used in the six-model comparison."""
    clf = model.named_steps["clf"]
    if name == "KNN":
        return float(clf._fit_X.size), "stored training values"
    if name == "SVM":
        return float(clf.support_vectors_.size + clf.dual_coef_.size), "support-vector values"
    if name == "RF":
        return float(sum(t.tree_.node_count for t in clf.estimators_)), "tree nodes"
    return float(len(clf.get_booster().trees_to_dataframe())), "tree nodes"


def export_artifacts(models: dict, X_va, X_te, mdl_dir: Path, tab_dir: Path) -> None:
    """Save validation/test class probabilities and model sizes to files.

    Later phases read these files instead of loading XGBoost next to PyTorch: on macOS the
    two OpenMP runtimes they bundle cannot share a process (segmentation fault).
    """
    info = {}
    for name, model in models.items():
        size, unit = model_size(name, model)
        info[name] = {
            "model_size": size,
            "model_size_unit": unit,
            "has_probabilities": hasattr(model, "predict_proba"),
        }
        if info[name]["has_probabilities"]:
            np.save(mdl_dir / f"{name}_val_proba.npy", model.predict_proba(X_va))
            np.save(mdl_dir / f"{name}_test_proba.npy", model.predict_proba(X_te))
    save_json(info, tab_dir / "p3_model_info.json")


# ---------------------------------------------------------------------------------------


def main() -> None:
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--config", type=Path, default=None)
    ap.add_argument("--models", nargs="+", default=list(MODEL_NAMES), choices=MODEL_NAMES)
    ap.add_argument(
        "--export-only",
        action="store_true",
        help="only export probabilities/model sizes from the saved models",
    )
    args = ap.parse_args()
    cfg = load_config(args.config)
    apply_style()
    root = RESULTS_ROOT / "phase3"
    fig_dir, tab_dir = ensure_dir(root / "figures"), ensure_dir(root / "tables")
    mdl_dir = ensure_dir(root / "models")

    parts, names = load_data(args.quick)
    X_tr, y_tr, snr_tr, id_tr = parts["train"]
    X_va, y_va, snr_va, _ = parts["val"]
    X_te, y_te, snr_te, id_te = parts["test"]
    log.info(
        "train %d / val %d / test %d frames, %d features",
        len(y_tr),
        len(y_va),
        len(y_te),
        X_tr.shape[1],
    )
    if args.export_only:
        saved = {n: joblib.load(mdl_dir / f"{n}.joblib") for n in MODEL_NAMES}
        export_artifacts(saved, X_va, X_te, mdl_dir, tab_dir)
        log.info("Exported probabilities and model sizes")
        return
    feat_info = load_json(
        tab_dir / ("feature_info_quick.json" if args.quick else "feature_info.json")
    )

    results: dict[str, TuningResult] = {}
    metrics: dict[str, dict] = {}
    preds = pd.DataFrame({"frame_id": id_te, "y_true": y_te, "snr_db": snr_te})
    rows, per_class_rows, search_rows = [], [], []
    for name in args.models:
        log.info("Tuning %s", name)
        t0 = time.perf_counter()
        res = TUNERS[name](X_tr, y_tr, X_va, y_va, cfg.seed)
        tune_s = time.perf_counter() - t0
        results[name] = res
        y_va_pred = res.model.predict(X_va)
        t0 = time.perf_counter()
        y_pred = res.model.predict(X_te)
        infer_s = time.perf_counter() - t0
        m = evaluate_predictions(y_te, y_pred, snr_te)
        m.update(
            model=name,
            best_params=res.best_params,
            tuning_seconds=tune_s,
            train_seconds=res.train_seconds,
            inference_ms_per_frame=1e3 * infer_s / len(y_te),
            val_accuracy=float(np.mean(y_va_pred == y_va)),
            val_macro_f1=float(f1_score(y_va, y_va_pred, average="macro")),
            notes=res.notes,
        )
        metrics[name] = m
        save_json(m, tab_dir / f"p3_metrics_{name}.json")
        joblib.dump(res.model, mdl_dir / f"{name}.joblib")
        preds[f"pred_{name}"] = y_pred
        rows.append(
            {
                "model": name,
                "best_hyperparameters": "; ".join(f"{k}={v}" for k, v in res.best_params.items()),
                "accuracy": m["accuracy"],
                "macro_f1": m["macro_f1"],
                "acc_low_snr_le_-10": m["accuracy_low"],
                "acc_mid_snr_-8_to_4": m["accuracy_mid"],
                "acc_high_snr_ge_6": m["accuracy_high"],
                "train_s": res.train_seconds,
                "tuning_s": tune_s,
                "inference_ms_per_frame": m["inference_ms_per_frame"],
                "inference_incl_features_ms_per_frame": m["inference_ms_per_frame"]
                + feat_info["extraction_ms_per_frame"],
                "val_macro_f1": m["val_macro_f1"],
            }
        )
        per_class_rows.append(per_class_report(m, name))
        search_rows += [
            {
                "model": name,
                **{k: str(v) for k, v in r.items() if k != "val_accuracy"},
                "val_accuracy": r["val_accuracy"],
            }
            for r in res.search
        ]
        log.info(
            "%s: test acc %.4f, macro-F1 %.4f (val %.4f), params %s",
            name,
            m["accuracy"],
            m["macro_f1"],
            m["val_accuracy"],
            res.best_params,
        )

    if set(MODEL_NAMES) <= set(results):
        export_artifacts({n: r.model for n, r in results.items()}, X_va, X_te, mdl_dir, tab_dir)
    comp = pd.DataFrame(rows)
    save_table(comp, tab_dir, "p3_table_model_comparison")
    save_table(pd.concat(per_class_rows), tab_dir, "p3_table_per_class")
    save_table(pd.DataFrame(search_rows), tab_dir, "p3_table_hyperparameter_search")
    preds.to_csv(tab_dir / "p3_test_predictions.csv", index=False)

    # Best classical model chosen on validation macro-F1 (the test set plays no part).
    best = max(metrics, key=lambda k: metrics[k]["val_macro_f1"])
    save_json(
        {
            "best_model": best,
            "selected_by": "validation macro-F1",
            "val_macro_f1": {k: v["val_macro_f1"] for k, v in metrics.items()},
        },
        tab_dir / "p3_best_model.json",
    )
    log.info("Best classical model (validation macro-F1): %s", best)

    if set(MODEL_NAMES) <= set(results):
        importance_rf, _ = fig_importance(
            results["RF"].model, results["XGBoost"].model, names, fig_dir
        )
        fig_feature_distributions(X_tr, y_tr, names, importance_rf, fig_dir)
        fig_correlation(X_tr, names, fig_dir)
        fig_tsne(X_tr, X_te, y_te, snr_te, cfg.seed, fig_dir)
        fig_hyperparams(results, fig_dir)

    fig, ax = plt.subplots(figsize=(9, 5.5))
    plot_metric_vs_snr(
        ax, {k: per_snr_frame(v, "accuracy") for k, v in metrics.items()}, "Test accuracy (%)"
    )
    ax.set_title("Classification accuracy vs SNR, classical models (test set)")
    save_figure(fig, fig_dir, "p3_fig04_accuracy_vs_snr_classical")

    fig, ax = plt.subplots(figsize=(9, 5.5))
    plot_metric_vs_snr(
        ax, {k: per_snr_frame(v, "macro_f1") for k, v in metrics.items()}, "Test macro-F1 (%)"
    )
    ax.set_title("Macro-F1 vs SNR, classical models (test set)")
    save_figure(fig, fig_dir, "p3_fig05_macro_f1_vs_snr_classical")

    fig, axs = plt.subplots(2, 2, figsize=(13, 11.5), layout="constrained")
    for ax, name in zip(axs.ravel(), metrics):
        im = plot_confusion(
            ax,
            metrics[name]["confusion"],
            f"{name}: accuracy {100 * metrics[name]['accuracy']:.1f} %",
        )
    fig.colorbar(im, ax=axs, shrink=0.6).set_label("Row-normalised (%)")
    fig.suptitle("Normalised confusion matrices, all SNRs (test set)")
    save_figure(fig, fig_dir, "p3_fig06_confusion_matrices")

    fig, axs = plt.subplots(1, 3, figsize=(19, 6.2), layout="constrained")
    pred_best = preds[f"pred_{best}"].to_numpy()
    for ax, s in zip(axs, (-10.0, 0.0, 10.0)):
        mk = snr_te == s
        sub = evaluate_predictions(y_te[mk], pred_best[mk], snr_te[mk])
        im = plot_confusion(
            ax,
            sub["confusion"],
            f"SNR {s:+.0f} dB: accuracy {100 * sub['accuracy']:.1f} % (n={mk.sum()})",
        )
    fig.colorbar(im, ax=axs, shrink=0.8).set_label("Row-normalised (%)")
    fig.suptitle(f"Best classical model ({best}) confusion matrices at three SNRs")
    save_figure(fig, fig_dir, "p3_fig07_best_model_confusion_by_snr")

    fig, ax = plt.subplots(figsize=(14, 5.2))
    im = plot_class_f1_heatmap(
        ax, metrics[best]["per_class_f1_per_snr"], f"Per-class F1 (%) vs SNR, {best} (test set)"
    )
    plt.colorbar(im, ax=ax, pad=0.01).set_label("F1 (%)")
    save_figure(fig, fig_dir, "p3_fig09_per_class_f1_vs_snr")

    acc_curves = pd.DataFrame({k: per_snr_frame(v, "accuracy") for k, v in metrics.items()})
    acc_curves.index.name = "snr_db"
    acc_curves.reset_index().to_csv(tab_dir / "p3_accuracy_vs_snr.csv", index=False)
    log.info("Done")


if __name__ == "__main__":
    main()
