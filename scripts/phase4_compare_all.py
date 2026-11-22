"""Phase 4b: compare all six classifiers on the same test split and SNR sweep.

Produces the six-model accuracy / macro-F1 curves, McNemar's test (best deep vs best
classical), the reliability diagram with ECE and temperature scaling for the best model,
architecture diagrams, the summary bar chart and Grad-CAM maps for the CNN.

Usage
-----
    python scripts/phase4_compare_all.py [--quick]
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import torch  # noqa: E402
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch  # noqa: E402

from ntn.classes import CLASS_LABELS, N_CLASSES  # noqa: E402
from ntn.config import PROJECT_ROOT, RESULTS_ROOT  # noqa: E402
from ntn.dataset.splits import load_splits  # noqa: E402
from ntn.dataset.storage import SPLITS_NAME, data_dir, load_iq, load_labels  # noqa: E402
from ntn.models.calibration import N_BINS, ece, fit_temperature, mcnemar, softmax  # noqa: E402
from ntn.models.cnn import SpectrogramCNN  # noqa: E402
from ntn.models.evaluate import per_snr_frame  # noqa: E402
from ntn.models.torch_data import spectrogram_input  # noqa: E402
from ntn.utils.io import ensure_dir, load_json, save_json  # noqa: E402
from ntn.utils.logging import get_logger  # noqa: E402
from ntn.viz.ml_plots import MODEL_COLORS, plot_metric_vs_snr  # noqa: E402
from ntn.viz.style import OKABE_ITO, apply_style, save_figure  # noqa: E402

log = get_logger("phase4-compare")
CLASSICAL = ("KNN", "SVM", "RF", "XGBoost")
DEEP = ("CNN", "CNN-LSTM")
FILE_KEY = {"CNN": "cnn", "CNN-LSTM": "cnn_lstm"}


def to_markdown(df: pd.DataFrame, floatfmt: str = ".4g") -> str:
    cols = [str(c) for c in df.columns]

    def fmt(v):
        return format(float(v), floatfmt) if isinstance(v, (float, np.floating)) else str(v)

    lines = ["| " + " | ".join(cols) + " |", "|" + "|".join("---" for _ in cols) + "|"]
    lines += ["| " + " | ".join(fmt(v) for v in row) + " |" for row in df.itertuples(index=False)]
    return "\n".join(lines) + "\n"


# ---------------------------------------------------------------------------------------


def draw_architecture(
    blocks: list[tuple[str, str, str]], title: str, out: Path, name: str, note: str
) -> None:
    """Horizontal block diagram: (layer text, output shape, colour) per block."""
    n = len(blocks)
    fig, ax = plt.subplots(figsize=(1.75 * n + 1, 2.9))
    ax.set_xlim(0, 1.75 * n)
    ax.set_ylim(0.55, 3.55)
    ax.axis("off")
    for k, (txt, shape, col) in enumerate(blocks):
        x = 0.1 + 1.75 * k
        ax.add_patch(
            FancyBboxPatch(
                (x, 1.2),
                1.45,
                1.6,
                boxstyle="round,pad=0.03,rounding_size=0.1",
                fc=col + "22",
                ec=col,
                lw=1.5,
            )
        )
        ax.text(x + 0.725, 2.0, txt, ha="center", va="center", fontsize=8.2)
        ax.text(x + 0.725, 0.95, shape, ha="center", va="top", fontsize=7.6, color="0.25")
        if k < n - 1:
            ax.add_patch(
                FancyArrowPatch(
                    (x + 1.45, 2.0),
                    (x + 1.75, 2.0),
                    arrowstyle="-|>",
                    mutation_scale=10,
                    color="0.3",
                )
            )
    ax.text(0.1, 3.35, note, fontsize=8.5, color="0.25")
    ax.set_title(title)
    save_figure(fig, out, name)


def architecture_figures(fig_dir: Path, deep_metrics: dict) -> None:
    c_in, c_conv, c_head, c_rnn = OKABE_ITO[5], OKABE_ITO[0], OKABE_ITO[1], OKABE_ITO[2]
    cnn = [
        ("Input\nlog-spectrogram", "1 x 64 x 64", c_in),
        ("Conv3x3 32\nBN, ReLU\nMaxPool 2x2", "32 x 32 x 32", c_conv),
        ("Conv3x3 64\nBN, ReLU\nMaxPool 2x2", "64 x 16 x 16", c_conv),
        ("Conv3x3 128\nBN, ReLU\nMaxPool 2x2", "128 x 8 x 8", c_conv),
        ("Conv3x3 128\nBN, ReLU\nMaxPool 2x2", "128 x 4 x 4", c_conv),
        ("Global\naverage pool", "128", c_head),
        ("Dropout 0.4\nLinear", "8 logits", c_head),
    ]
    draw_architecture(
        cnn,
        "Spectrogram CNN",
        fig_dir,
        "p4_fig02_cnn_architecture",
        f"{deep_metrics['CNN']['n_params']:,} trainable parameters "
        "(shapes: channels x frequency x time)",
    )
    lstm = [
        ("Input\nlog-spectrogram", "1 x 64 x 64", c_in),
        ("Conv3x3 32\nBN, ReLU\nMaxPool 2x1", "32 x 32 x 64", c_conv),
        ("Conv3x3 64\nBN, ReLU\nMaxPool 2x1", "64 x 16 x 64", c_conv),
        ("Conv3x3 128\nBN, ReLU\nMaxPool 2x1", "128 x 8 x 64", c_conv),
        ("Reshape per step\nLinear 1024->256\nReLU", "64 steps x 256", c_rnn),
        ("BiLSTM\n2 layers\nhidden 128", "64 steps x 256", c_rnn),
        ("Attention\npooling\nover time", "256", c_head),
        ("Dropout 0.4\nLinear", "8 logits", c_head),
    ]
    draw_architecture(
        lstm,
        "CNN-LSTM (frequency-only pooling keeps the time axis)",
        fig_dir,
        "p4_fig03_cnn_lstm_architecture",
        f"{deep_metrics['CNN-LSTM']['n_params']:,} trainable parameters "
        "(shapes: channels x frequency x time)",
    )


def grad_cam(fig_dir: Path, mdl_dir: Path, iq_te, y_te, snr_te) -> None:
    """Grad-CAM on the last CNN block: weights = spatially averaged gradients of the class
    logit w.r.t. the block's ReLU output; map = ReLU(sum_k w_k A_k), upsampled to 64 x 64."""
    model = SpectrogramCNN()
    model.load_state_dict(torch.load(mdl_dir / "cnn_seed0.pt", map_location="cpu"))
    model.eval()
    acts = {}
    layer = model.features[3][2]  # ReLU of the 4th block (8 x 8 maps, before pooling)
    layer.register_forward_hook(lambda m, i, o: acts.__setitem__("a", o))
    rng = np.random.default_rng(1)
    fig, axs = plt.subplots(2, 4, figsize=(15, 7.5), layout="constrained")
    for c, ax in enumerate(axs.ravel()):
        idx = rng.choice(np.where((y_te == c) & (snr_te == 10))[0])
        x = spectrogram_input(torch.from_numpy(iq_te[idx : idx + 1]))
        logits = model(x)
        a = acts["a"]
        grad = torch.autograd.grad(logits[0, c], a)[0]
        cam = torch.relu((grad.mean(dim=(2, 3), keepdim=True) * a).sum(1, keepdim=True))
        cam = torch.nn.functional.interpolate(cam, size=(64, 64), mode="bilinear")[0, 0]
        cam = (cam / cam.max().clamp_min(1e-12)).detach().numpy()
        ax.imshow(
            x[0, 0].numpy(), aspect="auto", origin="lower", cmap="gray", extent=[0, 64, -2.5, 2.5]
        )
        ax.imshow(
            cam,
            aspect="auto",
            origin="lower",
            cmap="inferno",
            alpha=0.45,
            extent=[0, 64, -2.5, 2.5],
        )
        p = torch.softmax(logits, 1)[0].detach().numpy()
        ax.set_title(f"{CLASS_LABELS[c]} (p = {p[c]:.2f})")
        ax.set_xlabel("Time step")
        ax.set_ylabel("Frequency (MHz)")
        ax.grid(False)
    fig.suptitle(
        "Grad-CAM of the CNN for the true class (one test frame per class, SNR +10 dB); "
        "bright = regions that raise the class score"
    )
    save_figure(fig, fig_dir, "p4_fig12_gradcam_cnn")


# ---------------------------------------------------------------------------------------


def main() -> None:
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument("--quick", action="store_true")
    args = ap.parse_args()
    apply_style()
    p3 = RESULTS_ROOT / "phase3"
    p4 = RESULTS_ROOT / "phase4"
    fig_dir, tab_dir = ensure_dir(p4 / "figures"), ensure_dir(p4 / "tables")
    mdl4 = p4 / "models"

    metrics = {n: load_json(p3 / "tables" / f"p3_metrics_{n}.json") for n in CLASSICAL}
    metrics |= {n: load_json(tab_dir / f"p4_metrics_{FILE_KEY[n]}.json") for n in DEEP}
    seeds = {n: pd.read_csv(tab_dir / f"p4_seeds_{FILE_KEY[n]}.csv") for n in DEEP}
    feat_ms = load_json(
        p3 / "tables" / ("feature_info_quick.json" if args.quick else "feature_info.json")
    )["extraction_ms_per_frame"]

    d = data_dir(PROJECT_ROOT, args.quick)
    splits = load_splits(d / SPLITS_NAME)
    labels = load_labels(d)
    y_all, snr_all = labels.class_id.to_numpy(), labels.snr_db.to_numpy()
    va, te = splits["val"], splits["test"]
    y_va, y_te, snr_te = y_all[va], y_all[te], snr_all[te]
    model_info = load_json(p3 / "tables" / "p3_model_info.json")

    # Test predictions of every model (same frame order: sorted test ids).
    p3_pred = pd.read_csv(p3 / "tables" / "p3_test_predictions.csv")
    p4_pred = pd.read_csv(tab_dir / "p4_test_predictions.csv")
    assert np.array_equal(p3_pred.frame_id, te) and np.array_equal(p4_pred.frame_id, te)
    preds = {n: p3_pred[f"pred_{n}"].to_numpy() for n in CLASSICAL}
    preds |= {n: p4_pred[f"pred_{n}"].to_numpy() for n in DEEP}

    # Logits for calibration: deep models directly; classical models use log-probabilities.
    def logits_for(name: str, split: str) -> np.ndarray | None:
        if name in DEEP:
            return np.load(mdl4 / f"{FILE_KEY[name]}_seed0_{split}_logits.npy")
        if not model_info[name]["has_probabilities"]:
            return None  # SVM was fitted without probability estimates
        # Exported by phase3_train_classical.py (XGBoost cannot be loaded next to PyTorch).
        return np.log(np.load(p3 / "models" / f"{name}_{split}_proba.npy") + 1e-12)

    # Six-model table.
    rows, ece_all = [], {}
    for n in CLASSICAL + DEEP:
        m = metrics[n]
        lt = logits_for(n, "test")
        e = ece(softmax(lt), y_te)[0] if lt is not None else float("nan")
        ece_all[n] = e
        if n in DEEP:
            size, size_kind = float(m["n_params"]), "trainable parameters"
        else:
            size, size_kind = model_info[n]["model_size"], model_info[n]["model_size_unit"]
        infer = m["inference_ms_per_frame"]
        rows.append(
            {
                "model": n,
                "family": (
                    "classical (84 features)" if n in CLASSICAL else "deep (64x64 spectrogram)"
                ),
                "accuracy": m["accuracy"],
                "macro_f1": m["macro_f1"],
                "acc_low_snr_le_-10": m["accuracy_low"],
                "acc_mid_snr_-8_to_4": m["accuracy_mid"],
                "acc_high_snr_ge_6": m["accuracy_high"],
                "val_macro_f1": m["val_macro_f1"],
                "train_s": m["train_seconds"],
                "inference_ms_per_frame_end_to_end": infer + feat_ms if n in CLASSICAL else infer,
                "model_size": size,
                "model_size_unit": size_kind,
                "ece_test": e,
            }
        )
    table = pd.DataFrame(rows)
    for n in DEEP:
        s = seeds[n]
        table.loc[table.model == n, "accuracy_mean_std_over_seeds"] = (
            f"{100 * s.accuracy.mean():.2f} +- {100 * s.accuracy.std(ddof=1):.2f} % (n={len(s)})"
            if len(s) > 1
            else "single seed"
        )
    table["accuracy_mean_std_over_seeds"] = table.get(
        "accuracy_mean_std_over_seeds", pd.Series(dtype=str)
    ).fillna("-")
    table.to_csv(tab_dir / "p4_table_all_models.csv", index=False)
    (tab_dir / "p4_table_all_models.md").write_text(to_markdown(table), encoding="utf-8")

    best_overall = max(metrics, key=lambda k: metrics[k]["val_macro_f1"])
    best_dl = max(DEEP, key=lambda k: metrics[k]["val_macro_f1"])
    best_cl = max(CLASSICAL, key=lambda k: metrics[k]["val_macro_f1"])
    mc = mcnemar(y_te, preds[best_dl], preds[best_cl])
    mc |= {
        "model_a": best_dl,
        "model_b": best_cl,
        "accuracy_a": metrics[best_dl]["accuracy"],
        "accuracy_b": metrics[best_cl]["accuracy"],
    }
    save_json(mc, tab_dir / "p4_mcnemar.json")
    (tab_dir / "p4_mcnemar.md").write_text(to_markdown(pd.DataFrame([mc])), encoding="utf-8")
    log.info(
        "McNemar %s vs %s: b=%d c=%d p=%.3g",
        best_dl,
        best_cl,
        mc["a_right_b_wrong"],
        mc["a_wrong_b_right"],
        mc["p_value_chi2"],
    )

    # Calibration of the best model (selected by validation macro-F1 over all six).
    lv, lt = logits_for(best_overall, "val"), logits_for(best_overall, "test")
    t_opt = fit_temperature(lv, y_va)
    e_raw, bins_raw = ece(softmax(lt), y_te)
    e_cal, bins_cal = ece(softmax(lt / t_opt), y_te)
    calib = {
        "best_model": best_overall,
        "selected_by": "validation macro-F1 over all six models",
        "temperature": t_opt,
        "ece_test_raw": e_raw,
        "ece_test_calibrated": e_cal,
        "mean_confidence_raw": float(softmax(lt).max(1).mean()),
        "mean_confidence_calibrated": float(softmax(lt / t_opt).max(1).mean()),
        "test_accuracy": metrics[best_overall]["accuracy"],
        "n_bins": N_BINS,
        "ece_test_all_models": ece_all,
    }
    save_json(calib, tab_dir / "p4_calibration.json")
    log.info("Best overall: %s, T=%.3f, ECE %.4f -> %.4f", best_overall, t_opt, e_raw, e_cal)

    # Figures: six-model curves.
    acc = {n: per_snr_frame(metrics[n], "accuracy") for n in CLASSICAL + DEEP}
    f1c = {n: per_snr_frame(metrics[n], "macro_f1") for n in CLASSICAL + DEEP}
    for key, curves, fname, ylabel in (
        ("accuracy", acc, "p4_fig07_accuracy_vs_snr_all_models", "Test accuracy (%)"),
        ("macro_f1", f1c, "p4_fig08_macro_f1_vs_snr_all_models", "Test macro-F1 (%)"),
    ):
        fig, ax = plt.subplots(figsize=(10, 6))
        plot_metric_vs_snr(ax, curves, ylabel)
        for n in DEEP:
            per_seed = []
            for k in range(len(seeds[n])):
                mk = load_json(tab_dir / f"p4_metrics_{FILE_KEY[n]}_seed{k}.json")
                per_seed.append(per_snr_frame(mk, key))
            if len(per_seed) > 1:
                arr = 100 * np.vstack([s.values for s in per_seed])
                ax.fill_between(
                    per_seed[0].index,
                    arr.mean(0) - arr.std(0, ddof=1),
                    arr.mean(0) + arr.std(0, ddof=1),
                    color=MODEL_COLORS[n],
                    alpha=0.15,
                    lw=0,
                )
        note = (
            f"; shaded: ±1 std over {len(seeds['CNN'])} seeds for the deep models"
            if len(seeds["CNN"]) > 1
            else ""
        )
        ax.set_title(
            f"{'Accuracy' if key == 'accuracy' else 'Macro-F1'} vs SNR, all six models "
            f"(same test set{note})",
            fontsize=10.5,
        )
        save_figure(fig, fig_dir, fname)

    # Reliability diagram.
    fig, axs = plt.subplots(1, 2, figsize=(12.5, 5.6), layout="constrained")
    for ax, b, e, ttl in (
        (axs[0], bins_raw, e_raw, "Uncalibrated"),
        (axs[1], bins_cal, e_cal, f"Temperature-scaled (T = {t_opt:.2f}, fit on val)"),
    ):
        width = 1 / N_BINS
        ax.bar(
            b.bin_lo,
            100 * b.accuracy,
            width=width,
            align="edge",
            color=OKABE_ITO[0],
            alpha=0.8,
            edgecolor="white",
            label="Accuracy in bin",
        )
        ax.bar(
            b.bin_lo,
            100 * (b.confidence - b.accuracy),
            bottom=100 * b.accuracy,
            width=width,
            align="edge",
            color=OKABE_ITO[1],
            alpha=0.35,
            edgecolor=OKABE_ITO[1],
            label="Gap to mean confidence",
        )
        ax.plot([0, 1], [0, 100], "k--", lw=1, label="Perfect calibration")
        ax.set_xlim(0, 1)
        ax.set_ylim(0, 100)
        ax.set_xlabel("Top-class confidence")
        ax.set_ylabel("Accuracy (%)")
        ax.set_title(f"{ttl}: ECE = {100 * e:.2f} %")
        ax.legend(loc="upper left")
    fig.suptitle(f"Reliability diagram of the best model ({best_overall}), test set, {N_BINS} bins")
    save_figure(fig, fig_dir, "p4_fig10_reliability_diagram")

    # Summary bars.
    fig, axs = plt.subplots(1, 4, figsize=(18, 4.8), layout="constrained")
    names = list(table.model)
    cols = [MODEL_COLORS[n] for n in names]
    for ax, col, ttl, log_y, fmt in (
        (axs[0], "accuracy", "Overall accuracy (%)", False, "{:.1f}"),
        (axs[1], "macro_f1", "Macro-F1 (%)", False, "{:.1f}"),
        (
            axs[2],
            "inference_ms_per_frame_end_to_end",
            "Inference time per frame (ms)\nincl. features / STFT",
            True,
            "{:.3g}",
        ),
        (
            axs[3],
            "model_size",
            "Model size (parameters, stored\nvalues or tree nodes)",
            True,
            "{:.2g}",
        ),
    ):
        vals = table[col].to_numpy(float) * (100 if col in ("accuracy", "macro_f1") else 1)
        ax.bar(names, vals, color=cols)
        if log_y:
            ax.set_yscale("log")
        else:
            ax.set_ylim(0, 100)
        for x, v in enumerate(vals):
            ax.text(x, v, fmt.format(v), ha="center", va="bottom", fontsize=8)
        ax.set_title(ttl, fontsize=10)
        ax.tick_params(axis="x", rotation=35)
    fig.suptitle("Six-model summary (test set)")
    save_figure(fig, fig_dir, "p4_fig11_summary_bars")

    architecture_figures(fig_dir, metrics)
    iq_te = load_iq(d, te)
    grad_cam(fig_dir, mdl4, iq_te, y_te, snr_te)
    save_json(
        {
            "best_overall_model": best_overall,
            "best_classical": best_cl,
            "best_deep": best_dl,
            "selected_by": "validation macro-F1",
            "val_macro_f1": {k: v["val_macro_f1"] for k, v in metrics.items()},
            "test_macro_f1": {k: v["macro_f1"] for k, v in metrics.items()},
        },
        tab_dir / "p4_best_model.json",
    )
    log.info("Done; best overall %s", best_overall)


if __name__ == "__main__":
    main()
