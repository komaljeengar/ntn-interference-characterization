"""Phase 4a: train the spectrogram CNN and the CNN-LSTM on the Phase 2 splits.

Usage
-----
    python scripts/phase4_train_deep.py --quick
    python scripts/phase4_train_deep.py --seeds 3

Seed index 0 (the global seed) is the primary model used in all comparisons; extra seeds
give the mean +- std error bars.
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import torch  # noqa: E402
from sklearn.metrics import f1_score  # noqa: E402
from torchinfo import summary  # noqa: E402

from ntn.classes import CLASS_LABELS, N_CLASSES  # noqa: E402
from ntn.config import PROJECT_ROOT, RESULTS_ROOT, load_config  # noqa: E402
from ntn.dataset.splits import load_splits  # noqa: E402
from ntn.dataset.storage import SPLITS_NAME, data_dir, load_iq, load_labels  # noqa: E402
from ntn.models.cnn import SpectrogramCNN  # noqa: E402
from ntn.models.cnn_lstm import CNNLSTM  # noqa: E402
from ntn.models.evaluate import evaluate_predictions  # noqa: E402
from ntn.models.torch_data import make_loader, select_device, spectrogram_input  # noqa: E402
from ntn.models.train import TrainConfig, fit, predict_logits  # noqa: E402
from ntn.utils.io import ensure_dir, save_json  # noqa: E402
from ntn.utils.logging import get_logger  # noqa: E402
from ntn.utils.seed import set_global_seed  # noqa: E402
from ntn.viz.ml_plots import plot_class_f1_heatmap, plot_confusion  # noqa: E402
from ntn.viz.style import OKABE_ITO, apply_style, save_figure  # noqa: E402

log = get_logger("phase4")
MODELS = {"CNN": SpectrogramCNN, "CNN-LSTM": CNNLSTM}
FILE_KEY = {"CNN": "cnn", "CNN-LSTM": "cnn_lstm"}
BATCH = 128


def fig_inputs(iq_te, y_te, snr_te, out):
    fig, axs = plt.subplots(2, 4, figsize=(15, 7.5), layout="constrained")
    rng = np.random.default_rng(0)
    for c, ax in enumerate(axs.ravel()):
        idx = rng.choice(np.where((y_te == c) & (snr_te == 10))[0])
        img = spectrogram_input(torch.from_numpy(iq_te[idx : idx + 1]))[0, 0].numpy()
        im = ax.imshow(
            img,
            aspect="auto",
            origin="lower",
            cmap="viridis",
            vmin=-2.5,
            vmax=3.5,
            extent=[0, 64, -2.5, 2.5],
        )
        ax.axvline(61, color="white", ls=":", lw=0.8)
        ax.set_title(CLASS_LABELS[c])
        ax.set_xlabel("Time step (hop 16 samples = 3.2 µs)")
        ax.set_ylabel("Frequency (MHz)")
        ax.grid(False)
    fig.colorbar(im, ax=axs, shrink=0.7).set_label("Standardised log power")
    fig.suptitle(
        "Network inputs: 64 x 64 standardised log-spectrograms, one test frame per class "
        "at SNR +10 dB (dotted line: zero padding from 61 to 64 steps)"
    )
    save_figure(fig, out, "p4_fig01_example_inputs")


def fig_history(hist: dict[int, pd.DataFrame], name: str, out: Path, fig_name: str):
    fig, axs = plt.subplots(1, 2, figsize=(13, 4.8), layout="constrained")
    for seed, h in hist.items():
        alpha = 1.0 if seed == 0 else 0.35
        lab = "" if seed else " (seed 0)"
        axs[0].plot(
            h.epoch,
            h.train_loss,
            color=OKABE_ITO[0],
            alpha=alpha,
            label="train" + lab if seed == 0 else None,
        )
        axs[0].plot(
            h.epoch,
            h.val_loss,
            color=OKABE_ITO[1],
            alpha=alpha,
            label="validation" + lab if seed == 0 else None,
        )
        axs[1].plot(
            h.epoch,
            100 * h.train_acc,
            color=OKABE_ITO[0],
            alpha=alpha,
            label="train" + lab if seed == 0 else None,
        )
        axs[1].plot(
            h.epoch,
            100 * h.val_acc,
            color=OKABE_ITO[1],
            alpha=alpha,
            label="validation" + lab if seed == 0 else None,
        )
        best = h.val_loss.idxmin()
        axs[0].plot(h.epoch[best], h.val_loss[best], "*", color=OKABE_ITO[1], ms=10, alpha=alpha)
    axs[0].set_xlabel("Epoch")
    axs[0].set_ylabel("Cross-entropy loss")
    axs[0].set_title("Loss (star: best validation epoch, checkpoint kept)")
    axs[1].set_xlabel("Epoch")
    axs[1].set_ylabel("Accuracy (%)")
    axs[1].set_title("Accuracy")
    for ax in axs:
        ax.legend()
    note = " (faint lines: other seeds)" if len(hist) > 1 else ""
    fig.suptitle(f"{name} training curves{note}")
    save_figure(fig, out, fig_name)


def main() -> None:
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--config", type=Path, default=None)
    ap.add_argument("--models", nargs="+", default=list(MODELS), choices=list(MODELS))
    ap.add_argument("--seeds", type=int, default=1)
    ap.add_argument("--max-epochs", type=int, default=None)
    args = ap.parse_args()
    cfg = load_config(args.config)
    apply_style()
    root = RESULTS_ROOT / "phase4"
    fig_dir, tab_dir = ensure_dir(root / "figures"), ensure_dir(root / "tables")
    mdl_dir = ensure_dir(root / "models")
    tcfg = TrainConfig()
    if args.max_epochs:
        tcfg.max_epochs = args.max_epochs
    elif args.quick:
        tcfg.max_epochs = 15

    d = data_dir(PROJECT_ROOT, args.quick)
    labels = load_labels(d)
    iq = load_iq(d)
    splits = load_splits(d / SPLITS_NAME)
    y_all = labels["class_id"].to_numpy()
    snr_all = labels["snr_db"].to_numpy()
    tr, va, te = splits["train"], splits["val"], splits["test"]
    device = select_device()
    log.info("Device %s; train %d / val %d / test %d", device, len(tr), len(va), len(te))
    fig_inputs(iq[te], y_all[te], snr_all[te], fig_dir)

    val_loader = make_loader(iq[va], y_all[va], 512, shuffle=False)
    test_loader = make_loader(iq[te], y_all[te], 512, shuffle=False)
    preds = pd.DataFrame({"frame_id": te, "y_true": y_all[te], "snr_db": snr_all[te]})
    primary = {}
    for name in args.models:
        key = FILE_KEY[name]
        histories, seed_rows = {}, []
        for k in range(args.seeds):
            seed = cfg.seed + k
            set_global_seed(seed)
            model = MODELS[name]()
            if k == 0:
                info = summary(
                    model,
                    input_size=(1, 1, 64, 64),
                    verbose=0,
                    col_names=("output_size", "num_params"),
                )
                (tab_dir / f"p4_summary_{key}.txt").write_text(str(info), encoding="utf-8")
            n_params = sum(p.numel() for p in model.parameters())
            train_loader = make_loader(iq[tr], y_all[tr], BATCH, shuffle=True, seed=seed)
            ckpt = mdl_dir / f"{key}_seed{k}.pt"
            t0 = time.perf_counter()
            hist = fit(model, train_loader, val_loader, device, tcfg, ckpt, f"{name}[s{k}]")
            train_s = time.perf_counter() - t0
            hist.to_csv(tab_dir / f"p4_history_{key}_seed{k}.csv", index=False)
            histories[k] = hist
            val_logits = predict_logits(model, val_loader, device)
            t0 = time.perf_counter()
            test_logits = predict_logits(model, test_loader, device)
            infer_s = time.perf_counter() - t0
            np.save(mdl_dir / f"{key}_seed{k}_val_logits.npy", val_logits)
            np.save(mdl_dir / f"{key}_seed{k}_test_logits.npy", test_logits)
            y_pred = test_logits.argmax(1)
            m = evaluate_predictions(y_all[te], y_pred, snr_all[te])
            va_pred = val_logits.argmax(1)
            m.update(
                model=name,
                seed=seed,
                n_params=int(n_params),
                train_seconds=train_s,
                epochs_run=int(len(hist)),
                best_epoch=int(hist.val_loss.idxmin() + 1),
                seconds_per_epoch=float(hist.seconds.mean()),
                device=str(device),
                inference_ms_per_frame=1e3 * infer_s / len(te),
                val_accuracy=float(np.mean(va_pred == y_all[va])),
                val_macro_f1=float(f1_score(y_all[va], va_pred, average="macro")),
            )
            save_json(m, tab_dir / f"p4_metrics_{key}_seed{k}.json")
            seed_rows.append(
                {
                    "seed": seed,
                    "accuracy": m["accuracy"],
                    "macro_f1": m["macro_f1"],
                    "val_macro_f1": m["val_macro_f1"],
                    "epochs": m["epochs_run"],
                    "best_epoch": m["best_epoch"],
                    "train_s": train_s,
                }
            )
            log.info(
                "%s seed %d: test acc %.4f, macro-F1 %.4f, val macro-F1 %.4f",
                name,
                seed,
                m["accuracy"],
                m["macro_f1"],
                m["val_macro_f1"],
            )
            if k == 0:
                save_json(m, tab_dir / f"p4_metrics_{key}.json")
                preds[f"pred_{name}"] = y_pred
                primary[name] = m
        pd.DataFrame(seed_rows).to_csv(tab_dir / f"p4_seeds_{key}.csv", index=False)
        fig_history(
            histories,
            name,
            fig_dir,
            (
                "p4_fig04_training_curves_cnn"
                if name == "CNN"
                else "p4_fig05_training_curves_cnn_lstm"
            ),
        )
    preds.to_csv(tab_dir / "p4_test_predictions.csv", index=False)

    if len(primary) == 2:
        fig, axs = plt.subplots(2, 2, figsize=(13, 11.5), layout="constrained")
        for r, name in enumerate(primary):
            m = primary[name]
            plot_confusion(
                axs[r, 0], m["confusion"], f"{name}, all SNRs: accuracy {100 * m['accuracy']:.1f} %"
            )
            mk = snr_all[te] == 0
            sub = evaluate_predictions(
                y_all[te][mk], preds[f"pred_{name}"].to_numpy()[mk], snr_all[te][mk]
            )
            im = plot_confusion(
                axs[r, 1],
                sub["confusion"],
                f"{name}, SNR 0 dB: accuracy {100 * sub['accuracy']:.1f} % (n={mk.sum()})",
            )
        fig.colorbar(im, ax=axs, shrink=0.6).set_label("Row-normalised (%)")
        fig.suptitle("Deep-model confusion matrices (test set)")
        save_figure(fig, fig_dir, "p4_fig06_confusion_deep")

        best = max(primary, key=lambda k: primary[k]["val_macro_f1"])
        fig, ax = plt.subplots(figsize=(14, 5.2), layout="constrained")
        im = plot_class_f1_heatmap(
            ax,
            primary[best]["per_class_f1_per_snr"],
            f"Per-class F1 (%) vs SNR, {best} (best deep model by validation macro-F1)",
        )
        fig.colorbar(im, ax=ax, pad=0.01).set_label("F1 (%)")
        save_figure(fig, fig_dir, "p4_fig09_per_class_f1_vs_snr_best_dl")
        save_json(
            {
                "best_deep_model": best,
                "selected_by": "validation macro-F1",
                "val_macro_f1": {k: v["val_macro_f1"] for k, v in primary.items()},
            },
            tab_dir / "p4_best_deep_model.json",
        )
    log.info("Done")


if __name__ == "__main__":
    main()
