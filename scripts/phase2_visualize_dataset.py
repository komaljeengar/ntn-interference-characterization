"""Phase 2: dataset figures and summary tables.

Usage
-----
    python scripts/phase2_visualize_dataset.py --quick   # reads data/quick/
    python scripts/phase2_visualize_dataset.py           # reads data/
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from ntn.characterization.severity import SEVERITY_LEVELS, inr_threshold_db  # noqa: E402
from ntn.classes import CLASS_LABELS, INTERFERER_TYPES, N_CLASSES, TYPE_LABELS  # noqa: E402
from ntn.config import PROJECT_ROOT, RESULTS_ROOT, Config, load_config  # noqa: E402
from ntn.dataset.generator import generate_frame  # noqa: E402
from ntn.dataset.storage import data_dir, load_labels  # noqa: E402
from ntn.signals.rrc import rrc_power_spectrum  # noqa: E402
from ntn.utils.io import ensure_dir, save_json  # noqa: E402
from ntn.utils.logging import get_logger  # noqa: E402
from ntn.viz.signal_plots import plot_spectrogram, welch_psd_db  # noqa: E402
from ntn.viz.style import OKABE_ITO, apply_style, save_figure  # noqa: E402

log = get_logger("phase2-viz")

SEVERITY_COLORS = {"Low": OKABE_ITO[2], "Moderate": OKABE_ITO[3], "High": OKABE_ITO[1]}
PLATFORMS = ("LEO", "MEO", "GEO", "HAPS", "UAV")
# Gallery frames use a fixed SIR so that the classes are visually comparable.
GALLERY_SIR_DB = {k: 0.0 for k in range(1, 7)} | {7: -15.0}


def to_markdown(df: pd.DataFrame, floatfmt: str = ".3g") -> str:
    cols = [str(c) for c in df.columns]

    def fmt(v):
        return format(float(v), floatfmt) if isinstance(v, (float, np.floating)) else str(v)

    lines = ["| " + " | ".join(cols) + " |", "|" + "|".join("---" for _ in cols) + "|"]
    lines += ["| " + " | ".join(fmt(v) for v in row) + " |" for row in df.itertuples(index=False)]
    return "\n".join(lines) + "\n"


def save_table(df: pd.DataFrame, out: Path, name: str) -> None:
    df.to_csv(out / f"{name}.csv", index=False)
    (out / f"{name}.md").write_text(to_markdown(df), encoding="utf-8")


def gallery_frames(cfg: Config, snr_db: float, seed_offset: int = 0) -> list[tuple]:
    """One illustrative LEO frame per class with a fixed SIR (same seed per class across SNRs)."""
    frames = []
    for c in range(N_CLASSES):
        seed = 777_000 + 31 * c + seed_offset
        rx, lab, comp = generate_frame(
            seed,
            c,
            snr_db,
            cfg,
            return_components=True,
            sir_db=GALLERY_SIR_DB.get(c),
            platform="LEO",
        )
        frames.append((rx, lab, comp))
    return frames


def _row_label(lab: dict) -> str:
    if not lab["has_interference"]:
        return CLASS_LABELS[lab["class_id"]]
    types = lab["interferer_subtypes"].replace(";", " + ")
    sir = round(lab["sir_db"]) + 0  # "+ 0" turns -0 into 0
    return f"{CLASS_LABELS[lab['class_id']]}\n{types}, SIR {sir:.0f} dB"


def fig_gallery(cfg: Config, snr_db: float, out: Path, name: str) -> None:
    fs = cfg.signal.fs_hz
    frames = gallery_frames(cfg, snr_db)
    fig, axs = plt.subplots(8, 3, figsize=(15, 24), gridspec_kw={"width_ratios": [1.3, 1, 1.2]})
    t_us = np.arange(cfg.signal.frame_len_samples) / fs * 1e6
    for r, (rx, lab, comp) in enumerate(frames):
        ax = axs[r, 0]
        ax.plot(t_us, np.abs(rx), color=OKABE_ITO[7], lw=0.7, label="|rx|")
        if lab["has_interference"]:
            ax.plot(
                t_us,
                np.abs(comp["i"]),
                color=OKABE_ITO[1],
                lw=0.7,
                alpha=0.8,
                label="|interference| (truth)",
            )
        ax.set_xlim(0, t_us[-1])
        ax.set_ylabel("Envelope (linear)")
        ax.set_title(_row_label(lab), loc="left", fontsize=9.5, fontweight="bold")
        if r == 0 or lab["has_interference"] and r == 1:
            ax.legend(loc="upper right", fontsize=7.5)
        f, p = welch_psd_db(rx, fs, nperseg=128, normalize_power=True)
        axs[r, 1].plot(f / 1e6, p, color=OKABE_ITO[0])
        axs[r, 1].set_xlim(-2.5, 2.5)
        axs[r, 1].set_ylim(-100, -40)
        axs[r, 1].set_ylabel("PSD (dBFS/Hz)")
        plot_spectrogram(axs[r, 2], rx, fs, nperseg=64, noverlap=48, dynamic_range_db=45)
        if r < 7:
            for ax in axs[r]:
                ax.set_xlabel("")
    axs[7, 0].set_xlabel("Time (µs)")
    axs[7, 1].set_xlabel("Frequency (MHz)")
    axs[0, 0].set_title(
        "Time-domain envelope\n" + _row_label(frames[0][1]),
        loc="left",
        fontsize=9.5,
        fontweight="bold",
    )
    axs[0, 1].set_title("Welch PSD")
    axs[0, 2].set_title("Spectrogram")
    fig.suptitle(
        f"Class gallery at SNR = {snr_db:+.0f} dB (LEO, SIR 0 dB for C2-C7, -15 dB for C8)",
        fontsize=13,
        y=0.997,
    )
    fig.tight_layout()
    save_figure(fig, out, name)


def fig_spectrogram_gallery(cfg: Config, out: Path) -> None:
    fs = cfg.signal.fs_hz
    snrs = (-10.0, 0.0, 10.0)
    fig, axs = plt.subplots(8, 3, figsize=(13, 22), sharex=True, sharey=True)
    for c_idx, snr in enumerate(snrs):
        for r, (rx, lab, _) in enumerate(gallery_frames(cfg, snr)):
            plot_spectrogram(
                axs[r, c_idx], rx, fs, nperseg=64, noverlap=48, dynamic_range_db=45, colorbar=False
            )
            if r == 0:
                axs[r, c_idx].set_title(f"SNR = {snr:+.0f} dB")
            if c_idx == 0:
                axs[r, c_idx].set_ylabel(f"{CLASS_LABELS[r]}\nFrequency (MHz)")
            else:
                axs[r, c_idx].set_ylabel("")
            if r < 7:
                axs[r, c_idx].set_xlabel("")
    fig.suptitle(
        "Spectrograms of the same frames at three SNRs (colour scale per panel, 45 dB range)",
        fontsize=12,
        y=0.997,
    )
    fig.tight_layout()
    save_figure(fig, out, "p2_fig03_spectrogram_gallery")


def fig_component_psd(cfg: Config, out: Path) -> None:
    fs = cfg.signal.fs_hz
    w = cfg.signal.occupied_bw_hz / 2
    cases = [
        ("wifi", None),
        ("bt", None),
        ("lte", None),
        ("nb", "cw"),
        ("wb", "barrage"),
        ("wb", "sweep"),
    ]
    fig, axs = plt.subplots(2, 3, figsize=(15, 8.5), sharey=True)
    for ax, (key, want) in zip(axs.ravel(), cases):
        cid = 1 + INTERFERER_TYPES.index(key)
        for seed in range(500):
            rx, lab, comp = generate_frame(
                880_000 + 7 * cid + seed,
                cid,
                20.0,
                cfg,
                return_components=True,
                sir_db=0.0,
                platform="LEO",
            )
            if want is None or lab["interferer_subtypes"] == want:
                break
        f0 = lab["doppler_hz"] + lab["cfo_hz"]
        for x, col, name in (
            (comp["s"], OKABE_ITO[0], "NTN signal s"),
            (comp["i"], OKABE_ITO[1], "Interference i"),
            (comp["n"], "0.55", "Noise n"),
        ):
            f, p = welch_psd_db(x, fs, nperseg=128)
            ax.plot(f / 1e6, p, color=col, label=name, lw=1.1)
        ax.axvspan(
            (f0 - w) / 1e6,
            (f0 + w) / 1e6,
            color=OKABE_ITO[0],
            alpha=0.08,
            label="NTN occupied band",
        )
        fc = float(lab["interf_center_hz"].split(";")[0])
        bw = float(lab["interf_bw_hz"].split(";")[0])
        if bw > 0:
            ax.axvspan(
                (fc - bw / 2) / 1e6,
                (fc + bw / 2) / 1e6,
                color=OKABE_ITO[1],
                alpha=0.08,
                label="Nominal interferer band",
            )
        else:
            ax.axvline(fc / 1e6, color=OKABE_ITO[1], ls="--", lw=0.8)
        for edge in (-2.0, 2.0):
            ax.axvline(edge, color="0.3", ls=":", lw=0.9)
        ax.set_title(
            f"{TYPE_LABELS[key]} ({lab['interferer_subtypes']}), overlap "
            f"{float(lab['overlap_frac']):.2f}, in-band INR {lab['inr_inband_db']:.1f} dB",
            fontsize=9.5,
        )
        ax.set_xlim(-2.5, 2.5)
        ax.set_ylim(-110, -40)
        ax.set_xlabel("Frequency (MHz)")
    for ax in axs[:, 0]:
        ax.set_ylabel("PSD (dB/Hz)")
    axs[0, 0].legend(loc="upper left", fontsize=7.5)
    fig.suptitle(
        "Component PSDs (SNR 20 dB, SIR 0 dB): NTN band vs interferer band; "
        "dotted lines mark the ±2 MHz interference limit",
        fontsize=12,
    )
    fig.tight_layout()
    save_figure(fig, out, "p2_fig04_interferer_psd_components")


def fig_distribution(labels: pd.DataFrame, out: Path) -> None:
    fig, axs = plt.subplots(1, 2, figsize=(15, 4.8), gridspec_kw={"width_ratios": [1, 1.6]})
    counts = labels.groupby("class_id").size()
    axs[0].bar([CLASS_LABELS[c] for c in counts.index], counts.values, color=OKABE_ITO[0])
    axs[0].set_ylabel("Frames")
    axs[0].set_title("Frames per class")
    axs[0].tick_params(axis="x", rotation=40)
    for x, v in enumerate(counts.values):
        axs[0].text(x, v, str(v), ha="center", va="bottom", fontsize=8)
    tab = labels.pivot_table(index="class_id", columns="snr_db", values="frame_id", aggfunc="count")
    im = axs[1].imshow(tab.values, aspect="auto", cmap="viridis")
    axs[1].set_yticks(range(len(tab.index)), [CLASS_LABELS[c] for c in tab.index])
    axs[1].set_xticks(range(len(tab.columns)), [f"{s:.0f}" for s in tab.columns], fontsize=8)
    axs[1].set_xlabel("SNR (dB)")
    axs[1].set_title("Frames per class and SNR level")
    axs[1].grid(False)
    for (i, j), v in np.ndenumerate(tab.values):
        axs[1].text(j, i, str(int(v)), ha="center", va="center", fontsize=6.5, color="white")
    plt.colorbar(im, ax=axs[1], pad=0.01).set_label("Frames")
    fig.tight_layout()
    save_figure(fig, out, "p2_fig05_class_snr_distribution")


def fig_sir_inr(labels: pd.DataFrame, out: Path) -> None:
    sub = labels[labels.has_interference]
    classes = sorted(sub.class_id.unique())
    fig, axs = plt.subplots(1, 3, figsize=(17, 5))
    for ax, col, title in (
        (axs[0], "sir_db", "Wideband SIR"),
        (axs[1], "inr_db", "Wideband INR"),
        (axs[2], "inr_inband_db", "In-band INR (after matched filter)"),
    ):
        data = [sub.loc[sub.class_id == c, col].to_numpy() for c in classes]
        parts = ax.violinplot(data, showmedians=True, showextrema=False)
        for k, b in enumerate(parts["bodies"]):
            b.set_facecolor(OKABE_ITO[1] if classes[k] == 7 else OKABE_ITO[0])
            b.set_alpha(0.55)
        ax.set_xticks(range(1, len(classes) + 1), [CLASS_LABELS[c] for c in classes], rotation=40)
        ax.set_ylabel(f"{title} (dB)")
        ax.set_title(title)
    axs[0].axhspan(-10, -5, color="0.85", alpha=0.6, label="5 dB gap between C2-C7 and C8")
    axs[0].legend(loc="lower left", fontsize=8)
    for thr, lab in (
        (inr_threshold_db(2.0), "Low/Moderate"),
        (inr_threshold_db(5.0), "Moderate/High"),
    ):
        axs[2].axhline(thr, color="0.3", ls="--", lw=0.9)
        axs[2].text(0.6, thr + 0.8, f"{lab} ({thr:+.2f} dB)", fontsize=7.5)
    fig.suptitle(
        "Interference-level distributions per class (C1 has no interference and is omitted)"
    )
    fig.tight_layout()
    save_figure(fig, out, "p2_fig06_sir_inr_distributions")


def fig_channel_distributions(labels: pd.DataFrame, out: Path) -> None:
    fig, axs = plt.subplots(2, 2, figsize=(13, 9))
    pc = labels.platform.value_counts().reindex(PLATFORMS)
    axs[0, 0].bar(pc.index, pc.values, color=OKABE_ITO[:5])
    axs[0, 0].set_ylabel("Frames")
    axs[0, 0].set_title("Platform")
    mc = labels.modulation.value_counts()
    axs[0, 1].bar([m.upper() for m in mc.index], mc.values, color=OKABE_ITO[:2])
    axs[0, 1].set_ylabel("Frames")
    axs[0, 1].set_title("NTN modulation")
    bins = np.linspace(-50, 50, 101)
    for p, col in zip(PLATFORMS, OKABE_ITO):
        axs[1, 0].hist(
            (
                labels.loc[labels.platform == p, "doppler_hz"]
                + labels.loc[labels.platform == p, "cfo_hz"]
            )
            / 1e3,
            bins=bins,
            histtype="step",
            lw=1.3,
            color=col,
            label=p,
        )
    axs[1, 0].set_xlabel("Total frequency offset, Doppler + CFO (kHz)")
    axs[1, 0].set_ylabel("Frames")
    axs[1, 0].set_yscale("log")
    axs[1, 0].set_title("Frequency offset by platform")
    axs[1, 0].legend(fontsize=8)
    bins = np.linspace(0, 20, 41)
    for p, col in zip(PLATFORMS, OKABE_ITO):
        axs[1, 1].hist(
            labels.loc[labels.platform == p, "k_factor_db"],
            bins=bins,
            histtype="step",
            lw=1.3,
            color=col,
            label=p,
        )
    axs[1, 1].set_xlabel("Rician K-factor (dB)")
    axs[1, 1].set_ylabel("Frames")
    axs[1, 1].set_title("K-factor by platform")
    axs[1, 1].legend(fontsize=8)
    fig.suptitle("Channel-parameter distributions in the dataset")
    fig.tight_layout()
    save_figure(fig, out, "p2_fig07_channel_distributions")


def fig_realized_vs_target(labels: pd.DataFrame, out: Path) -> None:
    fig, axs = plt.subplots(1, 2, figsize=(12, 5.2))
    rng = np.random.default_rng(0)
    jitter = rng.uniform(-0.4, 0.4, len(labels))
    axs[0].scatter(
        labels.snr_db + jitter,
        labels.snr_realized_db,
        s=3,
        alpha=0.3,
        color=OKABE_ITO[0],
        label="frames (target jittered ±0.4 dB for visibility)",
    )
    axs[0].plot([-21, 21], [-21, 21], color="k", lw=0.9, label="y = x")
    err = np.max(np.abs(labels.snr_realized_db - labels.snr_db))
    axs[0].set_title(f"SNR: max |realised - target| = {err:.1e} dB (labels.csv)")
    axs[0].set_xlabel("Target SNR (dB)")
    axs[0].set_ylabel("Realised SNR (dB)")
    axs[0].legend(loc="upper left", fontsize=8)
    sub = labels[labels.has_interference]
    axs[1].scatter(
        sub.sir_target_db,
        sub.sir_db,
        s=3,
        alpha=0.3,
        c=np.where(sub.class_id == 7, OKABE_ITO[1], OKABE_ITO[0]),
    )
    axs[1].plot([-21, 11], [-21, 11], color="k", lw=0.9)
    err = np.max(np.abs(sub.sir_db - sub.sir_target_db))
    axs[1].set_title(f"SIR: max |realised - target| = {err:.1e} dB (labels.csv)")
    axs[1].set_xlabel("Target SIR (dB)")
    axs[1].set_ylabel("Realised SIR (dB)")
    axs[1].scatter([], [], color=OKABE_ITO[0], label="C2-C7")
    axs[1].scatter([], [], color=OKABE_ITO[1], label="C8 Strong")
    axs[1].legend(loc="upper left", fontsize=8)
    fig.tight_layout()
    save_figure(fig, out, "p2_fig08_realized_vs_target")


def fig_severity(labels: pd.DataFrame, out: Path) -> pd.DataFrame:
    tab = (
        labels.groupby(["class_id", "severity_true"])
        .size()
        .unstack(fill_value=0)
        .reindex(columns=list(SEVERITY_LEVELS), fill_value=0)
    )
    frac = tab.div(tab.sum(axis=1), axis=0)
    fig, ax = plt.subplots(figsize=(11, 5))
    bottom = np.zeros(len(frac))
    names = [CLASS_LABELS[c] for c in frac.index]
    for lev in SEVERITY_LEVELS:
        ax.bar(names, 100 * frac[lev], bottom=100 * bottom, color=SEVERITY_COLORS[lev], label=lev)
        for x, (b, v) in enumerate(zip(bottom, frac[lev])):
            if v > 0.04:
                ax.text(
                    x,
                    100 * (b + v / 2),
                    f"{100 * v:.0f}%",
                    ha="center",
                    va="center",
                    fontsize=8,
                    color="white",
                )
        bottom += frac[lev].to_numpy()
    ax.set_ylabel("Frames (%)")
    ax.set_ylim(0, 100)
    ax.set_title("True severity per class (SINR loss: Low < 2 dB, Moderate 2-5 dB, High > 5 dB)")
    ax.legend(loc="upper left", bbox_to_anchor=(1.0, 1.0))
    ax.tick_params(axis="x", rotation=30)
    fig.tight_layout()
    save_figure(fig, out, "p2_fig09_severity_per_class")
    out_tab = tab.copy()
    out_tab.insert(0, "class", names)
    return out_tab.reset_index(drop=True)


def summary_tables(labels: pd.DataFrame) -> dict[str, pd.DataFrame]:
    rows = []
    for c in range(N_CLASSES):
        d = labels[labels.class_id == c]
        fin = d[np.isfinite(d.sir_db)]
        rows.append(
            {
                "class": CLASS_LABELS[c],
                "frames": len(d),
                "sir_db_min": fin.sir_db.min() if len(fin) else np.nan,
                "sir_db_max": fin.sir_db.max() if len(fin) else np.nan,
                "inr_inband_db_median": fin.inr_inband_db.median() if len(fin) else np.nan,
                "sinr_loss_db_median": d.sinr_loss_db.median(),
                "pct_high_severity": 100 * (d.severity_true == "High").mean(),
            }
        )
    per_class = pd.DataFrame(rows)

    src_rows = []
    for _, r in labels[labels.has_interference].iterrows():
        for t, st, pl, ov in zip(
            r.interferer_types.split(";"),
            r.interferer_subtypes.split(";"),
            r.interf_placement.split(";"),
            str(r.overlap_frac).split(";"),
        ):
            src_rows.append({"type": t, "subtype": st, "placement": pl, "overlap": float(ov)})
    src = pd.DataFrame(src_rows)
    subtypes = src.groupby(["type", "subtype"]).size().rename("sources").reset_index()
    placement = src.groupby(["type", "placement"]).size().unstack(fill_value=0).reset_index()
    return {
        "p2_table_class_summary": per_class,
        "p2_table_interferer_subtypes": subtypes,
        "p2_table_interferer_placement": placement,
    }


def main() -> None:
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--config", type=Path, default=None)
    args = ap.parse_args()
    cfg = load_config(args.config)
    apply_style()
    labels = load_labels(data_dir(PROJECT_ROOT, args.quick))
    fig_dir = ensure_dir(RESULTS_ROOT / "phase2" / "figures")
    tab_dir = ensure_dir(RESULTS_ROOT / "phase2" / "tables")
    log.info("Loaded %d labels", len(labels))

    fig_gallery(cfg, 10.0, fig_dir, "p2_fig01_class_gallery_snr10")
    fig_gallery(cfg, 0.0, fig_dir, "p2_fig02_class_gallery_snr0")
    fig_spectrogram_gallery(cfg, fig_dir)
    fig_component_psd(cfg, fig_dir)
    fig_distribution(labels, fig_dir)
    fig_sir_inr(labels, fig_dir)
    fig_channel_distributions(labels, fig_dir)
    fig_realized_vs_target(labels, fig_dir)
    sev = fig_severity(labels, fig_dir)
    save_table(sev, tab_dir, "p2_table_severity_per_class")
    for name, df in summary_tables(labels).items():
        save_table(df, tab_dir, name)

    stats = {
        "n_frames": len(labels),
        "severity_counts": labels.severity_true.value_counts().to_dict(),
        "platform_counts": labels.platform.value_counts().to_dict(),
        "modulation_counts": labels.modulation.value_counts().to_dict(),
        "inr_thresholds_db": {
            "low_moderate": inr_threshold_db(2.0),
            "moderate_high": inr_threshold_db(5.0),
        },
        "snr_inband_minus_snr_db_clean": {
            "mean": float((labels.snr_inband_db - labels.snr_db)[labels.class_id == 0].mean()),
            "std": float((labels.snr_inband_db - labels.snr_db)[labels.class_id == 0].std()),
        },
        "max_abs_total_offset_hz": float((labels.doppler_hz + labels.cfo_hz).abs().max()),
    }
    save_json(stats, tab_dir / ("dataset_stats_quick.json" if args.quick else "dataset_stats.json"))
    log.info("Figures and tables written")


if __name__ == "__main__":
    main()
