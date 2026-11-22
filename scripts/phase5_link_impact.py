"""Phase 5b: link impact (BER, throughput, spectral efficiency) and severity on the test split.

Uses ``results/phase5/tables/p5_characterization_results.csv`` from phase5_characterize.py.
* BER theory from SINR (Gaussian approximation: interference + noise treated as AWGN,
  Es/N0 = in-band SINR), using the true and the estimated SINR.
* Genie-aided measured BER on every test frame (frame rebuilt from its seed).
* A dedicated Monte-Carlo sweep per interferer type (fixed modulation, many frames) giving
  measured-vs-theory BER curves with >= 1e5 bits per plotted point.
* Uncoded and DVB-S2 ACM throughput, Shannon and ACM spectral efficiency, losses against the
  interference-free baseline (SINR = in-band SNR).
* Severity from the estimated in-band INR against the true severity.

Usage
-----
    python scripts/phase5_link_impact.py [--quick]
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from joblib import Parallel, delayed  # noqa: E402
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score  # noqa: E402

from ntn.characterization.ber import ber_theory, genie_bit_errors  # noqa: E402
from ntn.characterization.modcod import modcod_table  # noqa: E402
from ntn.characterization.severity import (
    SEVERITY_LEVELS,
    inr_threshold_db,
    severity_from_loss,
)  # noqa: E402
from ntn.characterization.throughput import (  # noqa: E402
    acm_throughput,
    loss_percent,
    shannon_efficiency,
    uncoded_throughput,
)
from ntn.classes import CLASS_KEYS, CLASS_LABELS, N_CLASSES  # noqa: E402
from ntn.config import PROJECT_ROOT, RESULTS_ROOT, Config, load_config  # noqa: E402
from ntn.dataset.generator import generate_frame  # noqa: E402
from ntn.dataset.storage import data_dir, load_labels  # noqa: E402
from ntn.utils.io import ensure_dir, load_json, save_json  # noqa: E402
from ntn.utils.logging import get_logger  # noqa: E402
from ntn.viz.style import OKABE_ITO, apply_style, save_figure  # noqa: E402

log = get_logger("phase5-link")
CLASS_COLORS = OKABE_ITO + ["#999999"]
SEV_COLORS = {"Low": OKABE_ITO[2], "Moderate": OKABE_ITO[3], "High": OKABE_ITO[1]}
SWEEP_TYPES = ("clean", "wifi", "bt", "lte", "nb", "wb")
SINR_BINS = np.arange(-6.0, 32.0, 2.0)
MIN_BITS = 100_000


def to_markdown(df, floatfmt=".3g"):
    cols = [str(c) for c in df.columns]

    def fmt(v):
        return format(float(v), floatfmt) if isinstance(v, (float, np.floating)) else str(v)

    lines = ["| " + " | ".join(cols) + " |", "|" + "|".join("---" for _ in cols) + "|"]
    lines += ["| " + " | ".join(fmt(v) for v in row) + " |" for row in df.itertuples(index=False)]
    return "\n".join(lines) + "\n"


def save_table(df, out, name):
    df.to_csv(out / f"{name}.csv", index=False)
    (out / f"{name}.md").write_text(to_markdown(df), encoding="utf-8")


def _genie_chunk(rows, cfg):
    out = []
    for seed, cid, snr, kw in rows:
        _, lab, comp = generate_frame(
            int(seed), int(cid), float(snr), cfg, return_components=True, **kw
        )
        e, b = genie_bit_errors(comp, lab, cfg.signal)
        out.append(
            {
                "errors": e,
                "bits": b,
                "sinr_ib": lab["sinr_inband_db"],
                "subtype": lab["interferer_subtypes"],
                "modulation": lab["modulation"],
            }
        )
    return out


def run_genie(rows, cfg, chunk=200):
    parts = Parallel(n_jobs=-1)(
        delayed(_genie_chunk)(rows[a : a + chunk], cfg) for a in range(0, len(rows), chunk)
    )
    return pd.DataFrame([r for p in parts for r in p])


def mc_sweep(cfg: Config, quick: bool) -> pd.DataFrame:
    """Measured BER vs in-band SINR per interferer type and modulation.

    SNR is fixed at +25 dB (Es/N0 = 34 dB) so that interference dominates the impairment; the
    SIR is swept from -10 to +20 dB. Clean frames sweep the SNR instead. Frames are binned by
    their realised in-band SINR.
    """
    n_per = 20 if quick else 500
    rows = []
    for t_i, key in enumerate(SWEEP_TYPES):
        cid = CLASS_KEYS.index(key)
        for m_i, mod in enumerate(("qpsk", "16qam")):
            levels = np.arange(-15.0, 21.0, 1.0) if key == "clean" else np.arange(-10.0, 21.0, 1.0)
            # Narrowband frames are split afterwards into CW and BPSK/FM (CW is one third of
            # them), so three times as many are drawn.
            n_type = 3 * n_per if key == "nb" else n_per
            for l_i, lev in enumerate(levels):
                for k in range(n_type):
                    seed = 7_000_000 + ((t_i * 2 + m_i) * 100 + l_i) * 10_000 + k
                    if key == "clean":
                        rows.append((seed, cid, lev, {"modulation": mod}))
                    else:
                        rows.append((seed, cid, 25.0, {"modulation": mod, "sir_db": lev}))
    df = run_genie(rows, cfg)
    df["type"] = [CLASS_KEYS[r[1]] for r in rows]
    return df


def aggregate_ber(df: pd.DataFrame, by: list[str]) -> pd.DataFrame:
    df = df.assign(
        sinr_bin=pd.cut(df.sinr_ib, np.append(SINR_BINS, 40.0), labels=SINR_BINS[:] + 1.0)
    )
    g = df.groupby(by + ["sinr_bin"], observed=True).agg(
        errors=("errors", "sum"), bits=("bits", "sum"), sinr_mean=("sinr_ib", "mean")
    )
    g = g.reset_index()
    g["ber"] = g.errors / g.bits
    return g


# ---------------------------------------------------------------------------------------


def main() -> None:
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--config", type=Path, default=None)
    args = ap.parse_args()
    cfg = load_config(args.config)
    apply_style()
    root = RESULTS_ROOT / "phase5"
    fig_dir, tab_dir = ensure_dir(root / "figures"), ensure_dir(root / "tables")
    sig = cfg.signal
    rs = sig.symbol_rate_hz
    res = pd.read_csv(tab_dir / "p5_characterization_results.csv")
    primary = load_json(tab_dir / "p5_primary_estimator.json")["primary_estimator"]
    labels = load_labels(data_dir(PROJECT_ROOT, args.quick)).set_index("frame_id")
    log.info("%d test frames, primary estimator %s", len(res), primary)

    # 1. Per-frame link quantities (true and estimated SINR).
    bps = np.where(res.modulation == "qpsk", 2, 4)
    est_sinr, est_snr, est_inr = (
        res[f"{primary}_sinr_ib"],
        res[f"{primary}_snr_ib"],
        res[f"{primary}_inr_ib"],
    )
    for tag, sinr, snr in (("true", res.sinr_ib_true, res.snr_ib_true), ("est", est_sinr, est_snr)):
        ber = np.where(
            res.modulation == "qpsk",
            ber_theory(sinr, "qpsk", kind="esn0"),
            ber_theory(sinr, "16qam", kind="esn0"),
        )
        ber_base = np.where(
            res.modulation == "qpsk",
            ber_theory(snr, "qpsk", kind="esn0"),
            ber_theory(snr, "16qam", kind="esn0"),
        )
        res[f"ber_{tag}"] = ber
        res[f"tput_unc_{tag}"] = uncoded_throughput(ber, bps, rs)
        res[f"tput_unc_base_{tag}"] = uncoded_throughput(ber_base, bps, rs)
        res[f"tput_acm_{tag}"], res[f"modcod_{tag}"] = acm_throughput(sinr, rs)
        res[f"tput_acm_base_{tag}"], _ = acm_throughput(snr, rs)
        res[f"se_shannon_{tag}"] = shannon_efficiency(sinr)
        res[f"se_shannon_base_{tag}"] = shannon_efficiency(snr)
        res[f"se_acm_{tag}"] = res[f"tput_acm_{tag}"] / rs
        res[f"tput_unc_loss_{tag}"] = loss_percent(
            res[f"tput_unc_{tag}"], res[f"tput_unc_base_{tag}"]
        )
        res[f"tput_acm_loss_{tag}"] = loss_percent(
            res[f"tput_acm_{tag}"], res[f"tput_acm_base_{tag}"]
        )
        res[f"se_loss_{tag}"] = loss_percent(
            res[f"se_shannon_{tag}"], res[f"se_shannon_base_{tag}"]
        )
    res["severity_est"] = severity_from_loss(
        10 * np.log10(1 + 10 ** (est_inr / 10)),
        cfg.severity.low_max_db,
        cfg.severity.moderate_max_db,
    )
    res["severity_est_A"] = severity_from_loss(
        10 * np.log10(1 + 10 ** (res.A_pred_inr_ib / 10)),
        cfg.severity.low_max_db,
        cfg.severity.moderate_max_db,
    )

    # 2. Genie-aided measured BER on every test frame.
    lab = labels.loc[res.frame_id]
    rows = list(zip(lab.seed, lab.class_id, lab.snr_db, [{}] * len(lab)))
    g = run_genie(rows, cfg)
    res["genie_errors"], res["genie_bits"] = g.errors.to_numpy(), g.bits.to_numpy()
    log.info(
        "Genie BER on %d frames: %d errors / %d bits",
        len(res),
        res.genie_errors.sum(),
        res.genie_bits.sum(),
    )

    # 3. Dedicated Monte-Carlo sweep.
    sweep = mc_sweep(cfg, args.quick)
    sweep.loc[(sweep.type == "nb") & (sweep.subtype == "cw"), "type"] = "nb_cw"
    sweep.loc[sweep.type == "nb", "type"] = "nb_mod"
    sw = aggregate_ber(sweep, ["type", "modulation"])
    sw["ber_theory"] = [
        float(ber_theory(s, m, kind="esn0")) for s, m in zip(sw.sinr_mean, sw.modulation)
    ]
    sw["reliable"] = sw.bits >= MIN_BITS
    sw.to_csv(tab_dir / "p5_ber_sweep.csv", index=False)
    log.info(
        "Monte-Carlo sweep: %d frames, %d points with >= 1e5 bits",
        len(sweep),
        int(sw.reliable.sum()),
    )

    # 4. Tables.
    res.to_csv(tab_dir / "p5_characterization_results.csv", index=False, float_format="%.5g")
    snr_groups = [(-20, -14), (-12, -6), (-4, 2), (4, 10), (12, 20)]
    rows_li = []
    for c in range(N_CLASSES):
        for lo, hi in snr_groups:
            s = res[(res.class_id == c) & res.snr_db.between(lo, hi)]
            sev = s.severity_true.value_counts(normalize=True)
            rows_li.append(
                {
                    "class": CLASS_LABELS[c],
                    "snr_group_db": f"{lo}..{hi}",
                    "n": len(s),
                    "mean_inr_ib_true_db": s.inr_ib_true.mean(),
                    "mean_sinr_ib_true_db": s.sinr_ib_true.mean(),
                    "mean_ber_theory_true": s.ber_true.mean(),
                    "ber_genie_measured": s.genie_errors.sum() / s.genie_bits.sum(),
                    "acm_tput_loss_true_pct": s.tput_acm_loss_true.mean(),
                    "acm_tput_loss_est_pct": s.tput_acm_loss_est.mean(),
                    "se_loss_true_pct": s.se_loss_true.mean(),
                    "se_loss_est_pct": s.se_loss_est.mean(),
                    "pct_low": 100 * sev.get("Low", 0),
                    "pct_moderate": 100 * sev.get("Moderate", 0),
                    "pct_high": 100 * sev.get("High", 0),
                }
            )
    li = pd.DataFrame(rows_li)
    save_table(li, tab_dir, "p5_table_link_impact")

    sev_rows = []
    for name, col in (
        (f"{primary} (primary)", "severity_est"),
        ("A, predicted class", "severity_est_A"),
    ):
        for gname, m in [("all", np.ones(len(res), bool))] + [
            (CLASS_LABELS[c], res.class_id == c) for c in range(N_CLASSES)
        ]:
            t, p = res.severity_true[m], res[col][m]
            sev_rows.append(
                {
                    "estimator": name,
                    "group": gname,
                    "n": int(m.sum()),
                    "accuracy": accuracy_score(t, p),
                    # macro-F1 over the severity levels present in this group's truth
                    "macro_f1": f1_score(
                        t,
                        p,
                        labels=[lv for lv in SEVERITY_LEVELS if (t == lv).any()],
                        average="macro",
                        zero_division=0,
                    ),
                }
            )
    sevt = pd.DataFrame(sev_rows)
    save_table(sevt, tab_dir, "p5_table_severity")
    cm = confusion_matrix(res.severity_true, res.severity_est, labels=list(SEVERITY_LEVELS))
    cm_a = confusion_matrix(res.severity_true, res.severity_est_A, labels=list(SEVERITY_LEVELS))

    valid = res.tput_acm_base_true > 0
    summary = {
        "primary_estimator": primary,
        "severity_accuracy": float(sevt.iloc[0].accuracy),
        "severity_macro_f1": float(sevt.iloc[0].macro_f1),
        "severity_accuracy_A": float(sevt[sevt.estimator.str.startswith("A")].iloc[0].accuracy),
        "severity_confusion": cm.tolist(),
        "severity_confusion_A": cm_a.tolist(),
        "inr_thresholds_db": [inr_threshold_db(2.0), inr_threshold_db(5.0)],
        "genie_ber_overall": float(res.genie_errors.sum() / res.genie_bits.sum()),
        "genie_bits_total": int(res.genie_bits.sum()),
        "mean_acm_tput_loss_true_pct": float(res.tput_acm_loss_true[valid].mean()),
        "mean_acm_tput_loss_est_pct": float(res.tput_acm_loss_est[valid].mean()),
        "acm_tput_loss_mae_pct_points": float(
            np.nanmean(np.abs(res.tput_acm_loss_est - res.tput_acm_loss_true)[valid])
        ),
        "mean_se_loss_true_pct": float(res.se_loss_true.mean()),
        "mean_se_loss_est_pct": float(res.se_loss_est.mean()),
        "modcod_agreement_pct": float(100 * np.mean(res.modcod_true == res.modcod_est)),
        "sweep_frames": int(len(sweep)),
        "sweep_points_reliable": int(sw.reliable.sum()),
    }
    save_json(summary, tab_dir / "p5_link_summary.json")

    # 5. Figures.
    styles = {
        "clean": (OKABE_ITO[7], "o"),
        "wifi": (OKABE_ITO[1], "s"),
        "bt": (OKABE_ITO[2], "^"),
        "lte": (OKABE_ITO[3], "D"),
        "nb_cw": (OKABE_ITO[4], "v"),
        "nb_mod": (OKABE_ITO[6], "<"),
        "wb": (OKABE_ITO[5], "P"),
    }
    names = {
        "clean": "Clean (AWGN only)",
        "wifi": "Wi-Fi (bursty OFDM)",
        "bt": "Bluetooth (GFSK)",
        "lte": "LTE (OFDM)",
        "nb_cw": "Narrowband CW tone",
        "nb_mod": "Narrowband BPSK/FM",
        "wb": "Wideband jammer",
    }
    fig, axs = plt.subplots(1, 2, figsize=(15, 6.2), layout="constrained")
    x = np.linspace(-6, 32, 300)
    for ax, mod in zip(axs, ("qpsk", "16qam")):
        ax.semilogy(
            x,
            ber_theory(x, mod, kind="esn0"),
            "k-",
            lw=1.6,
            label="Theory (Gaussian, Es/N0 = SINR)",
        )
        for t, (col, mk) in styles.items():
            s = sw[(sw.type == t) & (sw.modulation == mod) & sw.reliable & (sw.errors > 0)]
            ax.semilogy(
                s.sinr_mean, s.ber, marker=mk, ls="--", lw=0.9, color=col, ms=5, label=names[t]
            )
        ax.set_ylim(1e-6, 0.5)
        ax.set_xlim(-6, 30)
        ax.set_xlabel("In-band SINR (dB)")
        ax.set_ylabel("Bit error rate")
        ax.set_title(f"{mod.upper()}: measured (genie receiver) vs Gaussian theory")
        ax.grid(True, which="both", alpha=0.3)
    axs[1].legend(loc="lower left", fontsize=8)
    fig.suptitle(
        f"BER vs in-band SINR per interferer type (Monte-Carlo, >= 1e5 bits per point, "
        f"{len(sweep)} frames, SNR +25 dB)"
    )
    save_figure(fig, fig_dir, "p5_fig07_ber_vs_sinr_per_type")

    fig, axs = plt.subplots(2, 4, figsize=(19, 8.5), sharex=True, sharey=True, layout="constrained")
    for c, ax in enumerate(axs.ravel()):
        s = res[res.class_id == c].groupby("snr_db")
        ax.semilogy(
            s.ber_true.mean().index,
            s.ber_true.mean().clip(lower=1e-7),
            color=OKABE_ITO[0],
            label="Theory, true SINR",
        )
        ax.semilogy(
            s.ber_est.mean().index,
            s.ber_est.mean().clip(lower=1e-7),
            color=OKABE_ITO[1],
            ls="--",
            label=f"Theory, estimated SINR ({primary})",
        )
        meas = s.genie_errors.sum() / s.genie_bits.sum()
        ax.semilogy(
            meas.index,
            meas.where(meas > 0),
            "o",
            color=OKABE_ITO[7],
            ms=3.5,
            label="Measured (genie)",
        )
        ax.set_title(CLASS_LABELS[c])
        ax.set_ylim(1e-6, 0.6)
        ax.grid(True, which="both", alpha=0.3)
    for ax in axs[1]:
        ax.set_xlabel("SNR (dB)")
    for ax in axs[:, 0]:
        ax.set_ylabel("Mean BER")
    axs[0, 0].legend(fontsize=7.5, loc="lower left")
    fig.suptitle(
        "BER vs SNR per class (frame modulations as in the test set; points with zero errors omitted)"
    )
    save_figure(fig, fig_dir, "p5_fig08_ber_vs_snr_per_class")

    fig, axs = plt.subplots(2, 4, figsize=(19, 8.5), sharex=True, sharey=True, layout="constrained")
    for c, ax in enumerate(axs.ravel()):
        s = res[res.class_id == c].groupby("snr_db")
        ax.plot(
            s.tput_acm_base_true.mean().index,
            s.tput_acm_base_true.mean() / 1e3,
            color="0.5",
            lw=2,
            label="Baseline ACM (no interference)",
        )
        ax.plot(
            s.tput_acm_true.mean().index,
            s.tput_acm_true.mean() / 1e3,
            color=OKABE_ITO[0],
            label="ACM, true SINR",
        )
        ax.plot(
            s.tput_acm_est.mean().index,
            s.tput_acm_est.mean() / 1e3,
            color=OKABE_ITO[1],
            ls="--",
            label=f"ACM, estimated SINR ({primary})",
        )
        ax.plot(
            s.tput_unc_true.mean().index,
            s.tput_unc_true.mean() / 1e3,
            color=OKABE_ITO[2],
            label="Uncoded, true SINR",
        )
        ax.set_title(CLASS_LABELS[c])
    for ax in axs[1]:
        ax.set_xlabel("SNR (dB)")
    for ax in axs[:, 0]:
        ax.set_ylabel("Mean throughput (kbit/s)")
    axs[0, 0].legend(fontsize=7.5, loc="upper left")
    fig.suptitle(
        f"Throughput vs SNR per class (Rs = {rs / 1e3:.0f} ksym/s; uncoded: 1024-bit packets)"
    )
    save_figure(fig, fig_dir, "p5_fig09_throughput_vs_snr_per_class")

    def heat(col_true, col_est, title, fname, label):
        fig, axs = plt.subplots(1, 2, figsize=(17, 5), layout="constrained")
        for ax, col, ttl in (
            (axs[0], col_true, "true SINR"),
            (axs[1], col_est, f"estimated SINR ({primary})"),
        ):
            piv = res.pivot_table(index="class_id", columns="snr_db", values=col, aggfunc="mean")
            im = ax.imshow(piv.values, aspect="auto", cmap="magma_r", vmin=0, vmax=100)
            ax.set_yticks(range(N_CLASSES), [CLASS_LABELS[c] for c in piv.index])
            ax.set_xticks(range(len(piv.columns)), [f"{v:.0f}" for v in piv.columns], fontsize=8)
            ax.set_xlabel("SNR (dB)")
            ax.set_title(f"{title}, {ttl}")
            ax.grid(False)
            for (i, j), v in np.ndenumerate(piv.values):
                if np.isfinite(v):
                    ax.text(
                        j,
                        i,
                        f"{v:.0f}",
                        ha="center",
                        va="center",
                        fontsize=6,
                        color="white" if v > 55 else "black",
                    )
        fig.colorbar(im, ax=axs, shrink=0.9).set_label(label)
        save_figure(fig, fig_dir, fname)

    heat(
        "tput_acm_loss_true",
        "tput_acm_loss_est",
        "ACM throughput loss (%)",
        "p5_fig10_throughput_loss_heatmap",
        "Mean loss vs interference-free (%); blank: baseline in outage",
    )
    heat(
        "se_loss_true",
        "se_loss_est",
        "Shannon spectral-efficiency loss (%)",
        "p5_fig12_se_loss_heatmap",
        "Mean loss vs interference-free (%)",
    )

    fig, ax = plt.subplots(figsize=(10, 6))
    sx = np.linspace(-10, 32, 400)
    ax.plot(sx, shannon_efficiency(sx), color=OKABE_ITO[0], lw=1.8, label="Shannon log2(1 + SINR)")
    tab = modcod_table().sort_values("esn0_req_db")
    eta, _ = acm_throughput(sx, 1.0)  # returns (Rs eta, names); Rs = 1 gives eta
    ax.step(sx, eta, where="post", color=OKABE_ITO[1], lw=1.6, label="DVB-S2 ACM (best MODCOD)")
    ax.scatter(tab.esn0_req_db, tab.eta, s=12, color=OKABE_ITO[1], zorder=3)
    rng = np.random.default_rng(0)
    pick = rng.choice(len(res), min(1500, len(res)), replace=False)
    ax.scatter(
        res.sinr_ib_true.iloc[pick],
        res.se_acm_true.iloc[pick] + rng.uniform(-0.05, 0.05, len(pick)),
        s=4,
        alpha=0.3,
        color="0.4",
        label="Test frames (true SINR, jittered)",
    )
    ax.set_xlabel("In-band SINR = Es/(N0 + I0) (dB)")
    ax.set_ylabel("Spectral efficiency (bit/s/Hz or bit/symbol)")
    ax.set_xlim(-10, 32)
    ax.set_title("Spectral efficiency vs SINR: Shannon bound vs DVB-S2 ACM staircase")
    ax.legend(loc="upper left")
    save_figure(fig, fig_dir, "p5_fig11_spectral_efficiency_vs_sinr")

    fig, ax = plt.subplots(figsize=(13, 5.2), layout="constrained")
    w = 0.38
    for k, (col, lab_, hatch) in enumerate(
        (("severity_true", "true", ""), ("severity_est", f"estimated ({primary})", "//"))
    ):
        frac = (
            res.groupby("class_id")[col]
            .value_counts(normalize=True)
            .unstack(fill_value=0)
            .reindex(columns=list(SEVERITY_LEVELS), fill_value=0)
        )
        bottom = np.zeros(N_CLASSES)
        for lev in SEVERITY_LEVELS:
            ax.bar(
                np.arange(N_CLASSES) + (k - 0.5) * w,
                100 * frac[lev],
                w,
                bottom=100 * bottom,
                color=SEV_COLORS[lev],
                hatch=hatch,
                edgecolor="white",
                label=f"{lev} ({lab_})",
            )
            bottom += frac[lev].to_numpy()
    ax.set_xticks(range(N_CLASSES), [CLASS_LABELS[c] for c in range(N_CLASSES)])
    ax.set_ylabel("Frames (%)")
    ax.set_title("Severity distribution per class: true (left bars) vs estimated (right, hatched)")
    ax.legend(ncol=2, fontsize=8, loc="upper left", bbox_to_anchor=(1.0, 1.0))
    save_figure(fig, fig_dir, "p5_fig13_severity_distribution")

    fig, axs = plt.subplots(1, 2, figsize=(12, 5.2), layout="constrained")
    for ax, m, ttl in (
        (
            axs[0],
            cm,
            f"Estimator {primary} (primary): accuracy {100 * summary['severity_accuracy']:.1f} %",
        ),
        (
            axs[1],
            cm_a,
            f"Estimator A, predicted class: accuracy {100 * summary['severity_accuracy_A']:.1f} %",
        ),
    ):
        mn = m / m.sum(1, keepdims=True)
        im = ax.imshow(100 * mn, cmap="Blues", vmin=0, vmax=100)
        for (i, j), v in np.ndenumerate(m):
            ax.text(
                j,
                i,
                f"{v}\n({100 * mn[i, j]:.0f} %)",
                ha="center",
                va="center",
                fontsize=9,
                color="white" if mn[i, j] > 0.6 else "black",
            )
        ax.set_xticks(range(3), SEVERITY_LEVELS)
        ax.set_yticks(range(3), SEVERITY_LEVELS)
        ax.set_xlabel("Estimated severity")
        ax.set_ylabel("True severity")
        ax.set_title(ttl, fontsize=10)
        ax.grid(False)
    fig.colorbar(im, ax=axs, shrink=0.8).set_label("Row-normalised (%)")
    fig.suptitle("Severity confusion matrices (test set)")
    save_figure(fig, fig_dir, "p5_fig14_severity_confusion")
    log.info("Done: severity accuracy %.3f (%s)", summary["severity_accuracy"], primary)


if __name__ == "__main__":
    main()
