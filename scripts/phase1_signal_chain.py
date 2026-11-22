"""Phase 1: clean NTN downlink, NTN channel emulation, validation and figures.

Usage
-----
    python scripts/phase1_signal_chain.py --quick
    python scripts/phase1_signal_chain.py

Outputs go to ``results/phase1/{figures,tables}``.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch  # noqa: E402

from ntn.channel.awgn import awgn  # noqa: E402
from ntn.channel.doppler import (  # noqa: E402
    SPEED_OF_LIGHT,
    doppler_closed_form,
    orbit_doppler,
    orbital_speed,
)
from ntn.channel.impairments import PhaseFrequencyOffset  # noqa: E402
from ntn.channel.ntn_channel import NTNChannel  # noqa: E402
from ntn.channel.platforms import PLATFORM_NAMES, max_doppler_hz  # noqa: E402
from ntn.channel.rician import RicianChannel, estimate_k_factor, rician_pdf  # noqa: E402
from ntn.characterization.ber import ber_theory, simulate_ber_awgn  # noqa: E402
from ntn.config import PROJECT_ROOT, RESULTS_ROOT, Config, load_config  # noqa: E402
from ntn.signals.modulation import constellation  # noqa: E402
from ntn.signals.ntn_waveform import generate_ntn_burst, matched_filter_symbols  # noqa: E402
from ntn.signals.rrc import (  # noqa: E402
    isi_at_symbol_instants,
    isi_power_db,
    matched_filter,
    raised_cosine_cascade,
    rrc_power_spectrum,
    rrc_taps,
)
from ntn.utils.db import db10, power  # noqa: E402
from ntn.utils.io import ensure_dir, save_json  # noqa: E402
from ntn.utils.logging import get_logger  # noqa: E402
from ntn.utils.timing import Timer  # noqa: E402
from ntn.viz.signal_plots import (  # noqa: E402
    plot_constellation,
    plot_eye,
    plot_psd,
    plot_spectrogram,
    plot_time_domain,
    welch_psd_db,
)
from ntn.viz.style import OKABE_ITO, apply_style, save_figure  # noqa: E402

log = get_logger("phase1")

PLATFORM_COLORS = dict(zip(PLATFORM_NAMES, OKABE_ITO[:5]))


def rng_for(cfg: Config, stream: int) -> np.random.Generator:
    """Independent, reproducible random stream per experiment."""
    return np.random.default_rng([cfg.seed, 1, stream])


def to_markdown(df: pd.DataFrame, floatfmt: str = ".4g") -> str:
    """Render a DataFrame as a GitHub-style Markdown table without extra dependencies."""
    cols = list(df.columns)

    def fmt(v: object) -> str:
        if isinstance(v, (float, np.floating)):
            return format(float(v), floatfmt)
        return str(v)

    lines = ["| " + " | ".join(cols) + " |", "|" + "|".join("---" for _ in cols) + "|"]
    for _, row in df.iterrows():
        lines.append("| " + " | ".join(fmt(row[c]) for c in cols) + " |")
    return "\n".join(lines) + "\n"


def save_table(df: pd.DataFrame, tables_dir: Path, name: str) -> None:
    df.to_csv(tables_dir / f"{name}.csv", index=False)
    (tables_dir / f"{name}.md").write_text(to_markdown(df), encoding="utf-8")


# --------------------------------------------------------------------------------------
# Validation experiments
# --------------------------------------------------------------------------------------


def validate_rrc(cfg: Config) -> dict:
    s = cfg.signal
    return {
        "span_symbols": s.rrc_span_symbols,
        "n_taps": len(rrc_taps(s.rrc_beta, s.rrc_span_symbols, s.sps)),
        "tap_energy": float(np.sum(rrc_taps(s.rrc_beta, s.rrc_span_symbols, s.sps) ** 2)),
        "max_isi_configured_span": isi_at_symbol_instants(s.rrc_beta, s.rrc_span_symbols, s.sps),
        "isi_power_db_configured_span": isi_power_db(s.rrc_beta, s.rrc_span_symbols, s.sps),
        "max_isi_span32": isi_at_symbol_instants(s.rrc_beta, 32, s.sps),
        "isi_power_db_span32": isi_power_db(s.rrc_beta, 32, s.sps),
        "zero_isi_criterion": 1e-3,
    }


def validate_awgn(cfg: Config, n_trials: int) -> dict:
    rng = rng_for(cfg, 10)
    out = {"n_trials_per_snr": n_trials, "frame_len": cfg.signal.frame_len_samples, "per_snr": {}}
    burst = generate_ntn_burst(cfg.signal.frame_symbols, "qpsk", cfg.signal, rng)
    x = burst.samples[burst.payload_start : burst.payload_start + cfg.signal.frame_len_samples]
    worst_mean = 0.0
    worst_exact = 0.0
    for snr in (-20.0, -10.0, 0.0, 10.0, 20.0):
        errs, errs_exact = [], []
        for _ in range(n_trials):
            _, n = awgn(x, snr, measured=True, rng=rng, return_noise=True)
            errs.append(float(db10(power(x) / power(n))) - snr)
            _, n = awgn(x, snr, measured=True, rng=rng, exact_power=True, return_noise=True)
            errs_exact.append(float(db10(power(x) / power(n))) - snr)
        errs = np.asarray(errs)
        out["per_snr"][f"{snr:+.0f}"] = {
            "mean_error_db": float(errs.mean()),
            "std_error_db": float(errs.std()),
            "max_abs_error_db": float(np.max(np.abs(errs))),
            "max_abs_error_exact_power_db": float(np.max(np.abs(errs_exact))),
        }
        worst_mean = max(worst_mean, abs(float(errs.mean())))
        worst_exact = max(worst_exact, float(np.max(np.abs(errs_exact))))
    out["max_abs_mean_error_db"] = worst_mean
    out["max_abs_error_exact_power_db"] = worst_exact
    # Chi-square spread of a 1024-sample noise power estimate: std ~ (10/ln10) / sqrt(N) dB.
    out["predicted_std_db"] = float(10 / np.log(10) / np.sqrt(cfg.signal.frame_len_samples))
    return out


def validate_ber(cfg: Config, quick: bool) -> tuple[dict, pd.DataFrame]:
    rng = rng_for(cfg, 20)
    min_errors = 200 if quick else 1000
    max_bits = 2_000_000 if quick else 20_000_000
    rows = []
    for scheme in ("qpsk", "16qam"):
        for ebn0 in np.arange(0.0, 14.0 + 1e-9, 1.0):
            with Timer() as t:
                pt = simulate_ber_awgn(scheme, float(ebn0), cfg.signal, rng, min_errors, max_bits)
            lo, hi = pt.ci95() if pt.errors else (0.0, 3.0 / pt.bits)
            th = float(ber_theory(ebn0, scheme))
            rows.append(
                {
                    "scheme": scheme,
                    "ebn0_db": float(ebn0),
                    "bits": pt.bits,
                    "errors": pt.errors,
                    "ber_sim": pt.ber,
                    "ber_theory": th,
                    "ci95_low": lo,
                    "ci95_high": hi,
                    "theory_in_ci95": bool(lo <= th <= hi),
                    "rel_dev": (pt.ber - th) / th if pt.errors else float("nan"),
                    "seconds": t.elapsed,
                }
            )
            log.info(
                "BER %s Eb/N0=%4.1f dB: %d errors / %d bits -> %.3e (theory %.3e)",
                scheme,
                ebn0,
                pt.errors,
                pt.bits,
                pt.ber,
                th,
            )
    df = pd.DataFrame(rows)
    reliable = df[df.errors >= 100]
    summary = {
        "min_errors_target": min_errors,
        "max_bits_per_point": max_bits,
        "n_points": int(len(df)),
        "n_points_with_100plus_errors": int(len(reliable)),
        "theory_in_ci95_fraction_reliable": float(reliable.theory_in_ci95.mean()),
        "max_abs_rel_dev_reliable": float(np.max(np.abs(reliable.rel_dev))),
        "points_without_errors": df[df.errors == 0][["scheme", "ebn0_db", "bits"]].to_dict(
            "records"
        ),
    }
    return summary, df


def validate_cfo(cfg: Config) -> dict:
    fs = cfg.signal.fs_hz
    n = 2**16
    f = np.fft.fftshift(np.fft.fftfreq(n, 1 / fs))
    res = []
    for f_off in (-46_000.0, -4_000.0, 1_000.0, 13_000.0, 46_000.0):
        y = PhaseFrequencyOffset(f_off, 0.0, fs)(np.ones(n, dtype=complex))
        spec = np.fft.fftshift(np.abs(np.fft.fft(y * np.hanning(n))))
        f_peak = float(f[np.argmax(spec)])
        res.append({"offset_hz": f_off, "peak_hz": f_peak, "error_hz": f_peak - f_off})
    return {
        "fft_size": n,
        "bin_width_hz": fs / n,
        "tones": res,
        "max_abs_error_hz": max(abs(r["error_hz"]) for r in res),
    }


def rician_runs(cfg: Config, quick: bool) -> dict[float, np.ndarray]:
    """Long fading runs used for the K-factor validation and Fig. 10.

    The process depends only on f_d t, so a 10 kHz sample rate with f_d = 100 Hz
    gives many coherence times per run at low cost.
    """
    rng = rng_for(cfg, 30)
    n_real = 40 if quick else 200
    out = {}
    for k_db in (0.0, 5.0, 10.0):
        gains = []
        for _ in range(n_real):
            ch = RicianChannel(
                sample_rate=10e3,
                k_factor=10 ** (k_db / 10),
                maximum_doppler_shift=100.0,
                direct_path_initial_phase=rng.uniform(0, 2 * np.pi),
                n_sinusoids=cfg.channel.n_sinusoids,
                rng=rng,
            )
            gains.append(ch.path_gains(20_000)[0])
        out[k_db] = np.stack(gains)
    return out


def validate_rician(runs: dict[float, np.ndarray]) -> dict:
    res = {}
    for k_db, g in runs.items():
        h = g.ravel()
        r = np.abs(h)
        hist, edges = np.histogram(r, bins=80, density=True)
        centres = 0.5 * (edges[1:] + edges[:-1])
        pdf = rician_pdf(centres, 10 ** (k_db / 10))
        k_est = estimate_k_factor(h)
        res[f"K={k_db:.0f}dB"] = {
            "k_configured_db": k_db,
            "k_estimated_db": float(db10(k_est)),
            "k_error_db": float(db10(k_est) - k_db),
            "mean_power": float(np.mean(r**2)),
            "total_variation_hist_vs_pdf": float(0.5 * np.sum(np.abs(hist - pdf) * np.diff(edges))),
            "n_samples": int(h.size),
        }
    res["max_abs_k_error_db"] = max(abs(v["k_error_db"]) for v in res.values())
    return res


def validate_doppler(cfg: Config, quick: bool) -> tuple[dict, pd.DataFrame]:
    fc = cfg.signal.fc_hz
    e_min = cfg.channel.elevation_deg[0]
    rows = []
    for name in PLATFORM_NAMES:
        p = cfg.channel.platforms[name]
        h = p.altitude_m[0] if p.kind != "aerial" else p.altitude_m[1]
        row = {"platform": name, "altitude_km": h / 1e3, "kind": p.kind}
        if p.kind == "orbit":
            v = orbital_speed(h)
            fd_geo, _ = orbit_doppler(h, e_min, fc)
            _, rate_zen = orbit_doppler(h, 90.0, fc)
            row.update(
                speed_mps=v,
                max_doppler_formula_hz=float(doppler_closed_form(v, fc, h, e_min)),
                max_doppler_geometry_hz=float(fd_geo),
                max_doppler_horizon_hz=float(doppler_closed_form(v, fc, h, 0.0)),
                max_abs_rate_hz_s=float(abs(rate_zen)),
            )
        elif p.kind == "geostationary":
            row.update(
                speed_mps=0.0,
                max_doppler_formula_hz=p.residual_doppler_hz,
                max_doppler_geometry_hz=p.residual_doppler_hz,
                max_doppler_horizon_hz=p.residual_doppler_hz,
                max_abs_rate_hz_s=0.0,
            )
        else:
            v = p.speed_mps[1]
            fd = float(doppler_closed_form(v, fc, p.altitude_m[0], e_min))
            row.update(
                speed_mps=v,
                max_doppler_formula_hz=fd,
                max_doppler_geometry_hz=fd,
                max_doppler_horizon_hz=float(doppler_closed_form(v, fc, p.altitude_m[0], 0.0)),
                max_abs_rate_hz_s=fc / SPEED_OF_LIGHT * p.accel_mps2,
            )
        row["k_factor_db_range"] = f"{p.k_factor_db[0]:g} to {p.k_factor_db[1]:g}"
        rows.append(row)
    df = pd.DataFrame(rows)

    # Empirical check on parameters drawn by the channel itself.
    rng = rng_for(cfg, 40)
    n_draw = 300 if quick else 2000
    empirical = {}
    worst_fading_var = 0.0
    for name in PLATFORM_NAMES:
        ch = NTNChannel(cfg, platform=name)
        burst = generate_ntn_burst(cfg.signal.frame_symbols, "qpsk", cfg.signal, rng)
        fds, fvars, cfos = [], [], []
        for _ in range(n_draw):
            prm = ch.sample_parameters(rng)
            fds.append(prm["doppler_hz"])
            cfos.append(prm["cfo_hz"])
        for _ in range(min(n_draw, 300)):
            _, prm = ch(burst.samples, burst.payload_start, rng)
            fvars.append(prm["fading_variation_db"])
        bound = max_doppler_hz(cfg.channel.platforms[name], fc, e_min)
        empirical[name] = {
            "n_draws": n_draw,
            "max_abs_doppler_hz": float(np.max(np.abs(fds))),
            "analytic_bound_hz": bound,
            "within_bound": bool(np.max(np.abs(fds)) <= bound + 1e-6),
            "max_abs_cfo_hz": float(np.max(np.abs(cfos))),
            "fading_variation_db_median": float(np.median(fvars)),
            "fading_variation_db_max": float(np.max(fvars)),
        }
        worst_fading_var = max(worst_fading_var, float(np.max(fvars)))
    max_rel = float(
        np.max(
            np.abs(df.max_doppler_geometry_hz - df.max_doppler_formula_hz)
            / np.maximum(df.max_doppler_formula_hz, 1e-12)
        )
    )
    summary = {
        "fc_hz": fc,
        "min_elevation_deg": e_min,
        "max_rel_error_geometry_vs_formula": max_rel,
        "cfo_bound_hz": cfg.channel.cfo_ppm_max * 1e-6 * fc,
        "platforms": df.to_dict("records"),
        "empirical": empirical,
        "max_fading_variation_within_frame_db": worst_fading_var,
    }
    return summary, df


# --------------------------------------------------------------------------------------
# Figures
# --------------------------------------------------------------------------------------


def fig01_block_diagram(out: Path) -> None:
    fig, ax = plt.subplots(figsize=(13, 4.6))
    ax.set_xlim(0, 13)
    ax.set_ylim(0.75, 5.2)
    ax.axis("off")
    phase_col = {
        1: OKABE_ITO[0],
        2: OKABE_ITO[1],
        3: OKABE_ITO[2],
        4: OKABE_ITO[4],
        5: OKABE_ITO[3],
    }

    def box(x, y, w, h, text, ph):
        ax.add_patch(
            FancyBboxPatch(
                (x, y),
                w,
                h,
                boxstyle="round,pad=0.04,rounding_size=0.12",
                fc=phase_col[ph] + "22",
                ec=phase_col[ph],
                lw=1.6,
            )
        )
        ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=8.6)

    def arrow(x0, y0, x1, y1):
        ax.add_patch(
            FancyArrowPatch(
                (x0, y0), (x1, y1), arrowstyle="-|>", mutation_scale=12, lw=1.2, color="0.25"
            )
        )

    w, h, y1 = 1.75, 0.95, 3.75
    top = [
        ("Random bits\n+ Gray mapper\n(QPSK / 16QAM)", 1),
        ("RRC pulse\nshaping\n(β = 0.35, 8 sps)", 1),
        ("Timing offset\n(integer +\nfractional)", 1),
        ("Doppler + CFO\n+ Doppler rate", 1),
        ("Rician fading\n(K, f_d,\nsum of sinusoids)", 1),
        ("AWGN\n(wideband SNR\n−20…+20 dB)", 1),
    ]
    xs = [0.2 + k * 2.12 for k in range(len(top))]
    for x, (t, ph) in zip(xs, top):
        box(x, y1, w, h, t, ph)
    for k in range(len(xs) - 1):
        arrow(xs[k] + w, y1 + h / 2, xs[k + 1], y1 + h / 2)
    ax.add_patch(
        FancyBboxPatch(
            (xs[2] - 0.12, y1 - 0.18),
            xs[4] + w - xs[2] + 0.24 + 2.12,
            h + 0.36,
            boxstyle="round,pad=0.02",
            fc="none",
            ec="0.5",
            ls="--",
            lw=1.0,
        )
    )
    ax.text(
        xs[2] - 0.05,
        y1 + h + 0.28,
        "NTN channel emulator (LEO / MEO / GEO / HAPS / UAV)",
        fontsize=8.6,
        color="0.3",
    )

    y2 = 1.55
    bottom = [
        ("Interference\ninjection, 8 classes\n(target SIR, labels)", 2),
        ("Preprocessing\n+ feature\nextraction", 3),
        ("Classification\nKNN, SVM, RF, XGB\nCNN, CNN-LSTM", 4),
        ("Characterization\nI power, INR, SINR\nvs ground truth", 5),
        ("Link impact\nBER, throughput,\nspectral efficiency", 5),
        ("Severity\nLow / Moderate /\nHigh", 5),
    ]
    for x, (t, ph) in zip(xs, bottom):
        box(x, y2, w, h, t, ph)
    for k in range(len(xs) - 1):
        arrow(xs[k] + w, y2 + h / 2, xs[k + 1], y2 + h / 2)
    # Elbow connector from the AWGN block down to interference injection.
    y_mid = (y1 - 0.18 + y2 + h) / 2
    ax.plot(
        [xs[-1] + w / 2, xs[-1] + w / 2, xs[0] + w / 2],
        [y1 - 0.18, y_mid, y_mid],
        color="0.25",
        lw=1.2,
    )
    ax.plot([xs[-1] + w / 2, xs[-1] + w / 2], [y1, y1 - 0.18], color="0.25", lw=1.2)
    arrow(xs[0] + w / 2, y_mid, xs[0] + w / 2, y2 + h)
    handles = [
        plt.Rectangle((0, 0), 1, 1, fc=phase_col[k] + "22", ec=phase_col[k]) for k in phase_col
    ]
    labels = [
        "Phase 1: signal + channel",
        "Phase 2: labelled dataset",
        "Phase 3: features + classical ML",
        "Phase 4: deep learning",
        "Phase 5: characterization + link impact",
    ]
    ax.legend(
        handles,
        labels,
        loc="lower center",
        ncol=5,
        frameon=False,
        fontsize=8.2,
        bbox_to_anchor=(0.5, -0.04),
    )
    ax.set_title("End-to-end processing pipeline")
    save_figure(fig, out, "p1_fig01_system_block_diagram")


def fig02_rrc(cfg: Config, out: Path) -> None:
    s = cfg.signal
    h = rrc_taps(s.rrc_beta, s.rrc_span_symbols, s.sps)
    t_sym = (np.arange(len(h)) - (len(h) - 1) / 2) / s.sps
    rc = raised_cosine_cascade(s.rrc_beta, s.rrc_span_symbols, s.sps)
    t_rc = (np.arange(len(rc)) - (len(rc) - 1) / 2) / s.sps

    nfft = 8192
    hf = np.fft.fftshift(np.fft.fft(h, nfft))
    f = np.fft.fftshift(np.fft.fftfreq(nfft, 1 / s.fs_hz))
    h_db = 20 * np.log10(np.abs(hf) / np.max(np.abs(hf)) + 1e-12)
    ideal = rrc_power_spectrum(f, s.rrc_beta, s.symbol_rate_hz)

    fig, axs = plt.subplots(1, 3, figsize=(15, 4.2))
    ax = axs[0]
    ax.plot(t_sym, h, marker=".", ms=3)
    ax.set_xlabel("Time (symbol periods)")
    ax.set_ylabel("Amplitude (unit energy)")
    ax.set_title(f"(a) RRC impulse response (β = {s.rrc_beta}, span {s.rrc_span_symbols} symbols)")

    ax = axs[1]
    ax.plot(f / 1e3, h_db, label="Truncated RRC (|H(f)|, dB)")
    with np.errstate(divide="ignore"):
        ax.plot(
            f / 1e3,
            10 * np.log10(np.sqrt(ideal) ** 2 + 1e-12),
            ls="--",
            color=OKABE_ITO[1],
            label="Ideal RRC",
        )
    for edge, lab in ((s.symbol_rate_hz / 2, "±Rs/2"), (s.occupied_bw_hz / 2, "±Rs(1+β)/2")):
        for sg in (-1, 1):
            ax.axvline(sg * edge / 1e3, color="0.4", ls=":", lw=1)
        ax.text(edge / 1e3, -8 if "β" in lab else -3, " " + lab, fontsize=8)
    ax.set_xlim(-1000, 1000)
    ax.set_ylim(-80, 5)
    ax.set_xlabel("Frequency (kHz)")
    ax.set_ylabel("Magnitude (dB)")
    ax.set_title("(b) RRC frequency response")
    ax.legend(loc="lower center")

    ax = axs[2]
    ax.plot(t_rc, rc, label="TX RRC ⊗ RX RRC (raised cosine)")
    k = np.arange(-(len(rc) // 2) // s.sps, (len(rc) // 2) // s.sps + 1)
    ax.plot(
        k,
        rc[len(rc) // 2 + k * s.sps],
        "o",
        color=OKABE_ITO[1],
        ms=4,
        label="Symbol instants t = k·Ts",
    )
    max_isi = isi_at_symbol_instants(s.rrc_beta, s.rrc_span_symbols, s.sps)
    ax.text(
        0.02,
        0.62,
        f"max |RC(kTs)|, k≠0: {max_isi:.1e}\nISI power: "
        f"{isi_power_db(s.rrc_beta, s.rrc_span_symbols, s.sps):.1f} dB",
        transform=ax.transAxes,
        va="top",
        fontsize=8.5,
        bbox=dict(fc="white", ec="0.7", alpha=0.9),
    )
    ax.set_xlabel("Time (symbol periods)")
    ax.set_ylabel("Amplitude")
    ax.set_title("(c) Cascade: zero ISI at symbol instants")
    ax.legend(loc="center right", bbox_to_anchor=(1.0, 0.62))
    fig.tight_layout()
    save_figure(fig, out, "p1_fig02_rrc_response")


def fig03_constellations(cfg: Config, out: Path) -> None:
    rng = rng_for(cfg, 50)
    fig, axs = plt.subplots(2, 2, figsize=(8.5, 8.5))
    for row, scheme in enumerate(("qpsk", "16qam")):
        burst = generate_ntn_burst(512, scheme, cfg.signal, rng)
        payload = burst.symbols[burst.guard_symbols : burst.guard_symbols + 512]
        rx = matched_filter_symbols(
            burst.samples, burst.taps, cfg.signal.sps, burst.payload_start, 512
        )
        ref = constellation(scheme)
        plot_constellation(axs[row, 0], payload, ref, lim=1.5, size=14)
        axs[row, 0].set_title(f"{scheme.upper()}: transmitted symbols")
        plot_constellation(axs[row, 1], rx, ref, lim=1.5, color=OKABE_ITO[2], size=8)
        evm = np.sqrt(np.mean(np.abs(rx - payload) ** 2))
        axs[row, 1].set_title(f"{scheme.upper()}: after matched filter (EVM {100 * evm:.2f} %)")
        if scheme == "16qam":
            for idx, pt in enumerate(ref):
                axs[row, 0].annotate(
                    format(idx, "04b"),
                    (pt.real, pt.imag),
                    textcoords="offset points",
                    xytext=(0, 6),
                    ha="center",
                    fontsize=6.5,
                    color="0.3",
                )
        else:
            for idx, pt in enumerate(ref):
                axs[row, 0].annotate(
                    format(idx, "02b"),
                    (pt.real, pt.imag),
                    textcoords="offset points",
                    xytext=(0, 7),
                    ha="center",
                    fontsize=7.5,
                    color="0.3",
                )
    fig.suptitle("Clean Gray-coded constellations (unit average energy, noise-free)", y=0.995)
    fig.tight_layout()
    save_figure(fig, out, "p1_fig03_clean_constellations")


def fig04_eye(cfg: Config, out: Path) -> None:
    rng = rng_for(cfg, 60)
    fig, axs = plt.subplots(2, 2, figsize=(10, 7))
    for row, scheme in enumerate(("qpsk", "16qam")):
        burst = generate_ntn_burst(400, scheme, cfg.signal, rng)
        y = matched_filter(burst.samples, burst.taps) / np.sqrt(cfg.signal.sps)
        for col, comp in enumerate(("real", "imag")):
            ax = axs[row, col]
            plot_eye(
                ax,
                y,
                cfg.signal.sps,
                burst.payload_start + cfg.signal.sps,
                n_traces=380,
                component=comp,
            )
            ax.set_title(f"{scheme.upper()} eye diagram, {'I' if comp == 'real' else 'Q'} branch")
            if row == 0 and col == 0:
                ax.legend(loc="upper right")
    fig.suptitle("Eye diagrams after the matched filter (clean, 2 symbol periods per trace)")
    fig.tight_layout()
    save_figure(fig, out, "p1_fig04_eye_diagram")


def _demo_leo_params(ch: NTNChannel, rng: np.random.Generator) -> dict:
    """A representative LEO draw with fixed, readable values for the illustrative figures."""
    p = ch.sample_parameters(rng)
    p.update(
        elevation_deg=30.0,
        approaching=True,
        timing_int_samples=3,
        timing_frac_samples=0.4,
        timing_offset_samples=3.4,
        k_factor_db=8.0,
        max_doppler_spread_hz=150.0,
        phase_offset_deg=25.0,
        cfo_hz=1500.0,
    )
    fd, rate = orbit_doppler(600e3, 30.0, ch.cfg.signal.fc_hz)
    p.update(doppler_hz=float(fd), doppler_rate_hz_s=float(rate))
    return p


def fig05_chain(cfg: Config, out: Path) -> dict:
    rng = rng_for(cfg, 70)
    s = cfg.signal
    burst = generate_ntn_burst(s.frame_symbols, "qpsk", s, rng)
    ch = NTNChannel(cfg, platform="LEO")
    params = _demo_leo_params(ch, rng)
    _, params, stages = ch(
        burst.samples, burst.payload_start, rng, snr_db=15.0, params=params, return_stages=True
    )
    titles = {
        "clean": "Clean RRC signal",
        "timing": f"+ timing offset ({params['timing_offset_samples']:.1f} samples)",
        "doppler_cfo": f"+ Doppler/CFO ({(params['doppler_hz'] + params['cfo_hz']) / 1e3:.1f} kHz)",
        "rician": f"+ Rician fading (K = {params['k_factor_db']:.0f} dB)",
        "awgn": "+ AWGN (SNR = 15 dB)",
    }
    fig, axs = plt.subplots(
        5, 4, figsize=(17, 17), gridspec_kw={"width_ratios": [1.5, 1.2, 1.3, 0.9]}
    )
    # Symbols 4..frame_symbols-6 avoid the truncated matched filter at the frame edges.
    # Sampling uses the integer part of the true timing offset, so the timing row shows
    # the residual fractional offset and later rows show the other impairments.
    first, n_sym = 4, s.frame_symbols - 10
    for r, (key, x) in enumerate(stages.items()):
        plot_time_domain(axs[r, 0], x, s.fs_hz, n_max=400, legend=(r == 0))
        axs[r, 0].set_ylim(-2.6, 2.6)
        axs[r, 0].set_title(titles[key], loc="left", fontsize=10, fontweight="bold")
        plot_psd(axs[r, 1], x, s.fs_hz, nperseg=128)
        axs[r, 1].set_ylim(-110, -50)
        plot_spectrogram(axs[r, 2], x, s.fs_hz, nperseg=64, noverlap=48)
        shift = 0 if key == "clean" else params["timing_int_samples"]
        sym = matched_filter_symbols(x, burst.taps, s.sps, first * s.sps + shift, n_sym)
        plot_constellation(axs[r, 3], sym, constellation("qpsk"), lim=1.8, size=8)
        if r == 0:
            axs[r, 0].set_title(
                "Time domain (first 80 µs)\n" + titles[key],
                loc="left",
                fontsize=10,
                fontweight="bold",
            )
            axs[r, 1].set_title("Welch PSD")
            axs[r, 2].set_title("Spectrogram")
            axs[r, 3].set_title("Matched filter output\n(integer-timing-corrected instants)")
    fig.suptitle(
        "Impairment chain for one LEO frame (QPSK): each row adds one channel block",
        fontsize=13,
        y=0.995,
    )
    fig.tight_layout()
    save_figure(fig, out, "p1_fig05_impairment_chain_grid")
    # The per-sample fading gain (array) is for the genie receiver only, not for the summary.
    return {k: v for k, v in params.items() if k != "gain_trace"}


def fig06_final(cfg: Config, out: Path) -> None:
    rng = rng_for(cfg, 80)
    s = cfg.signal
    burst = generate_ntn_burst(s.frame_symbols, "16qam", s, rng)
    ch = NTNChannel(cfg, platform="LEO")
    params = _demo_leo_params(ch, rng)
    y, params, stages = ch(
        burst.samples, burst.payload_start, rng, snr_db=10.0, params=params, return_stages=True
    )
    t_us = np.arange(len(y)) / s.fs_hz * 1e6
    fig, axs = plt.subplots(2, 1, figsize=(13, 7), sharex=True)
    plot_time_domain(axs[0], y, s.fs_hz, envelope=False)
    axs[0].set_xlabel("")
    axs[0].set_title("In-phase and quadrature components")
    axs[1].plot(t_us, np.abs(y), color=OKABE_ITO[7], lw=0.8, label="|y| received (signal + noise)")
    axs[1].plot(
        t_us,
        np.abs(stages["rician"]),
        color=OKABE_ITO[2],
        lw=1.1,
        label="|s| impaired signal before AWGN",
    )
    axs[1].set_ylabel("Envelope (linear)")
    axs[1].set_xlabel("Time (µs)")
    axs[1].set_title("Envelope")
    axs[1].legend(loc="upper right")
    txt = (
        f"Platform LEO (600 km), elevation {params['elevation_deg']:.0f}°\n"
        f"Doppler {params['doppler_hz'] / 1e3:+.2f} kHz, rate {params['doppler_rate_hz_s']:+.0f} Hz/s\n"
        f"CFO {params['cfo_hz'] / 1e3:+.2f} kHz, K = {params['k_factor_db']:.0f} dB, "
        f"f_d = {params['max_doppler_spread_hz']:.0f} Hz, "
        f"fading gain {params['fading_power_db']:+.1f} dB\n"
        f"Timing offset {params['timing_offset_samples']:.1f} samples, 16QAM, "
        f"SNR {params['snr_measured_db']:.2f} dB (measured)"
    )
    axs[0].text(
        0.01,
        0.97,
        txt,
        transform=axs[0].transAxes,
        va="top",
        fontsize=8.5,
        bbox=dict(fc="white", ec="0.7", alpha=0.92),
    )
    axs[0].set_ylim(-3.2, 3.2)
    fig.suptitle("Final impaired NTN frame (1024 samples, 204.8 µs)", fontsize=12)
    fig.tight_layout()
    save_figure(fig, out, "p1_fig06_final_impaired_signal")


def fig07_psd_vs_snr(cfg: Config, out: Path) -> None:
    rng = rng_for(cfg, 90)
    s = cfg.signal
    n_long = 32 * s.frame_len_samples
    burst = generate_ntn_burst(n_long // s.sps, "qpsk", s, rng)
    ch = NTNChannel(cfg, platform="LEO")
    params = _demo_leo_params(ch, rng)
    params["max_doppler_spread_hz"] = 5.0
    clean, params = ch(burst.samples, burst.payload_start, rng, params=params, n_out=n_long)
    clean = clean / np.sqrt(power(clean))  # unit signal power: PSD level reads directly vs noise
    f0 = params["doppler_hz"] + params["cfo_hz"]
    fig, ax = plt.subplots(figsize=(10, 5))
    for snr, col in zip((20.0, 10.0, 0.0), OKABE_ITO[:3]):
        y = awgn(clean, snr, measured=True, rng=np.random.default_rng([cfg.seed, 91, int(snr)]))
        f, p = welch_psd_db(y, s.fs_hz, nperseg=256)
        ax.plot(f / 1e6, p, color=col, label=f"SNR = {snr:.0f} dB")
        ax.axhline(10 * np.log10(10 ** (-snr / 10) / s.fs_hz), color=col, ls=":", lw=1)
    bw = s.occupied_bw_hz
    ax.axvspan(
        (f0 - bw / 2) / 1e6,
        (f0 + bw / 2) / 1e6,
        color=OKABE_ITO[4],
        alpha=0.12,
        label=f"Occupied BW Rs(1+β) = {bw / 1e3:.2f} kHz",
    )
    ax.axvline(
        f0 / 1e6,
        color=OKABE_ITO[4],
        ls="--",
        lw=1,
        label=f"Carrier + Doppler/CFO ({f0 / 1e3:.1f} kHz)",
    )
    ax.set_xlim(-s.fs_hz / 2e6, s.fs_hz / 2e6)
    ax.set_xlabel("Frequency (MHz)")
    ax.set_ylabel("PSD (dB/Hz, unit signal power)")
    ax.set_title("Welch PSD of the impaired LEO signal (dotted: theoretical noise floor P_n / fs)")
    ax.legend(loc="upper right")
    fig.tight_layout()
    save_figure(fig, out, "p1_fig07_psd_vs_snr")


def fig08_long_spectrogram(cfg: Config, out: Path) -> dict:
    rng = rng_for(cfg, 100)
    s = cfg.signal
    n_long = int(round(20e-3 * s.fs_hz))  # 20 ms
    burst = generate_ntn_burst(n_long // s.sps, "qpsk", s, rng)
    ch = NTNChannel(cfg, platform="LEO")
    params = _demo_leo_params(ch, rng)
    params.update(k_factor_db=3.0, max_doppler_spread_hz=200.0)
    y, params = ch(
        burst.samples, burst.payload_start, rng, snr_db=10.0, params=params, n_out=n_long
    )
    f0 = params["doppler_hz"] + params["cfo_hz"]
    fig, axs = plt.subplots(
        2, 1, figsize=(12, 7.5), sharex=True, gridspec_kw={"height_ratios": [2.3, 1]}
    )
    plot_spectrogram(
        axs[0], y, s.fs_hz, nperseg=1024, noverlap=512, time_unit="ms", dynamic_range_db=45
    )
    for edge in (f0 - s.occupied_bw_hz / 2, f0 + s.occupied_bw_hz / 2):
        axs[0].axhline(edge / 1e6, color="white", ls="--", lw=0.9)
    axs[0].axhline(0.0, color="0.85", ls=":", lw=0.9)
    axs[0].set_xlabel("")
    axs[0].set_title(
        f"LEO, 20 ms burst: carrier shifted by Doppler + CFO = {f0 / 1e3:+.1f} kHz "
        f"(dashed: occupied band; dotted: 0 Hz)"
    )
    # Short-time signal power (1024-sample blocks) shows the slow Rician envelope.
    blk = 1024
    nb = len(y) // blk
    p_blk = db10(np.mean(np.abs(y[: nb * blk].reshape(nb, blk)) ** 2, axis=1))
    t_ms = (np.arange(nb) + 0.5) * blk / s.fs_hz * 1e3
    axs[1].plot(t_ms, p_blk, marker=".", ms=3)
    axs[1].set_ylabel("Block power (dB)")
    axs[1].set_xlabel("Time (ms)")
    axs[1].set_title(
        f"Received power per 204.8 µs frame: Rician fading, K = {params['k_factor_db']:.0f} dB, "
        f"f_d = {params['max_doppler_spread_hz']:.0f} Hz"
    )
    fig.tight_layout()
    save_figure(fig, out, "p1_fig08_spectrogram_leo_20ms")
    return {
        "doppler_hz": params["doppler_hz"],
        "cfo_hz": params["cfo_hz"],
        "doppler_rate_hz_s": params["doppler_rate_hz_s"],
        "doppler_drift_over_20ms_hz": params["doppler_rate_hz_s"] * 20e-3,
        "block_power_range_db": float(np.max(p_blk) - np.min(p_blk)),
    }


def fig09_doppler(cfg: Config, out: Path) -> None:
    fc = cfg.signal.fc_hz
    e = np.linspace(cfg.channel.elevation_deg[0], 90, 400)
    fig, axs = plt.subplots(1, 2, figsize=(13, 4.8))
    for name in PLATFORM_NAMES:
        p = cfg.channel.platforms[name]
        col = PLATFORM_COLORS[name]
        if p.kind == "orbit":
            fd, rate = orbit_doppler(p.altitude_m[0], e, fc)
            axs[0].plot(
                e, np.abs(fd) / 1e3, color=col, label=f"{name} ({p.altitude_m[0] / 1e3:.0f} km)"
            )
            axs[1].plot(e, np.abs(rate), color=col, label=name)
        elif p.kind == "geostationary":
            axs[0].plot(
                e,
                np.full_like(e, p.residual_doppler_hz / 1e3),
                color=col,
                ls="--",
                label=f"GEO (residual bound {p.residual_doppler_hz:.0f} Hz)",
            )
        else:
            fd = doppler_closed_form(p.speed_mps[1], fc, p.altitude_m[1], e)
            ls = "-." if name == "HAPS" else ":"
            axs[0].plot(
                e, fd / 1e3, color=col, ls=ls, label=f"{name} (v ≤ {p.speed_mps[1]:.0f} m/s)"
            )
            axs[1].plot(
                e,
                np.full_like(e, fc / SPEED_OF_LIGHT * p.accel_mps2),
                color=col,
                ls=ls,
                label=f"{name} (bound, a ≤ {p.accel_mps2:g} m/s²)",
            )
    axs[0].set_yscale("log")
    axs[0].set_xlabel("Elevation angle (deg)")
    axs[0].set_ylabel("|Doppler shift| (kHz)")
    axs[0].set_title(f"(a) Maximum Doppler shift at fc = {fc / 1e9:.1f} GHz")
    axs[0].legend(loc="lower left", fontsize=8)
    axs[0].set_ylim(1e-4, 1e2)
    axs[1].set_yscale("log")
    axs[1].set_xlabel("Elevation angle (deg)")
    axs[1].set_ylabel("|Doppler rate| (Hz/s)")
    axs[1].set_title("(b) Doppler rate (GEO: 0, not shown)")
    axs[1].legend(loc="upper left", fontsize=8)
    fig.tight_layout()
    save_figure(fig, out, "p1_fig09_doppler_vs_elevation")


def fig10_rician(runs: dict[float, np.ndarray], val: dict, out: Path) -> None:
    fig, axs = plt.subplots(1, 2, figsize=(13, 4.6))
    fs = 10e3
    n_show = 2000
    t_ms = np.arange(n_show) / fs * 1e3
    r_axis = np.linspace(0, 2.6, 400)
    for (k_db, g), col in zip(runs.items(), OKABE_ITO[:3]):
        axs[0].plot(
            t_ms, db10(np.abs(g[0, :n_show]) ** 2), color=col, lw=1.0, label=f"K = {k_db:.0f} dB"
        )
        r = np.abs(g.ravel())
        axs[1].hist(r, bins=80, density=True, histtype="stepfilled", alpha=0.25, color=col)
        v = val[f"K={k_db:.0f}dB"]
        axs[1].plot(
            r_axis,
            rician_pdf(r_axis, 10 ** (k_db / 10)),
            color=col,
            lw=1.6,
            label=f"K = {k_db:.0f} dB (estimated {v['k_estimated_db']:.2f} dB)",
        )
    axs[0].set_xlabel("Time (ms)")
    axs[0].set_ylabel("Envelope power |h|² (dB)")
    axs[0].set_title("(a) Fading envelope, f_d = 100 Hz")
    axs[0].legend(loc="lower right")
    axs[1].set_xlabel("Envelope |h| (linear)")
    axs[1].set_ylabel("Probability density")
    axs[1].set_title("(b) Histogram (shaded) vs theoretical Rician PDF (line)")
    axs[1].legend(loc="upper right")
    fig.tight_layout()
    save_figure(fig, out, "p1_fig10_rician_fading")


def fig11_ber(df: pd.DataFrame, out: Path) -> None:
    fig, ax = plt.subplots(figsize=(8, 5.8))
    e = np.linspace(0, 14, 200)
    for scheme, col in (("qpsk", OKABE_ITO[0]), ("16qam", OKABE_ITO[1])):
        ax.semilogy(e, ber_theory(e, scheme), color=col, label=f"{scheme.upper()} theory")
        d = df[(df.scheme == scheme) & (df.errors > 0)]
        yerr = np.vstack([d.ber_sim - d.ci95_low, d.ci95_high - d.ber_sim])
        ax.errorbar(
            d.ebn0_db,
            d.ber_sim,
            yerr=yerr,
            fmt="o",
            color=col,
            ms=5,
            mfc="white",
            capsize=2,
            label=f"{scheme.upper()} simulated (95 % CI)",
        )
    ax.set_xlabel("Eb/N0 (dB)")
    ax.set_ylabel("Bit error rate")
    ax.set_ylim(1e-7, 0.5)
    ax.set_xlim(0, 14)
    ax.set_title("BER through the full TX/RX chain in AWGN vs theory")
    ax.legend(loc="lower left")
    ax.grid(True, which="both", alpha=0.3)
    fig.tight_layout()
    save_figure(fig, out, "p1_fig11_ber_validation")


def fig12_degradation(cfg: Config, out: Path) -> None:
    rng = rng_for(cfg, 110)
    s = cfg.signal
    burst = generate_ntn_burst(s.frame_symbols, "16qam", s, rng)
    x = burst.samples[burst.payload_start - 64 : burst.payload_start + s.frame_len_samples + 64]
    n_sym = s.frame_symbols
    cfo = 500.0
    rot_deg = 360.0 * cfo * n_sym * s.sps / s.fs_hz
    noise_rng_seed = [cfg.seed, 111]
    fig, axs = plt.subplots(2, 3, figsize=(12.5, 8.6))
    for c, snr in enumerate((20.0, 10.0, 0.0)):
        for r, f_off in enumerate((0.0, cfo)):
            y = PhaseFrequencyOffset(f_off, 0.0, s.fs_hz, 0.0)(x, start_index=-64)
            y = awgn(
                y,
                snr,
                measured=False,
                signal_power=1.0,
                rng=np.random.default_rng(noise_rng_seed + [int(snr)]),
            )
            sym = matched_filter_symbols(y, burst.taps, s.sps, 64, n_sym)
            ax = axs[r, c]
            ax.scatter(sym.real, sym.imag, c=np.arange(n_sym), cmap="viridis", s=9, linewidths=0)
            ref = constellation("16qam")
            ax.scatter(ref.real, ref.imag, marker="+", s=40, color=OKABE_ITO[1])
            ax.set_xlim(-2, 2)
            ax.set_ylim(-2, 2)
            ax.set_aspect("equal")
            ax.set_xlabel("In-phase (I)")
            ax.set_ylabel("Quadrature (Q)")
            ttl = f"SNR {snr:.0f} dB (Es/N0 {snr + 10 * np.log10(s.sps):.0f} dB)"
            ax.set_title(
                ttl
                + ("\nno CFO" if f_off == 0 else f"\nCFO {f_off:.0f} Hz ({rot_deg:.0f}° per frame)")
            )
    sm = plt.cm.ScalarMappable(cmap="viridis", norm=plt.Normalize(0, n_sym - 1))
    cb = fig.colorbar(sm, ax=axs, shrink=0.6, pad=0.02)
    cb.set_label("Symbol index in frame")
    fig.suptitle("Constellation degradation of one 16QAM frame (after matched filter)", fontsize=12)
    save_figure(fig, out, "p1_fig12_constellation_degradation")


# --------------------------------------------------------------------------------------


def main() -> None:
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument("--quick", action="store_true", help="fewer Monte-Carlo trials")
    ap.add_argument("--config", type=Path, default=None)
    ap.add_argument("--out", type=Path, default=RESULTS_ROOT / "phase1")
    args = ap.parse_args()

    cfg = load_config(args.config)
    apply_style()
    fig_dir = ensure_dir(args.out / "figures")
    tab_dir = ensure_dir(args.out / "tables")
    mode = "quick" if args.quick else "full"
    log.info("Phase 1 (%s mode), output: %s", mode, args.out)

    with Timer() as total:
        summary: dict = {"mode": mode, "seed": cfg.seed}
        summary["signal"] = {
            "fs_hz": cfg.signal.fs_hz,
            "sps": cfg.signal.sps,
            "symbol_rate_hz": cfg.signal.symbol_rate_hz,
            "rrc_beta": cfg.signal.rrc_beta,
            "occupied_bw_hz": cfg.signal.occupied_bw_hz,
            "frame_len_samples": cfg.signal.frame_len_samples,
            "frame_duration_us": cfg.signal.frame_len_samples / cfg.signal.fs_hz * 1e6,
            "esn0_minus_wideband_snr_db": 10 * np.log10(cfg.signal.sps),
        }
        log.info("Validating RRC, AWGN, CFO")
        summary["rrc"] = validate_rrc(cfg)
        summary["awgn"] = validate_awgn(cfg, 200 if args.quick else 2000)
        summary["cfo"] = validate_cfo(cfg)
        log.info("Validating Rician fading")
        runs = rician_runs(cfg, args.quick)
        summary["rician"] = validate_rician(runs)
        log.info("Validating Doppler geometry and channel parameter draws")
        summary["doppler"], doppler_df = validate_doppler(cfg, args.quick)
        save_table(doppler_df, tab_dir, "p1_table_platform_doppler")
        log.info("Monte-Carlo BER sweep")
        summary["ber"], ber_df = validate_ber(cfg, args.quick)
        save_table(ber_df, tab_dir, "p1_table_ber_validation")

        log.info("Figures")
        fig01_block_diagram(fig_dir)
        fig02_rrc(cfg, fig_dir)
        fig03_constellations(cfg, fig_dir)
        fig04_eye(cfg, fig_dir)
        summary["fig05_params"] = fig05_chain(cfg, fig_dir)
        fig06_final(cfg, fig_dir)
        fig07_psd_vs_snr(cfg, fig_dir)
        summary["fig08_long_burst"] = fig08_long_spectrogram(cfg, fig_dir)
        fig09_doppler(cfg, fig_dir)
        fig10_rician(runs, summary["rician"], fig_dir)
        fig11_ber(ber_df, fig_dir)
        fig12_degradation(cfg, fig_dir)

        summary["checks"] = {
            "rrc_zero_isi_long_span_lt_1e-3": summary["rrc"]["max_isi_span32"] < 1e-3,
            "rrc_configured_span_isi_power_lt_-40dB": summary["rrc"]["isi_power_db_configured_span"]
            < -40,
            "awgn_mean_error_lt_0.1dB": summary["awgn"]["max_abs_mean_error_db"] < 0.1,
            "awgn_exact_power_error_lt_0.1dB": summary["awgn"]["max_abs_error_exact_power_db"]
            < 0.1,
            "cfo_peak_within_one_bin": summary["cfo"]["max_abs_error_hz"]
            <= summary["cfo"]["bin_width_hz"],
            "rician_k_within_1dB": summary["rician"]["max_abs_k_error_db"] < 1.0,
            "doppler_geometry_matches_formula": summary["doppler"][
                "max_rel_error_geometry_vs_formula"
            ]
            < 1e-9,
            "doppler_draws_within_bounds": all(
                v["within_bound"] for v in summary["doppler"]["empirical"].values()
            ),
            "ber_theory_in_ci95_ge_80pct": summary["ber"]["theory_in_ci95_fraction_reliable"]
            >= 0.8,
        }
    summary["runtime_s"] = total.elapsed
    save_json(summary, tab_dir / "validation_summary.json")
    for name, ok in summary["checks"].items():
        log.info("check %-45s %s", name, "PASS" if ok else "FAIL")
    log.info("Done in %.1f s", total.elapsed)


if __name__ == "__main__":
    main()
