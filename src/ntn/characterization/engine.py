"""End-to-end characterization of one received frame.

identification (XGBoost on 84 features) -> power / INR / SINR estimation -> BER, throughput,
spectral efficiency -> severity.

Both estimators always run: Estimator A (class-aware spectral analysis, which also provides the
noise floor, fitted template and interference mask for the report card) and Estimator B (the
feature regressor). ``primary`` selects which one feeds the link-impact and severity stages;
Phase 5 chose B on the validation split (lower in-band SINR error).

This module never imports PyTorch: on macOS, XGBoost and PyTorch bundle different OpenMP
runtimes that cannot share a process.
"""

from __future__ import annotations

import time
from dataclasses import asdict, dataclass, field
from pathlib import Path

import joblib
import numpy as np

from ntn.characterization.ber import ber_theory
from ntn.characterization.ml_estimator import stack_inputs
from ntn.characterization.power_estimation import EstimatorParams, SpectralEstimate, estimate_powers
from ntn.characterization.severity import severity_from_loss
from ntn.characterization.throughput import (
    acm_throughput,
    loss_percent,
    shannon_efficiency,
    uncoded_throughput,
)
from ntn.classes import CLASS_KEYS, CLASS_LABELS
from ntn.config import Config
from ntn.features.extract import extract_features
from ntn.signals.modulation import bits_per_symbol


@dataclass
class CharacterizationResult:
    """Every estimate produced for one frame (dB unless stated; powers linear)."""

    class_id: int
    class_name: str
    confidence: float
    top3: list[tuple[str, float]]
    s_power: float
    i_power: float
    n_power: float
    snr_db: float
    sir_db: float
    inr_db: float
    sinr_db: float
    snr_inband_db: float
    inr_inband_db: float
    sinr_inband_db: float
    inr_inband_spec_db: float
    sinr_inband_spec_db: float
    snr_inband_spec_db: float
    primary_estimator: str
    ber_qpsk: float
    ber_16qam: float
    modulation: str
    ber: float
    throughput_uncoded_bps: float
    acm_modcod: str
    throughput_acm_bps: float
    se_shannon: float
    se_acm: float
    baseline_throughput_acm_bps: float
    baseline_se_shannon: float
    throughput_loss_acm_pct: float
    se_loss_shannon_pct: float
    sinr_loss_db: float
    severity: str
    processing_ms: float
    spectral: SpectralEstimate | None = field(default=None, repr=False)

    def as_dict(self) -> dict:
        d = asdict(self)
        d.pop("spectral", None)
        d["top3"] = "; ".join(f"{n} {100 * p:.1f}%" for n, p in self.top3)
        return d

    def summary(self) -> str:
        """Readable multi-line report."""
        top = ", ".join(f"{n} {100 * p:.1f} %" for n, p in self.top3)
        return "\n".join(
            [
                f"Detected interferer : {self.class_name}, confidence {100 * self.confidence:.1f} %",
                f"Top-3 classes       : {top}",
                f"Powers (wideband)   : S {10 * np.log10(self.s_power):.1f} dB, I "
                f"{10 * np.log10(max(self.i_power, 1e-30)):.1f} dB, N {10 * np.log10(self.n_power):.1f} dB",
                f"Wideband SNR/SIR/INR/SINR : {self.snr_db:.1f} / {self.sir_db:.1f} / {self.inr_db:.1f} / "
                f"{self.sinr_db:.1f} dB",
                f"In-band SNR/INR/SINR      : {self.snr_inband_db:.1f} / {self.inr_inband_db:.1f} / "
                f"{self.sinr_inband_db:.1f} dB (estimator {self.primary_estimator}; spectral A: "
                f"INR {self.inr_inband_spec_db:.1f}, SINR {self.sinr_inband_spec_db:.1f} dB)",
                f"BER ({self.modulation.upper()})          : {self.ber:.2e}  (QPSK {self.ber_qpsk:.2e}, "
                f"16QAM {self.ber_16qam:.2e})",
                f"Throughput          : uncoded {self.throughput_uncoded_bps / 1e3:.0f} kbit/s; ACM "
                f"{self.acm_modcod} {self.throughput_acm_bps / 1e3:.0f} kbit/s "
                f"(loss {self.throughput_loss_acm_pct:.1f} % vs interference-free)",
                f"Spectral efficiency : Shannon {self.se_shannon:.2f} bit/s/Hz (loss "
                f"{self.se_loss_shannon_pct:.1f} %), ACM {self.se_acm:.2f} bit/symbol",
                f"Severity            : {self.severity} (SINR loss {self.sinr_loss_db:.2f} dB)",
                f"Processing time     : {self.processing_ms:.1f} ms",
            ]
        )


class Characterizer:
    """Loads the trained classifier (and regressor) once and characterizes frames.

    Parameters
    ----------
    cfg : Config
        Project configuration.
    classifier_path : Path
        Joblib pipeline of the identification classifier (XGBoost).
    regressor_path : Path, optional
        Joblib ``MLEstimator`` (Estimator B).
    """

    def __init__(
        self,
        cfg: Config,
        classifier_path: Path,
        regressor_path: Path | None = None,
        params: EstimatorParams | None = None,
        primary: str = "B",
    ) -> None:
        self.cfg = cfg
        self.clf = joblib.load(classifier_path)
        self.reg = (
            joblib.load(regressor_path)
            if regressor_path and Path(regressor_path).exists()
            else None
        )
        self.params = params or EstimatorParams()
        self.primary = primary if self.reg is not None else "A"

    def characterize(self, iq: np.ndarray, modulation: str | None = None) -> CharacterizationResult:
        """Characterize one frame; ``modulation`` is the link's own scheme if known."""
        t0 = time.perf_counter()
        sig = self.cfg.signal
        feats = extract_features(iq[None, :], sig.fs_hz)
        proba = self.clf.predict_proba(feats)[0]
        cid = int(np.argmax(proba))
        order = np.argsort(proba)[::-1][:3]
        est = estimate_powers(iq, sig, CLASS_KEYS[cid], float(proba[cid]), self.params)
        r = est.ratios_db()
        i_power = est.i
        if self.primary == "B":
            ml = self.reg.predict(stack_inputs(feats, proba[None, :])).iloc[0]
            sinr, snr = float(ml["sinr_inband_db"]), float(ml["snr_inband_db"])
            inr_ib = float(ml["inr_inband_db"])
            i_power = float(np.mean(np.abs(iq) ** 2) * 10 ** (ml["i_frac_db"] / 10))
        else:
            sinr, snr, inr_ib = (
                r["sinr_inband_est_db"],
                r["snr_inband_est_db"],
                r["inr_inband_est_db"],
            )
        mod = (modulation or "qpsk").lower()
        b_q = float(ber_theory(sinr, "qpsk", kind="esn0"))
        b_16 = float(ber_theory(sinr, "16qam", kind="esn0"))
        ber = b_q if mod == "qpsk" else b_16
        rs = sig.symbol_rate_hz
        t_unc = float(uncoded_throughput(ber, bits_per_symbol(mod), rs))
        t_acm, names = acm_throughput(sinr, rs)
        t_acm_base, _ = acm_throughput(snr, rs)
        se = float(shannon_efficiency(sinr))
        se_base = float(shannon_efficiency(snr))
        loss = float(10 * np.log10(1 + 10 ** (inr_ib / 10))) if np.isfinite(inr_ib) else 0.0
        sev = str(
            severity_from_loss(
                loss, self.cfg.severity.low_max_db, self.cfg.severity.moderate_max_db
            )
        )
        return CharacterizationResult(
            class_id=cid,
            class_name=CLASS_LABELS[cid],
            confidence=float(proba[cid]),
            top3=[(CLASS_LABELS[int(k)], float(proba[k])) for k in order],
            s_power=est.s,
            i_power=i_power,
            n_power=est.n,
            snr_db=r["snr_est_db"],
            sir_db=r["sir_est_db"],
            inr_db=r["inr_est_db"],
            sinr_db=r["sinr_est_db"],
            snr_inband_db=snr,
            inr_inband_db=inr_ib,
            sinr_inband_db=sinr,
            inr_inband_spec_db=r["inr_inband_est_db"],
            sinr_inband_spec_db=r["sinr_inband_est_db"],
            snr_inband_spec_db=r["snr_inband_est_db"],
            primary_estimator=self.primary,
            ber_qpsk=b_q,
            ber_16qam=b_16,
            modulation=mod,
            ber=ber,
            throughput_uncoded_bps=t_unc,
            acm_modcod=str(names[0]),
            throughput_acm_bps=float(t_acm[0]),
            se_shannon=se,
            se_acm=float(t_acm[0] / rs),
            baseline_throughput_acm_bps=float(t_acm_base[0]),
            baseline_se_shannon=se_base,
            throughput_loss_acm_pct=float(loss_percent(t_acm[0], t_acm_base[0])),
            se_loss_shannon_pct=float(loss_percent(se, se_base)),
            sinr_loss_db=loss,
            severity=sev,
            processing_ms=1e3 * (time.perf_counter() - t0),
            spectral=est,
        )
