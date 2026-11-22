"""Load and validate the YAML configuration into typed dataclasses."""

from __future__ import annotations

import os
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import yaml

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_CONFIG_PATH = PROJECT_ROOT / "configs" / "default.yaml"
# Output root of every script; ``run_all.py --quick`` points it at ``results_quick/`` so that a
# quick smoke run never overwrites the full results.
RESULTS_ROOT = Path(os.environ.get("NTN_RESULTS_ROOT", PROJECT_ROOT / "results")).resolve()


def _pair(value: Any, name: str) -> tuple[float, float]:
    """Return ``value`` as an ordered (low, high) float pair; scalars become (v, v)."""
    if isinstance(value, (int, float)):
        return float(value), float(value)
    if len(value) != 2:
        raise ValueError(f"{name} must be a scalar or a [low, high] pair, got {value!r}")
    low, high = float(value[0]), float(value[1])
    if low > high:
        raise ValueError(f"{name}: low ({low}) must not exceed high ({high})")
    return low, high


@dataclass(frozen=True)
class SignalConfig:
    """NTN downlink waveform parameters."""

    fs_hz: float
    sps: int
    rrc_beta: float
    rrc_span_symbols: int
    modulations: tuple[str, ...]
    frame_len_samples: int
    fc_hz: float
    guard_symbols: int

    @property
    def symbol_rate_hz(self) -> float:
        """Symbol rate Rs = fs / sps."""
        return self.fs_hz / self.sps

    @property
    def occupied_bw_hz(self) -> float:
        """Occupied (null-to-null) bandwidth of an RRC signal, Rs (1 + beta)."""
        return self.symbol_rate_hz * (1.0 + self.rrc_beta)

    @property
    def frame_symbols(self) -> int:
        """Number of symbols spanned by one frame."""
        return self.frame_len_samples // self.sps

    def __post_init__(self) -> None:
        if self.frame_len_samples % self.sps != 0:
            raise ValueError("frame_len_samples must be a multiple of sps")
        if not 0.0 < self.rrc_beta <= 1.0:
            raise ValueError("rrc_beta must lie in (0, 1]")
        for m in self.modulations:
            if m not in ("qpsk", "16qam"):
                raise ValueError(f"unsupported modulation {m!r}")


@dataclass(frozen=True)
class PlatformConfig:
    """One NTN platform profile (Section 1.4 of the specification)."""

    name: str
    kind: str  # "orbit", "geostationary" or "aerial"
    altitude_m: tuple[float, float]
    k_factor_db: tuple[float, float]
    speed_mps: tuple[float, float] = (0.0, 0.0)
    accel_mps2: float = 0.0
    residual_doppler_hz: float = 0.0

    def __post_init__(self) -> None:
        if self.kind not in ("orbit", "geostationary", "aerial"):
            raise ValueError(f"platform {self.name}: unknown kind {self.kind!r}")


@dataclass(frozen=True)
class ChannelConfig:
    """Channel emulation parameters."""

    cfo_ppm_max: float
    elevation_deg: tuple[float, float]
    max_doppler_spread_hz: tuple[float, float]
    timing_int_max_samples: int
    n_sinusoids: int
    platforms: dict[str, PlatformConfig]


@dataclass(frozen=True)
class InterferenceConfig:
    """Interference injection parameters."""

    band_limit_hz: float
    sir_db: tuple[float, float]
    sir_strong_db: tuple[float, float]
    mixed_n_sources: tuple[int, int]


@dataclass(frozen=True)
class DatasetConfig:
    """Dataset size, SNR grid and split ratios."""

    frames_per_class: int
    frames_per_class_quick: int
    snr_db: tuple[float, float, float]
    split: tuple[float, float, float]
    tolerance_db: float

    @property
    def snr_grid_db(self) -> list[float]:
        """Inclusive SNR grid, e.g. -20, -18, ..., +20 dB."""
        start, stop, step = self.snr_db
        n = int(round((stop - start) / step)) + 1
        return [start + k * step for k in range(n)]


@dataclass(frozen=True)
class SeverityConfig:
    """SINR-loss thresholds for the Low / Moderate / High severity rule."""

    low_max_db: float
    moderate_max_db: float


@dataclass(frozen=True)
class Config:
    """Top-level project configuration."""

    seed: int
    signal: SignalConfig
    channel: ChannelConfig
    interference: InterferenceConfig
    dataset: DatasetConfig
    severity: SeverityConfig
    raw: dict[str, Any] = field(default_factory=dict, repr=False, compare=False)

    def to_yaml(self) -> str:
        """Serialise the original YAML content (stored as an HDF5 attribute later)."""
        return yaml.safe_dump(self.raw, sort_keys=False)

    def to_dict(self) -> dict[str, Any]:
        """Return the parsed configuration as a plain dictionary."""
        d = asdict(self)
        d.pop("raw", None)
        return d


def _build(raw: dict[str, Any]) -> Config:
    s = raw["signal"]
    signal = SignalConfig(
        fs_hz=float(s["fs_hz"]),
        sps=int(s["sps"]),
        rrc_beta=float(s["rrc_beta"]),
        rrc_span_symbols=int(s["rrc_span_symbols"]),
        modulations=tuple(str(m).lower() for m in s["modulations"]),
        frame_len_samples=int(s["frame_len_samples"]),
        fc_hz=float(s["fc_hz"]),
        guard_symbols=int(s["guard_symbols"]),
    )

    c = raw["channel"]
    platforms: dict[str, PlatformConfig] = {}
    for name, p in c["platforms"].items():
        platforms[name] = PlatformConfig(
            name=name,
            kind=str(p["kind"]),
            altitude_m=_pair(p["altitude_m"], f"{name}.altitude_m"),
            k_factor_db=_pair(p["k_factor_db"], f"{name}.k_factor_db"),
            speed_mps=_pair(p.get("speed_mps", 0.0), f"{name}.speed_mps"),
            accel_mps2=float(p.get("accel_mps2", 0.0)),
            residual_doppler_hz=float(p.get("residual_doppler_hz", 0.0)),
        )
    channel = ChannelConfig(
        cfo_ppm_max=float(c["cfo_ppm_max"]),
        elevation_deg=_pair(c["elevation_deg"], "elevation_deg"),
        max_doppler_spread_hz=_pair(c["max_doppler_spread_hz"], "max_doppler_spread_hz"),
        timing_int_max_samples=int(c["timing_int_max_samples"]),
        n_sinusoids=int(c["n_sinusoids"]),
        platforms=platforms,
    )

    i = raw["interference"]
    n_lo, n_hi = _pair(i["mixed_n_sources"], "mixed_n_sources")
    interference = InterferenceConfig(
        band_limit_hz=float(i["band_limit_hz"]),
        sir_db=_pair(i["sir_db"], "sir_db"),
        sir_strong_db=_pair(i["sir_strong_db"], "sir_strong_db"),
        mixed_n_sources=(int(n_lo), int(n_hi)),
    )

    d = raw["dataset"]
    split = tuple(float(x) for x in d["split"])
    if abs(sum(split) - 1.0) > 1e-9:
        raise ValueError("dataset.split must sum to 1")
    dataset = DatasetConfig(
        frames_per_class=int(d["frames_per_class"]),
        frames_per_class_quick=int(d["frames_per_class_quick"]),
        snr_db=tuple(float(x) for x in d["snr_db"]),  # type: ignore[arg-type]
        split=split,  # type: ignore[arg-type]
        tolerance_db=float(d["tolerance_db"]),
    )

    v = raw["severity"]
    severity = SeverityConfig(
        low_max_db=float(v["low_max_db"]), moderate_max_db=float(v["moderate_max_db"])
    )

    return Config(
        seed=int(raw["seed"]),
        signal=signal,
        channel=channel,
        interference=interference,
        dataset=dataset,
        severity=severity,
        raw=raw,
    )


def load_config(path: str | Path | None = None) -> Config:
    """Load a YAML configuration file.

    Parameters
    ----------
    path : str or Path, optional
        Path to the YAML file. Defaults to ``configs/default.yaml``.

    Returns
    -------
    Config
        Validated, immutable configuration.
    """
    path = Path(path) if path is not None else DEFAULT_CONFIG_PATH
    with path.open("r", encoding="utf-8") as fh:
        raw = yaml.safe_load(fh)
    return _build(raw)
