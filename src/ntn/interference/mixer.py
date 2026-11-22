"""Class-level interference generation (C1-C8) and target-SIR draws."""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

import numpy as np

from ntn.classes import CLASS_KEYS, INTERFERER_TYPES
from ntn.config import InterferenceConfig
from ntn.interference.bluetooth import generate_bt
from ntn.interference.common import SpectrumContext
from ntn.interference.lte import generate_lte
from ntn.interference.narrowband import generate_nb
from ntn.interference.wideband import generate_wb
from ntn.interference.wifi import generate_wifi
from ntn.utils.db import power

GENERATORS: dict[str, Callable[[SpectrumContext, np.random.Generator], tuple[np.ndarray, dict]]] = {
    "wifi": generate_wifi,
    "bt": generate_bt,
    "lte": generate_lte,
    "nb": generate_nb,
    "wb": generate_wb,
}


def draw_sir_db(class_key: str, cfg: InterferenceConfig, rng: np.random.Generator) -> float:
    """Target wideband SIR: +inf for C1, U[-20, -10] dB for C8, U[-5, +10] dB otherwise."""
    if class_key == "clean":
        return float("inf")
    lo, hi = cfg.sir_strong_db if class_key == "strong" else cfg.sir_db
    return float(rng.uniform(lo, hi))


def generate_interference(
    class_key: str, ctx: SpectrumContext, cfg: InterferenceConfig, rng: np.random.Generator
) -> tuple[np.ndarray, dict[str, Any]]:
    """Unit-power interference for one class, plus per-source metadata.

    * ``clean``: all zeros, no sources.
    * single types: one generator.
    * ``mixed``: 2-3 distinct types; source j gets power share w_j with
      w ~ Dirichlet(1, ..., 1); the sum is rescaled to exactly unit power, so the
      class still meets its SIR target exactly.
    * ``strong``: one type drawn from the five (its SIR range differs, see ``draw_sir_db``).

    Returns
    -------
    iq : ndarray
        Unit-power interference (zeros for ``clean``).
    meta : dict
        ``sources`` (list of per-source dicts) and ``weights`` (power shares).
    """
    if class_key not in CLASS_KEYS:
        raise ValueError(f"unknown class {class_key!r}")
    if class_key == "clean":
        return np.zeros(ctx.n, dtype=complex), {"sources": [], "weights": []}

    if class_key == "mixed":
        k = int(rng.integers(cfg.mixed_n_sources[0], cfg.mixed_n_sources[1] + 1))
        types = list(rng.choice(INTERFERER_TYPES, size=k, replace=False))
        weights = rng.dirichlet(np.ones(k))
    elif class_key == "strong":
        types = [str(rng.choice(INTERFERER_TYPES))]
        weights = np.ones(1)
    else:
        types = [class_key]
        weights = np.ones(1)

    total = np.zeros(ctx.n, dtype=complex)
    sources = []
    for t, w in zip(types, weights):
        x, meta = GENERATORS[str(t)](ctx, rng)
        total += np.sqrt(w) * x
        sources.append(meta)
    total /= np.sqrt(power(total))
    return total, {"sources": sources, "weights": [float(w) for w in weights]}


def flatten_meta(meta: dict[str, Any]) -> dict[str, Any]:
    """Label-table fields; multi-source values are joined with ';'."""

    def join(values: list[Any]) -> str:
        out = []
        for v in values:
            if isinstance(v, float):
                out.append(f"{v:.6g}")
            else:
                out.append(str(v))
        return ";".join(out)

    src = meta["sources"]
    row = {
        "n_interferers": len(src),
        "interferer_types": join([s["type"] for s in src]),
        "interferer_subtypes": join([s["subtype"] for s in src]),
        "interf_center_hz": join([s["center_hz"] for s in src]),
        "interf_bw_hz": join([s["bw_hz"] for s in src]),
        "duty_cycle": join([s["duty_cycle"] for s in src]),
        "overlap_frac": join([s["overlap_frac"] for s in src]),
        "interf_placement": join([s["placement"] for s in src]),
        "interf_weights": join(meta["weights"]),
        "bt_hop_center_hz": next(
            (s["hop_center_hz"] for s in src if s["type"] == "bt"), float("nan")
        ),
    }
    return row
