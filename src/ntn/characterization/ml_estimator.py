"""Estimator B: data-driven regression of in-band INR, SINR, SNR and the interference share.

Inputs: the 84 Phase 3 features plus the 8 class probabilities of the identification stage.
Targets (dB):
* ``inr_inband_db``  clipped below at -30 dB (C1 frames have -inf; below -30 dB interference
  is irrelevant to the link),
* ``sinr_inband_db``, ``snr_inband_db``,
* ``i_frac_db`` = 10 log10(P_interf / mean|rx|^2), clipped at -40 dB; the features are scale
  invariant, so absolute interference power is recovered as mean|rx|^2 10^(i_frac/10).

The class probabilities used for training are out-of-fold (5-fold cross-validated) predictions
on the training split, so the regressor sees probabilities of the same quality it will receive
at test time. One histogram XGBoost regressor per target, early stopping on the validation split.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold

# XGBoost is imported inside the training functions only: importing this module for its
# helpers must not load XGBoost's OpenMP runtime into a process that also uses PyTorch
# (on macOS the two runtimes cannot coexist and the process crashes).

INR_FLOOR_DB = -30.0
IFRAC_FLOOR_DB = -40.0
TARGETS = ("inr_inband_db", "sinr_inband_db", "snr_inband_db", "i_frac_db")


def make_targets(labels: pd.DataFrame, p_total: np.ndarray) -> pd.DataFrame:
    """Regression targets from the label table (C1 conventions handled)."""
    inr = labels["inr_inband_db"].to_numpy(float)
    inr = np.where(np.isfinite(inr), inr, INR_FLOOR_DB)
    with np.errstate(divide="ignore"):
        frac = 10 * np.log10(labels["p_interf"].to_numpy(float) / p_total)
    return pd.DataFrame(
        {
            "inr_inband_db": np.maximum(inr, INR_FLOOR_DB),
            "sinr_inband_db": labels["sinr_inband_db"].to_numpy(float),
            "snr_inband_db": labels["snr_inband_db"].to_numpy(float),
            "i_frac_db": np.maximum(
                np.where(np.isfinite(frac), frac, IFRAC_FLOOR_DB), IFRAC_FLOOR_DB
            ),
        }
    )


def out_of_fold_proba(
    X: np.ndarray, y: np.ndarray, params: dict, seed: int, k: int = 5
) -> np.ndarray:
    """Class probabilities for every training frame from a classifier that did not see it."""
    from xgboost import XGBClassifier

    proba = np.zeros((len(y), int(y.max()) + 1))
    for tr, te in StratifiedKFold(k, shuffle=True, random_state=seed).split(X, y):
        clf = XGBClassifier(
            tree_method="hist",
            objective="multi:softprob",
            n_jobs=-1,
            random_state=seed,
            subsample=0.9,
            colsample_bytree=0.8,
            **params,
        )
        clf.fit(X[tr], y[tr])
        proba[te] = clf.predict_proba(X[te])
    return proba


@dataclass
class MLEstimator:
    """One XGBoost regressor per target."""

    models: dict[str, Any]

    @classmethod
    def fit(cls, X_tr, Y_tr: pd.DataFrame, X_va, Y_va: pd.DataFrame, seed: int) -> "MLEstimator":
        from xgboost import XGBRegressor

        models = {}
        for t in TARGETS:
            m = XGBRegressor(
                tree_method="hist",
                n_estimators=2000,
                learning_rate=0.05,
                max_depth=6,
                subsample=0.9,
                colsample_bytree=0.8,
                early_stopping_rounds=50,
                n_jobs=-1,
                random_state=seed,
            )
            m.fit(X_tr, Y_tr[t].to_numpy(), eval_set=[(X_va, Y_va[t].to_numpy())], verbose=False)
            models[t] = m
        return cls(models)

    def predict(self, X: np.ndarray) -> pd.DataFrame:
        return pd.DataFrame({t: m.predict(X) for t, m in self.models.items()})


def stack_inputs(features: np.ndarray, proba: np.ndarray) -> np.ndarray:
    """Regressor input: features followed by class probabilities."""
    return np.hstack([features, proba]).astype(np.float32)
