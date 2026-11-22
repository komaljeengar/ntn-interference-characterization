"""Classical classifiers (KNN, SVM, Random Forest, XGBoost) with validation-based tuning.

Every model is a scikit-learn ``Pipeline(StandardScaler -> estimator)``. Hyperparameters are
chosen by validation accuracy (train on the train split, score on the validation split);
the test split is used only once, for the final evaluation.
"""

from __future__ import annotations

import itertools
import time
from dataclasses import dataclass, field
from typing import Any

import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from xgboost import XGBClassifier

MODEL_NAMES = ("KNN", "SVM", "RF", "XGBoost")


@dataclass
class TuningResult:
    """Best pipeline, its hyperparameters and the full search log."""

    name: str
    model: Pipeline
    best_params: dict[str, Any]
    search: list[dict[str, Any]] = field(default_factory=list)
    train_seconds: float = 0.0
    notes: str = ""


def _pipe(est) -> Pipeline:
    return Pipeline([("scaler", StandardScaler()), ("clf", est)])


def _grid(**axes) -> list[dict[str, Any]]:
    keys = list(axes)
    return [dict(zip(keys, vals)) for vals in itertools.product(*axes.values())]


def _val_acc(model, X_val, y_val) -> float:
    return float(np.mean(model.predict(X_val) == y_val))


def tune_knn(X_tr, y_tr, X_va, y_va, seed: int) -> TuningResult:
    """k in {3, 5, 7, 11, 15}, distance weighting."""
    search = []
    for p in _grid(n_neighbors=[3, 5, 7, 11, 15]):
        m = _pipe(KNeighborsClassifier(weights="distance", n_jobs=-1, **p)).fit(X_tr, y_tr)
        search.append({**p, "val_accuracy": _val_acc(m, X_va, y_va)})
    best = max(search, key=lambda r: r["val_accuracy"])
    params = {"n_neighbors": best["n_neighbors"]}
    t0 = time.perf_counter()
    model = _pipe(KNeighborsClassifier(weights="distance", n_jobs=-1, **params)).fit(X_tr, y_tr)
    return TuningResult(
        "KNN", model, {**params, "weights": "distance"}, search, time.perf_counter() - t0
    )


def tune_svm(X_tr, y_tr, X_va, y_va, seed: int, subsample: int = 8000) -> TuningResult:
    """RBF SVM, C in {1, 10, 100}, gamma in {scale, 0.01, 0.1}.

    The grid is searched on a class- and SNR-stratified subsample of the training set
    (SVM training time grows roughly quadratically with N); the best configuration is
    then retrained on the full training set.
    """
    rng = np.random.default_rng(seed)
    n = len(y_tr)
    if n > subsample:
        idx = np.sort(rng.choice(n, subsample, replace=False))
        notes = (
            f"grid searched on a random {subsample}-frame subsample of train; best refit on all {n}"
        )
    else:
        idx = np.arange(n)
        notes = "grid searched on the full training set"
    search = []
    for p in _grid(C=[1.0, 10.0, 100.0], gamma=["scale", 0.01, 0.1]):
        m = _pipe(SVC(kernel="rbf", cache_size=2000, **p)).fit(X_tr[idx], y_tr[idx])
        search.append({**p, "val_accuracy": _val_acc(m, X_va, y_va)})
    best = max(search, key=lambda r: r["val_accuracy"])
    params = {"C": best["C"], "gamma": best["gamma"]}
    t0 = time.perf_counter()
    model = _pipe(SVC(kernel="rbf", cache_size=2000, **params)).fit(X_tr, y_tr)
    return TuningResult(
        "SVM", model, {**params, "kernel": "rbf"}, search, time.perf_counter() - t0, notes
    )


def tune_rf(X_tr, y_tr, X_va, y_va, seed: int) -> TuningResult:
    """400 trees; max_depth in {None, 16, 24}, min_samples_leaf in {1, 2, 4}."""
    search = []
    for p in _grid(max_depth=[None, 16, 24], min_samples_leaf=[1, 2, 4]):
        m = _pipe(RandomForestClassifier(n_estimators=400, n_jobs=-1, random_state=seed, **p))
        m.fit(X_tr, y_tr)
        search.append({**p, "val_accuracy": _val_acc(m, X_va, y_va)})
    best = max(search, key=lambda r: r["val_accuracy"])
    params = {"max_depth": best["max_depth"], "min_samples_leaf": best["min_samples_leaf"]}
    t0 = time.perf_counter()
    model = _pipe(RandomForestClassifier(n_estimators=400, n_jobs=-1, random_state=seed, **params))
    model.fit(X_tr, y_tr)
    return TuningResult(
        "RF", model, {**params, "n_estimators": 400}, search, time.perf_counter() - t0
    )


def tune_xgb(X_tr, y_tr, X_va, y_va, seed: int) -> TuningResult:
    """Histogram XGBoost; max_depth in {4, 6, 8}, learning_rate in {0.05, 0.1, 0.2};
    up to 1500 trees with early stopping (40 rounds) on the validation log-loss."""
    search = []
    fitted = {}
    for p in _grid(max_depth=[4, 6, 8], learning_rate=[0.05, 0.1, 0.2]):
        t0 = time.perf_counter()
        scaler = StandardScaler().fit(X_tr)
        clf = XGBClassifier(
            tree_method="hist",
            n_estimators=1500,
            early_stopping_rounds=40,
            objective="multi:softprob",
            eval_metric="mlogloss",
            subsample=0.9,
            colsample_bytree=0.8,
            n_jobs=-1,
            random_state=seed,
            **p,
        )
        clf.fit(
            scaler.transform(X_tr), y_tr, eval_set=[(scaler.transform(X_va), y_va)], verbose=False
        )
        model = Pipeline([("scaler", scaler), ("clf", clf)])
        key = (p["max_depth"], p["learning_rate"])
        fitted[key] = (model, time.perf_counter() - t0)
        search.append(
            {
                **p,
                "best_iteration": int(clf.best_iteration),
                "val_accuracy": _val_acc(model, X_va, y_va),
            }
        )
    best = max(search, key=lambda r: r["val_accuracy"])
    model, secs = fitted[(best["max_depth"], best["learning_rate"])]
    params = {
        "max_depth": best["max_depth"],
        "learning_rate": best["learning_rate"],
        "n_estimators": best["best_iteration"] + 1,
    }
    return TuningResult(
        "XGBoost",
        model,
        params,
        search,
        secs,
        "early stopping on the validation split (also used for model selection)",
    )


TUNERS = {"KNN": tune_knn, "SVM": tune_svm, "RF": tune_rf, "XGBoost": tune_xgb}
