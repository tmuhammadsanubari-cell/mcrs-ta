"""Agregasi rating kriteria menjadi overall rating (Tahap 3, subbab 3.9).

mean : R0 = rata-rata R1..Rk (desimal); untuk Macro F1 dibulatkan ke 1..5.
rf   : RandomForestClassifier dengan fitur rating kriteria dan target kelas 1..5.

Input saat memprediksi val/test SELALU prediksi RSVD, bukan hasil imputasi
val/test. Prediksi RSVD itu boleh dibulatkan dulu
(`rf.round_inputs`) supaya bentuknya sama dengan data latih RF.
"""
from __future__ import annotations

import time

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.inspection import permutation_importance
from sklearn.model_selection import ParameterGrid

from .metrics import macro_f1, mae


def mean_aggregate(criteria_pred: np.ndarray) -> np.ndarray:
    return np.asarray(criteria_pred, dtype=float).mean(axis=1)


def to_class(values, rating_min: int = 1, rating_max: int = 5) -> np.ndarray:
    """Bulatkan ke bilangan bulat terdekat lalu potong ke rentang rating."""
    return np.clip(np.rint(np.asarray(values, dtype=float)), rating_min, rating_max).astype(int)


def round_half_up(values, rating_min: int = 1, rating_max: int = 5) -> np.ndarray:
    """Bulatkan dengan 0,5 ke atas (4,5 -> 5), lalu potong ke rentang rating.

    Tidak memakai np.rint karena np.rint membulatkan 0,5 ke bilangan genap (4,5 -> 4).
    """
    return np.clip(np.floor(np.asarray(values, dtype=float) + 0.5), rating_min, rating_max)


def _rf(params: dict, seed: int, n_jobs: int) -> RandomForestClassifier:
    return RandomForestClassifier(random_state=seed, n_jobs=n_jobs, **params)


def tune_rf(X_train, y_train, X_val, y_val, grid: dict, seed: int, labels, selection_metric="macro_f1", n_jobs=-1):
    """Grid search pada validation set.

    macro_f1: pilih Macro F1 tertinggi, MAE sebagai pemecah seri.
    mae     : pilih MAE terendah, Macro F1 sebagai pemecah seri.
    """
    table, best = [], None
    for params in ParameterGrid(grid):
        model = _rf(params, seed, n_jobs).fit(X_train, y_train)
        pred = model.predict(X_val)
        f1, err = macro_f1(y_val, pred, labels), mae(y_val, pred)
        table.append({**params, "val_macro_f1": f1, "val_mae": err})
        key = (-f1, err) if selection_metric == "macro_f1" else (err, -f1)
        if best is None or key < best[0]:
            best = (key, params)
    return best[1], table


def fit_rf(X_train, y_train, params: dict, seed: int, n_jobs: int = -1):
    start = time.perf_counter()
    model = _rf(params, seed, n_jobs).fit(X_train, y_train)
    return model, time.perf_counter() - start


def importance_table(model, X, y, feature_names, seed: int, n_repeats: int = 10) -> pd.DataFrame:
    """Permutation importance dengan skor Macro F1, untuk pembahasan RQ2."""
    result = permutation_importance(model, X, y, scoring="f1_macro", n_repeats=n_repeats, random_state=seed)
    return (
        pd.DataFrame({"criterion": feature_names, "importance_mean": result.importances_mean,
                      "importance_std": result.importances_std})
        .sort_values("importance_mean", ascending=False)
        .reset_index(drop=True)
    )
