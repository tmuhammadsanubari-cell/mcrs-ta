"""Prediksi rating kriteria dengan Regularized SVD (Tahap 2, subbab 3.8).

Satu model surprise.SVD per kriteria, dilatih dari train set hasil imputasi.
Prediksi untuk validation/test hanya memakai pasangan (pengguna, item), jadi
tidak ada informasi overall rating test yang ikut masuk.
"""
from __future__ import annotations

import time

import numpy as np
import pandas as pd
from sklearn.model_selection import KFold, ParameterGrid
from surprise import SVD, Dataset, Reader

from .metrics import mae


def fit_svd(
    df: pd.DataFrame,
    user_col: str,
    item_col: str,
    rating_col: str,
    params: dict,
    n_epochs: int,
    seed: int,
    rating_scale: tuple[int, int],
    biased: bool = True,
) -> SVD:
    """Latih SVD dari baris yang rating_col-nya terisi (NaN diabaikan)."""
    sub = df.loc[df[rating_col].notna(), [user_col, item_col, rating_col]]
    data = Dataset.load_from_df(sub, Reader(rating_scale=rating_scale))
    algo = SVD(n_epochs=n_epochs, biased=biased, random_state=seed, **params)
    algo.fit(data.build_full_trainset())
    return algo


def predict_svd(algo: SVD, df: pd.DataFrame, user_col: str, item_col: str) -> np.ndarray:
    return np.array([algo.predict(u, i).est for u, i in zip(df[user_col], df[item_col])], dtype=float)


def known_pairs(algo: SVD, df: pd.DataFrame, user_col: str, item_col: str) -> np.ndarray:
    """True bila pengguna DAN item pernah muncul di data latih SVD."""
    ts = algo.trainset

    def _known(raw, to_inner):
        try:
            to_inner(raw)
            return True
        except ValueError:
            return False

    return np.array(
        [_known(u, ts.to_inner_uid) and _known(i, ts.to_inner_iid) for u, i in zip(df[user_col], df[item_col])],
        dtype=bool,
    )


def tune_svd(train_df, val_df, val_truth, user_col, item_col, rating_col, grid, n_epochs, seed, rating_scale, biased=True):
    """Grid search pada validation set; dinilai dengan MAE terhadap rating asli."""
    table, best = [], None
    for params in ParameterGrid(grid):
        algo = fit_svd(train_df, user_col, item_col, rating_col, params, n_epochs, seed, rating_scale, biased)
        score = mae(val_truth, predict_svd(algo, val_df, user_col, item_col))
        table.append({**params, "val_mae": score})
        if best is None or score < best[0]:
            best = (score, params)
    return best[1], table


def oof_predictions(train_df, user_col, item_col, rating_col, params, n_epochs, seed, rating_scale, folds=5, biased=True):
    """Prediksi out-of-fold untuk setiap baris train (dipakai bila RF dilatih dari keluaran RSVD)."""
    pred = np.full(len(train_df), np.nan)
    for fit_idx, hold_idx in KFold(n_splits=folds, shuffle=True, random_state=seed).split(train_df):
        algo = fit_svd(train_df.iloc[fit_idx], user_col, item_col, rating_col, params, n_epochs, seed, rating_scale, biased)
        pred[hold_idx] = predict_svd(algo, train_df.iloc[hold_idx], user_col, item_col)
    return pred


def predict_all_criteria(
    train_imp: pd.DataFrame,
    val_df: pd.DataFrame,
    test_df: pd.DataFrame,
    val_truth: pd.DataFrame,
    criteria: list[str],
    user_col: str,
    item_col: str,
    rsvd_cfg: dict,
    seed: int,
    rating_scale: tuple[int, int],
    need_oof: bool = False,
    oof_folds: int = 5,
) -> dict:
    """Tuning, pelatihan, dan prediksi RSVD untuk semua kriteria.

    Hasil: matriks prediksi (n_baris x k) untuk train (in-sample), val, test,
    serta oof (bila diminta), parameter terbaik, dan mask pasangan yang dikenal.
    """
    n_epochs = rsvd_cfg.get("n_epochs", 20)
    biased = rsvd_cfg.get("biased", True)
    out = {
        "train": np.zeros((len(train_imp), len(criteria))),
        "val": np.zeros((len(val_df), len(criteria))),
        "test": np.zeros((len(test_df), len(criteria))),
        "oof": np.zeros((len(train_imp), len(criteria))) if need_oof else None,
        "best_params": {},
        "tuning": {},
        "known_test": None,
        "seconds": 0.0,
    }
    start = time.perf_counter()
    for j, c in enumerate(criteria):
        best, table = tune_svd(
            train_imp, val_df, val_truth[c].to_numpy(dtype=float), user_col, item_col, c,
            rsvd_cfg["grid"], n_epochs, seed, rating_scale, biased,
        )
        algo = fit_svd(train_imp, user_col, item_col, c, best, n_epochs, seed, rating_scale, biased)
        out["train"][:, j] = predict_svd(algo, train_imp, user_col, item_col)
        out["val"][:, j] = predict_svd(algo, val_df, user_col, item_col)
        out["test"][:, j] = predict_svd(algo, test_df, user_col, item_col)
        if need_oof:
            out["oof"][:, j] = oof_predictions(
                train_imp, user_col, item_col, c, best, n_epochs, seed, rating_scale, oof_folds, biased
            )
        if out["known_test"] is None:
            out["known_test"] = known_pairs(algo, test_df, user_col, item_col)
        out["best_params"][c] = best
        out["tuning"][c] = table
    out["seconds"] = time.perf_counter() - start
    return out
