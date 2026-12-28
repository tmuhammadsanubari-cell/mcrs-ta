"""Metrik evaluasi tiga aspek (subbab 2.7 dan 3.10).

Aspek 1: MAE imputasi pada sel ter-masking (Persamaan 3.5).
Aspek 2: MAE prediksi rating kriteria terhadap rating asli.
Aspek 3: MAE overall rating (Persamaan 3.6), Macro F1 lima kelas (3.7-3.10),
         dan Macro F1 biner dengan ambang rekomendasi 3 dan 4. Versi utama
         dihitung dari kelas bulat, sama seperti MAE kelas.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.metrics import confusion_matrix, f1_score


def mae(y_true, y_pred) -> float:
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)
    if y_true.size == 0:
        return float("nan")
    return float(np.mean(np.abs(y_true - y_pred)))


def macro_f1(y_true, y_pred, labels) -> float:
    return float(f1_score(y_true, y_pred, labels=labels, average="macro", zero_division=0))


def binary_macro_f1(y_true, y_pred, threshold: float) -> float:
    """Rating >= threshold dianggap 'direkomendasikan'. Prediksi desimal dibandingkan apa adanya."""
    t = np.asarray(y_true, dtype=float) >= threshold
    p = np.asarray(y_pred, dtype=float) >= threshold
    return float(f1_score(t, p, labels=[False, True], average="macro", zero_division=0))


# Aspek 1: imputasi

def imputation_mae(truth: pd.DataFrame, imputed: pd.DataFrame, mask: np.ndarray, criteria: list[str]) -> dict:
    """MAE antara nilai imputasi dan nilai asli, hanya pada sel ter-masking."""
    per_criterion, errors = {}, []
    for j, c in enumerate(criteria):
        cells = mask[:, j]
        err = np.abs(truth[c].to_numpy(dtype=float)[cells] - imputed[c].to_numpy(dtype=float)[cells])
        per_criterion[c] = float(err.mean()) if err.size else float("nan")
        errors.append(err)
    all_err = np.concatenate(errors) if errors else np.array([])
    return {
        "mae": float(all_err.mean()) if all_err.size else float("nan"),
        "n_cells": int(all_err.size),
        "per_criterion": per_criterion,
    }


def imputation_detail(truth: pd.DataFrame, imputed: pd.DataFrame, info: dict) -> dict:
    """MAE per posisi kriteria dan per status CT (diterima vs cadangan).

    Dipakai untuk RQ1: bila error propagation terjadi, MAE RNB naik pada posisi
    belakang, dan CT seharusnya meratakannya.
    """
    by_position, acceptance = {}, {}
    for c, d in info.items():
        rows = d.get("rows", np.array([], dtype=int))
        if rows.size == 0:
            continue
        err = np.abs(truth[c].to_numpy(dtype=float)[rows] - imputed[c].to_numpy(dtype=float)[rows])
        if d.get("position") is not None:
            by_position[int(d["position"])] = {"criterion": c, "mae": float(err.mean()), "n": int(rows.size)}
        accepted = d.get("accepted")
        if accepted is not None and accepted.size:
            acceptance[c] = {
                "accept_rate": float(accepted.mean()),
                "mae_accepted": float(err[accepted].mean()) if accepted.any() else float("nan"),
                "mae_fallback": float(err[~accepted].mean()) if (~accepted).any() else float("nan"),
                "n_accepted": int(accepted.sum()),
                "n_fallback": int((~accepted).sum()),
            }
            # Fallback user_mean: sel cadangan yang penggunanya tidak punya nilai teramati
            # kriteria ini di train, sehingga memakai rata-rata global.
            is_global = d.get("fallback_global")
            if is_global is not None:
                g = ~accepted & is_global
                acceptance[c]["n_fallback_global"] = int(g.sum())
                acceptance[c]["mae_fallback_global"] = float(err[g].mean()) if g.any() else float("nan")
                acceptance[c]["mae_fallback_user"] = (float(err[~accepted & ~is_global].mean())
                                                      if (~accepted & ~is_global).any() else float("nan"))
    return {"by_position": dict(sorted(by_position.items())), "acceptance": acceptance}


# Aspek 2: rating kriteria

def criteria_mae(truth: pd.DataFrame, pred: np.ndarray, criteria: list[str], known: np.ndarray | None = None) -> dict:
    """MAE prediksi RSVD per kriteria. `known` = pasangan yang pengguna dan itemnya ada di train."""
    out = {}
    for j, c in enumerate(criteria):
        y = truth[c].to_numpy(dtype=float)
        row = {"mae": mae(y, pred[:, j])}
        if known is not None:
            row["mae_known"] = mae(y[known], pred[known, j])
            row["mae_unknown"] = mae(y[~known], pred[~known, j])
        out[c] = row
    if known is not None:
        out["_share_unknown_pairs"] = float((~known).mean())
    return out


# Aspek 3: overall rating

def overall_metrics(y_true, pred_cont, pred_class, labels, thresholds=(3, 4)) -> dict:
    """pred_cont = prediksi sebelum pembulatan (mean: desimal; RF: sama dengan kelas).

    Macro F1 biner ada dua versi; untuk RF keduanya sama:
      binary_macro_f1_kelas_t{t} : dari kelas bulat. Versi utama, supaya agregasi
                                   mean dan RF dinilai dengan ambang yang sama (setara MAE kelas).
      binary_macro_f1_t{t}       : dari pred_cont. Untuk mean, desimal >= t lebih ketat dari kelas >= t
                                   (setara desimal >= t - 0,5), sehingga hasilnya bisa terbalik.
                                   Dipertahankan supaya run lama tetap bisa dibaca.
    """
    y_true = np.asarray(y_true, dtype=int)
    result = {
        "mae": mae(y_true, pred_cont),
        "mae_class": mae(y_true, pred_class),
        "macro_f1": macro_f1(y_true, pred_class, labels),
        "confusion_matrix": confusion_matrix(y_true, pred_class, labels=labels).tolist(),
        "labels": list(labels),
    }
    for t in thresholds:
        result[f"binary_macro_f1_t{t}"] = binary_macro_f1(y_true, pred_cont, t)
        result[f"binary_macro_f1_kelas_t{t}"] = binary_macro_f1(y_true, pred_class, t)
    return result
