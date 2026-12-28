"""Simulasi partial preference lewat random masking (Algoritma 1, subbab 3.4).

Satu matriks acak U ~ Uniform(0, 1) dibangkitkan per seed, lalu mask untuk
tingkat p adalah U < p. Setiap skenario tetap MCAR dengan peluang p per sel,
dan sel yang hilang pada p = 0,1 juga hilang pada p = 0,3 dan 0,5 (mask
bersarang), sehingga antar-skenario yang berubah hanya tingkat kekosongannya.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd


def uniform_matrix(n_rows: int, n_criteria: int, seed: int) -> np.ndarray:
    """Matriks U ~ Uniform(0, 1) berukuran (n_rows, n_criteria)."""
    rng = np.random.default_rng(seed)
    return rng.random((n_rows, n_criteria))


def nested_masks(u: np.ndarray, p_list) -> dict[float, np.ndarray]:
    """Mask boolean per tingkat p. True = sel disembunyikan (menjadi NaN)."""
    return {float(p): u < float(p) for p in p_list}


def apply_mask(df: pd.DataFrame, criteria: list[str], mask: np.ndarray) -> pd.DataFrame:
    """Salinan df dengan sel kriteria yang ter-masking diganti NaN.

    df asli tidak diubah; nilai aslinya tetap menjadi ground truth.
    """
    if mask.shape != (len(df), len(criteria)):
        raise ValueError(
            f"Ukuran mask {mask.shape} tidak cocok dengan data ({len(df)}, {len(criteria)})."
        )
    out = df.copy()
    values = out[criteria].to_numpy(dtype=float, copy=True)
    values[mask] = np.nan
    out[criteria] = values
    return out


def masking_report(mask: np.ndarray, criteria: list[str], p: float) -> dict:
    """Angka realisasi masking untuk dibandingkan dengan Persamaan 3.1."""
    k = len(criteria)
    return {
        "p_miss": float(p),
        "n_rows": int(mask.shape[0]),
        "sc_per_criterion": {c: float(v) for c, v in zip(criteria, mask.mean(axis=0))},
        "partial_rows_realized": float(mask.any(axis=1).mean()),
        "partial_rows_expected": float(1 - (1 - p) ** k),
        "all_missing_rows": int(mask.all(axis=1).sum()),
        "all_missing_share": float(mask.all(axis=1).mean()),
    }


def masked_dir(root: Path, dataset: str, p: float, seed: int) -> Path:
    """Folder data/masked/<dataset>/p<10|30|50>/seed<n>/."""
    return Path(root) / dataset / f"p{int(round(p * 100))}" / f"seed{seed}"


def save_mask(folder: Path, mask: np.ndarray, report: dict | None = None) -> None:
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    np.save(folder / "mask.npy", mask)
    if report is not None:
        (folder / "masking_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")


def load_mask(folder: Path) -> np.ndarray:
    path = Path(folder) / "mask.npy"
    if not path.exists():
        raise FileNotFoundError(f"{path} belum ada. Jalankan dulu: python -m src.run_experiment prepare")
    return np.load(path)
