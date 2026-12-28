"""Pembagian data train/validation/test (subbab 3.5).

Split dibuat sekali per seed dan dipakai untuk ketiga tingkat masking, sehingga
perbandingan antar-skenario dan antar-konfigurasi memakai baris test yang sama.
Indeks yang disimpan adalah posisi baris (0..n-1) pada file data/processed.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split


def make_split(
    df: pd.DataFrame,
    overall_col: str,
    ratios: tuple[float, float, float] = (0.70, 0.15, 0.15),
    seed: int = 42,
    stratify: bool = True,
) -> dict[str, np.ndarray]:
    """Bagi indeks baris menjadi train, val, dan test."""
    train_r, val_r, test_r = ratios
    if abs(train_r + val_r + test_r - 1.0) > 1e-9:
        raise ValueError(f"Rasio split harus berjumlah 1, sekarang {ratios}.")

    idx = np.arange(len(df))
    y = df[overall_col].to_numpy() if stratify else None
    try:
        train_idx, rest_idx = train_test_split(
            idx, train_size=train_r, random_state=seed, stratify=y
        )
        y_rest = y[rest_idx] if stratify else None
        val_idx, test_idx = train_test_split(
            rest_idx, train_size=val_r / (val_r + test_r), random_state=seed, stratify=y_rest
        )
    except ValueError as err:
        raise ValueError(
            "Stratified split gagal, biasanya karena ada kelas overall rating yang terlalu "
            "sedikit. Periksa distribusi rating atau set split.stratify: false. "
            f"Detail: {err}"
        ) from err

    return {"train": np.sort(train_idx), "val": np.sort(val_idx), "test": np.sort(test_idx)}


def save_split(folder: Path, split: dict[str, np.ndarray], meta: dict | None = None) -> None:
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    payload = {k: v.tolist() for k, v in split.items()}
    if meta:
        payload["meta"] = meta
    (folder / "split.json").write_text(json.dumps(payload), encoding="utf-8")


def load_split(folder: Path) -> dict[str, np.ndarray]:
    path = Path(folder) / "split.json"
    if not path.exists():
        raise FileNotFoundError(f"{path} belum ada. Jalankan dulu: python -m src.run_experiment prepare")
    raw = json.loads(path.read_text(encoding="utf-8"))
    return {k: np.asarray(raw[k], dtype=int) for k in ("train", "val", "test")}
