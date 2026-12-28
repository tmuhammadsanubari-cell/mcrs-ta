"""Uji signifikansi dan ringkasan hasil (Fase 6).

Semua uji dilakukan berpasangan per sampel test di dalam satu seed:
- Wilcoxon signed-rank untuk selisih absolute error (MAE),
- McNemar eksak untuk benar/salah klasifikasi,
- bootstrap 95% CI untuk selisih Macro F1.
Antar-seed cukup dilaporkan rata-rata dan simpangan baku: dengan 5 seed,
p-value Wilcoxon terkecil yang mungkin adalah 0,0625.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import binomtest, wilcoxon

from .metrics import macro_f1


def wilcoxon_abs_error(y_true, pred_a, pred_b) -> dict:
    y = np.asarray(y_true, dtype=float)
    d = np.abs(y - np.asarray(pred_a, dtype=float)) - np.abs(y - np.asarray(pred_b, dtype=float))
    nonzero = int(np.count_nonzero(d))
    if nonzero == 0:
        return {"statistic": None, "pvalue": 1.0, "n_nonzero": 0, "mean_diff": 0.0}
    res = wilcoxon(d, zero_method="wilcox", alternative="two-sided")
    return {"statistic": float(res.statistic), "pvalue": float(res.pvalue),
            "n_nonzero": nonzero, "mean_diff": float(d.mean())}


def mcnemar_exact(y_true, class_a, class_b) -> dict:
    y = np.asarray(y_true)
    a_ok, b_ok = np.asarray(class_a) == y, np.asarray(class_b) == y
    b, c = int(np.sum(a_ok & ~b_ok)), int(np.sum(~a_ok & b_ok))
    pvalue = 1.0 if b + c == 0 else float(binomtest(min(b, c), b + c, 0.5).pvalue)
    return {"a_only_correct": b, "b_only_correct": c, "pvalue": pvalue}


def bootstrap_macro_f1_diff(y_true, class_a, class_b, labels, n_boot=1000, seed=0, level=0.95) -> dict:
    """Selisih Macro F1 (a - b) beserta interval kepercayaan bootstrap."""
    y, a, b = np.asarray(y_true), np.asarray(class_a), np.asarray(class_b)
    rng = np.random.default_rng(seed)
    diffs = np.empty(n_boot)
    for i in range(n_boot):
        idx = rng.integers(0, len(y), len(y))
        diffs[i] = macro_f1(y[idx], a[idx], labels) - macro_f1(y[idx], b[idx], labels)
    lo, hi = np.quantile(diffs, [(1 - level) / 2, 1 - (1 - level) / 2])
    return {"diff": macro_f1(y, a, labels) - macro_f1(y, b, labels), "ci_low": float(lo), "ci_high": float(hi)}


def compare_predictions(file_a: Path, file_b: Path, labels, split: str = "test", n_boot=1000, seed=0) -> dict:
    """Bandingkan dua run (file .npz di results/runs/preds/) pada baris yang sama."""
    a, b = np.load(file_a), np.load(file_b)
    if not np.array_equal(a[f"{split}_index"], b[f"{split}_index"]):
        raise ValueError("Kedua run tidak memakai baris yang sama. Pastikan dataset, p, dan seed sama.")
    y = a[f"{split}_y_true"]
    return {
        "a": str(file_a), "b": str(file_b), "split": split, "n": int(len(y)),
        # Galat dihitung dari kelas bulat, konsisten dengan MAE kelas di Bab 4.
        "wilcoxon_abs_error": wilcoxon_abs_error(y, a[f"{split}_pred_class"], b[f"{split}_pred_class"]),
        # Versi lama: dari pred_cont (desimal untuk agregasi mean). Hanya pembanding.
        "wilcoxon_abs_error_desimal": wilcoxon_abs_error(y, a[f"{split}_pred_cont"], b[f"{split}_pred_cont"]),
        "mcnemar": mcnemar_exact(y, a[f"{split}_pred_class"], b[f"{split}_pred_class"]),
        "bootstrap_macro_f1": bootstrap_macro_f1_diff(
            y, a[f"{split}_pred_class"], b[f"{split}_pred_class"], labels, n_boot, seed
        ),
    }


def evaluate_hypotheses(runs_dir: Path, hyp_cfg: dict, datasets, p_list, seeds, labels,
                        split: str = "test", alpha: float = 0.05):
    """Kriteria penerimaan hipotesis yang ditetapkan sebelum pengujian.

    Untuk setiap pasangan (A, B) di `hyp_cfg["pasangan"]`, A diharapkan lebih baik dari B.
    - Satu setting (dataset x tingkat masking) memenuhi bila rata-rata 5 seed MAE kelas A < B
      DAN Macro F1 lima kelas A > B, serta selisih absolute error kelas signifikan memihak A
      (Wilcoxon, p < alpha, rata-rata selisih < 0) di >= `min_seed_signifikan` seed.
    - Hipotesis diterima untuk satu dataset bila >= `min_masking` dari 3 tingkat masking memenuhi.
    Tiap pasangan dinilai terpisah. Hasil: (per seed, per setting, per dataset).
    """
    runs_dir = Path(runs_dir)
    min_seed, min_mask = hyp_cfg["min_seed_signifikan"], hyp_cfg["min_masking"]
    rows = []
    for h, pairs in hyp_cfg["pasangan"].items():
        for a_name, b_name in pairs:
            for d in datasets:
                for p in p_list:
                    for s in seeds:
                        stem = f"{d}_p{int(round(float(p) * 100))}_seed{s}_{{}}_{split}.npz"
                        a = np.load(runs_dir / "preds" / stem.format(a_name))
                        b = np.load(runs_dir / "preds" / stem.format(b_name))
                        if not np.array_equal(a[f"{split}_index"], b[f"{split}_index"]):
                            raise ValueError(f"{stem}: baris {a_name} dan {b_name} berbeda")
                        y, ca, cb = a[f"{split}_y_true"], a[f"{split}_pred_class"], b[f"{split}_pred_class"]
                        w = wilcoxon_abs_error(y, ca, cb)
                        rows.append({"hipotesis": h, "A": a_name, "B": b_name, "dataset": d, "p": float(p), "seed": s,
                                     "mae_kelas_A": float(np.mean(np.abs(y - ca))), "mae_kelas_B": float(np.mean(np.abs(y - cb))),
                                     "macro_f1_A": macro_f1(y, ca, labels), "macro_f1_B": macro_f1(y, cb, labels),
                                     "wilcoxon_p": w["pvalue"], "selisih_abs_error": w["mean_diff"],
                                     "signifikan_memihak_A": bool(w["pvalue"] < alpha and w["mean_diff"] < 0)})
    per_seed = pd.DataFrame(rows)
    keys = ["hipotesis", "A", "B", "dataset", "p"]
    per_setting = per_seed.groupby(keys, as_index=False).agg(
        mae_kelas_A=("mae_kelas_A", "mean"), mae_kelas_B=("mae_kelas_B", "mean"),
        macro_f1_A=("macro_f1_A", "mean"), macro_f1_B=("macro_f1_B", "mean"),
        n_seed_signifikan=("signifikan_memihak_A", "sum"), n_seed=("seed", "size"))
    per_setting["arah_lebih_baik"] = ((per_setting.mae_kelas_A < per_setting.mae_kelas_B)
                                      & (per_setting.macro_f1_A > per_setting.macro_f1_B))
    per_setting["memenuhi"] = per_setting.arah_lebih_baik & (per_setting.n_seed_signifikan >= min_seed)
    per_dataset = per_setting.groupby(keys[:-1], as_index=False).agg(
        n_masking_memenuhi=("memenuhi", "sum"), n_masking=("p", "size"))
    per_dataset["diterima"] = per_dataset.n_masking_memenuhi >= min_mask
    return per_seed, per_setting, per_dataset


def load_runs(runs_dir: Path, stage: str | None = None) -> pd.DataFrame:
    """Ratakan semua file JSON di results/runs/ menjadi satu tabel.

    Run tahap test juga menyimpan metrik val. Untuk tabel final Bab 4 pakai
    load_runs(runs_dir, stage="test") lalu ambil baris split == "test".
    """
    rows = []
    for path in sorted(Path(runs_dir).glob("*.json")):
        run = json.loads(path.read_text(encoding="utf-8"))
        meta = run["meta"]
        if stage is not None and meta["stage"] != stage:
            continue
        for split in ("val", "test"):
            overall = run["metrics"]["overall"].get(split)
            if not overall:
                continue
            imp = run["metrics"]["imputation"].get(split) or {}
            rows.append({
                "dataset": meta["dataset"], "p_miss": meta["p_miss"], "seed": meta["seed"],
                "config": meta["config"], "stage": meta["stage"], "split": split,
                "theta": run.get("theta"),
                "imputation_mae": imp.get("mae"),
                "overall_mae": overall["mae"],
                "overall_mae_class": overall["mae_class"],
                "macro_f1": overall["macro_f1"],
                **{k: v for k, v in overall.items() if k.startswith("binary_macro_f1")},
                "seconds_total": run["timings"]["total_s"],
                "file": path.name,
            })
    return pd.DataFrame(rows)


def summarize(runs: pd.DataFrame, metrics=("overall_mae", "macro_f1"), by=("dataset", "p_miss", "config", "split")) -> pd.DataFrame:
    """Rata-rata dan simpangan baku antar-seed."""
    return runs.groupby(list(by))[list(metrics)].agg(["mean", "std"]).round(4)
