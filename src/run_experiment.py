"""Titik masuk pipeline eksperimen. Jalankan dari folder root proyek.

Perintah:
    python -m src.run_experiment env
        Catat spesifikasi komputer dan versi library ke results/env.json.
    python -m src.run_experiment prepare --dataset all
        Buat mask (10/30/50%) dan split 70/15/15 untuk setiap seed (Fase 2).
    python -m src.run_experiment run --dataset itmrec --p 0.3 --seed 42 --config B0
        Satu run pada validation set.
    python -m src.run_experiment run-all --stage val
        Semua kombinasi dataset x p x seed x konfigurasi.
    python -m src.run_experiment simpan-model --configs B0 Usulan [--datasets ..] [--seeds ..] [--p ..]
        Latih pipeline dari pilihan validation (tanpa tuning), cek sama dengan run val, simpan ke results/models/.
    python -m src.run_experiment uji --configs B0 Usulan [--datasets ..] [--seeds ..] [--p ..]
        Evaluasi test dari model tersimpan, tanpa training. Hanya setelah experiment.locked = true.
    python -m src.run_experiment compare --a <run_a.npz> --b <run_b.npz>
        Uji berpasangan dua run pada baris test yang sama.

Pilihan metode dan hyperparameter ada di configs/experiment.yaml.
"""
from __future__ import annotations

import argparse
import json
import math
import platform
import sys
import time
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

from . import aggregate, masking, metrics, rnb, rsvd, stats
from . import split as splitting

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CONFIG = ROOT / "configs" / "experiment.yaml"
SPLITS = ("train", "val", "test")



def load_config(path: Path | str = DEFAULT_CONFIG) -> dict:
    with open(path, encoding="utf-8") as f:
        return yaml.safe_load(f)


def _path(cfg: dict, key: str) -> Path:
    p = Path(cfg["paths"][key])
    return p if p.is_absolute() else ROOT / p


def _p_value(p: float) -> float:
    """Terima 0.3 maupun 30."""
    p = float(p)
    return p / 100 if p > 1 else p


def _run_name(dataset: str, p: float, seed: int, config: str, stage: str) -> str:
    return f"{dataset}_p{int(round(p * 100))}_seed{seed}_{config}_{stage}"


def _jsonable(obj):
    """Ubah tipe numpy/NaN menjadi tipe yang aman untuk JSON."""
    if isinstance(obj, dict):
        return {str(k): _jsonable(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_jsonable(v) for v in obj]
    if isinstance(obj, np.ndarray):
        return _jsonable(obj.tolist())
    if isinstance(obj, (np.bool_,)):
        return bool(obj)
    if isinstance(obj, (np.integer,)):
        return int(obj)
    if isinstance(obj, (float, np.floating)):
        return None if math.isnan(obj) else float(obj)
    return obj


def _versions() -> dict:
    import scipy
    import sklearn
    import surprise

    return {
        "python": platform.python_version(),
        "numpy": np.__version__,
        "pandas": pd.__version__,
        "scipy": scipy.__version__,
        "scikit-learn": sklearn.__version__,
        "scikit-surprise": surprise.__version__,
    }


def load_dataset(cfg: dict, name: str) -> tuple[pd.DataFrame, dict]:
    """Baca data/processed/<file> dan pastikan formatnya sesuai."""
    if name not in cfg["datasets"]:
        raise SystemExit(f"Dataset '{name}' tidak ada di configs/experiment.yaml.")
    ds = cfg["datasets"][name]
    path = _path(cfg, "processed") / ds["file"]
    if not path.exists():
        raise SystemExit(f"{path} belum ada. Simpan dataset bersih di data/processed/ dulu (Fase 1).")

    df = pd.read_csv(path)
    cols = [ds["user_col"], ds["item_col"], ds["overall_col"], *ds["criteria"]]
    absent = [c for c in cols if c not in df.columns]
    if absent:
        raise SystemExit(f"Kolom {absent} tidak ada di {path.name}. Kolom yang tersedia: {list(df.columns)}")
    df = df[cols].reset_index(drop=True)

    lo, hi = cfg["rating"]["min"], cfg["rating"]["max"]
    rating_cols = [ds["overall_col"], *ds["criteria"]]
    if df[rating_cols].isna().any().any():
        raise SystemExit(
            f"{path.name} masih punya nilai kosong di kolom rating. Data processed harus lengkap "
            "sebelum masking, karena nilai aslinya dipakai sebagai ground truth."
        )
    values = df[rating_cols].to_numpy(dtype=float)
    if not np.all(values == np.round(values)) or values.min() < lo or values.max() > hi:
        raise SystemExit(f"Semua rating di {path.name} harus bilangan bulat {lo}-{hi}.")
    df[rating_cols] = values.astype(int)
    return df, ds



def write_env(cfg: dict) -> Path:
    """Spesifikasi komputer untuk subbab 3.9 dan konteks waktu latih di Bab 4."""
    info = {
        "recorded_at": datetime.now().isoformat(timespec="seconds"),
        "platform": platform.platform(),
        "machine": platform.machine(),
        "processor": platform.processor(),
        "packages": _versions(),
    }
    try:
        import psutil

        info["cpu_physical_cores"] = psutil.cpu_count(logical=False)
        info["cpu_logical_cores"] = psutil.cpu_count(logical=True)
        info["ram_gb"] = round(psutil.virtual_memory().total / 1024**3, 1)
    except ImportError:
        info["note"] = "Pasang psutil untuk mencatat jumlah core dan RAM."
    if sys.platform == "win32":
        try:
            import winreg

            key = winreg.OpenKey(winreg.HKEY_LOCAL_MACHINE, r"HARDWARE\DESCRIPTION\System\CentralProcessor\0")
            info["cpu_name"] = winreg.QueryValueEx(key, "ProcessorNameString")[0].strip()
        except OSError:
            pass
    out = ROOT / "results" / "env.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(info, indent=2), encoding="utf-8")
    print(json.dumps(info, indent=2))
    return out


def prepare(cfg: dict, dataset: str) -> None:
    """Fase 2: mask bersarang dan split untuk setiap seed."""
    df, ds = load_dataset(cfg, dataset)
    criteria = ds["criteria"]
    sp = cfg["split"]
    ratios = (sp["train"], sp["val"], sp["test"])
    root = _path(cfg, "masked")
    for seed in cfg["experiment"]["seeds"]:
        u = masking.uniform_matrix(len(df), len(criteria), seed)
        masks = masking.nested_masks(u, cfg["experiment"]["p_miss"])
        idx = splitting.make_split(df, ds["overall_col"], ratios, seed, sp.get("stratify", True))
        for p, mask in masks.items():
            folder = masking.masked_dir(root, dataset, p, seed)
            report = masking.masking_report(mask, criteria, p)
            masking.save_mask(folder, mask, report)
            splitting.save_split(folder, idx, {"seed": seed, "ratios": list(ratios), "stratify": sp.get("stratify", True)})
            print(
                f"{dataset:>10} p={p:.0%} seed={seed}: baris partial {report['partial_rows_realized']:.2%} "
                f"(teori {report['partial_rows_expected']:.2%}), semua kriteria hilang {report['all_missing_rows']}"
            )


def _rf_train_features(features: str, truth_train: pd.DataFrame, train_imp: pd.DataFrame, oof, criteria,
                       masked_train: pd.DataFrame | None = None) -> np.ndarray:
    """Fitur latih RF sesuai `rf.train_features`.

    imputed  : rating kriteria train hasil imputasi.
               Tidak dapat digunakan dengan imputasi 'none'.
    masked   : rating kriteria train setelah masking, sel ter-masking dibiarkan NaN.
               RandomForestClassifier scikit-learn
               >= 1.4 menerima NaN.
    original : rating kriteria train sebelum masking. Hanya untuk
               konfigurasi lama yang dikunci supaya run-nya tetap sah. Ini satu-satunya tempat di luar
               metrics.py yang membaca nilai asli sel ter-masking, dan hanya untuk baris train.
    rsvd_oof : prediksi RSVD out-of-fold di train (diagnostik).
    """
    if features == "original":
        return truth_train[criteria].to_numpy(dtype=float)
    if features == "masked":
        if masked_train is None:
            raise ValueError("train_features 'masked' butuh train ter-masking")
        return masked_train[criteria].to_numpy(dtype=float)
    if features == "rsvd_oof":
        return oof
    if features == "imputed":
        X = train_imp[criteria].to_numpy(dtype=float)
        if np.isnan(X).any():
            raise SystemExit("RF dengan train_features 'imputed' butuh train tanpa nilai kosong; "
                             "pakai imputasi selain 'none' atau train_features 'masked'/'original'.")
        return X
    raise SystemExit(f"rf.train_features tidak dikenal: {features}")


def run_one(cfg: dict, dataset: str, p: float, seed: int, config_name: str, stage: str = "val",
            overwrite: bool = False) -> Path:
    """Satu run: imputasi -> RSVD -> agregasi -> metrik, hasil ke results/runs/."""
    if config_name not in cfg["configs"]:
        raise SystemExit(f"Konfigurasi '{config_name}' tidak ada. Pilihan: {list(cfg['configs'])}")
    if stage == "test":
        # Pengujian hanya memakai model tersimpan yang dipilih saat validasi.
        raise SystemExit("Test tidak dijalankan lewat run/run-all. Pakai `simpan-model`, lalu `uji` "
                         "setelah experiment.locked = true.")
    p = _p_value(p)
    runs_dir = _path(cfg, "runs")
    out_json = runs_dir / f"{_run_name(dataset, p, seed, config_name, stage)}.json"
    if out_json.exists() and not overwrite:
        print(f"Lewati, sudah ada: {out_json.name} (pakai --overwrite untuk mengulang)")
        return out_json

    t_start = time.perf_counter()
    spec = cfg["configs"][config_name]
    df, ds = load_dataset(cfg, dataset)
    criteria, ucol, icol, ocol = ds["criteria"], ds["user_col"], ds["item_col"], ds["overall_col"]
    lo, hi = cfg["rating"]["min"], cfg["rating"]["max"]
    labels, scale = list(range(lo, hi + 1)), (lo, hi)
    evaluated = ["val", "test"] if stage == "test" else ["val"]

    folder = masking.masked_dir(_path(cfg, "masked"), dataset, p, seed)
    mask, idx = masking.load_mask(folder), splitting.load_split(folder)
    if mask.shape != (len(df), len(criteria)):
        raise SystemExit("Mask tidak cocok dengan data processed. Jalankan ulang prepare setelah data berubah.")
    masked = masking.apply_mask(df, criteria, mask)
    part = {s: masked.iloc[idx[s]].reset_index(drop=True) for s in SPLITS}
    truth = {s: df.iloc[idx[s]].reset_index(drop=True) for s in SPLITS}
    part_mask = {s: mask[idx[s]] for s in SPLITS}
    if stage != "test":
        # Test set tidak disentuh sama sekali selama pengembangan.
        part["test"] = part["test"].iloc[0:0]

    # Tahap 1: imputasi (model dipelajari dari train saja)
    # Konfigurasi khusus RNB
    imp_name = spec["imputation"]
    rnb_cfg = {**cfg["rnb"], **spec.get("rnb", {})}
    is_ct = imp_name in rnb.CT_METHODS
    theta, theta_table = 0.0, None
    t0 = time.perf_counter()
    if is_ct:
        theta_table = []
        for th in rnb_cfg["theta_grid"]:
            cand = rnb.make_imputer(imp_name, criteria, ocol, lo, hi, rnb_cfg, theta=th, user_col=ucol)
            cand.fit_transform(part["train"])
            v_imp, v_info = cand.transform(part["val"])
            m = metrics.imputation_mae(truth["val"], v_imp, part_mask["val"], criteria)
            theta_table.append({"theta": th, "val_imputation_mae": m["mae"], "per_criterion": m["per_criterion"],
                                **metrics.imputation_detail(truth["val"], v_imp, v_info)})
        theta = float(min(theta_table, key=lambda r: r["val_imputation_mae"])["theta"])
    t_tune_imp = time.perf_counter() - t0

    t0 = time.perf_counter()
    imputer = rnb.make_imputer(imp_name, criteria, ocol, lo, hi, rnb_cfg, theta=theta, user_col=ucol)
    train_imp, _ = imputer.fit_transform(part["train"])
    t_fit_imp = time.perf_counter() - t0
    filled = {s: imputer.transform(part[s]) for s in evaluated}

    imp_metrics = {}
    if imp_name != "none":
        for s in evaluated:
            s_imp, s_info = filled[s]
            m = metrics.imputation_mae(truth[s], s_imp, part_mask[s], criteria)
            m.update(metrics.imputation_detail(truth[s], s_imp, s_info))
            imp_metrics[s] = m

    # Tahap 2: RSVD per kriteria (input val/test hanya pasangan pengguna-item)
    # Konfigurasi khusus RSVD
    rsvd_cfg = {**cfg["rsvd"], **spec.get("rsvd", {})}
    # Konfigurasi khusus RF
    rf_cfg, agg_name = {**cfg["rf"], **spec.get("rf", {})}, spec["aggregation"]
    rf_features = rf_cfg.get("train_features", "imputed")
    need_oof = agg_name == "rf" and rf_features == "rsvd_oof"
    rs = rsvd.predict_all_criteria(
        train_imp, part["val"], part["test"], truth["val"], criteria, ucol, icol,
        rsvd_cfg, seed, scale, need_oof, rf_cfg.get("oof_folds", 5),
    )
    crit_metrics = {"val": metrics.criteria_mae(truth["val"], rs["val"], criteria)}
    if stage == "test":
        crit_metrics["test"] = metrics.criteria_mae(truth["test"], rs["test"], criteria, rs["known_test"])

    # Tahap 3: agregasi
    y = {s: truth[s][ocol].to_numpy(dtype=int) for s in SPLITS}
    t0 = time.perf_counter()
    preds, rf_info = {}, None
    if agg_name == "mean":
        for s in evaluated:
            cont = aggregate.mean_aggregate(rs[s])
            preds[s] = (cont, aggregate.to_class(cont, lo, hi))
    elif agg_name == "rf":
        X_train = _rf_train_features(rf_features, truth["train"], train_imp, rs.get("oof"), criteria, part["train"])
        # Input RF di val/test selalu prediksi RSVD; `round_inputs` membulatkannya dulu.
        # Prediksi RSVD yang disimpan di npz tetap desimal, untuk MAE kriteria.
        round_inputs = bool(rf_cfg.get("round_inputs", False))
        X_eval = {s: aggregate.round_half_up(rs[s], lo, hi) if round_inputs else rs[s] for s in evaluated}
        if round_inputs and rf_features == "rsvd_oof":
            X_train = aggregate.round_half_up(X_train, lo, hi)
        n_jobs = rf_cfg.get("n_jobs", -1)
        best, table = aggregate.tune_rf(X_train, y["train"], X_eval["val"], y["val"], rf_cfg["grid"], seed, labels,
                                        rf_cfg.get("selection_metric", "macro_f1"), n_jobs)
        model, fit_s = aggregate.fit_rf(X_train, y["train"], best, seed, n_jobs)
        for s in evaluated:
            cls = model.predict(X_eval[s]).astype(int)
            preds[s] = (cls.astype(float), cls)
        rf_info = {"best_params": best, "train_features": rf_features, "round_inputs": round_inputs,
                   "tuning": table, "fit_seconds": fit_s}
    else:
        raise SystemExit(f"Agregasi tidak dikenal: {agg_name}")
    t_agg = time.perf_counter() - t0

    overall = {s: metrics.overall_metrics(y[s], preds[s][0], preds[s][1], labels,
                                          cfg["metrics"]["binary_thresholds"]) for s in evaluated}

    runs_dir.mkdir(parents=True, exist_ok=True)
    pred_dir = runs_dir / "preds"
    pred_dir.mkdir(parents=True, exist_ok=True)
    arrays = {}
    for s in evaluated:
        arrays.update({f"{s}_index": idx[s], f"{s}_y_true": y[s], f"{s}_pred_cont": preds[s][0],
                       f"{s}_pred_class": preds[s][1], f"{s}_criteria_pred": rs[s]})
    np.savez(pred_dir / f"{out_json.stem}.npz", **arrays)

    run = {
        "meta": {
            "dataset": dataset, "p_miss": p, "seed": seed, "config": config_name, "spec": spec,
            "stage": stage, "criteria": criteria, "created": datetime.now().isoformat(timespec="seconds"),
            "versions": _versions(), "rnb_settings": rnb_cfg, "rsvd_settings": rsvd_cfg,
            "rf_settings": rf_cfg if agg_name == "rf" else None,
        },
        "criteria_order": getattr(imputer, "order_", None),
        "order_scores": getattr(imputer, "order_scores_", None),
        "theta": theta if is_ct else None,
        "theta_table": theta_table,
        "rsvd": {"best_params": rs["best_params"], "tuning": rs["tuning"]},
        "rf": rf_info,
        "metrics": {"imputation": imp_metrics, "criteria": crit_metrics, "overall": overall},
        "timings": {
            "imputation_tuning_s": t_tune_imp, "imputation_fit_s": t_fit_imp,
            "rsvd_s": rs["seconds"], "aggregation_s": t_agg,
            "total_s": time.perf_counter() - t_start,
        },
    }
    out_json.write_text(json.dumps(_jsonable(run), indent=2), encoding="utf-8")
    v = overall["val"]
    print(f"{out_json.name}: val MAE {v['mae']:.4f}, Macro F1 {v['macro_f1']:.4f}"
          + (f", theta {theta:.2f}" if is_ct else ""))
    return out_json


def rf_inputs(cfg: dict, dataset: str, p: float, seed: int, config_name: str, stage: str = "val") -> dict:
    """Susun ulang data latih dan data evaluasi RF dari run RF yang sudah ada, untuk analisis
    (misalnya permutation importance, RQ2). Model RF tidak disimpan di run, jadi harus dilatih ulang.

    Langkahnya sama dengan run_one, tetapi θ dan parameter RSVD terbaik diambil dari JSON run,
    jadi tidak ada tuning ulang. Fitur evaluasi diambil dari npz run (prediksi RSVD), bukan dihitung
    ulang, lalu dibulatkan kalau run memakai `round_inputs`. Nilai asli sel ter-masking hanya dibaca
    kalau `train_features` = original (rating train sebelum masking, sama dengan run_one). Untuk
    `masked`, fitur latihnya train ter-masking dengan NaN.
    """
    p = _p_value(p)
    name = _run_name(dataset, p, seed, config_name, stage)
    runs_dir = _path(cfg, "runs")
    run = json.loads((runs_dir / f"{name}.json").read_text(encoding="utf-8"))
    if run["meta"]["spec"]["aggregation"] != "rf":
        raise ValueError(f"{config_name} bukan konfigurasi dengan agregasi RF")
    z = np.load(runs_dir / "preds" / f"{name}.npz")

    spec = run["meta"]["spec"]
    df, ds = load_dataset(cfg, dataset)
    criteria, ucol, icol, ocol = ds["criteria"], ds["user_col"], ds["item_col"], ds["overall_col"]
    lo, hi = cfg["rating"]["min"], cfg["rating"]["max"]
    folder = masking.masked_dir(_path(cfg, "masked"), dataset, p, seed)
    mask, idx = masking.load_mask(folder), splitting.load_split(folder)
    masked = masking.apply_mask(df, criteria, mask)
    train = masked.iloc[idx["train"]].reset_index(drop=True)
    truth_train = df.iloc[idx["train"]].reset_index(drop=True)
    y_train = truth_train[ocol].to_numpy(dtype=int)

    rnb_cfg = run["meta"].get("rnb_settings") or {**cfg["rnb"], **spec.get("rnb", {})}
    theta = run["theta"] if run["theta"] is not None else 0.0
    imputer = rnb.make_imputer(spec["imputation"], criteria, ocol, lo, hi, rnb_cfg, theta=theta, user_col=ucol)
    train_imp, _ = imputer.fit_transform(train)

    # Pengaturan RNB, RSVD, dan RF diambil dari JSON run, bukan config sekarang, supaya run lama tetap bisa
    # dibuat ulang walaupun default config sudah berubah.
    rf_cfg = run["meta"].get("rf_settings") or {**cfg["rf"], **spec.get("rf", {})}
    features = run["rf"].get("train_features", rf_cfg.get("train_features", "imputed"))
    round_inputs = bool(run["rf"].get("round_inputs", False))
    oof = None
    if features == "rsvd_oof":
        rsvd_cfg = run["meta"].get("rsvd_settings") or {**cfg["rsvd"], **spec.get("rsvd", {})}
        oof = np.column_stack([
            rsvd.oof_predictions(train_imp, ucol, icol, c, run["rsvd"]["best_params"][c],
                                 rsvd_cfg.get("n_epochs", 20), seed, (lo, hi),
                                 rf_cfg.get("oof_folds", 5), rsvd_cfg.get("biased", True))
            for c in criteria
        ])
    X_train = _rf_train_features(features, truth_train, train_imp, oof, criteria, train)
    X_eval = z[f"{stage}_criteria_pred"]
    if round_inputs:
        X_eval = aggregate.round_half_up(X_eval, lo, hi)
        if features == "rsvd_oof":
            X_train = aggregate.round_half_up(X_train, lo, hi)

    return {
        "criteria": criteria, "train_features": features, "round_inputs": round_inputs,
        "best_params": run["rf"]["best_params"],
        "X_train": X_train, "y_train": y_train,
        "X_eval": X_eval, "y_eval": z[f"{stage}_y_true"],
        "pred_eval": z[f"{stage}_pred_class"],          # prediksi RF yang tersimpan, untuk cek model ulang
        "labels": list(range(lo, hi + 1)),
    }


# model tersimpan dan uji test (Fase 6)
# Model terbaik disimpan, lalu diuji tanpa
# training ulang. `simpan-model` melatih pipeline sekali dari pilihan validation (θ, parameter RSVD dan RF
# di JSON run val, tanpa tuning), memastikan prediksi validation-nya sama persis dengan run val, lalu
# menyimpannya. `uji` hanya memuat model dan memprediksi; test set tidak dipakai untuk apa pun selain metrik.

def _model_path(cfg: dict, dataset: str, p: float, seed: int, config: str) -> Path:
    return _path(cfg, "models") / f"{_run_name(dataset, p, seed, config, 'model')}.joblib"


def _load_parts(cfg: dict, dataset: str, p: float, seed: int, with_test: bool):
    """Data ter-masking dan ground truth per split. Tanpa `with_test`, baris test dikosongkan."""
    df, ds = load_dataset(cfg, dataset)
    criteria = ds["criteria"]
    folder = masking.masked_dir(_path(cfg, "masked"), dataset, p, seed)
    mask, idx = masking.load_mask(folder), splitting.load_split(folder)
    if mask.shape != (len(df), len(criteria)):
        raise SystemExit("Mask tidak cocok dengan data processed. Jalankan ulang prepare setelah data berubah.")
    masked = masking.apply_mask(df, criteria, mask)
    part = {s: masked.iloc[idx[s]].reset_index(drop=True) for s in SPLITS}
    truth = {s: df.iloc[idx[s]].reset_index(drop=True) for s in SPLITS}
    part_mask = {s: mask[idx[s]] for s in SPLITS}
    if not with_test:
        part["test"], truth["test"], part_mask["test"] = part["test"].iloc[0:0], truth["test"].iloc[0:0], part_mask["test"][:0]
        idx = {**idx, "test": idx["test"][:0]}
    return ds, idx, part, truth, part_mask


def _aggregate_predict(agg: str, crit_pred: np.ndarray, model, round_inputs: bool, lo: int, hi: int):
    """Sama dengan Tahap 3 di run_one: (prediksi kontinu, kelas)."""
    if agg == "mean":
        cont = aggregate.mean_aggregate(crit_pred)
        return cont, aggregate.to_class(cont, lo, hi)
    X = aggregate.round_half_up(crit_pred, lo, hi) if round_inputs else crit_pred
    cls = model.predict(X).astype(int)
    return cls.astype(float), cls


def _predict_bundle(bundle: dict, part: dict, splits) -> dict:
    """Prediksi RSVD per kriteria dan agregasi dari model tersimpan, untuk split yang diminta."""
    ucol, icol, criteria = bundle["user_col"], bundle["item_col"], bundle["criteria"]
    lo, hi = bundle["rating_scale"]
    out = {}
    for s in splits:
        crit = np.column_stack([rsvd.predict_svd(bundle["rsvd"][c], part[s], ucol, icol) for c in criteria])
        cont, cls = _aggregate_predict(bundle["spec"]["aggregation"], crit, bundle["rf"], bundle["round_inputs"], lo, hi)
        out[s] = {"criteria_pred": crit, "pred_cont": cont, "pred_class": cls}
    return out


def save_model(cfg: dict, dataset: str, p: float, seed: int, config_name: str, overwrite: bool = False) -> Path:
    """Latih pipeline satu konfigurasi dari pilihan validation, cocokkan dengan run val, lalu simpan."""
    import joblib

    if config_name not in cfg["configs"]:
        raise SystemExit(f"Konfigurasi '{config_name}' tidak ada. Pilihan: {list(cfg['configs'])}")
    p = _p_value(p)
    out = _model_path(cfg, dataset, p, seed, config_name)
    if out.exists() and not overwrite:
        print(f"Lewati, sudah ada: {out.name} (pakai --overwrite untuk mengulang)")
        return out

    runs_dir = _path(cfg, "runs")
    val_name = _run_name(dataset, p, seed, config_name, "val")
    if not (runs_dir / f"{val_name}.json").exists():
        raise SystemExit(f"Run val {val_name}.json belum ada. Jalankan run-all --stage val dulu.")
    run = json.loads((runs_dir / f"{val_name}.json").read_text(encoding="utf-8"))
    spec = cfg["configs"][config_name]
    if run["meta"]["spec"] != spec:
        raise SystemExit(f"{val_name}: spesifikasi di config sudah berbeda dari run val. "
                         "Jalankan ulang run val dengan --overwrite dulu.")
    z = np.load(runs_dir / "preds" / f"{val_name}.npz")

    t_start = time.perf_counter()
    ds, idx, part, truth, _ = _load_parts(cfg, dataset, p, seed, with_test=False)
    criteria, ucol, icol, ocol = ds["criteria"], ds["user_col"], ds["item_col"], ds["overall_col"]
    lo, hi = cfg["rating"]["min"], cfg["rating"]["max"]

    rnb_cfg = run["meta"]["rnb_settings"]
    theta = run["theta"] if run["theta"] is not None else 0.0
    imputer = rnb.make_imputer(spec["imputation"], criteria, ocol, lo, hi, rnb_cfg, theta=theta, user_col=ucol)
    train_imp, _ = imputer.fit_transform(part["train"])

    # Jika rsvd_settings tidak tercatat pada hasil validasi lama, gunakan konfigurasi saat ini seperti
    # pada rf_inputs. Perbedaan prediksi akan terdeteksi saat verifikasi.
    rsvd_cfg = run["meta"].get("rsvd_settings") or {**cfg["rsvd"], **spec.get("rsvd", {})}
    algos = {c: rsvd.fit_svd(train_imp, ucol, icol, c, run["rsvd"]["best_params"][c], rsvd_cfg.get("n_epochs", 20),
                             seed, (lo, hi), rsvd_cfg.get("biased", True)) for c in criteria}

    model, rf_meta, round_inputs = None, None, False
    if spec["aggregation"] == "rf":
        rf_cfg = run["meta"]["rf_settings"]
        features, round_inputs = run["rf"]["train_features"], bool(run["rf"]["round_inputs"])
        if features == "rsvd_oof":
            raise SystemExit("Konfigurasi rsvd_oof hanya diagnostik dan tidak disimpan untuk test.")
        X_train = _rf_train_features(features, truth["train"], train_imp, None, criteria, part["train"])
        y_train = truth["train"][ocol].to_numpy(dtype=int)
        model, _ = aggregate.fit_rf(X_train, y_train, run["rf"]["best_params"], seed, rf_cfg.get("n_jobs", -1))
        rf_meta = {"best_params": run["rf"]["best_params"], "train_features": features, "round_inputs": round_inputs}

    bundle = {
        "dataset": dataset, "p_miss": p, "seed": seed, "config": config_name, "spec": spec,
        "criteria": criteria, "user_col": ucol, "item_col": icol, "overall_col": ocol, "rating_scale": (lo, hi),
        "theta": theta, "imputer": imputer, "rsvd": algos, "rf": model, "round_inputs": round_inputs,
        "rnb_settings": rnb_cfg, "rsvd_settings": rsvd_cfg, "rsvd_best_params": run["rsvd"]["best_params"],
        "rf_settings": run["meta"].get("rf_settings"), "rf_info": rf_meta,
        "val_run": val_name, "train_index": idx["train"], "created": datetime.now().isoformat(timespec="seconds"),
        "versions": _versions(),
    }

    # Verifikasi: model yang disimpan harus mereproduksi run val persis sama.
    pred = _predict_bundle(bundle, part, ["val"])["val"]
    cek = {"prediksi RSVD val": bool(np.allclose(pred["criteria_pred"], z["val_criteria_pred"])),
           "prediksi kelas val": bool(np.array_equal(pred["pred_class"], z["val_pred_class"])),
           "baris val": bool(np.array_equal(idx["val"], z["val_index"]))}
    if not all(cek.values()):
        raise SystemExit(f"{val_name}: model tidak mereproduksi run val ({cek}). Model tidak disimpan.")

    out.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(bundle, out, compress=3)
    print(f"{out.name}: tersimpan ({out.stat().st_size / 1024**2:.1f} MB, {time.perf_counter() - t_start:.1f} s), "
          f"prediksi val identik dengan {val_name}")
    return out


def test_from_model(cfg: dict, dataset: str, p: float, seed: int, config_name: str, overwrite: bool = False) -> Path:
    """Evaluasi test dari model tersimpan, tanpa training. Hasil ke results/runs/<...>_test.json dan .npz."""
    import joblib

    if not cfg["experiment"].get("locked", False):
        raise SystemExit(
            "Evaluasi test ditolak karena experiment.locked masih false. Kunci dulu semua pilihan, "
            "commit dengan tag git, lalu ubah locked menjadi true (Fase 6)."
        )
    if config_name not in cfg["configs"]:
        raise SystemExit(f"Konfigurasi '{config_name}' tidak ada. Pilihan: {list(cfg['configs'])}")
    p = _p_value(p)
    runs_dir = _path(cfg, "runs")
    out_json = runs_dir / f"{_run_name(dataset, p, seed, config_name, 'test')}.json"
    if out_json.exists() and not overwrite:
        print(f"Lewati, sudah ada: {out_json.name} (test hanya dievaluasi sekali)")
        return out_json
    mpath = _model_path(cfg, dataset, p, seed, config_name)
    if not mpath.exists():
        raise SystemExit(f"{mpath.name} belum ada. Jalankan simpan-model dulu.")
    bundle = joblib.load(mpath)
    spec = cfg["configs"][config_name]
    if bundle["spec"] != spec:
        raise SystemExit(f"{mpath.name}: spesifikasi model berbeda dari config sekarang. Simpan ulang modelnya.")

    t_start = time.perf_counter()
    ds, idx, part, truth, part_mask = _load_parts(cfg, dataset, p, seed, with_test=True)
    if not np.array_equal(idx["train"], bundle["train_index"]):
        raise SystemExit(f"{mpath.name}: baris train berbeda dari saat model disimpan (split berubah?).")
    criteria, ocol = bundle["criteria"], bundle["overall_col"]
    lo, hi = bundle["rating_scale"]
    labels, evaluated = list(range(lo, hi + 1)), ["val", "test"]

    # Aspek 1: MAE imputasi val/test. Hasil imputasi ini tidak masuk agregator.
    imp_metrics = {}
    if spec["imputation"] != "none":
        for s in evaluated:
            s_imp, s_info = bundle["imputer"].transform(part[s])
            m = metrics.imputation_mae(truth[s], s_imp, part_mask[s], criteria)
            m.update(metrics.imputation_detail(truth[s], s_imp, s_info))
            imp_metrics[s] = m

    pred = _predict_bundle(bundle, part, evaluated)
    known_test = rsvd.known_pairs(bundle["rsvd"][criteria[0]], part["test"], bundle["user_col"], bundle["item_col"])
    crit_metrics = {"val": metrics.criteria_mae(truth["val"], pred["val"]["criteria_pred"], criteria),
                    "test": metrics.criteria_mae(truth["test"], pred["test"]["criteria_pred"], criteria, known_test)}
    y = {s: truth[s][ocol].to_numpy(dtype=int) for s in evaluated}
    overall = {s: metrics.overall_metrics(y[s], pred[s]["pred_cont"], pred[s]["pred_class"], labels,
                                          cfg["metrics"]["binary_thresholds"]) for s in evaluated}

    # Pengaman: prediksi val dari model tersimpan harus sama dengan run val.
    z_val = np.load(runs_dir / "preds" / f"{bundle['val_run']}.npz")
    if not np.array_equal(pred["val"]["pred_class"], z_val["val_pred_class"]):
        raise SystemExit(f"{mpath.name}: prediksi val tidak sama dengan {bundle['val_run']}. Hasil test tidak disimpan.")

    runs_dir.mkdir(parents=True, exist_ok=True)
    (runs_dir / "preds").mkdir(parents=True, exist_ok=True)
    arrays = {}
    for s in evaluated:
        arrays.update({f"{s}_index": idx[s], f"{s}_y_true": y[s], f"{s}_pred_cont": pred[s]["pred_cont"],
                       f"{s}_pred_class": pred[s]["pred_class"], f"{s}_criteria_pred": pred[s]["criteria_pred"]})
    np.savez(runs_dir / "preds" / f"{out_json.stem}.npz", **arrays)

    val_run = json.loads((runs_dir / f"{bundle['val_run']}.json").read_text(encoding="utf-8"))
    imputer = bundle["imputer"]
    run = {
        "meta": {
            "dataset": dataset, "p_miss": p, "seed": seed, "config": config_name, "spec": spec,
            "stage": "test", "criteria": criteria, "created": datetime.now().isoformat(timespec="seconds"),
            "source": "model tersimpan (simpan-model), tanpa training ulang", "model_file": mpath.name,
            "model_created": bundle["created"], "val_run": bundle["val_run"],
            "versions": _versions(), "model_versions": bundle["versions"],
            "rnb_settings": bundle["rnb_settings"], "rsvd_settings": bundle["rsvd_settings"],
            "rf_settings": bundle["rf_settings"],
        },
        "criteria_order": getattr(imputer, "order_", None),
        "order_scores": getattr(imputer, "order_scores_", None),
        "theta": bundle["theta"] if spec["imputation"] in rnb.CT_METHODS else None,
        "theta_table": None,
        "rsvd": {"best_params": bundle["rsvd_best_params"], "tuning": None},
        "rf": bundle["rf_info"],
        "metrics": {"imputation": imp_metrics, "criteria": crit_metrics, "overall": overall},
        "timings": {**val_run["timings"], "test_eval_s": time.perf_counter() - t_start},
    }
    out_json.write_text(json.dumps(_jsonable(run), indent=2), encoding="utf-8")
    t = overall["test"]
    print(f"{out_json.name}: test MAE kelas {t['mae_class']:.4f}, Macro F1 {t['macro_f1']:.4f}, "
          f"F1 dua kelas (t4) {t['binary_macro_f1_kelas_t4']:.4f}")
    return out_json


def _for_all(fn, cfg, datasets=None, configs=None, seeds=None, p_list=None, overwrite=False) -> None:
    datasets = datasets or list(cfg["datasets"])
    configs = configs or list(cfg["configs"])
    seeds = seeds or cfg["experiment"]["seeds"]
    p_list = [_p_value(p) for p in (p_list or cfg["experiment"]["p_miss"])]
    total, done = len(datasets) * len(p_list) * len(seeds) * len(configs), 0
    for d in datasets:
        for p in p_list:
            for seed in seeds:
                for c in configs:
                    done += 1
                    print(f"[{done}/{total}] ", end="")
                    fn(cfg, d, p, seed, c, overwrite)


def run_all(cfg, stage="val", datasets=None, configs=None, seeds=None, p_list=None, overwrite=False) -> None:
    datasets = datasets or list(cfg["datasets"])
    configs = configs or list(cfg["configs"])
    seeds = seeds or cfg["experiment"]["seeds"]
    p_list = [_p_value(p) for p in (p_list or cfg["experiment"]["p_miss"])]
    total = len(datasets) * len(p_list) * len(seeds) * len(configs)
    done = 0
    for d in datasets:
        for p in p_list:
            for seed in seeds:
                for c in configs:
                    done += 1
                    print(f"[{done}/{total}] ", end="")
                    run_one(cfg, d, p, seed, c, stage, overwrite)



def main(argv=None) -> None:
    parser = argparse.ArgumentParser(prog="python -m src.run_experiment", description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--config-file", default=str(DEFAULT_CONFIG), help="Lokasi experiment.yaml")
    sub = parser.add_subparsers(dest="command", required=True)

    sub.add_parser("env", help="Catat spesifikasi komputer ke results/env.json")

    p_prep = sub.add_parser("prepare", help="Buat mask dan split (Fase 2)")
    p_prep.add_argument("--dataset", default="all", help="Nama dataset atau 'all'")

    p_run = sub.add_parser("run", help="Jalankan satu konfigurasi")
    p_run.add_argument("--dataset", required=True)
    p_run.add_argument("--p", type=float, required=True, help="Tingkat masking, misalnya 0.3 atau 30")
    p_run.add_argument("--seed", type=int, required=True)
    p_run.add_argument("--config", required=True, help="Nama konfigurasi di configs/experiment.yaml, misalnya B0, B1, IMP_nb, IMP_rnbct_user, B0_rsvdpaper")
    p_run.add_argument("--stage", choices=["val", "test"], default="val")
    p_run.add_argument("--overwrite", action="store_true")

    p_all = sub.add_parser("run-all", help="Jalankan semua kombinasi")
    p_all.add_argument("--stage", choices=["val", "test"], default="val")
    p_all.add_argument("--datasets", nargs="*")
    p_all.add_argument("--configs", nargs="*")
    p_all.add_argument("--seeds", nargs="*", type=int)
    p_all.add_argument("--p", nargs="*", type=float, dest="p_list")
    p_all.add_argument("--overwrite", action="store_true")

    for nama, bantuan in [("simpan-model", "Latih dan simpan model dari pilihan validation (Fase 6)"),
                          ("uji", "Evaluasi test dari model tersimpan (Fase 6, setelah locked)")]:
        p_m = sub.add_parser(nama, help=bantuan)
        p_m.add_argument("--configs", nargs="+", required=True, help="Konfigurasi yang diuji, misalnya B0 B2 Usulan")
        p_m.add_argument("--datasets", nargs="*")
        p_m.add_argument("--seeds", nargs="*", type=int)
        p_m.add_argument("--p", nargs="*", type=float, dest="p_list")
        p_m.add_argument("--overwrite", action="store_true")

    p_cmp = sub.add_parser("compare", help="Uji berpasangan dua run")
    p_cmp.add_argument("--a", required=True, help="File .npz run pertama (misalnya Usulan)")
    p_cmp.add_argument("--b", required=True, help="File .npz run pembanding (misalnya B0)")
    p_cmp.add_argument("--split", choices=["val", "test"], default="test")
    p_cmp.add_argument("--out", help="Simpan hasil ke file JSON ini")

    args = parser.parse_args(argv)
    cfg = load_config(args.config_file)

    if args.command == "env":
        write_env(cfg)
    elif args.command == "prepare":
        for d in (list(cfg["datasets"]) if args.dataset == "all" else [args.dataset]):
            prepare(cfg, d)
    elif args.command == "run":
        run_one(cfg, args.dataset, args.p, args.seed, args.config, args.stage, args.overwrite)
    elif args.command == "run-all":
        run_all(cfg, args.stage, args.datasets, args.configs, args.seeds, args.p_list, args.overwrite)
    elif args.command in ("simpan-model", "uji"):
        fn = save_model if args.command == "simpan-model" else test_from_model
        _for_all(fn, cfg, args.datasets, args.configs, args.seeds, args.p_list, args.overwrite)
    elif args.command == "compare":
        labels = list(range(cfg["rating"]["min"], cfg["rating"]["max"] + 1))
        result = stats.compare_predictions(Path(args.a), Path(args.b), labels, args.split,
                                           cfg["stats"]["n_bootstrap"], seed=0)
        text = json.dumps(_jsonable(result), indent=2)
        print(text)
        if args.out:
            Path(args.out).write_text(text, encoding="utf-8")


if __name__ == "__main__":
    main()
