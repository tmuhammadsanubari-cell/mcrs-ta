"""Imputasi partial preference (Tahap 1, subbab 3.7).

Isi modul:
- NoImputer                 : pembanding "tanpa imputasi" (NaN dibiarkan).
- MeanImputer               : mean imputation per kriteria.
- NaiveBayesImputer         : Naive Bayes biasa, tiap kriteria diprediksi dari overall rating saja.
- RecurrentNaiveBayesImputer: RNB (Algoritma 2). theta = 0 berarti RNB konvensional,
                              theta > 0 berarti RNB + confidence thresholding.
                              Dengan recurrent=False, kelas yang sama menjadi NB biasa + CT
                              (metode `nb_ct`).

Semua imputer memakai pola yang sama:
    filled_train, info = imputer.fit_transform(train_df)   # model dipelajari dari train saja
    filled_val,   info = imputer.transform(val_df)

`info[kriteria]` berisi posisi baris yang diisi, keyakinan posterior, dan status
diterima/cadangan. Data ini dipakai metrics.py untuk analisis RQ1.

RNB menggunakan overall rating sebagai fitur.
Hasil imputasi validation/test hanya digunakan untuk menghitung
MAE imputasi agar tidak terjadi data leakage.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.naive_bayes import CategoricalNB


def _codes(values, rating_min: int, rating_max: int) -> np.ndarray:
    """Rating (boleh desimal) -> kode kategori 0..K-1 untuk CategoricalNB."""
    arr = np.rint(np.asarray(values, dtype=float))
    arr = np.clip(arr, rating_min, rating_max)
    return (arr - rating_min).astype(int)


def _round_half_up(values):
    """Pembulatan ke bilangan bulat terdekat, 0,5 dibulatkan ke atas (4,5 -> 5).

    Dipakai untuk rata-rata per pengguna, yang sering bernilai x,5. np.rint memakai
    pembulatan ke genap (4,5 -> 4, 3,5 -> 4) sehingga arahnya tidak konsisten.
    """
    return np.floor(np.asarray(values, dtype=float) + 0.5)


def criteria_order(
    train_df: pd.DataFrame, criteria: list[str], overall_col: str, rule: str = "sparsity"
) -> tuple[list[str], dict[str, float]]:
    """Urutan imputasi kriteria beserta skor yang menentukannya.

    sparsity     : Sc terendah lebih dulu (Persamaan 3.3), sesuai proposal.
    corr_overall : korelasi Spearman tertinggi dengan overall rating lebih dulu.
                   Alternatif bila Sc semua kriteria nyaris sama akibat masking MCAR.
    """
    if rule == "sparsity":
        scores = {c: float(train_df[c].isna().mean()) for c in criteria}
        order = sorted(criteria, key=lambda c: (scores[c], criteria.index(c)))
    elif rule == "corr_overall":
        scores = {}
        for c in criteria:
            observed = train_df[c].notna()
            scores[c] = float(
                train_df.loc[observed, c].corr(train_df.loc[observed, overall_col], method="spearman")
            )
        order = sorted(criteria, key=lambda c: (-scores[c], criteria.index(c)))
    else:
        raise ValueError(f"order_rule tidak dikenal: {rule}")
    return order, scores


class NoImputer:
    """Tidak mengisi apa pun. RSVD nanti dilatih dari sel yang teramati saja."""

    name = "none"

    def __init__(self, criteria, overall_col, rating_min=1, rating_max=5):
        self.criteria = list(criteria)
        self.overall_col = overall_col

    def fit_transform(self, df: pd.DataFrame):
        return df.copy(), {}

    def transform(self, df: pd.DataFrame):
        return df.copy(), {}


class MeanImputer:
    """Isi sel kosong dengan rata-rata kriteria dari train set."""

    name = "mean"

    def __init__(self, criteria, overall_col, rating_min=1, rating_max=5, round_values=False):
        self.criteria = list(criteria)
        self.overall_col = overall_col
        self.round_values = round_values
        self.means_: dict[str, float] = {}

    def fit_transform(self, df: pd.DataFrame):
        self.means_ = {c: float(df[c].mean(skipna=True)) for c in self.criteria}
        return self.transform(df)

    def transform(self, df: pd.DataFrame):
        out = df.copy()
        info = {}
        for c in self.criteria:
            missing = out[c].isna().to_numpy()
            value = round(self.means_[c]) if self.round_values else self.means_[c]
            out.loc[missing, c] = value
            info[c] = {"rows": np.flatnonzero(missing), "confidence": None, "accepted": None}
        return out, info


class NaiveBayesImputer:
    """Naive Bayes non-rekuren: tiap kriteria diprediksi dari overall rating saja."""

    name = "nb"

    def __init__(self, criteria, overall_col, rating_min=1, rating_max=5, alpha=1.0):
        self.criteria = list(criteria)
        self.overall_col = overall_col
        self.rating_min, self.rating_max = rating_min, rating_max
        self.alpha = alpha
        self.models_: dict[str, CategoricalNB] = {}

    def _n_categories(self) -> int:
        return self.rating_max - self.rating_min + 1

    def fit_transform(self, df: pd.DataFrame):
        for c in self.criteria:
            observed = df[c].notna().to_numpy()
            if not observed.any():
                raise ValueError(f"Kriteria {c} tidak punya nilai teramati di train set.")
            x = _codes(df.loc[observed, [self.overall_col]], self.rating_min, self.rating_max)
            y = _codes(df.loc[observed, c], self.rating_min, self.rating_max)
            self.models_[c] = CategoricalNB(alpha=self.alpha, min_categories=self._n_categories()).fit(x, y)
        return self.transform(df)

    def transform(self, df: pd.DataFrame):
        out = df.copy()
        info = {}
        for c in self.criteria:
            missing = out[c].isna().to_numpy()
            if missing.any():
                model = self.models_[c]
                x = _codes(out.loc[missing, [self.overall_col]], self.rating_min, self.rating_max)
                proba = model.predict_proba(x)
                pred = model.classes_[proba.argmax(axis=1)] + self.rating_min
                out.loc[missing, c] = pred.astype(float)
                info[c] = {"rows": np.flatnonzero(missing), "confidence": proba.max(axis=1), "accepted": None}
            else:
                info[c] = {"rows": np.array([], dtype=int), "confidence": None, "accepted": None}
        return out, info


FALLBACKS = ("mean_rounded", "mode", "mean", "user_mean", "nb")


class RecurrentNaiveBayesImputer:
    """Recurrent Naive Bayes dengan confidence thresholding opsional (Algoritma 2).

    theta     : ambang max P(y|x). 0 = setiap prediksi diterima (RNB konvensional).
    fallback  : nilai pengganti bila max P(y|x) < theta.
                mean_rounded = rata-rata train dibulatkan, mode = nilai tersering,
                mean = rata-rata desimal (dibulatkan hanya saat dipakai sebagai fitur),
                user_mean = rata-rata kriteria itu milik pengguna yang sama, dari sel
                    teramati di train saja, dibulatkan 0,5 ke atas. Pengguna tanpa sel
                    teramati kriteria itu di train memakai mean_rounded global,
                nb = prediksi NB biasa (overall -> kriteria) yang dilatih dari train.
    recurrent : True = RNB (H bertambah satu kriteria tiap iterasi). False = NB biasa,
                fitur selalu overall saja; dipakai untuk metode `nb_ct`.
    user_col  : kolom ID pengguna, wajib untuk fallback user_mean.
    """

    def __init__(
        self,
        criteria,
        overall_col,
        rating_min=1,
        rating_max=5,
        theta: float = 0.0,
        alpha: float = 1.0,
        fallback: str = "mean_rounded",
        order_rule: str = "sparsity",
        recurrent: bool = True,
        user_col: str | None = None,
    ):
        if fallback not in FALLBACKS:
            raise ValueError(f"fallback tidak dikenal: {fallback}. Pilihan: {FALLBACKS}")
        if fallback == "user_mean" and user_col is None:
            raise ValueError("fallback user_mean butuh user_col.")
        if fallback == "nb" and not recurrent:
            raise ValueError("NB biasa + CT dengan cadangan NB biasa sama dengan NB biasa tanpa CT.")
        self.criteria = list(criteria)
        self.overall_col = overall_col
        self.rating_min, self.rating_max = rating_min, rating_max
        self.theta = float(theta)
        self.alpha = alpha
        self.fallback = fallback
        self.order_rule = order_rule
        self.recurrent = recurrent
        self.user_col = user_col
        self.name = ("rnb" if recurrent else "nb") + ("_ct" if self.theta > 0 else "")
        self.order_: list[str] = []
        self.order_scores_: dict[str, float] = {}
        self.models_: dict[str, CategoricalNB] = {}
        self.features_: dict[str, list[str]] = {}
        self.fallback_values_: dict[str, float] = {}        # skalar global per kriteria
        self.user_means_: dict[str, pd.Series] = {}         # fallback user_mean
        self.fallback_models_: dict[str, CategoricalNB] = {}  # fallback nb

    def _n_categories(self) -> int:
        return self.rating_max - self.rating_min + 1

    def _fallback_value(self, observed: pd.Series) -> float:
        """Nilai cadangan global satu kriteria. Untuk user_mean dan nb, ini cadangan terakhir."""
        if self.fallback == "mean":
            return float(observed.mean())
        if self.fallback == "mode":
            counts = observed.round().value_counts()
            return float(counts[counts == counts.max()].index.min())
        # mean_rounded, dan cadangan global untuk user_mean / nb
        return float(np.clip(np.rint(observed.mean()), self.rating_min, self.rating_max))

    def _fit_fallback(self, df: pd.DataFrame, c: str, observed: np.ndarray) -> None:
        """Pelajari nilai cadangan kriteria c dari sel teramati di train (sebelum c diisi)."""
        self.fallback_values_[c] = self._fallback_value(df.loc[observed, c])
        if self.fallback == "user_mean":
            means = df.loc[observed].groupby(self.user_col)[c].mean()
            self.user_means_[c] = pd.Series(
                np.clip(_round_half_up(means.to_numpy()), self.rating_min, self.rating_max), index=means.index
            )
        elif self.fallback == "nb":
            x = _codes(df.loc[observed, [self.overall_col]], self.rating_min, self.rating_max)
            y = _codes(df.loc[observed, c], self.rating_min, self.rating_max)
            self.fallback_models_[c] = CategoricalNB(alpha=self.alpha, min_categories=self._n_categories()).fit(x, y)

    def _fallback_for(self, df: pd.DataFrame, c: str, missing: np.ndarray):
        """Nilai cadangan untuk setiap sel kosong, dan penanda sel yang memakai cadangan global."""
        if self.fallback == "user_mean":
            # copy=True: dengan Copy-on-Write pandas, to_numpy() bisa mengembalikan array baca-saja.
            vals = df.loc[missing, self.user_col].map(self.user_means_[c]).to_numpy(dtype=float, copy=True)
            is_global = np.isnan(vals)
            vals[is_global] = self.fallback_values_[c]
            return vals, is_global
        if self.fallback == "nb":
            model = self.fallback_models_[c]
            x = _codes(df.loc[missing, [self.overall_col]], self.rating_min, self.rating_max)
            return (model.classes_[model.predict_proba(x).argmax(axis=1)] + self.rating_min).astype(float), None
        return np.full(int(missing.sum()), self.fallback_values_[c]), None

    def _fill(self, df: pd.DataFrame, c: str, position: int) -> dict:
        """Isi sel kosong kriteria c pada df (in place) memakai model yang sudah dilatih."""
        missing = df[c].isna().to_numpy()
        if not missing.any():
            return {"rows": np.array([], dtype=int), "confidence": np.array([]),
                    "accepted": np.array([], dtype=bool), "position": position}
        model = self.models_[c]
        x = _codes(df.loc[missing, self.features_[c]], self.rating_min, self.rating_max)
        proba = model.predict_proba(x)
        confidence = proba.max(axis=1)
        pred = (model.classes_[proba.argmax(axis=1)] + self.rating_min).astype(float)
        accepted = confidence >= self.theta
        fallback, is_global = self._fallback_for(df, c, missing)
        df.loc[missing, c] = np.where(accepted, pred, fallback)
        info = {"rows": np.flatnonzero(missing), "confidence": confidence,
                "accepted": accepted, "position": position}
        if is_global is not None:
            info["fallback_global"] = is_global
        return info

    def fit_transform(self, df: pd.DataFrame):
        out = df.copy()
        self.order_, self.order_scores_ = criteria_order(out, self.criteria, self.overall_col, self.order_rule)
        features = [self.overall_col]
        info = {}
        for position, c in enumerate(self.order_, start=1):
            observed = out[c].notna().to_numpy()
            if not observed.any():
                raise ValueError(f"Kriteria {c} tidak punya nilai teramati di train set.")
            # Fitur kriteria sebelumnya pada baris train sudah berisi hasil imputasi,
            # sesuai Algoritma 2 (H bertambah satu kriteria tiap iterasi).
            x = _codes(out.loc[observed, features], self.rating_min, self.rating_max)
            y = _codes(out.loc[observed, c], self.rating_min, self.rating_max)
            self.models_[c] = CategoricalNB(alpha=self.alpha, min_categories=self._n_categories()).fit(x, y)
            self.features_[c] = list(features)
            self._fit_fallback(out, c, observed)
            info[c] = self._fill(out, c, position)
            if self.recurrent:
                features.append(c)
        return out, info

    def transform(self, df: pd.DataFrame):
        if not self.models_:
            raise RuntimeError("Panggil fit_transform pada train set terlebih dulu.")
        out = df.copy()
        info = {}
        for position, c in enumerate(self.order_, start=1):
            info[c] = self._fill(out, c, position)
        return out, info


CT_METHODS = ("rnb_ct", "nb_ct")


def make_imputer(name: str, criteria, overall_col, rating_min, rating_max, rnb_cfg: dict, theta: float = 0.0,
                 user_col: str | None = None):
    """Buat imputer dari nama di configs/experiment.yaml.

    nb_ct = NB biasa (fitur overall saja) + confidence thresholding.
    user_col wajib bila rnb_cfg["fallback"] == "user_mean".
    """
    common = dict(criteria=criteria, overall_col=overall_col, rating_min=rating_min, rating_max=rating_max)
    if name == "none":
        return NoImputer(**common)
    if name == "mean":
        return MeanImputer(**common)
    if name == "nb":
        return NaiveBayesImputer(**common, alpha=rnb_cfg.get("alpha", 1.0))
    if name in ("rnb", "rnb_ct", "nb_ct"):
        return RecurrentNaiveBayesImputer(
            **common,
            theta=0.0 if name == "rnb" else theta,
            alpha=rnb_cfg.get("alpha", 1.0),
            fallback=rnb_cfg.get("fallback", "mean_rounded"),
            order_rule=rnb_cfg.get("order_rule", "sparsity"),
            recurrent=name != "nb_ct",
            user_col=user_col,
        )
    raise ValueError(f"Metode imputasi tidak dikenal: {name}")
