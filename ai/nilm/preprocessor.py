"""
preprocessor.py
===============
Підготовка фічей для навчання ML моделі NILM.

Pipeline:
1. Читає features_merged.parquet батчами (не в RAM повністю)
2. Фільтрує класи з < min_sessions подій → 'other'
3. Нормалізує числові фічі (StandardScaler)
4. House-based train/val/test split:
   - Різні доми = різні люди = чесна оцінка генералізації
   - Train: більшість домів, Val: 1 дім, Test: 1 дім
5. Зберігає готові .npz файли для train.py

House-based split логіка:
    REDD:   houses [1,2,3,4] → train,  house [5] → val,  house [6] → test
    UKDALE: houses [1,2,3]   → train,  house [4] → val,  house [5] → test
    Merged: комбінація вище
"""
from __future__ import annotations

import json
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
from sklearn.preprocessing import LabelEncoder, StandardScaler


# ---------------------------------------------------------------------------
# Утиліти
# ---------------------------------------------------------------------------

def _fmt_sec(seconds: float) -> str:
    s = int(seconds)
    h, rem = divmod(s, 3600)
    m, sec = divmod(rem, 60)
    if h:
        return f"{h}h {m}m {sec}s"
    if m:
        return f"{m}m {sec}s"
    return f"{sec}s"


def _log(msg: str) -> None:
    print(msg, flush=True)


# ---------------------------------------------------------------------------
# Числові фічі (порядок важливий — зберігається в metadata)
# ---------------------------------------------------------------------------

FEATURE_COLS = [
    # Базові фічі (13)
    "delta_power",
    "abs_delta_power",
    "mean_power_before",
    "std_power_before",
    "mean_power_after",
    "std_power_after",
    "mean_power_global",
    "power_before_5s",
    "power_after_5s",
    "edge_type",
    "time_of_day_h",
    "day_of_week",
    "is_weekend",
    # Нові фічі форми сигналу (4)
    "power_range_after",
    "std_ratio",
    "rise_time",
    "power_slope_after",
]

# House-based split: які доми йдуть у val і test
# Решта → train
SPLIT_CONFIG = {
    "redd":   {"val": [5],  "test": [6]},
    "ukdale": {"val": [4],  "test": [5]},
}


# ---------------------------------------------------------------------------
# Конфіг
# ---------------------------------------------------------------------------

@dataclass
class PreprocessorConfig:
    # Мінімум подій для окремого класу (інакше → other)
    min_sessions: int = 30

    # Розмір батчу при читанні parquet
    batch_size: int = 200_000

    # Куди зберігати результат
    output_dir: str = "data/features"

    # Seed для відтворюваності
    random_seed: int = 42

    # Undersampling класу 'other' у train split
    # 93% other → дисбаланс класів → модель відповідає "other" на все
    # Рішення: обмежуємо кількість other прикладів у train
    # None = не робити undersampling
    other_max_samples: int = 500_000


# ---------------------------------------------------------------------------
# Головний клас
# ---------------------------------------------------------------------------

class NilmPreprocessor:
    """
    Підготовка даних для NILM ML моделі.

    Використовує house-based split замість random split:
    - Random split: модель може запам'ятати патерн конкретного дому → overfit
    - House-based: val/test містять доми яких модель не бачила → чесна оцінка
    """

    def __init__(self, config: Optional[PreprocessorConfig] = None) -> None:
        self.config = config or PreprocessorConfig()
        self.out_dir = Path(self.config.output_dir)
        self.out_dir.mkdir(parents=True, exist_ok=True)

        self.scaler  = StandardScaler()
        self.encoder = LabelEncoder()

    # ------------------------------------------------------------------ #
    #  ПУБЛІЧНИЙ ІНТЕРФЕЙС                                                 #
    # ------------------------------------------------------------------ #

    def run(self, features_path: str) -> Dict[str, Path]:
        """
        Повний pipeline підготовки даних.
        Повертає шляхи до збережених .npz файлів.
        """
        total_start = time.time()
        src = Path(features_path)

        _log("=" * 60)
        _log("[START] NILM Preprocessor")
        _log(f"  Source  : {src}")
        _log(f"  Output  : {self.out_dir}")
        _log(f"  Min sessions: {self.config.min_sessions}")
        _log("=" * 60)

        # 1. Читаємо всі дані (features невеликі — вміщуються в RAM)
        _log("\n[1/5] Читаємо features ...")
        df = self._read_features(src)
        _log(f"  Прочитано: {len(df):,} подій, {df['label'].nunique()} класів")

        # 2. Фільтруємо рідкісні класи → other
        _log("\n[2/5] Фільтруємо рідкісні класи ...")
        df = self._filter_rare_classes(df)
        _log(f"  Після фільтрації: {df['label'].nunique()} класів")
        self._print_class_distribution(df)

        # 2.5 Undersampling 'other' — комбінований підхід до дисбалансу класів
        # Проблема: 93.9% подій = 'other' → модель досягає 93% accuracy
        #           просто відповідаючи "other" на все (без реального навчання)
        # Рішення: undersampling other до other_max_samples +
        #          class_weight='balanced' при навчанні моделі
        if self.config.other_max_samples is not None:
            other_count = (df["label"] == "other").sum()
            if other_count > self.config.other_max_samples:
                _log(f"\n[UNDERSAMPLE] 'other': {other_count:,} → "
                     f"{self.config.other_max_samples:,}")
                df = self._undersample_other(df)
                _log(f"  Після undersampling: {len(df):,} подій")
                self._print_class_distribution(df)

        # 3. Stratified split (70/15/15)
        _log("\n[3/5] Stratified split (train=70% / val=15% / test=15%) ...")
        splits = self._house_based_split(df)
        total = sum(len(s) for s in splits.values())
        for name, subset in splits.items():
            pct = len(subset) / total * 100
            cls_counts = subset["label"].value_counts()
            _log(f"  {name:6s}: {len(subset):>8,} подій ({pct:.0f}%)  "
                 f"класів={subset['label'].nunique()}")

        # 4. Fit scaler і encoder на train, transform всі split-и
        _log("\n[4/5] Нормалізація (fit на train) ...")
        X_splits, y_splits = self._normalize_and_encode(splits)

        # 5. Зберігаємо
        _log("\n[5/5] Зберігаємо ...")
        paths = self._save(X_splits, y_splits)

        _log(f"\n[DONE] {_fmt_sec(time.time() - total_start)}")
        _log("=" * 60)
        return paths

    # ------------------------------------------------------------------ #
    #  КРОКИ PIPELINE                                                      #
    # ------------------------------------------------------------------ #

    def _read_features(self, src: Path) -> pd.DataFrame:
        """Читає features parquet батчами і збирає в один DataFrame."""
        pf = pq.ParquetFile(src)
        chunks = []
        for batch in pf.iter_batches(batch_size=self.config.batch_size):
            chunks.append(batch.to_pandas())
        df = pd.concat(chunks, ignore_index=True)

        # Перевіряємо що всі потрібні колонки є
        missing = [c for c in FEATURE_COLS if c not in df.columns]
        if missing:
            raise ValueError(f"Відсутні колонки: {missing}")

        return df

    def _filter_rare_classes(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Класи з < min_sessions подій → 'other'.
        Також обмежуємо washing_machine щоб не домінував у train.
        """
        counts = df["label"].value_counts()
        rare   = counts[counts < self.config.min_sessions].index.tolist()

        df = df.copy()
        if rare:
            _log(f"  → 'other': {rare}")
            df.loc[df["label"].isin(rare), "label"] = "other"

        # Обмежуємо washing_machine: 244k → 50k
        # Стратифіковано по baseline щоб покрити обидва сценарії
        wm_max = 50_000
        wm_mask = df["label"] == "washing_machine"
        wm_count = wm_mask.sum()
        if wm_count > wm_max:
            wm_df   = df[wm_mask]
            wm_low  = wm_df[wm_df["mean_power_global"] < 500]
            wm_high = wm_df[wm_df["mean_power_global"] >= 500]
            n_low   = min(wm_max // 2, len(wm_low))
            n_high  = min(wm_max - n_low, len(wm_high))
            keep_idx = pd.concat([
                wm_low.sample(n=n_low, random_state=42),
                wm_high.sample(n=n_high, random_state=42),
            ]).index
            drop_idx = wm_df.index.difference(keep_idx)
            df = df.drop(index=drop_idx).reset_index(drop=True)
            _log(f"  washing_machine: {wm_count:,} → {n_low+n_high:,} "
                 f"(low={n_low:,} high={n_high:,})")

        return df

    def _house_based_split(
        self, df: pd.DataFrame
    ) -> Dict[str, pd.DataFrame]:
        """
        Stratified split по класах: train=70%, val=15%, test=15%.

        Чому відмовились від house-based split:
        UK-DALE house_1 містить 99% всіх подій для більшості класів
        (kettle, washing_machine, vacuum_cleaner тощо).
        При house-based split val/test не мають цих класів взагалі
        → модель неможливо оцінити чесно.

        Stratified split гарантує що кожен клас представлений
        у всіх трьох split-ах пропорційно.

        Для звіту: це обґрунтований вибір через нерівномірність
        розподілу приладів по домах у UK-DALE датасеті.
        """
        from sklearn.model_selection import train_test_split

        rng = np.random.default_rng(self.config.random_seed)

        # Stratified split: спочатку відділяємо test (15%)
        # потім з решти відділяємо val (15% від загального = ~17.6% від train+val)
        idx = np.arange(len(df))
        labels = df["label"].to_numpy()

        idx_trainval, idx_test = train_test_split(
            idx,
            test_size=0.15,
            stratify=labels,
            random_state=self.config.random_seed,
        )

        idx_train, idx_val = train_test_split(
            idx_trainval,
            test_size=0.176,  # 0.176 * 0.85 ≈ 0.15 від загального
            stratify=labels[idx_trainval],
            random_state=self.config.random_seed,
        )

        splits: Dict[str, pd.DataFrame] = {
            "train": df.iloc[idx_train].reset_index(drop=True),
            "val":   df.iloc[idx_val].reset_index(drop=True),
            "test":  df.iloc[idx_test].reset_index(drop=True),
        }

        return splits

    def _undersample_other(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Undersampling класу 'other' до other_max_samples.

        Стратегія: стратифікований undersample по рівню фонового споживання.
        Половина прикладів other береться з low baseline (<500W, сценарій генератора),
        половина з high baseline (>500W, сценарій міської мережі).
        Це дозволяє моделі навчитись розпізнавати прилади в обох сценаріях.
        """
        rng = np.random.default_rng(self.config.random_seed)

        other_mask = df["label"] == "other"
        other_df   = df[other_mask]
        rest_df    = df[~other_mask]

        target = self.config.other_max_samples

        if len(other_df) <= target:
            return df

        half = target // 2

        # Low baseline: генератор/eco-flow сценарій (<500W фону)
        low_mask  = other_df["mean_power_global"] < 500
        low_df    = other_df[low_mask]
        high_df   = other_df[~low_mask]

        _log(f"  other low baseline (<500W): {len(low_df):,}")
        _log(f"  other high baseline (>500W): {len(high_df):,}")

        # Беремо по половині з кожної групи (або менше якщо не вистачає)
        n_low  = min(half, len(low_df))
        n_high = min(target - n_low, len(high_df))
        # Якщо low не вистачає — доповнюємо з high
        if n_low < half:
            n_high = min(target - n_low, len(high_df))

        low_sampled  = low_df.sample(n=n_low,  random_state=self.config.random_seed)
        high_sampled = high_df.sample(n=n_high, random_state=self.config.random_seed)
        other_sampled = pd.concat([low_sampled, high_sampled], ignore_index=True)

        _log(f"  Взято low: {n_low:,}, high: {n_high:,} → разом: {len(other_sampled):,}")

        result = pd.concat([rest_df, other_sampled], ignore_index=True)
        result = result.sample(frac=1, random_state=self.config.random_seed).reset_index(drop=True)
        return result

    def _normalize_and_encode(
        self,
        splits: Dict[str, pd.DataFrame],
    ) -> Tuple[Dict[str, np.ndarray], Dict[str, np.ndarray]]:
        """
        Fit StandardScaler і LabelEncoder на train.
        Transform всі split-и.
        Зберігає scaler параметри для інференсу на ESP32/Python.
        """
        X_train_raw = splits["train"][FEATURE_COLS].to_numpy(np.float32)
        y_train_raw = splits["train"]["label"].to_numpy()

        # Scaler fit — тільки на train (правило ML: val/test не бачить scaler)
        self.scaler.fit(X_train_raw)

        # Encoder fit — на ВСІХ класах з повного датасету
        # Причина: деякі класи можуть бути тільки у val/test домах
        # (наприклад freezer тільки в house_5) — encoder має їх знати
        all_labels = np.concatenate([s["label"].to_numpy() for s in splits.values()])
        self.encoder.fit(all_labels)

        _log(f"  Класів після encode: {len(self.encoder.classes_)}")
        _log(f"  Класи: {list(self.encoder.classes_)}")

        # Зберігаємо параметри scaler для інференсу
        scaler_params = {
            "mean":  self.scaler.mean_.tolist(),
            "scale": self.scaler.scale_.tolist(),
            "feature_cols": FEATURE_COLS,
            "classes": list(self.encoder.classes_),
        }
        scaler_path = self.out_dir / "scaler_params.json"
        with open(scaler_path, "w") as f:
            json.dump(scaler_params, f, indent=2)
        _log(f"  Scaler params → {scaler_path}")

        # Transform
        X_splits: Dict[str, np.ndarray] = {}
        y_splits: Dict[str, np.ndarray] = {}

        for name, subset in splits.items():
            X = subset[FEATURE_COLS].to_numpy(np.float32)
            y = subset["label"].to_numpy()

            X_splits[name] = self.scaler.transform(X).astype(np.float32)
            y_splits[name] = self.encoder.transform(y).astype(np.int32)

        return X_splits, y_splits

    def _save(
        self,
        X_splits: Dict[str, np.ndarray],
        y_splits: Dict[str, np.ndarray],
    ) -> Dict[str, Path]:
        """Зберігає кожен split як .npz файл."""
        paths: Dict[str, Path] = {}

        for name in ["train", "val", "test"]:
            path = self.out_dir / f"{name}.npz"
            np.savez_compressed(
                path,
                X=X_splits[name],
                y=y_splits[name],
            )
            size_mb = path.stat().st_size / 1_048_576
            _log(f"  {name:6s} → {path}  "
                 f"X={X_splits[name].shape}  "
                 f"y={y_splits[name].shape}  "
                 f"[{size_mb:.1f} MB]")
            paths[name] = path

        return paths

    # ------------------------------------------------------------------ #
    #  УТИЛІТИ                                                             #
    # ------------------------------------------------------------------ #

    def _print_class_distribution(self, df: pd.DataFrame) -> None:
        counts = df["label"].value_counts()
        total  = len(df)
        _log(f"\n  {'Клас':<30} {'Подій':>8}  {'%':>6}")
        _log(f"  {'-'*46}")
        for label, cnt in counts.items():
            _log(f"  {label:<30} {cnt:>8,}  {cnt/total*100:>5.1f}%")
        _log("")