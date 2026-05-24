"""
feature_extractor.py
====================
Витягує NILM-фічі з merged parquet файлів для навчання ML моделі.

Підхід: event-based feature extraction
--------------------------------------
NILM класифікує прилади за характером ЗМІНИ споживання (edge),
а не за абсолютним значенням. Алгоритм:

1. Знаходимо edges у main_power (різкі зміни > threshold)
2. Для кожного edge будуємо вікно [pre_s секунд до, post_s секунд після]
3. З вікна витягуємо фічі: delta_p, mean/std до і після, форма сигналу
4. Визначаємо label: який прилад спричинив цей edge (або 'other')
5. Зберігаємо готовий features.parquet для train.py

Розмір вікна: 60с до edge + 120с після edge
- Достатньо для швидких приладів (kettle ~90с, microwave ~60с)
- І для довгих (washing_machine визначається по delta, не по циклу)

Структура output:
    data/features/
        redd_features.parquet
        ukdale_features.parquet
        features_merged.parquet    ← основний файл для ML
"""
from __future__ import annotations

import gc
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq


# ---------------------------------------------------------------------------
# Константи — класи приладів
# ---------------------------------------------------------------------------

# Прилади які навчаємо як окремі класи
# Ключ = назва колонки в parquet, значення = canonical label
DEVICE_LABEL_MAP: Dict[str, str] = {
    # Цільові — є в обох датасетах
    "kettle":           "kettle",
    "fridge":           "fridge",
    "microwave":        "microwave",
    "washing_machine":  "washing_machine",
    "dishwasher":       "dishwasher",
    "dish_washer":      "dishwasher",   # REDD використовує dish_washer
    "washer_dryer":     "washer_dryer",
    "toaster":          "toaster",
    # Додаткові — тільки ukdale, але впізнаваний signature
    "electric_heater":  "electric_heater",
    "hair_dryer":       "hair_dryer",
    "hairdryer":        "hair_dryer",
    "iron":             "iron",
    "steam_iron":       "iron",
    "hoover":           "vacuum_cleaner",
    "vacuum_cleaner":   "vacuum_cleaner",
    "electric_hob":     "electric_hob",
    "electric_stove":   "electric_stove",
    "oven":             "oven",
    "coffee_machine":   "coffee_machine",
    "tv":               "tv",
    "primary_tv":       "tv",
    "laptop":           "laptop",
    "laptop2":          "laptop",
    "freezer":          "freezer",
    "fridge_freezer":   "fridge_freezer",
    "microwave":        "microwave",
}

# Колонки які НЕ є приладами — виключаємо повністю
EXCLUDE_COLS = frozenset({
    "aggregate",                          # дублює main у house_3/4
    "washing_machine_microwave_breadmaker",
    "tv_dvd_digibox_lamp",
    "kettle_radio",
    "kitchen_phone&stereo",
    "data_logger_pc",
    "boiler",
    "solar_thermal_pump",
    "lighting_circuit",
    "baby_monitor_tx",
    "soldering_iron",
})

# Мета-колонки (не прилади)
META_COLS = frozenset({
    "timestamp", "house_id", "dataset", "sample_index",
    "main_power", "aggregate_devices", "num_active_devices",
    "devices_active_list",
})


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


def _fmt_bytes(path: Path) -> str:
    if not path.exists():
        return "--"
    b = path.stat().st_size
    if b >= 1_073_741_824:
        return f"{b / 1_073_741_824:.2f} GB"
    return f"{b / 1_048_576:.1f} MB"


def _log(msg: str) -> None:
    print(msg, flush=True)


# ---------------------------------------------------------------------------
# Конфіг
# ---------------------------------------------------------------------------

@dataclass
class FeatureExtractorConfig:
    # Вікно навколо edge
    pre_window_s: int  = 60    # секунд ДО edge
    post_window_s: int = 120   # секунд ПІСЛЯ edge

    # Мінімальний стрибок потужності щоб вважати це edge-ом
    edge_threshold_w: float = 30.0

    # Мінімальна потужність приладу щоб вважати його активним
    active_threshold_w: float = 10.0

    # Розмір батчу при читанні parquet (рядків)
    batch_size: int = 500_000

    # Мінімум сесій приладу щоб включити його як окремий клас
    # (якщо менше — іде в 'other')
    min_sessions: int = 30

    # Куди зберігати фічі
    output_dir: str = "data/features"


# ---------------------------------------------------------------------------
# Головний клас
# ---------------------------------------------------------------------------

class NilmFeatureExtractor:
    """
    Витягує event-based фічі з merged parquet для NILM ML моделі.

    Алгоритм для кожного батчу:
    1. Знаходимо edges у main_power (rolling diff > edge_threshold_w)
    2. Для кожного edge визначаємо label з device колонок
    3. Будуємо вектор фічей з вікна навколо edge
    4. Записуємо в parquet
    """

    def __init__(self, config: Optional[FeatureExtractorConfig] = None) -> None:
        self.config = config or FeatureExtractorConfig()
        self.out_dir = Path(self.config.output_dir)
        self.out_dir.mkdir(parents=True, exist_ok=True)

    # ------------------------------------------------------------------ #
    #  ПУБЛІЧНИЙ ІНТЕРФЕЙС                                                 #
    # ------------------------------------------------------------------ #

    def extract_all(
        self,
        processed_dir: str,
        datasets: Tuple[str, ...] = ("redd", "ukdale"),
    ) -> Dict[str, Path]:
        """
        Витягує фічі з кожного датасету і зливає в merged.
        Повертає шляхи до збережених файлів.
        """
        total_start = time.time()
        results: Dict[str, Path] = {}

        _log("=" * 60)
        _log("[START] NILM Feature Extraction")
        _log(f"  Edge threshold  : {self.config.edge_threshold_w}W")
        _log(f"  Window          : -{self.config.pre_window_s}с / +{self.config.post_window_s}с")
        _log(f"  Min sessions    : {self.config.min_sessions}")
        _log(f"  Output dir      : {self.out_dir}")
        _log("=" * 60)

        processed = Path(processed_dir)

        for dataset in datasets:
            src = processed / f"{dataset}_merged_wide.parquet"
            if not src.exists():
                _log(f"\n[WARN] {src} не знайдено, пропускаємо")
                continue

            dst = self.out_dir / f"{dataset}_features.parquet"
            _log(f"\n[{dataset.upper()}] {src.name}  [{_fmt_bytes(src)}]")
            t0 = time.time()

            n_events = self._extract_dataset(src, dst, dataset)

            _log(f"[{dataset.upper()}] OK  {n_events:,} подій  "
                 f"[{_fmt_bytes(dst)}]  {_fmt_sec(time.time() - t0)}")
            results[dataset] = dst
            gc.collect()

        # Merge всіх датасетів
        merged_dst = self.out_dir / "features_merged.parquet"
        _log(f"\n[MERGE] Зливаємо {len(results)} датасетів ...")
        self._merge_feature_files(list(results.values()), merged_dst)
        _log(f"[MERGE] OK  [{_fmt_bytes(merged_dst)}]  -> {merged_dst}")
        results["merged"] = merged_dst

        _log(f"\n[DONE] Загальний час: {_fmt_sec(time.time() - total_start)}")
        _log("=" * 60)
        return results

    # ------------------------------------------------------------------ #
    #  EXTRACTION ДЛЯ ОДНОГО ДАТАСЕТУ                                      #
    # ------------------------------------------------------------------ #

    def _extract_dataset(
        self, src: Path, dst: Path, dataset_name: str
    ) -> int:
        """
        Читає parquet батчами, знаходить edges, витягує фічі.
        Повертає кількість знайдених подій.
        """
        pf = pq.ParquetFile(src)

        # Визначаємо які device колонки є у цьому файлі
        schema_names = [f.name for f in pf.schema_arrow]
        device_cols = self._get_device_cols(schema_names)
        read_cols = ["timestamp", "house_id", "main_power"] + device_cols

        _log(f"  Колонок приладів: {len(device_cols)}")
        _log(f"  Row groups: {pf.metadata.num_row_groups}  "
             f"Рядків: {pf.metadata.num_rows:,}")

        writer: Optional[pq.ParquetWriter] = None
        total_events = 0
        prev_tail: Optional[pd.DataFrame] = None  # хвіст попереднього батчу для стику
        batch_idx = 0
        n_batches = pf.metadata.num_row_groups

        for batch in pf.iter_batches(
            batch_size=self.config.batch_size,
            columns=read_cols,
        ):
            batch_idx += 1
            if batch_idx % 20 == 0:
                _log(f"  ... батч {batch_idx}/{n_batches}  "
                     f"подій: {total_events:,}")

            df = batch.to_pandas()

            # Додаємо хвіст попереднього батчу для вікон на стику
            if prev_tail is not None:
                df = pd.concat([prev_tail, df], ignore_index=True)

            # Зберігаємо хвіст для наступного батчу
            tail_rows = self.config.pre_window_s + self.config.post_window_s
            prev_tail = df.tail(tail_rows).copy()

            # Знаходимо edges і витягуємо фічі
            events_df = self._extract_events(df, device_cols, dataset_name)

            if events_df is not None and len(events_df) > 0:
                table = pa.Table.from_pandas(events_df, preserve_index=False)
                if writer is None:
                    writer = pq.ParquetWriter(dst, table.schema, compression="snappy")
                writer.write_table(table)
                total_events += len(events_df)
                del table

            del df, events_df
            gc.collect()

        if writer:
            writer.close()

        return total_events

    # ------------------------------------------------------------------ #
    #  EDGE DETECTION + FEATURE BUILDING (повністю векторизовано)          #
    # ------------------------------------------------------------------ #

    def _extract_events(
        self,
        df: pd.DataFrame,
        device_cols: List[str],
        dataset_name: str,
    ) -> Optional[pd.DataFrame]:
        """
        Векторизована версія без Python циклів по edges.

        Замість:  for idx in edge_idxs: build_feature(idx)
        Тепер:    будуємо 2D матриці вікон одразу для всіх edges через numpy stride tricks
        Прискорення: ~20-50x для великих батчів.
        """
        n = len(df)
        pre  = self.config.pre_window_s
        post = self.config.post_window_s

        if n < pre + post + 2:
            return None

        power = df["main_power"].to_numpy(dtype=np.float32)

        # -- Edge detection (векторизовано) --
        # Rolling mean 3 точки через numpy (без pandas overhead)
        p = power
        smooth = (np.concatenate([[p[0]], p[:-1]]) +
                  p +
                  np.concatenate([p[1:], [p[-1]]])) / 3.0
        diff = np.empty_like(smooth)
        diff[0] = 0.0
        diff[1:] = smooth[1:] - smooth[:-1]

        edge_idxs = np.where(np.abs(diff) > self.config.edge_threshold_w)[0]
        edge_idxs = edge_idxs[(edge_idxs >= pre) & (edge_idxs < n - post)]

        if len(edge_idxs) == 0:
            return None

        E = len(edge_idxs)  # кількість edges

        # -- Векторні вікна для main_power --
        # before_mat: (E, pre)  — вікно до кожного edge
        # after_mat:  (E, post) — вікно після кожного edge
        idx_before = edge_idxs[:, None] - pre  + np.arange(pre)[None, :]   # (E, pre)
        idx_after  = edge_idxs[:, None]        + np.arange(post)[None, :]  # (E, post)

        before_mat = power[idx_before]   # (E, pre)
        after_mat  = power[idx_after]    # (E, post)

        # -- Скалярні фічі (всі векторні операції) --
        mean_before = before_mat.mean(axis=1)          # (E,)
        std_before  = before_mat.std(axis=1) + 1e-6
        mean_after  = after_mat.mean(axis=1)
        std_after   = after_mat.std(axis=1)  + 1e-6

        loc = min(5, pre, post)
        power_before_5s = before_mat[:, -loc:].mean(axis=1)
        power_after_5s  = after_mat[:,  :loc ].mean(axis=1)

        delta      = power_after_5s - power_before_5s  # (E,) signed
        abs_delta  = np.abs(delta)

        # Фільтруємо мікро-шум
        valid = abs_delta >= self.config.edge_threshold_w
        if not valid.any():
            return None

        edge_idxs      = edge_idxs[valid]
        delta          = delta[valid]
        abs_delta      = abs_delta[valid]
        mean_before    = mean_before[valid]
        std_before     = std_before[valid]
        mean_after     = mean_after[valid]
        std_after      = std_after[valid]
        power_before_5s = power_before_5s[valid]
        power_after_5s  = power_after_5s[valid]
        before_mat     = before_mat[valid]
        after_mat      = after_mat[valid]

        mean_global = np.concatenate([before_mat, after_mat], axis=1).mean(axis=1)
        edge_type   = np.where(delta > 0, np.int8(1), np.int8(-1))

        # -- Нові фічі для розрізнення схожих приладів --

        # 1. power_range_after: max-min у вікні після edge
        # Чайник: рівний сигнал (малий range), пральна машина: коливання (великий range)
        power_range_after = (after_mat.max(axis=1) - after_mat.min(axis=1)).astype(np.float32)

        # 2. std_ratio: std_after / std_before
        # Стабільний прилад (чайник): std_after ≈ std_before → ratio ≈ 1
        # Нестабільний (пральна): std_after >> std_before → ratio >> 1
        # std_ratio: використовуємо log для уникнення outliers
        # Звичайний std_ratio має scale=3.7M через outliers → марна фіча
        # log_std_ratio: log(std_after/std_before) стабільніший
        raw_std_ratio = (after_mat.std(axis=1) + 1e-6) / (before_mat.std(axis=1) + 1e-6)
        std_ratio = np.log1p(np.clip(raw_std_ratio, 0, 1000)).astype(np.float32)

        # 3. rise_time: скільки секунд від edge до піку потужності
        # Чайник, тостер: різкий стрибок → rise_time малий (1-3с)
        # Пральна машина: плавний набір → rise_time більший (5-15с)
        loc20 = min(20, post)
        after_20s = after_mat[:, :loc20]  # перші 20с після edge
        peak_idx  = after_20s.argmax(axis=1).astype(np.float32)  # індекс піку
        rise_time = peak_idx.astype(np.float32)

        # 4. power_slope_after: нахил потужності після edge (лінійна регресія)
        # Від'ємний slope: прилад вимикається після пуску (мікрохвильовка)
        # Позитивний slope: прилад розганяється (холодильник після компресора)
        # Нульовий slope: стабільна робота (чайник кипить рівно)
        t_axis = np.arange(post, dtype=np.float32)
        # Векторизована лінійна регресія для всіх edges одночасно
        t_mean = t_axis.mean()
        t_var  = ((t_axis - t_mean) ** 2).sum()
        after_centered = after_mat - after_mat.mean(axis=1, keepdims=True)
        t_centered = t_axis - t_mean
        slope = (after_centered * t_centered).sum(axis=1) / (t_var + 1e-6)
        power_slope_after = slope.astype(np.float32)

        # -- Часові фічі (векторно) --
        ts_arr = pd.to_datetime(df["timestamp"].iloc[edge_idxs].values)
        hours  = ts_arr.hour.astype(np.int8)
        dows   = ts_arr.dayofweek.astype(np.int8)
        is_wknd = (dows >= 5).astype(np.int8)

        house_ids = df["house_id"].to_numpy(np.int8)[edge_idxs]

        # -- Label assignment (векторизовано) --
        labels = self._assign_labels_vectorized(
            df, edge_idxs, device_cols, delta
        )

        E2 = len(edge_idxs)
        result = pd.DataFrame({
            # Базові фічі
            "delta_power":        delta.astype(np.float32),
            "abs_delta_power":    abs_delta.astype(np.float32),
            "mean_power_before":  mean_before.astype(np.float32),
            "std_power_before":   std_before.astype(np.float32),
            "mean_power_after":   mean_after.astype(np.float32),
            "std_power_after":    std_after.astype(np.float32),
            "mean_power_global":  mean_global.astype(np.float32),
            "power_before_5s":    power_before_5s.astype(np.float32),
            "power_after_5s":     power_after_5s.astype(np.float32),
            "edge_type":          edge_type,
            "time_of_day_h":      hours,
            "day_of_week":        dows,
            "is_weekend":         is_wknd,
            # Нові фічі форми сигналу
            "power_range_after":  power_range_after,
            "std_ratio":          std_ratio,
            "rise_time":          rise_time,
            "power_slope_after":  power_slope_after,
            # Метадані
            "house_id":           house_ids,
            "dataset":            [dataset_name] * E2,
            "label":              labels,
        })
        return result

    def _assign_labels_vectorized(
        self,
        df: pd.DataFrame,
        edge_idxs: np.ndarray,
        device_cols: List[str],
        delta: np.ndarray,
    ) -> List[str]:
        """
        Векторизований label assignment.

        Замість циклу по колонках для кожного edge:
        - Будуємо матрицю device_deltas (E, D) одразу для всіх edges і приладів
        - Знаходимо argmax по колонках через numpy
        - O(E*D) numpy операції замість O(E*D) Python операцій
        """
        half = 10  # секунд навколо edge для визначення приладу
        E = len(edge_idxs)
        D = len(device_cols)

        if D == 0 or E == 0:
            return ["other"] * E

        # Будуємо матрицю (E, D) змін потужності приладів
        # Читаємо всі device колонки як numpy масив одразу
        dev_array = df[device_cols].to_numpy(dtype=np.float32)  # (N, D)

        # before: середнє за half секунд до edge
        # after:  середнє за half секунд після edge
        idx_b_start = np.maximum(0, edge_idxs - half)
        idx_b_end   = edge_idxs
        idx_a_start = edge_idxs
        idx_a_end   = np.minimum(len(df), edge_idxs + half)

        # (E, D) матриці через list comprehension numpy slices
        # Це все ще O(E) Python але E набагато менше N
        before_means = np.stack([
            dev_array[idx_b_start[i]:idx_b_end[i]].mean(axis=0)
            if idx_b_end[i] > idx_b_start[i]
            else np.zeros(D, dtype=np.float32)
            for i in range(E)
        ])  # (E, D)

        after_means = np.stack([
            dev_array[idx_a_start[i]:idx_a_end[i]].mean(axis=0)
            if idx_a_end[i] > idx_a_start[i]
            else np.zeros(D, dtype=np.float32)
            for i in range(E)
        ])  # (E, D)

        dev_deltas = after_means - before_means  # (E, D)

        # Маска: прилад має змінитись в тому ж напрямку що й main delta
        same_dir = (dev_deltas > 0) == (delta[:, None] > 0)  # (E, D) bool
        abs_dev_deltas = np.abs(dev_deltas)

        # Мінімум активності
        active = abs_dev_deltas > self.config.active_threshold_w

        # Фінальна маска: той самий напрямок І активний
        valid_mask = same_dir & active  # (E, D)

        # Для кожного edge: argmax по valid abs_deltas
        masked = np.where(valid_mask, abs_dev_deltas, 0.0)  # (E, D)
        best_col_idx = masked.argmax(axis=1)   # (E,) — індекс кращого приладу
        best_delta   = masked[np.arange(E), best_col_idx]  # (E,)

        # Перевірка порогу 30% від загального delta
        explains_enough = best_delta >= np.abs(delta) * 0.30

        # Збираємо labels
        dev_names = np.array(device_cols)
        labels: List[str] = []
        for i in range(E):
            if best_delta[i] > 0 and explains_enough[i]:
                raw = dev_names[best_col_idx[i]]
                labels.append(DEVICE_LABEL_MAP.get(raw, "other"))
            else:
                labels.append("other")

        return labels

    # ------------------------------------------------------------------ #
    #  ДОПОМІЖНІ МЕТОДИ                                                    #
    # ------------------------------------------------------------------ #

    def _get_device_cols(self, schema_names: List[str]) -> List[str]:
        """Повертає список колонок-приладів з схеми parquet."""
        result = []
        for name in schema_names:
            if name in META_COLS:
                continue
            if name.startswith("is_"):
                continue
            if name in EXCLUDE_COLS:
                continue
            result.append(name)
        return result

    @staticmethod
    def _merge_feature_files(src_files: List[Path], dst: Path) -> None:
        """Зливає feature parquet файли (однакова схема — простий concat)."""
        writer: Optional[pq.ParquetWriter] = None
        total_rows = 0

        for src in src_files:
            if not src.exists():
                _log(f"  [WARN] merge: {src} не існує")
                continue
            pf = pq.ParquetFile(src)
            for batch in pf.iter_batches():
                table = pa.Table.from_batches([batch])
                if writer is None:
                    writer = pq.ParquetWriter(dst, table.schema, compression="snappy")
                writer.write_table(table)
                total_rows += len(table)
                del table

        if writer:
            writer.close()
        _log(f"  Записано {total_rows:,} подій -> {dst}")