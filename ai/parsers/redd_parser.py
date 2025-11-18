from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, List, Dict, Tuple

import numpy as np
import pandas as pd


@dataclass
class ReddNilmParserConfig:
    """
    Конфіг для REDD NILM-парсера.

    sample_rate_hz:
        Частота дискретизації даних у CSV (рядків на секунду).
        У твоєму наборі, скоріш за все, 1 Hz (1 рядок = 1 секунда).
    active_threshold_w:
        Потужність, вище якої прилад вважається "активним".
    """
    sample_rate_hz: float = 1.0
    active_threshold_w: float = 10.0
    houses: Tuple[int, ...] = (1, 2, 6)


class ReddNilmParser:
    """
    Advanced NILM parser for pre-processed REDD-like CSVs.

    Очікуваний формат файлів:
        redd_house_{house_id}_{part_id}.csv

    Формат CSV:
        ,dish washer,electric space heater,...,main
        0,0.0,0.0,...,103.79
        1,0.0,0.0,..., 99.63
        ...

    Функціонал:
    - читає всі частини будинку (house_X_0, house_X_1, ...)
    - перевіряє однаковість колонок
    - конкатенує в один DataFrame
    - генерує synthetic timestamp
    - додає інженерні фічі NILM:
        * aggregate_devices
        * num_active_devices
        * is_<device>_active
        * devices_active_list
    - зберігає:
        * wide parquet per house
        * long-form parquet per house
        * merged parquet по всіх будинках
    """

    FILE_PATTERN = re.compile(r"redd_house(\d+)_(\d+)\.csv")

    def __init__(self, raw_path: str, processed_path: str, config: ReddNilmParserConfig | None = None):
        self.raw_path = Path(raw_path)
        self.processed_path = Path(processed_path)
        self.config = config or ReddNilmParserConfig()

        self.processed_path.mkdir(parents=True, exist_ok=True)

    # ------------------------
    # Публічні методи
    # ------------------------

    def parse_all_houses(self) -> Dict[int, Dict[str, Path]]:
        """
        Парсить усі будинки, вказані в config.houses.

        Повертає:
            dict[house_id] = {
                "wide": Path(...),
                "long": Path(...),
            }
        """
        results: Dict[int, Dict[str, Path]] = {}
        wide_dfs: List[pd.DataFrame] = []
        long_dfs: List[pd.DataFrame] = []

        for house_id in self.config.houses:
            wide_df, long_df, paths = self._parse_single_house(house_id)
            results[house_id] = paths

            wide_dfs.append(wide_df)
            long_dfs.append(long_df)

        # Обʼєднаний wide
        merged_wide = pd.concat(wide_dfs, ignore_index=True)
        merged_wide_file = self.processed_path / "redd_merged_wide.parquet"
        merged_wide.to_parquet(merged_wide_file)

        # Обʼєднаний long
        merged_long = pd.concat(long_dfs, ignore_index=True)
        merged_long_file = self.processed_path / "redd_merged_long.parquet"
        merged_long.to_parquet(merged_long_file)

        print(f"[OK] Saved merged WIDE dataset → {merged_wide_file}")
        print(f"[OK] Saved merged LONG dataset → {merged_long_file}")

        return results

    # ------------------------
    # Внутрішні методи
    # ------------------------

    def _parse_single_house(self, house_id: int) -> Tuple[pd.DataFrame, pd.DataFrame, Dict[str, Path]]:
        """
        Парсить один будинок, повертає:
            wide_df, long_df, paths
        """
        part_files = self._find_house_part_files(house_id)

        if not part_files:
            raise FileNotFoundError(f"No files found for house {house_id} in {self.raw_path}")

        print(f"[INFO] House {house_id}: found {len(part_files)} part files")

        # Читаємо та обʼєднуємо
        dfs = [self._load_part_file(path) for _, path in part_files]

        # Перевірка колонок
        self._validate_columns_consistency(dfs, house_id)

        concatenated = pd.concat(dfs, ignore_index=True)

        # Інженерні фічі NILM
        wide_df = self._build_wide_features(concatenated, house_id)

        # Long format для ML
        long_df = self._build_long_format(wide_df)

        # Збереження
        wide_file = self.processed_path / f"redd_house_{house_id}_wide.parquet"
        long_file = self.processed_path / f"redd_house_{house_id}_long.parquet"

        wide_df.to_parquet(wide_file)
        long_df.to_parquet(long_file)

        print(f"[OK] Saved WIDE house {house_id} → {wide_file}")
        print(f"[OK] Saved LONG house {house_id} → {long_file}")

        return wide_df, long_df, {"wide": wide_file, "long": long_file}

    def _find_house_part_files(self, house_id: int) -> List[Tuple[int, Path]]:
        """
        Знаходить усі файли виду redd_house_{house_id}_{part}.csv,
        повертає відсортований список (part_id, path).
        """
        files: List[Tuple[int, Path]] = []

        for path in self.raw_path.glob(f"redd_house{house_id}_*.csv"):
            match = self.FILE_PATTERN.match(path.name)
            if not match:
                continue
            h_id_str, part_str = match.groups()
            h_id = int(h_id_str)
            if h_id != house_id:
                continue
            part_id = int(part_str)
            files.append((part_id, path))

        # Сортуємо за part_id
        files.sort(key=lambda x: x[0])
        return files

    def _load_part_file(self, path: Path) -> pd.DataFrame:
        """
        Читає один CSV-файл. Очікуваний формат:
            ,dish washer,electric space heater,...,main
            0,0.0,0.0,...,103.79
            ...
        Перший стовпець → index (sample index).
        """
        df = pd.read_csv(path, index_col=0)
        # Переконаємось, що всі колонки числові
        df = df.astype(float)
        return df

    def _validate_columns_consistency(self, dfs: Iterable[pd.DataFrame], house_id: int) -> None:
        """
        Перевірка, що всі частини будинку мають однаковий порядок колонок.
        Якщо ні — кидаємо ValueError (краще дізнатись про це рано).
        """
        columns_list = [tuple(df.columns) for df in dfs]
        first = columns_list[0]
        for i, cols in enumerate(columns_list[1:], start=1):
            if cols != first:
                raise ValueError(
                    f"Column mismatch in house {house_id} between part 0 and part {i}: "
                    f"{first} vs {cols}"
                )

    def _build_wide_features(self, df: pd.DataFrame, house_id: int) -> pd.DataFrame:
        """
        Будує wide-формат з додатковими NILM-фічами.

        Додає:
            - house_id
            - sample_index
            - timestamp (synthetic)
            - aggregate_devices (сума всіх приладів, крім main)
            - num_active_devices
            - is_<device>_active
            - devices_active_list
        """
        df = df.copy()

        # Початковий index → sample_index
        df["sample_index"] = np.arange(len(df))

        # Ідентифікатор будинку
        df["house_id"] = house_id

        # Генеруємо синтетичний timestamp
        # Припускаємо, що кожен рядок = 1 / sample_rate_hz секунди
        sample_period_s = 1.0 / self.config.sample_rate_hz
        start_time = pd.Timestamp("2000-01-01 00:00:00")  # умовна дата
        df["timestamp"] = start_time + pd.to_timedelta(df["sample_index"] * sample_period_s, unit="s")

        # Визначаємо, які колонки відповідають приладам
        device_cols = [c for c in df.columns if c not in ("main", "sample_index", "house_id", "timestamp")]

        # Сума потужності приладів (очікувано близька до main)
        df["aggregate_devices"] = df[device_cols].sum(axis=1)

        # Бінарні фічі: активний / неактивний прилад
        active_mask = df[device_cols] > self.config.active_threshold_w
        num_active = active_mask.sum(axis=1)
        df["num_active_devices"] = num_active

        # Створюємо колонки is_<device>_active
        for dev in device_cols:
            col_name = f"is_{dev.replace(' ', '_').lower()}_active"
            df[col_name] = active_mask[dev].astype(int)

        # Список активних приладів у вигляді строки
        def active_devices_str(row) -> str:
            active = [dev for dev in device_cols if row[f"is_{dev.replace(' ', '_').lower()}_active"] == 1]
            return ";".join(active)

        df["devices_active_list"] = df.apply(active_devices_str, axis=1)

        # Сортуємо по timestamp (на всяк випадок)
        df = df.sort_values(["house_id", "timestamp"]).reset_index(drop=True)

        return df

    def _build_long_format(self, wide_df: pd.DataFrame) -> pd.DataFrame:
        """
        Створює long-form DataFrame для ML:

        Кожен рядок:
            house_id
            timestamp
            device
            power
            is_active
            main_power
            aggregate_devices

        Зручно для тренування моделей типу:
            - класифікація активності приладу
            - регресія потужності
        """
        device_cols = self._infer_device_cols(wide_df)

        records = []

        for dev in device_cols:
            power_series = wide_df[dev].values
            is_active_col = f"is_{dev.replace(' ', '_').lower()}_active"
            is_active_series = wide_df[is_active_col].values

            for i in range(len(wide_df)):
                records.append({
                    "house_id": int(wide_df.at[i, "house_id"]),
                    "timestamp": wide_df.at[i, "timestamp"],
                    "device": dev,
                    "power": float(power_series[i]),
                    "is_active": int(is_active_series[i]),
                    "main_power": float(wide_df.at[i, "main"]),
                    "aggregate_devices": float(wide_df.at[i, "aggregate_devices"]),
                })

        long_df = pd.DataFrame.from_records(records)
        long_df = long_df.sort_values(["house_id", "timestamp", "device"]).reset_index(drop=True)
        return long_df

    @staticmethod
    def _infer_device_cols(wide_df: pd.DataFrame) -> List[str]:
        """
        Визначає, які колонки є реальними приладами (без службових).
        """
        exclude = {
            "main",
            "sample_index",
            "house_id",
            "timestamp",
            "aggregate_devices",
            "num_active_devices",
            "devices_active_list",
        }
        exclude |= {c for c in wide_df.columns if c.startswith("is_")}

        return [c for c in wide_df.columns if c not in exclude]
