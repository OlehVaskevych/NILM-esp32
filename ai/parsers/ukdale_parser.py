from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import List, Tuple, Dict

import numpy as np
import pandas as pd


@dataclass
class UkDaleParserConfig:
    sample_rate_hz: float = 1.0          # 1 рядок = 1 секунда
    active_threshold_w: float = 10.0     # поріг "прилад увімкнений"
    houses: Tuple[int, ...] = (1, 2, 3, 4, 5)


class UkDaleParser:
    """
    Парсер UK-DALE (low-frequency .dat) у формат wide/long, сумісний з REDD-пайплайном.
    """

    def __init__(self, raw_root: str, processed_root: str, config: UkDaleParserConfig | None = None):
        self.raw_root = Path(raw_root)
        self.processed_root = Path(processed_root)
        self.config = config or UkDaleParserConfig()

        self.processed_root.mkdir(parents=True, exist_ok=True)

    # ------------ ПУБЛІЧНИЙ ІНТЕРФЕЙС ------------

    def parse_all_houses(self) -> Dict[int, Dict[str, Path]]:
        results: Dict[int, Dict[str, Path]] = {}
        wide_all: List[pd.DataFrame] = []
        long_all: List[pd.DataFrame] = []

        for house_id in self.config.houses:
            house_path = self.raw_root / f"house_{house_id}"
            if not house_path.exists():
                print(f"[WARN] house_{house_id} not found, skipping")
                continue

            wide_df, long_df, paths = self._parse_single_house(house_id, house_path)
            results[house_id] = paths
            wide_all.append(wide_df)
            long_all.append(long_df)

        if wide_all:
            merged_wide = pd.concat(wide_all, ignore_index=True)
            merged_wide_file = self.processed_root / "ukdale_merged_wide.parquet"
            merged_wide.to_parquet(merged_wide_file)
            print(f"[OK] Saved UK-DALE merged WIDE → {merged_wide_file}")

        if long_all:
            merged_long = pd.concat(long_all, ignore_index=True)
            merged_long_file = self.processed_root / "ukdale_merged_long.parquet"
            merged_long.to_parquet(merged_long_file)
            print(f"[OK] Saved UK-DALE merged LONG → {merged_long_file}")

        return results

    # ------------ ВНУТРІШНІ МЕТОДИ ------------

    def _parse_single_house(self, house_id: int, house_path: Path) -> Tuple[pd.DataFrame, pd.DataFrame, Dict[str, Path]]:
        print(f"[INFO] Parsing UK-DALE house_{house_id} at {house_path}")

        labels = self._load_labels(house_path / "labels.dat")
        mains = self._load_dat_file(house_path / "mains.dat", col_name="main")

        # Завантажуємо всі channel_X.dat, ігноруючи *_button_press.dat
        device_dfs: Dict[str, pd.DataFrame] = {}
        for ch_id, dev_name in labels.items():
            ch_file = house_path / f"channel_{ch_id}.dat"
            if not ch_file.exists():
                # деякі канали можуть бути відсутні
                continue
            df_dev = self._load_dat_file(ch_file, col_name=dev_name)
            device_dfs[dev_name] = df_dev

        # Обʼєднуємо mains + прилади у один wide DataFrame
        wide = mains.copy()
        for dev_name, df_dev in device_dfs.items():
            wide = wide.join(df_dev, how="outer")

        # Пропущені значення (прилад не мірявся) → 0
        wide = wide.fillna(0.0)

        # Перетворюємо index у стовпець timestamp
        wide = wide.sort_index()
        wide["timestamp"] = wide.index
        wide["house_id"] = house_id

        # Будуємо NILM-фічі
        wide_features = self._build_wide_features(wide)

        # Будуємо long-формат
        long_df = self._build_long_format(wide_features)

        # Збереження
        wide_file = self.processed_root / f"ukdale_house_{house_id}_wide.parquet"
        long_file = self.processed_root / f"ukdale_house_{house_id}_long.parquet"

        wide_features.to_parquet(wide_file)
        long_df.to_parquet(long_file)

        print(f"[OK] Saved house_{house_id} WIDE → {wide_file}")
        print(f"[OK] Saved house_{house_id} LONG → {long_file}")

        return wide_features, long_df, {"wide": wide_file, "long": long_file}

    @staticmethod
    def _load_labels(labels_path: Path) -> Dict[int, str]:
        """
        labels.dat:
            1 aggregate
            2 boiler
            ...
        """
        labels: Dict[int, str] = {}
        with labels_path.open("r") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                parts = line.split()
                ch_id = int(parts[0])
                name = "_".join(parts[1:])  # на випадок пробілів
                labels[ch_id] = name
        return labels

    def _load_dat_file(self, path: Path, col_name: str) -> pd.DataFrame:
        """
        .dat формат:
            <timestamp> <power>
        """
        df = pd.read_csv(
            path,
            sep=r"\s+",
            header=None,
            names=["timestamp", col_name],
            engine="python",
        )
        # Перетворюємо UNIX timestamp → datetime
        df["timestamp"] = pd.to_datetime(df["timestamp"], unit="s")
        df = df.set_index("timestamp")

        # Нормалізуємо до sample_rate_hz (якщо потрібно)
        if self.config.sample_rate_hz != 0:
            period = f"{int(1 / self.config.sample_rate_hz)}S"
            df = df.resample(period).mean()

        return df

    def _build_wide_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Аналогічно REDD: додаємо sample_index, aggregate_devices, is_*_active, num_active_devices, devices_active_list.
        Очікується, що:
            - є колонка 'main'
            - інші колонки (крім службових) — це прилади
        """
        df = df.copy()

        # sample_index по порядку
        df = df.sort_values(["house_id", "timestamp"])
        df["sample_index"] = np.arange(len(df))

        # Визначаємо колонки-прилади
        exclude = {"main", "timestamp", "house_id", "sample_index"}
        device_cols = [c for c in df.columns if c not in exclude]

        # aggregate_devices: сума всіх приладів (включно з 'aggregate', якщо він є)
        df["aggregate_devices"] = df[device_cols].sum(axis=1)

        # Маска активності
        active_mask = df[device_cols] > self.config.active_threshold_w
        df["num_active_devices"] = active_mask.sum(axis=1)

        # Колонки is_<device>_active
        for dev in device_cols:
            safe_name = dev.replace(" ", "_")
            col_name = f"is_{safe_name}_active"
            df[col_name] = active_mask[dev].astype(int)

        # Список активних приладів
        def active_list(row) -> str:
            active_devs: List[str] = []
            for dev in device_cols:
                col_name = f"is_{dev.replace(' ', '_')}_active"
                if row[col_name] == 1:
                    active_devs.append(dev)
            return ";".join(active_devs)

        df["devices_active_list"] = df.apply(active_list, axis=1)

        return df

    def _build_long_format(self, wide_df: pd.DataFrame) -> pd.DataFrame:
        """
        Перетворює wide → long для ML:
            house_id, timestamp, device, power, is_active, main_power, aggregate_devices
        """
        device_cols = self._infer_device_cols(wide_df)
        records: List[Dict] = []

        for dev in device_cols:
            power_arr = wide_df[dev].to_numpy()
            is_active_col = f"is_{dev.replace(' ', '_')}_active"
            is_active_arr = wide_df[is_active_col].to_numpy()

            for i in range(len(wide_df)):
                records.append(
                    {
                        "house_id": int(wide_df.at[i, "house_id"]),
                        "timestamp": wide_df.at[i, "timestamp"],
                        "device": dev,
                        "power": float(power_arr[i]),
                        "is_active": int(is_active_arr[i]),
                        "main_power": float(wide_df.at[i, "main"]),
                        "aggregate_devices": float(wide_df.at[i, "aggregate_devices"]),
                    }
                )

        long_df = pd.DataFrame.from_records(records)
        long_df = long_df.sort_values(["house_id", "timestamp", "device"]).reset_index(drop=True)
        return long_df

    @staticmethod
    def _infer_device_cols(wide_df: pd.DataFrame) -> List[str]:
        exclude_prefixes = ("is_",)
        exclude_names = {
            "main",
            "timestamp",
            "house_id",
            "sample_index",
            "aggregate_devices",
            "num_active_devices",
            "devices_active_list",
        }
        result: List[str] = []
        for c in wide_df.columns:
            if c in exclude_names:
                continue
            if any(c.startswith(p) for p in exclude_prefixes):
                continue
            result.append(c)
        return result