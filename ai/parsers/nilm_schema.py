"""
nilm_schema.py
==============
Єдина canonical схема parquet-файлів для REDD і UK-DALE.
Обидва парсери імпортують звідси типи і список колонок.

WIDE формат (один рядок = один момент часу для одного дому):
┌─────────────────────┬───────────┬──────────────────────────────────────┐
│ Колонка             │ Тип       │ Опис                                 │
├─────────────────────┼───────────┼──────────────────────────────────────┤
│ timestamp           │ datetime  │ UTC момент виміру                    │
│ house_id            │ int8      │ номер дому                           │
│ dataset             │ category  │ "redd" або "ukdale"                  │
│ sample_index        │ int32     │ глобально монотонний лічильник       │
│ main_power          │ float32   │ сумарна потужність на введенні (Вт)  │
│ <device>            │ float32   │ потужність приладу (Вт)              │
│ aggregate_devices   │ float32   │ сума потужностей приладів            │
│ num_active_devices  │ int16     │ кількість активних приладів          │
│ is_<device>_active  │ int8      │ 1 якщо прилад активний               │
│ devices_active_list │ str       │ "kettle;fridge" — активні прилади    │
└─────────────────────┴───────────┴──────────────────────────────────────┘

LONG формат (один рядок = один прилад в один момент часу):
┌─────────────────────┬───────────┬──────────────────────────────────────┐
│ Колонка             │ Тип       │ Опис                                 │
├─────────────────────┼───────────┼──────────────────────────────────────┤
│ timestamp           │ datetime  │ UTC момент виміру                    │
│ house_id            │ int8      │ номер дому                           │
│ dataset             │ category  │ "redd" або "ukdale"                  │
│ device              │ category  │ назва приладу                        │
│ power               │ float32   │ потужність приладу (Вт)              │
│ is_active           │ int8      │ 1 якщо прилад активний               │
│ main_power          │ float32   │ сумарна потужність на введенні (Вт)  │
│ aggregate_devices   │ float32   │ сума потужностей приладів            │
└─────────────────────┴───────────┴──────────────────────────────────────┘
"""

from __future__ import annotations

from typing import List
import pandas as pd
import numpy as np


# Службові колонки — не є приладами
WIDE_META_COLS = frozenset(
    {
        "timestamp",
        "house_id",
        "dataset",
        "sample_index",
        "main_power",
        "aggregate_devices",
        "num_active_devices",
        "devices_active_list",
    }
)

WIDE_META_PREFIXES = ("is_",)

LONG_COLS_ORDERED: List[str] = [
    "timestamp",
    "house_id",
    "dataset",
    "device",
    "power",
    "is_active",
    "main_power",
    "aggregate_devices",
]


def infer_device_cols(wide_df: pd.DataFrame) -> List[str]:
    """Повертає список колонок-приладів з wide DataFrame."""
    result: List[str] = []
    for c in wide_df.columns:
        if c in WIDE_META_COLS:
            continue
        if any(c.startswith(p) for p in WIDE_META_PREFIXES):
            continue
        result.append(c)
    return result


def build_wide_features_inplace(
    df: pd.DataFrame,
    device_cols: List[str],
    active_threshold_w: float,
    sample_offset: int,
    dataset: str,
) -> None:
    """
    Додає NILM-фічі прямо в df (без copy).
    Працює однаково для REDD і UK-DALE.
    """
    n = len(df)

    df["sample_index"] = np.arange(sample_offset, sample_offset + n, dtype=np.int32)
    df["dataset"] = pd.Categorical([dataset] * n)
    df[device_cols] = df[device_cols].astype("float32")

    dev_array = df[device_cols].to_numpy(dtype=np.float32)          # (n, d)
    active_mask: np.ndarray = dev_array > active_threshold_w         # bool (n, d)

    df["aggregate_devices"] = dev_array.sum(axis=1).astype(np.float32)
    df["num_active_devices"] = active_mask.sum(axis=1).astype(np.int16)

    dev_names = np.array(device_cols)

    active_cols = {
        f"is_{dev.replace(" ", "_").lower()}_active": active_mask[:, i].astype(np.int8)
        for i, dev in enumerate(dev_names)
    }
    df = pd.concat([df, pd.DataFrame(active_cols, index=df.index)], axis=1)

    devices_active = [
        ";".join(np.array(device_cols)[row])
        for row in active_mask
    ]

    df["devices_active_list"] = devices_active


def build_long_chunk(
    wide_df: pd.DataFrame,
    device_cols: List[str],
    active_threshold_w: float,
) -> pd.DataFrame:
    """
    Перетворює wide-чанк у long формат.
    melt() тільки на потрібних колонках → мінімум RAM.
    """
    id_cols = ["timestamp", "house_id", "dataset", "main_power", "aggregate_devices"]
    subset = wide_df[id_cols + device_cols].copy(deep=False)  # shallow copy

    long_df = subset.melt(
        id_vars=id_cols,
        value_vars=device_cols,
        var_name="device",
        value_name="power",
    )

    long_df["is_active"] = (long_df["power"] > active_threshold_w).astype(np.int8)
    long_df["device"] = pd.Categorical(long_df["device"])

    # canonical порядок колонок
    long_df = long_df[LONG_COLS_ORDERED]
    long_df.sort_values(["house_id", "timestamp", "device"], inplace=True)
    long_df.reset_index(drop=True, inplace=True)

    return long_df