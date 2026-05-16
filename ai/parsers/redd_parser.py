"""
redd_parser.py
==============
Парсер REDD CSV → canonical wide/long parquet (nilm_schema).

Структура вхідних файлів:
    data/raw/redd/
        redd_house1_0.csv  ...  redd_house1_10.csv
        redd_house2_0.csv  ...  redd_house2_6.csv
        redd_house3_0.csv  ...  redd_house3_5.csv
        redd_house4_0.csv  ...  redd_house4_5.csv
        redd_house5_0.csv
        redd_house6_0.csv  ...  redd_house6_3.csv

Формат CSV:
    ,dish washer,electric space heater,...,main
    0,0.0,0.0,...,103.79

Особливості:
- перший стовпець — порядковий індекс, не timestamp
- колонки однакові в межах одного дому, різні між домами
- файли сортуються ЧИСЛОВО: house1_2 < house1_10 (не алфавітно)
- timestamp синтетичний: base_year+house_id → кожен дім має унікальний діапазон
- merge через union-schema: відсутні прилади → 0.0
"""
from __future__ import annotations

import gc
import re
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

from ai.parsers.nilm_schema import (
    build_long_chunk,
    build_wide_features_inplace,
    infer_device_cols,
)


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
class ReddNilmParserConfig:
    sample_rate_hz: float = 1.0
    active_threshold_w: float = 10.0
    # Всі знайдені будинки
    houses: Tuple[int, ...] = (1, 2, 3, 4, 5, 6)
    # Базовий рік для синтетичного timestamp.
    # house_id додається як зсув: house_1→2001, house_2→2002, ..., house_6→2006
    # Це гарантує що timestamps різних домів не перетинаються при merge.
    base_year: int = 2000


# ---------------------------------------------------------------------------
# Парсер
# ---------------------------------------------------------------------------

class ReddNilmParser:
    """
    Парсер REDD CSV → canonical wide/long parquet.

    Ключові рішення:
    1. Файли сортуються ЧИСЛОВО за part_id (house1_2 < house1_10).
    2. sample_index монотонно зростає через всі частини одного дому.
    3. Timestamp синтетичний і унікальний per-house (base_year + house_id).
    4. Merge через union-schema — різні прилади в різних домах не проблема.
    5. Skip якщо per-house parquet вже існує.
    """

    # redd_house1_0.csv → groups: (house_id=1, part_id=0)
    FILE_PATTERN = re.compile(r"redd_house(\d+)_(\d+)\.csv")

    def __init__(
        self,
        raw_root: str,
        processed_root: str,
        config: Optional[ReddNilmParserConfig] = None,
    ) -> None:
        self.raw_root = Path(raw_root)
        self.processed_root = Path(processed_root)
        self.config = config or ReddNilmParserConfig()
        self.processed_root.mkdir(parents=True, exist_ok=True)

    # ------------------------------------------------------------------ #
    #  ПУБЛІЧНИЙ ІНТЕРФЕЙС                                                 #
    # ------------------------------------------------------------------ #

    def parse_all_houses(self) -> Dict[int, Dict[str, Path]]:
        total_start = time.time()
        results: Dict[int, Dict[str, Path]] = {}

        # Автоматично знаходимо які будинки реально є у файловій системі
        available = self._discover_houses()
        houses_to_parse = [h for h in self.config.houses if h in available]
        houses_missing = [h for h in self.config.houses if h not in available]

        _log("=" * 60)
        _log("[START] REDD парсинг")
        _log(f"  Знайдено будинків : {sorted(available.keys())}")
        _log(f"  До обробки        : {houses_to_parse}")
        if houses_missing:
            _log(f"  [WARN] Не знайдено: house {houses_missing}")
        _log(f"  RAW path   : {self.raw_root}")
        _log(f"  Output     : {self.processed_root}")
        _log("=" * 60)

        for i, house_id in enumerate(houses_to_parse, 1):
            wide_file = self.processed_root / f"redd_house_{house_id}_wide.parquet"
            long_file = self.processed_root / f"redd_house_{house_id}_long.parquet"

            if wide_file.exists() and long_file.exists():
                _log(f"\n[{i}/{len(houses_to_parse)}] [SKIP] house_{house_id} — parquet вже існує "
                     f"(WIDE {_fmt_bytes(wide_file)}, LONG {_fmt_bytes(long_file)})")
                results[house_id] = {"wide": wide_file, "long": long_file}
                continue

            _log(f"\n[{i}/{len(houses_to_parse)}] Починаємо house_{house_id} "
                 f"({len(available[house_id])} файлів)")
            house_start = time.time()
            paths = self._parse_single_house(house_id, available[house_id])
            results[house_id] = paths
            _log(f"[{i}/{len(houses_to_parse)}] house_{house_id} готово за "
                 f"{_fmt_sec(time.time() - house_start)}")
            gc.collect()

        # Merge через union-schema (різні прилади в різних домах)
        merged_wide = self.processed_root / "redd_merged_wide.parquet"
        merged_long = self.processed_root / "redd_merged_long.parquet"

        _log(f"\n[MERGE] Зливаємо {len(results)} домів ...")
        t0 = time.time()

        _log("  -> Merge WIDE ...")
        _merge_parquet_files([r["wide"] for r in results.values()], merged_wide)
        _log(f"  OK WIDE [{_fmt_bytes(merged_wide)}] -> {merged_wide}")

        _log("  -> Merge LONG ...")
        _merge_parquet_files([r["long"] for r in results.values()], merged_long)
        _log(f"  OK LONG [{_fmt_bytes(merged_long)}] -> {merged_long}")

        _log(f"  Merge час: {_fmt_sec(time.time() - t0)}")
        _log(f"\n[DONE] Загальний час: {_fmt_sec(time.time() - total_start)}")
        _log("=" * 60)
        return results

    # ------------------------------------------------------------------ #
    #  DISCOVERY                                                           #
    # ------------------------------------------------------------------ #

    def _discover_houses(self) -> Dict[int, List[Path]]:
        """
        Сканує raw_root і повертає:
            {house_id: [part_files, ...]}  відсортовано ЧИСЛОВО за part_id.

        Числове сортування критичне: house1_10 > house1_9,
        але алфавітно "10" < "2" — тому sort by int(part_id).
        """
        houses: Dict[int, List[Tuple[int, Path]]] = {}

        for path in self.raw_root.glob("redd_house*.csv"):
            m = self.FILE_PATTERN.match(path.name)
            if not m:
                continue
            house_id = int(m.group(1))
            part_id = int(m.group(2))
            houses.setdefault(house_id, []).append((part_id, path))

        # Сортуємо числово і повертаємо тільки шляхи
        return {
            h: [path for _, path in sorted(parts, key=lambda x: x[0])]
            for h, parts in sorted(houses.items())
        }

    # ------------------------------------------------------------------ #
    #  ПАРСИНГ ОДНОГО ДОМУ                                                 #
    # ------------------------------------------------------------------ #

    def _parse_single_house(
        self, house_id: int, part_files: List[Path]
    ) -> Dict[str, Path]:

        wide_file = self.processed_root / f"redd_house_{house_id}_wide.parquet"
        long_file = self.processed_root / f"redd_house_{house_id}_long.parquet"

        # Унікальний base timestamp для цього дому
        # house_1 → 2001-01-01, house_2 → 2002-01-01, ..., house_6 → 2006-01-01
        base_ts = pd.Timestamp(f"{self.config.base_year + house_id}-01-01")
        sample_period_s = 1.0 / self.config.sample_rate_hz

        wide_writer: Optional[pq.ParquetWriter] = None
        long_writer: Optional[pq.ParquetWriter] = None
        sample_offset = 0
        rows_total = 0

        for part_idx, path in enumerate(part_files):
            _log(f"  [house_{house_id}] part {part_idx + 1}/{len(part_files)}: "
                 f"{path.name} ...")

            df = self._load_csv(path)
            n = len(df)

            # main → main_power (canonical)
            if "main" in df.columns:
                df.rename(columns={"main": "main_power"}, inplace=True)
            elif "main_power" not in df.columns:
                raise ValueError(
                    f"{path.name}: немає колонки 'main' або 'main_power'. "
                    f"Колонки: {df.columns.tolist()}"
                )

            # Синтетичний timestamp — монотонно зростає через всі частини
            df["timestamp"] = base_ts + pd.to_timedelta(
                (sample_offset + np.arange(n)) * sample_period_s, unit="s"
            )
            df["house_id"] = np.int8(house_id)

            device_cols = infer_device_cols(df)

            # NILM фічі in-place (canonical nilm_schema)
            build_wide_features_inplace(
                df, device_cols, self.config.active_threshold_w,
                sample_offset, "redd"
            )

            rows_total += n
            sample_offset += n

            # wide → parquet
            wide_table = pa.Table.from_pandas(df, preserve_index=False)
            if wide_writer is None:
                wide_writer = pq.ParquetWriter(
                    wide_file, wide_table.schema, compression="snappy"
                )
            wide_writer.write_table(wide_table)
            del wide_table

            # long → parquet
            long_chunk = build_long_chunk(df, device_cols, self.config.active_threshold_w)
            long_table = pa.Table.from_pandas(long_chunk, preserve_index=False)
            if long_writer is None:
                long_writer = pq.ParquetWriter(
                    long_file, long_table.schema, compression="snappy"
                )
            long_writer.write_table(long_table)

            del df, long_chunk, long_table
            gc.collect()

        if wide_writer:
            wide_writer.close()
        if long_writer:
            long_writer.close()

        _log(f"  [house_{house_id}] OK {rows_total:,} рядків")
        _log(f"  [house_{house_id}] WIDE [{_fmt_bytes(wide_file)}] -> {wide_file}")
        _log(f"  [house_{house_id}] LONG [{_fmt_bytes(long_file)}] -> {long_file}")

        return {"wide": wide_file, "long": long_file}

    # ------------------------------------------------------------------ #
    #  ЗАВАНТАЖЕННЯ CSV                                                    #
    # ------------------------------------------------------------------ #

    def _load_csv(self, path: Path) -> pd.DataFrame:
        """
        Читає один REDD CSV файл.
        Перший стовпець — порядковий індекс (index_col=0), ігноруємо його.
        Всі значення → float32 (економія RAM vs float64).
        """
        df = pd.read_csv(
            path,
            index_col=0,
            dtype=np.float32,
        )
        # Нормалізуємо назви колонок: пробіли → підкреслення, lower
        df.columns = [
            c.strip().replace(" ", "_").replace("/", "_").replace("&", "and").lower()
            for c in df.columns
        ]
        return df


# ---------------------------------------------------------------------------
# Union-schema merge (ідентична логіка з ukdale_parser)
# ---------------------------------------------------------------------------

def _build_union_schema(src_files: List[Path]) -> pa.Schema:
    """
    Будує union-схему з усіх parquet файлів — зчитує тільки метадані (швидко).
    Порядок колонок: мета → прилади → is_*_active.
    """
    META = [
        "timestamp", "house_id", "dataset", "sample_index",
        "main_power", "aggregate_devices", "num_active_devices",
        "devices_active_list",
        # long-формат
        "device", "power", "is_active",
    ]
    field_map: Dict[str, pa.Field] = {}
    for src in src_files:
        if not src.exists():
            continue
        for f in pq.read_schema(src):
            if f.name not in field_map:
                field_map[f.name] = f

    ordered: List[pa.Field] = []
    for name in META:
        if name in field_map:
            ordered.append(field_map[name])
    for name, f in field_map.items():
        if name not in META and not name.startswith("is_"):
            ordered.append(f)
    for name, f in field_map.items():
        if name not in META and name.startswith("is_"):
            ordered.append(f)
    return pa.schema(ordered)


def _align_table_to_schema(table: pa.Table, schema: pa.Schema) -> pa.Table:
    """Приводить table до schema: відсутні колонки → 0, зайві → видаляє."""
    n = len(table)
    cols: Dict[str, pa.Array] = {}
    for field in schema:
        if field.name in table.schema.names:
            col = table.column(field.name)
            if col.type != field.type:
                try:
                    col = col.cast(field.type)
                except Exception:
                    pass
            cols[field.name] = col
        else:
            if pa.types.is_floating(field.type):
                cols[field.name] = pa.array([0.0] * n, type=field.type)
            elif pa.types.is_integer(field.type):
                cols[field.name] = pa.array([0] * n, type=field.type)
            elif pa.types.is_dictionary(field.type):
                cols[field.name] = (
                    pa.array([""] * n, type=pa.string())
                    .dictionary_encode()
                    .cast(field.type)
                )
            else:
                cols[field.name] = pa.nulls(n, type=field.type)
    return pa.table(cols, schema=schema)


def _merge_parquet_files(src_files: List[Path], dst: Path) -> None:
    """
    Зливає parquet файли з різними схемами через union-schema.
    Відсутні прилади в якомусь домі → 0.0 у merged файлі.
    Читає по одному row group — без RAM spike.
    """
    existing = [p for p in src_files if p.exists()]
    for p in src_files:
        if not p.exists():
            _log(f"    [WARN] merge: {p} не існує, пропускаємо")
    if not existing:
        _log("    [WARN] merge: жодного файлу не знайдено")
        return

    _log(f"    Будуємо union-схему з {len(existing)} файлів ...")
    union_schema = _build_union_schema(existing)
    _log(f"    Union-схема: {len(union_schema)} колонок")

    writer: Optional[pq.ParquetWriter] = None
    total_rows = 0

    for src in existing:
        pf = pq.ParquetFile(src)
        for batch in pf.iter_batches():
            table = pa.Table.from_batches([batch])
            aligned = _align_table_to_schema(table, union_schema)
            if writer is None:
                writer = pq.ParquetWriter(dst, union_schema, compression="snappy")
            writer.write_table(aligned)
            total_rows += len(aligned)
            del table, aligned

    if writer:
        writer.close()
    _log(f"    Записано {total_rows:,} рядків -> {dst}")