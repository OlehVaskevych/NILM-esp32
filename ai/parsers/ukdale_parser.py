"""
ukdale_parser.py
================
Парсер UK-DALE (low-frequency .dat) → canonical wide/long parquet (nilm_schema).
"""
from __future__ import annotations

import gc
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Iterator, List, Optional, Tuple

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
# O(1) читання першого/останнього timestamp
# ---------------------------------------------------------------------------

def _read_first_last_ts(
    path: Path, tail_bytes: int = 8192
) -> Tuple[Optional[float], Optional[float]]:
    """
    Читає перший і останній unix timestamp з .dat за O(1).
    Перший рядок: readline(). Останній: seek до хвоста файлу.
    """
    first_ts: Optional[float] = None
    last_ts: Optional[float] = None

    with path.open("rb") as f:
        # --- перший непустий рядок ---
        for raw in f:
            line = raw.decode("ascii", errors="ignore").strip()
            if not line:
                continue
            parts = line.split()
            if parts:
                try:
                    first_ts = float(parts[0])
                except ValueError:
                    pass
            break

        # --- останній рядок через seek ---
        f.seek(0, 2)
        file_size = f.tell()
        f.seek(max(0, file_size - tail_bytes))
        tail = f.read().decode("ascii", errors="ignore")

    for line in reversed(tail.splitlines()):
        line = line.strip()
        if not line:
            continue
        parts = line.split()
        if parts:
            try:
                candidate = float(parts[0])
                # unix timestamp має бути > 1_000_000_000 (після 2001 року)
                if candidate > 1_000_000_000:
                    last_ts = candidate
                    break
            except ValueError:
                continue

    return first_ts, last_ts


# ---------------------------------------------------------------------------
# Визначення кількості колонок у .dat
# ---------------------------------------------------------------------------

def _detect_dat_columns(path: Path) -> int:
    """Читає перший непустий рядок і повертає кількість колонок."""
    with path.open("rb") as f:
        for raw in f:
            line = raw.decode("ascii", errors="ignore").strip()
            if not line:
                continue
            return len(line.split())
    return 2  # fallback


# ---------------------------------------------------------------------------
# Конфіг
# ---------------------------------------------------------------------------

@dataclass
class UkDaleParserConfig:
    sample_rate_hz: float = 1.0
    active_threshold_w: float = 10.0
    houses: Tuple[int, ...] = (1, 2, 3, 4, 5)
    # Розмір часового вікна. При 16 ГБ RAM і ~54 каналах:
    #   7 діб (~604800с) → ~250 МБ RAM на чанк, вдвічі менше I/O ніж 1 доба
    stream_chunk_sec: int = 604_800   # 7 діб
    dat_chunk_rows: int = 1_000_000   # більший CSV chunk → менше Python overhead


# ---------------------------------------------------------------------------
# Головний клас
# ---------------------------------------------------------------------------

class UkDaleParser:
    """
    Парсер UK-DALE (low-frequency .dat) -> canonical wide/long parquet.

    Стратегія:
    1. Межі часових вікон — O(1) через seek (без сканування файлу).
    2. mains.dat: автоматично визначає кількість колонок.
       - 2 колонки: timestamp, power
       - 4 колонки: timestamp, P1, P2, voltage  → main_power = P1 + P2
    3. .dat читається чанками (dat_chunk_rows рядків).
    4. Join каналів — покроково з негайним del.
    5. Фічі in-place через nilm_schema.build_wide_features_inplace.
    6. Wide/long — стрімінг через PyArrow ParquetWriter.
    7. Merged — по одному row group без RAM spike.
    """

    def __init__(
        self,
        raw_root: str,
        processed_root: str,
        config: Optional[UkDaleParserConfig] = None,
    ) -> None:
        self.raw_root = Path(raw_root)
        self.processed_root = Path(processed_root)
        self.config = config or UkDaleParserConfig()
        self.processed_root.mkdir(parents=True, exist_ok=True)

    # ------------------------------------------------------------------ #
    #  ПУБЛІЧНИЙ ІНТЕРФЕЙС                                                 #
    # ------------------------------------------------------------------ #

    def parse_all_houses(self) -> Dict[int, Dict[str, Path]]:
        total_start = time.time()
        results: Dict[int, Dict[str, Path]] = {}

        houses_found = [
            h for h in self.config.houses
            if (self.raw_root / f"house_{h}").exists()
        ]
        houses_missing = [
            h for h in self.config.houses
            if not (self.raw_root / f"house_{h}").exists()
        ]

        _log("=" * 60)
        _log("[START] UK-DALE парсинг")
        _log(f"  Доми до обробки : {houses_found}")
        if houses_missing:
            _log(f"  [WARN] Не знайдено: {[f'house_{h}' for h in houses_missing]}")
        _log(f"  RAW root        : {self.raw_root}")
        _log(f"  Output root     : {self.processed_root}")
        _log(f"  Часовий чанк    : {self.config.stream_chunk_sec}с "
             f"(~{self.config.stream_chunk_sec // 86400} діб)")
        _log(f"  CSV chunk rows  : {self.config.dat_chunk_rows:,}")
        _log("=" * 60)

        for i, house_id in enumerate(houses_found, 1):
            house_path = self.raw_root / f"house_{house_id}"
            wide_file = self.processed_root / f"ukdale_house_{house_id}_wide.parquet"
            long_file = self.processed_root / f"ukdale_house_{house_id}_long.parquet"

            if wide_file.exists() and long_file.exists():
                _log(f"\n[{i}/{len(houses_found)}] [SKIP] house_{house_id} — parquet вже існує "
                     f"(WIDE {_fmt_bytes(wide_file)}, LONG {_fmt_bytes(long_file)})")
                results[house_id] = {"wide": wide_file, "long": long_file}
                continue

            _log(f"\n[{i}/{len(houses_found)}] Починаємо house_{house_id}")
            house_start = time.time()
            paths = self._parse_single_house(house_id, house_path)
            results[house_id] = paths
            _log(f"[{i}/{len(houses_found)}] house_{house_id} готово за "
                 f"{_fmt_sec(time.time() - house_start)}")
            gc.collect()

        merged_wide = self.processed_root / "ukdale_merged_wide.parquet"
        merged_long = self.processed_root / "ukdale_merged_long.parquet"

        _log(f"\n[MERGE] Зливаємо {len(results)} домів ...")
        t0 = time.time()
        _merge_parquet_files([r["wide"] for r in results.values()], merged_wide)
        _log(f"  OK WIDE [{_fmt_bytes(merged_wide)}] -> {merged_wide}")
        _merge_parquet_files([r["long"] for r in results.values()], merged_long)
        _log(f"  OK LONG [{_fmt_bytes(merged_long)}] -> {merged_long}")
        _log(f"  Merge час: {_fmt_sec(time.time() - t0)}")

        _log(f"\n[DONE] Загальний час: {_fmt_sec(time.time() - total_start)}")
        _log("=" * 60)
        return results

    # ------------------------------------------------------------------ #
    #  ПАРСИНГ ОДНОГО ДОМУ                                                 #
    # ------------------------------------------------------------------ #

    def _parse_single_house(self, house_id: int, house_path: Path) -> Dict[str, Path]:
        _log(f"  [house_{house_id}] Читаємо labels.dat ...")
        labels = _load_labels(house_path / "labels.dat")
        _log(f"  [house_{house_id}] Знайдено {len(labels)} каналів: "
             f"{list(labels.values())[:6]}{'...' if len(labels) > 6 else ''}")

        wide_file = self.processed_root / f"ukdale_house_{house_id}_wide.parquet"
        long_file = self.processed_root / f"ukdale_house_{house_id}_long.parquet"

        # -- визначаємо джерело mains ------------------------------------
        # UK-DALE house_3/4 не мають mains.dat → fallback на channel_1
        # (у UK-DALE channel_1 завжди є aggregate за специфікацією датасету)
        mains_path = house_path / "mains.dat"
        if not mains_path.exists():
            # шукаємо channel з назвою "aggregate" у labels
            aggregate_ch_id = next(
                (ch_id for ch_id, name in labels.items() if name == "aggregate"),
                1,  # fallback: channel_1
            )
            mains_path = house_path / f"channel_{aggregate_ch_id}.dat"
            _log(f"  [house_{house_id}] mains.dat відсутній — "
                 f"використовуємо channel_{aggregate_ch_id}.dat як aggregate")

        mains_cols = _detect_dat_columns(mains_path)
        _log(f"  [house_{house_id}] mains source: {mains_path.name}  "
             f"{_fmt_bytes(mains_path)}  {mains_cols} колонок"
             f"{'  (P1+P2+voltage → summing P1+P2)' if mains_cols >= 3 else ''}")

        _log(f"  [house_{house_id}] Визначаємо діапазон (O(1) seek) ...")
        t0 = time.time()
        time_chunks = list(
            self._time_chunk_boundaries(mains_path, self.config.stream_chunk_sec)
        )
        if not time_chunks:
            raise RuntimeError(
                f"house_{house_id}: не вдалось прочитати timestamps з {mains_path.name}. "
                f"Перевір формат файлу."
            )
        _log(f"  [house_{house_id}] Діапазон: {time_chunks[0][0].date()} -> "
             f"{time_chunks[-1][1].date()} | "
             f"{len(time_chunks)} чанків (~{self.config.stream_chunk_sec // 86400} діб кожен) | "
             f"{_fmt_sec(time.time() - t0)}")

        wide_writer: Optional[pq.ParquetWriter] = None
        long_writer: Optional[pq.ParquetWriter] = None
        sample_offset = 0
        rows_total = 0
        chunk_start = time.time()

        for chunk_idx, (t_start, t_end) in enumerate(time_chunks):

            if chunk_idx % 2 == 0:  # прогрес кожні 2 чанки (= ~2 тижні)
                elapsed = time.time() - chunk_start
                done_frac = chunk_idx / len(time_chunks)
                eta = (elapsed / max(chunk_idx, 1)) * (len(time_chunks) - chunk_idx)
                _log(
                    f"  [house_{house_id}]"
                    f"  чанк {chunk_idx + 1:>3}/{len(time_chunks)}"
                    f"  ({done_frac * 100:5.1f}%)"
                    f"  {t_start.date()}"
                    f"  elapsed={_fmt_sec(elapsed)}"
                    f"  ETA~{_fmt_sec(eta)}"
                    f"  rows={rows_total:,}"
                )

            # 1. mains
            mains = self._load_mains_slice(mains_path, mains_cols, t_start, t_end)
            if mains.empty:
                _log(f"  [house_{house_id}] [WARN] чанк {chunk_idx + 1}: mains порожній, пропускаємо")
                continue

            # 2. канали
            wide = mains
            missing_ch = 0
            for ch_id, dev_name in labels.items():
                ch_file = house_path / f"channel_{ch_id}.dat"
                if not ch_file.exists():
                    missing_ch += 1
                    continue
                dev_df = self._load_channel_slice(ch_file, dev_name, t_start, t_end)
                if dev_df.empty:
                    wide[dev_name] = np.float32(0.0)
                else:
                    wide = wide.join(dev_df, how="left")
                    del dev_df

            if missing_ch and chunk_idx == 0:
                _log(f"  [house_{house_id}] [WARN] {missing_ch} канал(и) без .dat файлу")

            wide.fillna(0.0, inplace=True)
            wide["house_id"] = np.int8(house_id)
            wide["timestamp"] = wide.index

            device_cols = infer_device_cols(wide)

            # 3. фічі in-place (canonical)
            build_wide_features_inplace(
                wide, device_cols, self.config.active_threshold_w, sample_offset, "ukdale"
            )
            rows_total += len(wide)
            sample_offset += len(wide)

            # 4. wide -> parquet
            wide_table = pa.Table.from_pandas(wide, preserve_index=False)
            if wide_writer is None:
                wide_writer = pq.ParquetWriter(
                    wide_file, wide_table.schema, compression="snappy"
                )
            wide_writer.write_table(wide_table)
            del wide_table

            # 5. long -> parquet
            long_chunk = build_long_chunk(wide, device_cols, self.config.active_threshold_w)
            long_table = pa.Table.from_pandas(long_chunk, preserve_index=False)
            if long_writer is None:
                long_writer = pq.ParquetWriter(
                    long_file, long_table.schema, compression="snappy"
                )
            long_writer.write_table(long_table)

            del wide, long_chunk, long_table
            gc.collect()

        if wide_writer:
            wide_writer.close()
        if long_writer:
            long_writer.close()

        _log(f"  [house_{house_id}] OK {rows_total:,} рядків за "
             f"{_fmt_sec(time.time() - chunk_start)}")
        _log(f"  [house_{house_id}] WIDE [{_fmt_bytes(wide_file)}] -> {wide_file}")
        _log(f"  [house_{house_id}] LONG [{_fmt_bytes(long_file)}] -> {long_file}")
        return {"wide": wide_file, "long": long_file}

    # ------------------------------------------------------------------ #
    #  ЗАВАНТАЖЕННЯ MAINS (з підтримкою 2 і 4+ колонок)                   #
    # ------------------------------------------------------------------ #

    def _load_mains_slice(
        self,
        path: Path,
        n_cols: int,
        t_start: pd.Timestamp,
        t_end: pd.Timestamp,
    ) -> pd.DataFrame:
        """
        Завантажує mains для часового вікна.

        2 колонки  → [timestamp, power]       main_power = power
        4+ колонки → [timestamp, P1, P2, ...] main_power = P1 + P2
        """
        if n_cols >= 3:
            # читаємо timestamp + всі фази (окрім останньої — voltage)
            phase_cols = [f"p{i}" for i in range(1, n_cols)]  # p1, p2, ..., voltage
            col_names = ["ts_unix"] + phase_cols
            dtypes = {"ts_unix": np.float64}
            for c in phase_cols:
                dtypes[c] = np.float32

            raw = self._resample_dat_slice(
                path, col_names, dtypes, t_start, t_end, value_cols=phase_cols[:-1]  # без voltage
            )
            # raw має колонки p1, p2 → summed
            if raw.empty:
                return raw
            # сумуємо фази → main_power
            phase_data = raw.to_numpy()
            main_power = phase_data.sum(axis=1).astype(np.float32)
            df = pd.DataFrame({"main_power": main_power}, index=raw.index)
            return df
        else:
            return self._resample_dat_slice(
                path,
                col_names=["ts_unix", "main_power"],
                dtypes={"ts_unix": np.float64, "main_power": np.float32},
                t_start=t_start,
                t_end=t_end,
                value_cols=["main_power"],
            )

    def _load_channel_slice(
        self,
        path: Path,
        dev_name: str,
        t_start: pd.Timestamp,
        t_end: pd.Timestamp,
    ) -> pd.DataFrame:
        """Завантажує один канал (channel_X.dat) для часового вікна."""
        n_cols = _detect_dat_columns(path)
        if n_cols >= 3:
            phase_cols = [f"p{i}" for i in range(1, n_cols)]
            col_names = ["ts_unix"] + phase_cols
            dtypes = {"ts_unix": np.float64}
            for c in phase_cols:
                dtypes[c] = np.float32
            raw = self._resample_dat_slice(
                path, col_names, dtypes, t_start, t_end, value_cols=phase_cols[:-1]
            )
            if raw.empty:
                return raw
            summed = raw.to_numpy().sum(axis=1).astype(np.float32)
            return pd.DataFrame({dev_name: summed}, index=raw.index)
        else:
            return self._resample_dat_slice(
                path,
                col_names=["ts_unix", dev_name],
                dtypes={"ts_unix": np.float64, dev_name: np.float32},
                t_start=t_start,
                t_end=t_end,
                value_cols=[dev_name],
            )

    def _resample_dat_slice(
        self,
        path: Path,
        col_names: List[str],
        dtypes: dict,
        t_start: pd.Timestamp,
        t_end: pd.Timestamp,
        value_cols: List[str],
    ) -> pd.DataFrame:
        """
        Читає .dat чанками, resample до sample_rate_hz через numpy bucketing.
        Пік RAM = один csv-чанк.
        Повертає DataFrame з DatetimeIndex.
        """
        freq = f"{int(1 / self.config.sample_rate_hz)}s"
        target_index = pd.date_range(t_start, t_end, freq=freq, inclusive="left")
        n_vals = len(value_cols)
        n_target = len(target_index)

        acc_sums = np.zeros((n_target, n_vals), dtype=np.float64)
        acc_cnt = np.zeros(n_target, dtype=np.int32)

        t_start_unix = t_start.timestamp()
        t_end_unix = t_end.timestamp()
        target_unix = target_index.asi8 / 1e9

        for chunk in pd.read_csv(
            path,
            sep=r"\s+",
            header=None,
            names=col_names,
            chunksize=self.config.dat_chunk_rows,
            engine="c",
            dtype=dtypes,
        ):
            mask = (chunk["ts_unix"] >= t_start_unix) & (chunk["ts_unix"] < t_end_unix)
            chunk = chunk.loc[mask]
            if chunk.empty:
                continue

            bucket_unix = (
                chunk["ts_unix"].to_numpy() // (1 / self.config.sample_rate_hz)
            ) * (1 / self.config.sample_rate_hz)

            idxs = np.searchsorted(target_unix, bucket_unix)
            valid = (idxs >= 0) & (idxs < n_target)
            idxs = idxs[valid]
            vals = chunk[value_cols].to_numpy()[valid]  # (m, n_vals)

            for j in range(n_vals):
                np.add.at(acc_sums[:, j], idxs, vals[:, j])
            np.add.at(acc_cnt, idxs, 1)

        nonzero = acc_cnt > 0
        denom = np.where(nonzero, acc_cnt, 1)
        result = np.where(nonzero[:, None], acc_sums / denom[:, None], 0.0).astype(np.float32)

        df = pd.DataFrame(result, index=target_index, columns=value_cols)
        df.index.name = "timestamp"
        return df

    # ------------------------------------------------------------------ #
    #  ЧАСОВІ МЕЖІ                                                         #
    # ------------------------------------------------------------------ #

    def _time_chunk_boundaries(
        self, mains_path: Path, chunk_sec: int
    ) -> Iterator[Tuple[pd.Timestamp, pd.Timestamp]]:
        first_ts, last_ts = _read_first_last_ts(mains_path)
        if first_ts is None or last_ts is None:
            _log(f"  [WARN] _read_first_last_ts повернув None для {mains_path}")
            return

        _log(f"  [DEBUG] first_ts={first_ts} ({pd.Timestamp(first_ts, unit='s').date()}), "
             f"last_ts={last_ts} ({pd.Timestamp(last_ts, unit='s').date()})")

        t = int(first_ts)
        t_end_global = int(last_ts) + 1
        while t < t_end_global:
            yield (
                pd.Timestamp(t, unit="s"),
                pd.Timestamp(min(t + chunk_sec, t_end_global), unit="s"),
            )
            t += chunk_sec


# ---------------------------------------------------------------------------
# ЧИСТІ ФУНКЦІЇ
# ---------------------------------------------------------------------------

def _load_labels(labels_path: Path) -> Dict[int, str]:
    labels: Dict[int, str] = {}
    with labels_path.open("r") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            parts = line.split()
            ch_id = int(parts[0])
            name = "_".join(parts[1:])
            labels[ch_id] = name
    return labels


def _build_union_schema(src_files: List[Path]) -> pa.Schema:
    """
    Будує union-схему з усіх parquet-файлів:
    - мета-колонки (timestamp, house_id, ...) зберігають свій тип
    - колонки приладів — float32
    - is_*_active — int8
    - відсутні в деяких файлах колонки додаються з типом з union
    """
    # Збираємо всі унікальні поля з усіх файлів
    field_map: dict = {}
    for src in src_files:
        if not src.exists():
            continue
        schema = pq.read_schema(src)
        for field in schema:
            if field.name not in field_map:
                field_map[field.name] = field
    # Канонічний порядок: спочатку мета, потім прилади, потім is_*, потім решта
    META = ["timestamp", "house_id", "dataset", "sample_index",
            "main_power", "aggregate_devices", "num_active_devices",
            "devices_active_list",
            # long-формат
            "device", "power", "is_active"]
    ordered_fields = []
    for name in META:
        if name in field_map:
            ordered_fields.append(field_map[name])
    for name, field in field_map.items():
        if name not in META and not name.startswith("is_"):
            ordered_fields.append(field)
    for name, field in field_map.items():
        if name not in META and name.startswith("is_"):
            ordered_fields.append(field)
    return pa.schema(ordered_fields)


def _align_table_to_schema(table: pa.Table, union_schema: pa.Schema) -> pa.Table:
    """
    Приводить table до union_schema:
    - відсутні float колонки → заповнює 0.0
    - відсутні int колонки   → заповнює 0
    - зайві колонки видаляє
    - зберігає canonical порядок
    """
    columns = {}
    n = len(table)
    for field in union_schema:
        if field.name in table.schema.names:
            col = table.column(field.name)
            # cast якщо тип не збігається
            if col.type != field.type:
                try:
                    col = col.cast(field.type)
                except Exception:
                    pass
            columns[field.name] = col
        else:
            # відсутня колонка — заповнюємо нулями відповідного типу
            if pa.types.is_floating(field.type):
                fill = pa.array([0.0] * n, type=field.type)
            elif pa.types.is_integer(field.type):
                fill = pa.array([0] * n, type=field.type)
            elif pa.types.is_string(field.type) or pa.types.is_large_string(field.type):
                fill = pa.array([""] * n, type=field.type)
            elif pa.types.is_dictionary(field.type):
                fill = pa.array([""] * n, type=pa.string()).dictionary_encode().cast(field.type)
            else:
                fill = pa.nulls(n, type=field.type)
            columns[field.name] = fill
    return pa.table(columns, schema=union_schema)


def _merge_parquet_files(src_files: List[Path], dst: Path) -> None:
    """
    Зливає parquet-файли з різними схемами (різні набори приладів по домах)
    в один файл через union-схему. Відсутні прилади → 0.0.
    """
    existing = [p for p in src_files if p.exists()]
    missing  = [p for p in src_files if not p.exists()]
    for p in missing:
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