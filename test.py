import pandas as pd
from pathlib import Path

PROCESSED = Path("data/processed")

for name in ["redd_merged_wide.parquet", "ukdale_merged_wide.parquet"]:
    path = PROCESSED / name
    df = pd.read_parquet(path, engine="pyarrow")
    print(f"\n{'='*60}")
    print(f"{name}")
    print(f"  Розмір         : {df.shape[0]:,} рядків × {df.shape[1]} колонок")
    print(f"  Доми           : {sorted(df['house_id'].unique().tolist())}")
    print(f"  Датасет        : {df['dataset'].unique().tolist()}")
    print(f"  Timestamp діап : {df['timestamp'].min()} -> {df['timestamp'].max()}")
    print(f"  main_power     : min={df['main_power'].min():.1f}  "
          f"max={df['main_power'].max():.1f}  "
          f"mean={df['main_power'].mean():.1f}")
    print(f"  NULL значень   : {df.isnull().sum().sum()}")

    # Прилади (не мета-колонки)
    meta = {'timestamp','house_id','dataset','sample_index','main_power',
            'aggregate_devices','num_active_devices','devices_active_list'}
    device_cols = [c for c in df.columns
                   if c not in meta and not c.startswith('is_')]
    print(f"  Приладів       : {len(device_cols)}")
    print(f"  Список         : {device_cols}")

    # Активність приладів
    print(f"\n  Активність приладів (% часу увімкнено):")
    for dev in device_cols:
        if dev in df.columns:
            pct = (df[dev] > 10).mean() * 100
            mean_w = df.loc[df[dev] > 10, dev].mean()
            print(f"    {dev:<40} {pct:5.1f}%  ~{mean_w:.0f}W")

    del df