"""
build_profiles.py
=================
Будує device_profiles.json з реальних даних датасету.

Профілі містять:
- abs_delta_median_w: медіана потужності приладу (для визначення hint)
- norm_targets: цільові нормалізовані значення фічей форми сигналу

Запуск: python scripts/build_profiles.py
"""
import numpy as np
import json
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]

with open(PROJECT_ROOT / "data/features/scaler_params.json") as f:
    params = json.load(f)

classes = params["classes"]
cols    = params["feature_cols"]
mean    = np.array(params["mean"],  dtype=np.float32)
scale   = np.array(params["scale"], dtype=np.float32)

test = np.load(PROJECT_ROOT / "data/features/test.npz")
X_test, y_test = test["X"], test["y"]

# Фічі для адаптації (форма сигналу + рівень потужності)
adapt_cols = [
    "std_power_before", "std_power_after", "power_range_after",
    "std_ratio", "rise_time", "power_slope_after",
    "power_before_5s", "power_after_5s", "abs_delta_power", "delta_power",
]
adapt_idx     = [cols.index(c) for c in adapt_cols]
abs_delta_idx = cols.index("abs_delta_power")
edge_idx      = cols.index("edge_type")

targets = [
    "kettle", "washing_machine", "microwave", "dishwasher",
    "toaster", "vacuum_cleaner", "electric_heater", "hair_dryer",
    "iron", "fridge", "freezer", "washer_dryer", "oven", "tv",
]

profiles = {}
print("Будуємо профілі приладів з датасету...")
print(f"{'Клас':<22} {'abs_delta_median':>17} {'n_samples':>10}")
print("-" * 52)

for cls in targets:
    if cls not in classes:
        continue
    idx  = classes.index(cls)
    mask = y_test == idx
    if mask.sum() < 5:
        continue
    X_cls = X_test[mask]

    # Falling edges — характерніші для автоматичного вимкнення
    fall_mask = X_cls[:, edge_idx] < 0
    X_use = X_cls[fall_mask] if fall_mask.sum() >= 5 else X_cls

    # Медіани нормалізованих фічей форми сигналу
    norm_targets = [float(np.median(X_use[:, i])) for i in adapt_idx]

    # Медіана abs_delta в сирих Ватах — для визначення hint по потужності
    abs_delta_norm = float(np.median(X_cls[:, abs_delta_idx]))
    abs_delta_w    = abs_delta_norm * scale[abs_delta_idx] + mean[abs_delta_idx]

    # Також зберігаємо p25 і p75 для кращого визначення hint
    abs_delta_all_w = X_cls[:, abs_delta_idx] * scale[abs_delta_idx] + mean[abs_delta_idx]
    p25 = float(np.percentile(abs_delta_all_w, 25))
    p75 = float(np.percentile(abs_delta_all_w, 75))

    profiles[cls] = {
        "abs_delta_median_w": round(float(abs_delta_w), 1),
        "abs_delta_p25_w":    round(p25, 1),
        "abs_delta_p75_w":    round(p75, 1),
        "norm_targets":       [round(v, 4) for v in norm_targets],
        "n_samples":          int(mask.sum()),
        "n_falling":          int(fall_mask.sum()),
    }
    print(f"  {cls:<20} {abs_delta_w:>10.0f}W  [{p25:.0f}-{p75:.0f}W]  n={mask.sum()}")

# Зберігаємо
out = PROJECT_ROOT / "models" / "device_profiles.json"
with open(out, "w", encoding="utf-8") as f:
    json.dump(
        {"adapt_cols": adapt_cols, "profiles": profiles},
        f, indent=2, ensure_ascii=False
    )

print(f"\nЗбережено → {out}")
print(f"Профілів: {len(profiles)}")