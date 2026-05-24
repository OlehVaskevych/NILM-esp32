"""
augment_features.py
===================
Додає синтетичні приклади з низьким базовим споживанням до навчальної вибірки.

Проблема: модель навчена на UK-DALE де середній фон ~2000W.
При тестуванні з генератором/eco-flow фон ~150W — модель не розпізнає прилади.

Рішення: для кожного реального прикладу генеруємо копію
з перерахованими фічами для низького baseline (150-500W).
"""
from __future__ import annotations

import json
import numpy as np
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[1]
FEATURES_DIR = PROJECT_ROOT / "data" / "features"


def shift_baseline(X: np.ndarray, feature_cols: list,
                   mean: np.ndarray, scale: np.ndarray,
                   new_baseline_w: float) -> np.ndarray:
    """
    Перераховує фічі для нового рівня базового споживання.

    Логіка: денормалізуємо → змінюємо baseline → нормалізуємо назад.
    Змінюємо тільки фічі пов'язані з абсолютним рівнем потужності.
    Delta і std фічі залишаємо незмінними.
    """
    X_raw = X * scale + mean  # денормалізація

    # Фічі що залежать від абсолютного рівня потужності
    absolute_cols = [
        "mean_power_before", "mean_power_after", "mean_power_global",
        "power_before_5s", "power_after_5s",
    ]

    # Обчислюємо поточний baseline (mean_power_global до зміни)
    global_idx = feature_cols.index("mean_power_global")
    current_baseline = X_raw[:, global_idx]

    # Різниця між приладом і фоном
    # delta_power залишається незмінним (абсолютна зміна)
    delta_idx = feature_cols.index("abs_delta_power")
    appliance_power = X_raw[:, delta_idx]

    X_shifted = X_raw.copy()

    for col in absolute_cols:
        if col not in feature_cols:
            continue
        idx = feature_cols.index(col)
        col_vals = X_raw[:, idx]

        # Частка приладу в поточному значенні
        # Якщо mean_power_before ≈ baseline → після зміни теж baseline
        # Якщо mean_power_after ≈ baseline + appliance → після зміни new_baseline + appliance

        ratio_appliance = np.clip(
            (col_vals - current_baseline) / (appliance_power + 1e-6), 0, 1
        )
        X_shifted[:, idx] = new_baseline_w + ratio_appliance * appliance_power

    # Нормалізуємо назад
    X_new = (X_shifted - mean) / scale
    return X_new.astype(np.float32)


def augment(
    features_dir: Path = FEATURES_DIR,
    baselines: list = None,
    augment_ratio: float = 0.3,
    random_seed: int = 42,
) -> None:
    """
    Додає синтетичні приклади з низьким baseline до train split.

    Args:
        baselines: список baseline значень (Вт) для аугментації
        augment_ratio: частка прикладів для аугментації (0.3 = 30%)
    """
    if baselines is None:
        baselines = [150.0, 250.0, 350.0, 500.0]

    print("=" * 60)
    print("[START] Аугментація даних для низького baseline")
    print(f"  Baselines: {baselines}")
    print(f"  Augment ratio: {augment_ratio:.0%}")
    print("=" * 60)

    # Завантажуємо параметри нормалізації
    with open(features_dir / "scaler_params.json") as f:
        params = json.load(f)

    feature_cols = params["feature_cols"]
    mean  = np.array(params["mean"],  dtype=np.float32)
    scale = np.array(params["scale"], dtype=np.float32)
    classes = params["classes"]

    # Завантажуємо train split
    train_data = np.load(features_dir / "train.npz")
    X_train = train_data["X"].astype(np.float32)
    y_train = train_data["y"]

    print(f"\n[1/3] Train: {X_train.shape}, класів: {len(np.unique(y_train))}")

    # Знаходимо індекс mean_power_global
    global_idx = feature_cols.index("mean_power_global")

    # Вибираємо прилади з HIGH baseline для аугментації
    # (тільки не-other класи з великим фоном)
    other_idx = classes.index("other")
    non_other_mask = y_train != other_idx

    # Денормалізований mean_power_global
    global_raw = X_train[:, global_idx] * scale[global_idx] + mean[global_idx]
    high_baseline_mask = global_raw > 800  # > 800W фону

    augment_mask = non_other_mask & high_baseline_mask
    X_aug_source = X_train[augment_mask]
    y_aug_source = y_train[augment_mask]

    print(f"[2/3] Прикладів для аугментації: {augment_mask.sum():,}")

    rng = np.random.default_rng(random_seed)
    n_aug = int(len(X_aug_source) * augment_ratio)

    X_augmented_list = []
    y_augmented_list = []

    for baseline in baselines:
        # Вибираємо випадкову підмножину
        idx = rng.choice(len(X_aug_source), min(n_aug, len(X_aug_source)),
                         replace=False)
        X_subset = X_aug_source[idx]
        y_subset = y_aug_source[idx]

        # Зсуваємо baseline
        X_shifted = shift_baseline(X_subset, feature_cols, mean, scale, baseline)

        # Додаємо невеликий шум
        noise = rng.normal(0, 0.02, X_shifted.shape).astype(np.float32)
        X_shifted = X_shifted + noise

        X_augmented_list.append(X_shifted)
        y_augmented_list.append(y_subset)

        print(f"  baseline={baseline:.0f}W: +{len(X_shifted):,} прикладів")

    X_aug = np.vstack(X_augmented_list).astype(np.float32)
    y_aug = np.concatenate(y_augmented_list)

    # Об'єднуємо з оригінальними даними
    X_new = np.vstack([X_train, X_aug]).astype(np.float32)
    y_new = np.concatenate([y_train, y_aug])

    # Перемішуємо
    perm = rng.permutation(len(X_new))
    X_new = X_new[perm]
    y_new = y_new[perm]

    print(f"\n[3/3] Зберігаємо оновлений train...")
    print(f"  Було:  {X_train.shape}")
    print(f"  Стало: {X_new.shape}")

    # Зберігаємо оригінальний train як backup
    backup_path = features_dir / "train_original.npz"
    if not backup_path.exists():
        np.savez_compressed(backup_path, X=X_train, y=y_train)
        print(f"  Backup → {backup_path}")

    np.savez_compressed(
        features_dir / "train.npz",
        X=X_new, y=y_new
    )
    print(f"  Збережено → {features_dir / 'train.npz'}")

    # Статистика по класах після аугментації
    print(f"\nРозподіл класів після аугментації (топ-10):")
    unique, counts = np.unique(y_new, return_counts=True)
    sorted_idx = counts.argsort()[::-1][:10]
    for i in sorted_idx:
        cls = classes[unique[i]]
        print(f"  {cls:<25} {counts[i]:>8,}  ({counts[i]/len(y_new)*100:.1f}%)")

    print(f"\n[DONE] Аугментація завершена. Тепер запускай: python scripts/run_train.py")
    print("=" * 60)


if __name__ == "__main__":
    augment(
        baselines=[150.0, 250.0, 350.0, 500.0],
        augment_ratio=0.5,
    )