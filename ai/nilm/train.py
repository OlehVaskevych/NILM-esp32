"""
train.py
========
Навчання NILM моделі на підготовлених фічах.

Архітектура: Random Forest Classifier
--------------------------------------
Чому RF для NILM:
- Табличні фічі (13 числових) → RF зазвичай краще нейронних мереж
- Інтерпретабельність: feature_importance показує які фічі важливі
- Стійкий до дисбалансу через class_weight='balanced'
- Швидке навчання: 755k × 13 → 2-5 хвилин на CPU
- Легко конвертується в правила для ESP32

Pipeline:
1. Завантажуємо train/val/test .npz
2. Навчаємо RandomForestClassifier з class_weight='balanced'
3. Оцінюємо на val і test (F1, precision, recall per class)
4. Зберігаємо модель як .pkl
5. Зберігаємо метрики як .json для звіту
"""
from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import joblib
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    classification_report,
    f1_score,
    confusion_matrix,
)
import xgboost as xgb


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
# Конфіг моделі
# ---------------------------------------------------------------------------

# XGBoost параметри
# Переваги над RF для NILM:
# - Краще справляється з нерівномірними класами
# - Менший розмір моделі при кращій якості
# - Підтримує sample_weight для балансування
XGB_PARAMS = {
    # Збільшили до 1200 — на 600 mlogloss ще падав (0.579 на ітерації 599)
    # early_stopping_rounds=80 зупинить якщо val не покращується 80 ітерацій
    "n_estimators":       1200,
    "max_depth":           6,
    "learning_rate":       0.1,
    "subsample":           0.8,
    "colsample_bytree":    0.8,
    "min_child_weight":   10,
    "gamma":               0.1,
    "reg_alpha":           0.1,
    "reg_lambda":          1.0,
    "n_jobs":             -1,
    "random_state":        42,
    "verbosity":           1,
    "eval_metric":         "mlogloss",
    # Зупиняємось якщо val mlogloss не покращується 50 ітерацій підряд
    "early_stopping_rounds": 80,
}

# RF залишаємо як fallback і для порівняння у звіті
RF_PARAMS = {
    "n_estimators":    100,
    "max_depth":        15,
    "min_samples_split": 20,
    "min_samples_leaf":  10,
    "class_weight":   "balanced",
    "max_features":   "sqrt",
    "n_jobs":           -1,
    "random_state":     42,
    "verbose":           1,
}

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
    "power_range_after",   # max-min після edge: чайник=рівний, пральна=коливання
    "std_ratio",           # std_after/std_before: стабільність сигналу
    "rise_time",           # секунд до піку: чайник=1-3с, пральна=5-15с
    "power_slope_after",   # нахил після edge: мікрохвильовка↓, холодильник↑
]


# ---------------------------------------------------------------------------
# Завантаження даних
# ---------------------------------------------------------------------------

def load_splits(features_dir: Path) -> Tuple[
    np.ndarray, np.ndarray,
    np.ndarray, np.ndarray,
    np.ndarray, np.ndarray,
    List[str],
]:
    """
    Завантажує train/val/test .npz і classes з scaler_params.json.
    Повертає X_train, y_train, X_val, y_val, X_test, y_test, class_names.
    """
    train = np.load(features_dir / "train.npz")
    val   = np.load(features_dir / "val.npz")
    test  = np.load(features_dir / "test.npz")

    X_train, y_train = train["X"], train["y"]
    X_val,   y_val   = val["X"],   val["y"]
    X_test,  y_test  = test["X"],  test["y"]

    # Назви класів зі збереженого scaler_params.json
    scaler_path = features_dir / "scaler_params.json"
    with open(scaler_path) as f:
        params = json.load(f)
    class_names: List[str] = params["classes"]

    _log(f"  Train : {X_train.shape}  унікальних класів: {len(np.unique(y_train))}")
    _log(f"  Val   : {X_val.shape}")
    _log(f"  Test  : {X_test.shape}")
    _log(f"  Класи : {class_names}")

    return X_train, y_train, X_val, y_val, X_test, y_test, class_names


# ---------------------------------------------------------------------------
# Оцінка
# ---------------------------------------------------------------------------

def evaluate(
    model: RandomForestClassifier,
    X: np.ndarray,
    y: np.ndarray,
    class_names: List[str],
    split_name: str,
) -> Dict:
    """
    Оцінює модель і повертає метрики у вигляді dict для збереження в JSON.
    """
    y_pred = model.predict(X)

    # Macro F1 — середнє по всіх класах без врахування їх розміру
    # Важливо для нерівномірних класів — показує якість на рідкісних
    macro_f1 = f1_score(y, y_pred, average="macro")

    # Weighted F1 — зважене по кількості прикладів
    weighted_f1 = f1_score(y, y_pred, average="weighted")

    # Accuracy
    accuracy = (y == y_pred).mean()

    _log(f"\n  [{split_name}] accuracy={accuracy:.4f}  "
         f"macro_F1={macro_f1:.4f}  weighted_F1={weighted_f1:.4f}")

    # Per-class метрики
    # labels — тільки класи що реально є у цьому split-і
    # це вирішує проблему коли val/test не містять всіх 20 класів
    present_labels = sorted(np.unique(np.concatenate([y, y_pred])))
    present_names  = [class_names[i] for i in present_labels]

    report = classification_report(
        y, y_pred,
        labels=present_labels,
        target_names=present_names,
        output_dict=True,
        zero_division=0,
    )

    # Красивий вивід per-class (всі 20 класів, відсутні показуємо як 0)
    _log(f"\n  {'Клас':<25} {'Precision':>10} {'Recall':>8} {'F1':>8} {'Підтримка':>12}")
    _log(f"  {'-'*65}")
    for cls in class_names:
        if cls in report:
            r = report[cls]
            _log(f"  {cls:<25} {r['precision']:>10.3f} {r['recall']:>8.3f} "
                 f"{r['f1-score']:>8.3f} {int(r['support']):>12,}")
        else:
            _log(f"  {cls:<25} {'—':>10} {'—':>8} {'—':>8} {'0':>12}")

    return {
        "split": split_name,
        "accuracy":    round(float(accuracy), 4),
        "macro_f1":    round(float(macro_f1), 4),
        "weighted_f1": round(float(weighted_f1), 4),
        "per_class":   {
            cls: {
                "precision": round(report[cls]["precision"], 4),
                "recall":    round(report[cls]["recall"], 4),
                "f1":        round(report[cls]["f1-score"], 4),
                "support":   int(report[cls]["support"]),
            }
            for cls in class_names
            if cls in report
        },
    }


def print_feature_importance(
    model,
    feature_cols: List[str],
) -> None:
    """Виводить важливість фічей — корисно для аналізу в БКР."""
    importances = model.feature_importances_
    indices = np.argsort(importances)[::-1]

    _log(f"\n  {'Фіча':<25} {'Важливість':>12}")
    _log(f"  {'-'*40}")
    for i in indices:
        _log(f"  {feature_cols[i]:<25} {importances[i]:>12.4f}")


# ---------------------------------------------------------------------------
# Головна функція
# ---------------------------------------------------------------------------

def train(
    features_dir: str,
    models_dir: str,
) -> Path:
    """
    Повний pipeline навчання.
    Повертає шлях до збереженої моделі.
    """
    total_start = time.time()
    feat_path   = Path(features_dir)
    model_path  = Path(models_dir)
    model_path.mkdir(parents=True, exist_ok=True)

    _log("=" * 60)
    _log("[START] NILM Model Training")
    _log(f"  Features dir : {feat_path}")
    _log(f"  Models dir   : {model_path}")
    _log(f"  XGB params   : n_estimators={XGB_PARAMS['n_estimators']}  "
         f"max_depth={XGB_PARAMS['max_depth']}  lr={XGB_PARAMS['learning_rate']}  "
         f"early_stopping={XGB_PARAMS['early_stopping_rounds']}")
    _log("=" * 60)

    # 1. Завантаження
    _log("\n[1/4] Завантажуємо дані ...")
    X_train, y_train, X_val, y_val, X_test, y_test, class_names = load_splits(feat_path)

    # 2. Навчання
    _log(f"\n[2/4] Навчаємо Random Forest ...")
    _log(f"  {XGB_PARAMS['n_estimators']} дерев × {X_train.shape[1]} фічей × "
         f"{X_train.shape[0]:,} прикладів")
    _log(f"  sample_weight='balanced' → компенсуємо дисбаланс класів")
    _log(f"  n_jobs=-1 → використовуємо всі ядра CPU")
    _log(f"  eval_set=val → early stopping якщо доступно")

    # Обчислюємо sample_weight для балансування класів
    # XGBoost не має вбудованого class_weight='balanced' як RF
    # Тому вручну рахуємо вагу кожного прикладу
    from sklearn.utils.class_weight import compute_sample_weight
    sample_weights = compute_sample_weight("balanced", y_train)

    model = xgb.XGBClassifier(**XGB_PARAMS)
    t0 = time.time()
    model.fit(
        X_train, y_train,
        sample_weight=sample_weights,
        eval_set=[(X_val, y_val)],
        verbose=50,  # прогрес кожні 50 дерев
        # early_stopping_rounds вже в XGB_PARAMS
    )
    best_iter = model.best_iteration
    _log(f"  Best iteration: {best_iter} (з 1200 можливих)")
    train_time = time.time() - t0
    _log(f"  Навчання завершено за {_fmt_sec(train_time)}")

    # 3. Оцінка
    _log("\n[3/4] Оцінка моделі ...")
    metrics = {}

    _log("\n--- Validation set ---")
    metrics["val"]  = evaluate(model, X_val,  y_val,  class_names, "val")

    _log("\n--- Test set ---")
    metrics["test"] = evaluate(model, X_test, y_test, class_names, "test")

    _log("\n--- Feature importance ---")
    print_feature_importance(model, FEATURE_COLS)

    # 4. Збереження
    _log("\n[4/4] Зберігаємо ...")

    # Модель
    pkl_path = model_path / "nilm_rf_model.pkl"
    joblib.dump(model, pkl_path)
    size_mb = pkl_path.stat().st_size / 1_048_576
    _log(f"  Модель → {pkl_path}  [{size_mb:.1f} MB]")

    # Метрики для звіту
    metrics["train_time_sec"] = round(train_time, 1)
    metrics["model_params"]   = {k: v for k, v in XGB_PARAMS.items() if k != "verbosity"}
    metrics["n_train"]        = int(X_train.shape[0])
    metrics["n_val"]          = int(X_val.shape[0])
    metrics["n_test"]         = int(X_test.shape[0])
    metrics["classes"]        = class_names
    metrics["feature_cols"]   = FEATURE_COLS
    metrics["feature_importance"] = {
        FEATURE_COLS[i]: round(float(model.feature_importances_[i]), 6)
        for i in range(len(FEATURE_COLS))
    }

    metrics_path = model_path / "metrics.json"
    with open(metrics_path, "w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=2, ensure_ascii=False)
    _log(f"  Метрики → {metrics_path}")

    _log(f"\n[DONE] Загальний час: {_fmt_sec(time.time() - total_start)}")
    _log("=" * 60)

    return pkl_path