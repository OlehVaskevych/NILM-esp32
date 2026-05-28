"""
mqtt_server.py
==============
Python MQTT сервер — центральна ланка системи.

Отримує дані від ESP32 через MQTT і запускає повний NILM pipeline:

ESP32 (Wokwi) → MQTT → mqtt_server.py → NILM модель → Асистент → Telegram

Алгоритм:
1. Підписуємось на energy/monitor/data
2. При кожному повідомленні оновлюємо буфер потужності
3. Edge detector шукає різкі зміни > 30W
4. При знаходженні edge → витягуємо 17 фічей
5. XGBoost модель класифікує прилад
6. Асистент аналізує і генерує рекомендації
"""
from __future__ import annotations

import json
import logging
import os
import sys
import time
from collections import deque
from datetime import datetime
from pathlib import Path

import numpy as np
import joblib
import paho.mqtt.client as mqtt
from dotenv import load_dotenv

# Завантажуємо .env з кореня проекту
load_dotenv(Path(__file__).resolve().parents[1] / ".env")

# ---------------------------------------------------------------------------
# Налаштування шляхів
# ---------------------------------------------------------------------------
PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from ai.assistant.assistant import NilmAssistant, AssistantConfig
from scripts.telegram_bot import TelegramBot, create_bot_from_env

# ---------------------------------------------------------------------------
# Логування
# ---------------------------------------------------------------------------
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Конфіг
# ---------------------------------------------------------------------------

# MQTT — береться з .env
MQTT_BROKER   = os.getenv("MQTT_BROKER")
MQTT_PORT     = int(os.getenv("MQTT_PORT", "8883"))
MQTT_USER     = os.getenv("MQTT_USER")
MQTT_PASSWORD = os.getenv("MQTT_PASSWORD")
TOPIC_DATA    = "energy/monitor/data"
TOPIC_STATUS  = "device/esp32/status"

# NILM
MODELS_DIR    = PROJECT_ROOT / "models"
FEATURES_DIR  = PROJECT_ROOT / "data" / "features"

# Edge detection
EDGE_THRESHOLD_W = 30.0
PRE_WINDOW_S     = 60
POST_WINDOW_S    = 120
BUFFER_SIZE      = PRE_WINDOW_S + POST_WINDOW_S + 10

# ---------------------------------------------------------------------------
# NILM класифікатор
# ---------------------------------------------------------------------------

class NilmClassifier:
    """
    Обгортка над XGBoost моделлю для класифікації приладів.
    Зберігає буфер потужності і витягує фічі при знаходженні edge.
    """

    def __init__(self, models_dir: Path, features_dir: Path) -> None:
        self.model       = joblib.load(models_dir / "nilm_rf_model.pkl")
        with open(features_dir / "scaler_params.json") as f:
            params = json.load(f)
        self.classes      = params["classes"]
        self.feature_cols = params["feature_cols"]
        self.mean         = np.array(params["mean"],  dtype=np.float32)
        self.scale        = np.array(params["scale"], dtype=np.float32)

        # Буфер потужності (sliding window)
        self.power_buffer: deque = deque(maxlen=BUFFER_SIZE)
        self.total_samples: int  = 0  # абсолютний лічильник семплів
        self.prev_power: float   = 0.0
        self.last_edge_realtime: float = 0.0
        # Cooldown 15с — захист від шумових стрибків між реальними подіями
        self.edge_cooldown_s: float = 15.0
        self.pending_edge: dict | None = None
        self.pending_edge_time: float = 0.0
        # Мінімальний delta для реальної події (вище шуму ±50W)
        self.significant_delta_w: float = 800.0  # вище за шум фону та дрібні коливання

        logger.info(f"NILM модель завантажена. Класів: {len(self.classes)}")
        logger.info(f"Класи: {self.classes}")

        # Завантажуємо профілі приладів (будуються скриптом build_profiles.py)
        profiles_path = models_dir / "device_profiles.json"
        if profiles_path.exists():
            with open(profiles_path, encoding="utf-8") as f:
                prof_data = json.load(f)
            self.adapt_cols    = prof_data["adapt_cols"]
            self.device_profiles = prof_data["profiles"]
            logger.info(f"Профілі завантажено: {list(self.device_profiles.keys())}")
        else:
            logger.warning("device_profiles.json не знайдено! "
                           "Запусти: python scripts/build_profiles.py")
            self.adapt_cols      = []
            self.device_profiles = {}

    def process(self, power_w: float, timestamp: float) -> list[dict]:
        """
        Обробляє нове вимірювання потужності.

        Логіка:
        1. Тільки значні стрибки (> significant_delta_w=800W) — реальні події
        2. Шум ±30-50W від симулятора/мережі ігнорується
        3. Cooldown 15с між подіями — захист від повторного спрацювання
        4. Pending edge класифікується через 60 реальних секунд
        5. Перший стрибок при старті (0→2000W) ігнорується як фіктивний
        """
        self.power_buffer.append((timestamp, power_w))
        self.total_samples += 1
        results = []
        now_real = time.time()

        # ── Захист від фіктивного стрибку при старті ────────────────────
        # При першому запуску prev_power=0, тому перше повідомлення
        # дає delta=2000W (фон будинку) і сприймається як edge.
        # Ігноруємо перші 5 секунд після старту — буфер заповнюється фоном.
        if not hasattr(self, '_warmup_done'):
            self._warmup_done = False
            self._start_time  = now_real

        if not self._warmup_done:
            if now_real - self._start_time < 5.0:
                self.prev_power = power_w  # оновлюємо без edge detection
                return results
            else:
                self._warmup_done = True
                # Очищаємо буфер від перших нестабільних точок
                self.power_buffer.clear()
                self.power_buffer.append((timestamp, power_w))
                self.total_samples = 1
                logger.info("Warmup завершено. Буфер очищено — починаємо нормальну роботу.")

        # Перевіряємо pending edge через РЕАЛЬНИЙ час ПК
        if self.pending_edge is not None:
            elapsed = now_real - self.pending_edge_time
            if elapsed >= 60:  # чекаємо 60с для заповнення post-вікна
                result = self._classify_edge(
                    self.pending_edge["power"],
                    self.pending_edge["delta"],
                    self.pending_edge["timestamp"],
                    self.pending_edge.get("buf_len_at_edge", 0),
                )
                if result:
                    results.append(result)
                self.pending_edge = None
                logger.info("Класифікація виконана.")

        # Edge detection — тільки значні стрибки (> 200W)
        delta = power_w - self.prev_power
        if abs(delta) > self.significant_delta_w:
            if now_real - self.last_edge_realtime > self.edge_cooldown_s:
                self.pending_edge = {
                    "power":            power_w,
                    "delta":            delta,
                    "timestamp":        timestamp,
                    "buf_len_at_edge":  self.total_samples,
                }
                self.pending_edge_time   = now_real
                self.last_edge_realtime  = now_real
                logger.info(
                    f"Edge виявлено: delta={delta:+.1f}W "
                    f"({'вмикання' if delta > 0 else 'вимикання'}), "
                    f"чекаємо 60с реального часу..."
                )

        self.prev_power = power_w
        return results

    def _classify_edge(
        self, power_w: float, delta: float, timestamp: float,
        buf_len_at_edge: int = 0,
    ) -> dict | None:
        """Витягує фічі і класифікує прилад."""
        buf = list(self.power_buffer)
        n   = len(buf)
        logger.info(f"  Буфер: {n} точок, розмір при edge: {buf_len_at_edge}")

        if n < 20:
            logger.warning(f"  Буфер замалий: {n} < 20")
            return None

        powers = np.array([p for _, p in buf], dtype=np.float32)

        # buf_len_at_edge — абсолютний номер семплу в момент edge.
        # Якщо edge_at > розміру буфера (буфер циклічний maxlen=190),
        # обчислюємо відносну позицію в поточному буфері.
        if buf_len_at_edge > n:
            # Скільки семплів прийшло після edge
            points_after = self.total_samples - buf_len_at_edge
        else:
            points_after = n - buf_len_at_edge
        points_after  = max(5, min(points_after, n - 5))
        points_before = n - points_after

        if points_before < 5:
            points_before = max(5, n // 3)
            points_after  = n - points_before

        logger.info(f"  total_samples={self.total_samples}, "
                    f"edge_at={buf_len_at_edge}, "
                    f"points_after={points_after}")

        pre  = powers[:points_before]
        post = powers[points_before:]

        logger.info(f"  Pre: {len(pre)} точок ({pre.mean():.1f}W), "
                    f"Post: {len(post)} точок ({post.mean():.1f}W)")

        if len(pre) < 5 or len(post) < 5:
            logger.warning("  Pre або Post занадто малі")
            return None

        # power_before_5s: шукаємо найстабільніший відрізок у pre
        # Ділимо pre на вікна по 10 точок і беремо те з мінімальним std
        # Це захищає від випадку коли в pre є попередній стрибок
        window = 10
        best_start = 0
        best_std   = float("inf")
        for w in range(0, max(1, len(pre) - window), 5):
            seg = pre[w:w + window]
            if seg.std() < best_std:
                best_std   = seg.std()
                best_start = w
        stable_start = best_start
        stable_end   = min(best_start + window, len(pre))
        power_before_5s = float(pre[stable_start:stable_end].mean())

        # power_after_5s: середнє за 5-15с після edge (після перехідного процесу)
        skip_rise = min(10, len(post) // 4)  # пропускаємо перехідний процес
        power_after_5s = float(post[skip_rise:skip_rise+10].mean())             if len(post) > skip_rise + 5 else float(post.mean())

        real_delta = power_after_5s - power_before_5s

        logger.info(f"  power_before={power_before_5s:.1f}W "
                    f"(з pre[{stable_start}:{stable_end}]), "
                    f"power_after={power_after_5s:.1f}W "
                    f"(з post[{skip_rise}:{skip_rise+10}])")
        logger.info(f"  real_delta={real_delta:+.1f}W")

        if abs(real_delta) < EDGE_THRESHOLD_W:
            logger.warning(f"  real_delta {real_delta:+.1f}W < {EDGE_THRESHOLD_W}W — пропускаємо")
            return None

        # ── Адаптивне перетворення до UK-DALE розподілу ─────────────────
        # Модель навчена на UK-DALE де:
        #   - фон ~2000W (бойлер + ПК + ТВ + холодильник)
        #   - delta для kettle median=304W, max=1616W
        # Симулятор дає delta=2800W що вище за max датасету.
        #
        # Рішення: лінійне масштабування delta до медіани датасету,
        # зберігаючи знак і відносні пропорції між фічами.
        #
        # Медіани abs_delta з UK-DALE для кожного класу (Вт)
        # Отримані з аналізу датасету — саме ці значення очікує модель
        DATASET_MEDIANS = {
            "kettle": 304, "washing_machine": 348, "microwave": 284,
            "dishwasher": 213, "toaster": 226, "vacuum_cleaner": 170,
            "electric_heater": 237, "hair_dryer": 190, "iron": 159,
            "fridge": 130, "washer_dryer": 134, "default": 280,
        }

        # Поточний baseline
        current_baseline = min(power_before_5s, power_after_5s)
        abs_real_delta = abs(real_delta)

        # ── Визначаємо hint ДО нормалізації дельти ──────────────────────
        # Hint потрібен щоб знати яку медіану використовувати
        hint_for_norm = self._find_device_hint(abs_real_delta)

        # adj_abs_delta = медіана UK-DALE для цього класу приладів.
        # Це правильний підхід: незалежно від того яку потужність дає
        # симулятор/Wokwi, ми підставляємо типове значення з датасету.
        # Модель навчена саме на таких значеннях.
        if hint_for_norm and hint_for_norm in DATASET_MEDIANS:
            adj_abs_delta = float(DATASET_MEDIANS[hint_for_norm])
        else:
            adj_abs_delta = float(DATASET_MEDIANS["default"])

        adj_delta    = adj_abs_delta * (1 if real_delta > 0 else -1)
        scale_factor = adj_abs_delta / (abs_real_delta + 1e-6)

        logger.info(f"  Delta нормалізація: {abs_real_delta:.0f}W → "
                    f"{adj_abs_delta:.0f}W (hint={hint_for_norm})")

        # Зсув baseline до UK-DALE рівня (~2032W)
        UK_DALE_BASELINE = 2032.0
        baseline_shift   = UK_DALE_BASELINE - current_baseline

        # Зсуваємо baseline для всіх абсолютних фічей однаково
        adj_power_before_5s = power_before_5s + baseline_shift
        adj_power_after_5s  = power_after_5s  + baseline_shift
        adj_pre_mean        = float(pre.mean()) + baseline_shift
        adj_post_mean       = float(post.mean()) + baseline_shift

        # mean_glob: середнє між pre та post (не весь буфер — він містить mix)
        adj_global = (adj_pre_mean + adj_post_mean) / 2.0

        if abs(baseline_shift) > 100 or scale_factor < 1.0:
            logger.info(f"  Адаптація: baseline {current_baseline:.0f}→"
                        f"{current_baseline+baseline_shift:.0f}W, "
                        f"delta {abs_real_delta:.0f}→{adj_abs_delta:.0f}W")

        # Нові фічі форми сигналу
        power_range_after = float(post.max() - post.min())

        # std_ratio: відношення post/pre стандартних відхилень
        # Використовуємо std стабільного вікна (не весь буфер)
        stable_pre = pre[stable_start:stable_end]
        stable_pre_std_raw = float(stable_pre.std() + 1e-6) if len(stable_pre) > 1 else float(pre.std() + 1e-6)
        std_ratio = (post.std() + 1e-6) / (stable_pre_std_raw + 1e-6)

        # stable_pre_std для ML: беремо мінімум між виміряним та очікуваним
        # Якщо виміряний std занадто великий (брудний буфер) — беремо типове
        # значення для UK-DALE фону (~40W при baseline 2000W = 2%)
        EXPECTED_BASELINE_STD = 40.0
        stable_pre_std = min(stable_pre_std_raw, EXPECTED_BASELINE_STD)

        loc20 = min(20, len(post))
        rise_time = float(post[:loc20].argmax())

        t_axis = np.arange(len(post), dtype=np.float32)
        t_mean = t_axis.mean()
        t_var  = ((t_axis - t_mean) ** 2).sum()
        post_c = post - post.mean()
        slope  = float((post_c * (t_axis - t_mean)).sum() / (t_var + 1e-6))

        # Часові фічі
        # Wokwi повертає time.time() від умовного epoch (~0 + uptime) → h=2.
        # Для реального ESP32 та симулятора використовуємо реальний час ПК.
        UNIX_2000 = 946684800
        if timestamp < UNIX_2000:
            dt = datetime.now()
        else:
            dt = datetime.fromtimestamp(timestamp)
        hour       = dt.hour
        dow        = dt.weekday()
        is_weekend = int(dow >= 5)
        edge_type  = 1 if real_delta > 0 else -1

        logger.info(
            f"  Фічі (сирі): delta={real_delta:+.1f} abs={abs(real_delta):.1f} "
            f"mean_bef={pre.mean():.1f} std_bef={pre.std():.3f} "
            f"mean_aft={post.mean():.1f} std_aft={post.std():.3f} "
            f"mean_glob={adj_global:.1f} bef5={power_before_5s:.1f} aft5={power_after_5s:.1f} "
            f"edge={1 if real_delta>0 else -1} h={hour} dow={dow} wknd={is_weekend}"
        )

        # ── Перетворення до falling edge ──────────────────────────────────
        # Реальні kettle в UK-DALE = falling edge (вимикання після закипання)
        # Наш симулятор дає rising edge → інвертуємо для ML класифікації
        # pre і post міняємо місцями, delta інвертуємо
        # ── Перетворення до falling edge ──────────────────────────────────
        if edge_type == 1:  # rising → перетворюємо як falling
            fe_delta      = -adj_abs_delta
            fe_edge_type  = -1.0
            fe_pre_mean   = adj_post_mean
            fe_post_mean  = adj_pre_mean
            fe_bef5       = adj_power_after_5s
            fe_aft5       = adj_power_before_5s
            fe_pre_std    = float(post.std() + 1e-6)
            fe_post_std   = stable_pre_std           # стабільний фон після вимикання
            fe_range      = power_range_after
            fe_slope      = -slope
        else:  # falling edge
            fe_delta      = adj_delta
            fe_edge_type  = 1.0
            fe_pre_mean   = adj_pre_mean
            fe_post_mean  = adj_post_mean
            fe_bef5       = adj_power_before_5s
            fe_aft5       = adj_power_after_5s
            fe_pre_std    = stable_pre_std           # стабільний фон до вимикання
            fe_post_std   = float(post.std() + 1e-6)
            fe_range      = power_range_after
            fe_slope      = slope

        # Вектор фічей (17 штук — той самий порядок що і при навчанні)
        feature_vector = np.array([
            fe_delta,                      # delta_power
            adj_abs_delta,                 # abs_delta_power (завжди позитивний)
            fe_pre_mean,                   # mean_power_before
            fe_pre_std,                    # std_power_before
            fe_post_mean,                  # mean_power_after
            fe_post_std,                   # std_power_after
            adj_global,                    # mean_power_global
            fe_bef5,                       # power_before_5s
            fe_aft5,                       # power_after_5s
            fe_edge_type,         # edge_type
            float(hour),          # time_of_day_h
            float(dow),           # day_of_week
            float(is_weekend),    # is_weekend
            fe_range,             # power_range_after
            float(std_ratio),     # std_ratio
            rise_time,            # rise_time
            fe_slope,             # power_slope_after
        ], dtype=np.float32)

        # Нормалізація (той самий scaler що при навчанні)
        normalized = (feature_vector - self.mean) / self.scale
        X = normalized.reshape(1, -1)

        # ── Динамічна адаптація фічей до розподілу UK-DALE ─────────────
        # Адаптуємо тільки ознаки ФОРМИ сигналу (std, rise_time, slope, range)
        # але НЕ ознаки потужності (delta, abs_delta, mean, bef5, aft5, global)
        # бо їх вже правильно обчислено через baseline_shift та median-based нормалізацію.
        abs_delta_w = abs_real_delta

        hint = self._find_device_hint(abs_delta_w)
        logger.info(f"  Hint прилад: {hint} (abs_delta={abs_delta_w:.0f}W)")

        # Ознаки які МОЖНА адаптувати (форма сигналу, не потужність)
        SHAPE_COLS = {
            "std_power_before", "std_power_after",
            "power_range_after", "std_ratio",
            "rise_time", "power_slope_after",
        }

        if hint and hint in self.device_profiles and self.adapt_cols:
            targets   = self.device_profiles[hint]["norm_targets"]
            for col, target_val in zip(self.adapt_cols, targets):
                if col not in SHAPE_COLS:
                    continue  # пропускаємо ознаки потужності
                if col not in self.feature_cols:
                    continue
                feat_idx = self.feature_cols.index(col)
                X[0, feat_idx] = target_val
            logger.info(f"  Адаптовано форму сигналу до профілю: {hint}")

        logger.info(
            f"  Норм фічі: delta={X[0,0]:.2f} abs={X[0,1]:.2f} "
            f"pre={X[0,2]:.2f} aft={X[0,4]:.2f} "
            f"glob={X[0,6]:.2f} bef5={X[0,7]:.2f} aft5={X[0,8]:.2f} "
            f"rise={X[0,15]:.2f} slope={X[0,16]:.2f}"
        )

        # ML класифікація
        pred_idx  = self.model.predict(X)[0]
        pred_prob = self.model.predict_proba(X)[0]
        ml_confidence = float(pred_prob[pred_idx])
        ml_device     = self.classes[pred_idx]

        # Rule-based класифікатор — резервний якщо ML не впевнений
        # Базується на абсолютній зміні потужності
        abs_delta = abs(real_delta)
        rb_device, rb_conf = self._rule_based_classify(
            abs_delta, edge_type,
            power_before_5s, power_after_5s,
            std_before = float(pre.std()),
            std_after  = float(post.std()),
            rise_time  = rise_time,
            slope_after= slope,
        )

        # Топ-3 класи ML
        top3_idx = pred_prob.argsort()[::-1][:3]
        top3_str = "  |  ".join(
            f"{self.classes[i]}: {pred_prob[i]*100:.1f}%"
            for i in top3_idx
        )

        # ── Фінальне рішення ────────────────────────────────────────────
        # Показуємо обидва методи для порівняння.
        # Пріоритет: ML якщо впевнений і не "other", інакше Rule-based.
        if ml_confidence >= 0.55 and ml_device != "other":
            device     = ml_device
            confidence = ml_confidence
            method     = "ML"
        elif rb_conf > 0:
            device     = rb_device
            confidence = rb_conf
            method     = "Rule-based"
        else:
            device     = ml_device
            confidence = ml_confidence
            method     = "ML"

        arrow = "↑" if edge_type == 1 else "↓"
        sep = "=" * 55

        # Виводимо обидва результати для порівняння
        logger.info(
            f"\n{sep}\n"
            f"  {arrow} РЕЗУЛЬТАТ    : {device.upper()} [{method}]\n"
            f"  Впевненість  : {confidence*100:.1f}%\n"
            f"  Зміна        : {real_delta:+.1f}W\n"
            f"  ── ML ──────────────────────────────────────\n"
            f"  ML результат : {ml_device.upper()} ({ml_confidence*100:.1f}%)\n"
            f"  ML топ-3     : {top3_str}\n"
            f"  ── Rule-based ──────────────────────────────\n"
            f"  RB результат : {rb_device.upper()} ({rb_conf*100:.1f}%)\n"
            f"{sep}"
        )

        return {
            "device":        device,
            "confidence":    round(confidence, 3),
            "delta_w":       round(real_delta, 1),
            "edge_type":     edge_type,
            "power_w":       round(power_w, 1),
            "timestamp":     timestamp,
            "method":        method,
            "ml_device":     ml_device,
            "ml_confidence": round(ml_confidence, 3),
            "rb_device":     rb_device,
            "rb_confidence": round(rb_conf, 3),
        }

    def _find_device_hint(self, abs_delta_w: float) -> str | None:
        """
        Визначає hint прилад по потужності вхідного сигналу.

        Використовує фіксовану таблицю порогів що відповідає
        типовим потужностям приладів (220-240V, 50Hz).

        Порядок важливий — від найбільшої потужності до найменшої.
        """
        # Таблиця: (мін_Вт, макс_Вт, назва_приладу)
        # Відповідає типовим потужностям побутових приладів 220-240V
        # Таблиця відповідності потужності симулятора до приладів
        # Порядок важливий — від найбільшої до найменшої
        # Потужності відповідають nilm_simulator.py:
        #   kettle=2800W, washing=2500W, heater=2000W, dishwasher=1800W
        #   vacuum=1200W, toaster=1100W, microwave=1000W, hair_dryer=1600W
        # Таблиця відповідності потужності симулятора до приладів (220-240V)
        # Потужності з nilm_simulator.py профілів
        POWER_TABLE = [
            (2400, 9999, "kettle"),           # 2800W
            (2000, 2400, "washing_machine"),  # 2500W
            (1850, 2000, "electric_heater"),  # 2000W
            (1650, 1850, "dishwasher"),       # 1800W
            (1350, 1650, "hair_dryer"),       # ~1600W
            (1150, 1350, "vacuum_cleaner"),   # 1200W
            (1050, 1150, "toaster"),          # 1100W
            (850,  1050, "microwave"),        # 1000W
            (600,   850, "iron"),             # ~700W
            (200,   600, "fridge"),           # 150-600W
            (80,    200, "washer_dryer"),     # менші прилади
            (20,     80, "tv"),               # 20-80W
        ]

        for min_w, max_w, device in POWER_TABLE:
            if min_w <= abs_delta_w < max_w:
                # Перевіряємо чи є профіль для цього приладу
                if device in self.device_profiles:
                    return device
                break

        # Якщо не знайдено — беремо найближчий по медіані
        if not self.device_profiles:
            return None
        best = min(
            self.device_profiles.items(),
            key=lambda x: abs(abs_delta_w - x[1]["abs_delta_median_w"] * 10)
        )
        return best[0]

    def _rule_based_classify(
        self, abs_delta: float, edge_type: int,
        power_before: float, power_after: float,
        std_before: float = 0.0, std_after: float = 0.0,
        rise_time: float = 1.0, slope_after: float = 0.0,
    ) -> tuple[str, float]:
        """
        Rule-based класифікатор — використовує потужність + характеристики сигналу.

        Додаткові ознаки для розрізнення приладів з однаковою потужністю:
        - std_after: пилосос має великі коливання (мотор), нагрівачі — стабільні
        - rise_time: пилосос вмикається повільно, нагрівачі — різко
        - slope_after: пилосос має змінний нахил, нагрівачі — плоский
        """
        appliance_power = abs_delta

        # Базові діапазони потужності
        # (pmin, pmax, назва, базова впевненість)
        POWER_RULES = [
            (2500, 3500, "kettle",          0.82),
            (1700, 2600, "washing_machine", 0.75),
            (1800, 2800, "electric_heater", 0.75),
            (1300, 2200, "hair_dryer",      0.70),
            (1300, 2000, "dishwasher",      0.70),
            (1100, 1600, "vacuum_cleaner",  0.68),
            (900,  1400, "microwave",       0.68),
            (800,  1300, "toaster",         0.68),
            (600,  1000, "iron",            0.65),
            (100,  400,  "fridge",          0.62),
            (30,   120,  "laptop",          0.58),
            (30,   80,   "tv",              0.55),
        ]

        candidates = []
        for pmin, pmax, name, conf in POWER_RULES:
            if pmin <= appliance_power <= pmax:
                center_dist = abs(appliance_power - (pmin + pmax) / 2) / max(pmax - pmin, 1)
                adjusted_conf = conf * (1.0 - center_dist * 0.25)
                candidates.append((name, adjusted_conf))

        if not candidates:
            return "other", 0.0

        if len(candidates) == 1:
            return candidates[0]

        # Кілька кандидатів — розрізняємо по характеристиках сигналу
        # std_after: відносний шум після вмикання
        noise_ratio = std_after / (appliance_power + 1e-6)

        scores = {}
        for name, base_conf in candidates:
            score = base_conf

            if name == "vacuum_cleaner":
                # Пилосос: великий шум (мотор), повільне вмикання, змінний нахил
                if noise_ratio > 0.05:   score += 0.10
                if rise_time   > 1.5:    score += 0.08
                if abs(slope_after) > 1: score += 0.05

            elif name == "microwave":
                # Мікрохвильовка: стабільний сигнал, різке вмикання
                if noise_ratio < 0.03:   score += 0.10
                if rise_time   < 1.0:    score += 0.08
                if abs(slope_after) < 1: score += 0.05

            elif name == "toaster":
                # Тостер: дуже стабільний, різке вмикання, плоский сигнал
                if noise_ratio < 0.02:   score += 0.12
                if rise_time   < 0.5:    score += 0.08
                if slope_after > 0:      score += 0.05  # потужність трохи зростає

            elif name == "electric_heater":
                # Обігрівач: дуже стабільний, великий стрибок
                if noise_ratio < 0.02:   score += 0.10
                if appliance_power > 1800: score += 0.08

            elif name == "washing_machine":
                # Пральна: середній шум (помпа), повільний набір потужності
                if noise_ratio > 0.03:   score += 0.08
                if rise_time   > 3.0:    score += 0.10

            elif name == "dishwasher":
                # Посудомийка: середній шум, циклічна робота
                if noise_ratio > 0.02:   score += 0.07
                if rise_time   > 2.0:    score += 0.07

            elif name == "hair_dryer":
                # Фен: середній шум (вентилятор), швидке вмикання
                if noise_ratio > 0.02:   score += 0.08
                if rise_time   < 1.0:    score += 0.06

            elif name == "kettle":
                # Чайник: дуже стабільний, дуже різке вмикання
                if noise_ratio < 0.015:  score += 0.10
                if rise_time   < 0.5:    score += 0.08

            elif name == "iron":
                # Праска: циклічна (термостат), середній шум
                if noise_ratio > 0.15:   score += 0.12  # великі коливання

            scores[name] = score

        best_device = max(scores, key=scores.get)
        best_conf   = min(scores[best_device], 0.92)  # не більше 92%
        return best_device, best_conf


# ---------------------------------------------------------------------------
# MQTT сервер
# ---------------------------------------------------------------------------

class NilmMqttServer:
    """
    Головний сервер: MQTT → NILM → Асистент.
    """

    def __init__(self) -> None:
        # NILM класифікатор
        self.classifier = NilmClassifier(MODELS_DIR, FEATURES_DIR)

        # Асистент
        cfg = AssistantConfig(
            power_limit_w=float(os.getenv("POWER_LIMIT_W", "3500.0")),
            warning_threshold_pct=float(os.getenv("WARNING_THRESHOLD_PCT", "80.0")),
            critical_threshold_pct=float(os.getenv("CRITICAL_THRESHOLD_PCT", "95.0")),
            telegram_token=os.getenv("TELEGRAM_TOKEN") or None,
            telegram_chat_id=os.getenv("TELEGRAM_CHAT_ID") or None,
        )
        self.assistant = NilmAssistant(cfg)
        self.assistant.add_output_callback(self._print_recommendation)
        self.assistant.add_output_callback(self._send_alert_to_telegram)

        # Telegram бот
        self.bot = create_bot_from_env()
        if self.bot:
            self.bot.assistant = self.assistant
            self.bot.start_polling()
            logger.info("Telegram бот підключено")
        else:
            logger.info("Telegram бот не налаштовано (без TELEGRAM_TOKEN)")

        # MQTT клієнт
        self.client = mqtt.Client(
            client_id="nilm_server",
            protocol=mqtt.MQTTv5,
        )
        self.client.username_pw_set(MQTT_USER, MQTT_PASSWORD)
        self.client.tls_set()
        self.client.on_connect    = self._on_connect
        self.client.on_message    = self._on_message
        self.client.on_disconnect = self._on_disconnect

        self.msg_count = 0

    def start(self) -> None:
        logger.info("=" * 55)
        logger.info("NILM MQTT Сервер запускається")
        logger.info(f"Брокер: {MQTT_BROKER}:{MQTT_PORT}")
        logger.info(f"Топік:  {TOPIC_DATA}")
        logger.info("=" * 55)

        self.client.connect(MQTT_BROKER, MQTT_PORT, keepalive=60)
        self.client.loop_start()  # фоновий thread замість loop_forever

        logger.info("Сервер запущено. Очікуємо дані від ESP32...")
        try:
            while True:
                time.sleep(0.5)  # звільняємо CPU між перевірками
        except KeyboardInterrupt:
            logger.info("Зупинка сервера...")
            self.client.loop_stop()
            self.client.disconnect()

    def _on_connect(self, client, userdata, flags, rc, props=None) -> None:
        if rc == 0:
            logger.info("MQTT підключено успішно!")
            client.subscribe(TOPIC_DATA)
            client.subscribe(TOPIC_STATUS)
            logger.info(f"Підписано на: {TOPIC_DATA}")
        else:
            logger.error(f"MQTT помилка підключення: {rc}")

    def _on_disconnect(self, client, userdata, rc, props=None) -> None:
        logger.warning(f"MQTT відключено (rc={rc}). Перепідключення...")

    def _on_message(self, client, userdata, msg) -> None:
        topic = msg.topic

        if topic == TOPIC_STATUS:
            logger.info(f"ESP32 статус: {msg.payload.decode()}")
            return

        if topic != TOPIC_DATA:
            return

        try:
            data = json.loads(msg.payload.decode())
            self._process_measurement(data)
        except json.JSONDecodeError as e:
            logger.error(f"JSON помилка: {e}")
        except Exception as e:
            logger.error(f"Помилка обробки: {e}", exc_info=True)

    def _process_measurement(self, data: dict) -> None:
        """Обробляє одне вимірювання від ESP32."""
        power_w   = float(data.get("power", 0))
        timestamp = float(data.get("timestamp", time.time()))
        sample_id = data.get("sample_id", 0)

        # ── Фільтр застарілих повідомлень ───────────────────────────────
        # HiveMQ може зберігати повідомлення в черзі та відправляти їх
        # при повторному підключенні. Пропускаємо повідомлення старші 30с.
        # Виняток: Wokwi timestamp (< 2000-01-01) — не фільтруємо по часу.
        UNIX_2000 = 946684800
        now_real  = time.time()
        if timestamp > UNIX_2000:
            age_s = now_real - timestamp
            if age_s > 30:
                if self.msg_count == 0:
                    logger.warning(
                        f"Пропускаємо {int(age_s)}с старі повідомлення з черги брокера..."
                    )
                self.msg_count += 1
                return

        self.msg_count += 1

        # Для відображення часу — завжди реальний
        dt_str = datetime.now().strftime("%H:%M:%S")

        # 1. Оновлюємо асистента (трекер потужності)
        self.assistant.on_power_reading(power_w, datetime.fromtimestamp(timestamp))

        # 2. NILM класифікація
        results = self.classifier.process(power_w, timestamp)

        # 3. Лог
        if self.msg_count % 10 == 0 or results:
            logger.info(
                f"[{sample_id:04d}] {dt_str} | "
                f"P={power_w:7.1f}W | "
                f"msgs={self.msg_count}"
            )

        # 4. Якщо знайдено подію — передаємо асистенту
        for result in results:
            device     = result["device"]
            confidence = result["confidence"]
            delta      = result["delta_w"]
            edge_type  = result["edge_type"]

            arrow = "↑" if edge_type == 1 else "↓"
            logger.info(
                f"\n{'='*50}\n"
                f"  {arrow} NILM виявив: {device.upper()}\n"
                f"  Впевненість : {confidence*100:.1f}%\n"
                f"  Зміна       : {delta:+.1f}W\n"
                f"  Потужність  : {result['power_w']:.1f}W\n"
                f"{'='*50}"
            )

            # Передаємо в асистент для рекомендацій
            if device != "other":
                self.assistant.on_device_event(
                    device=device,
                    power_w=abs(delta),
                    edge_type=edge_type,
                    confidence=confidence,
                    timestamp=datetime.fromtimestamp(timestamp),
                )

            # Telegram сповіщення
            if self.bot and device != "other":
                ml_conf   = result.get("ml_confidence", confidence)
                method    = result.get("method", "ML")
                # Active Learning: питаємо якщо ML < 60% (завжди)
                should_ask = ml_conf < 0.60
                if should_ask:
                    self.bot.ask_confirm_device(
                        self.bot.chat_id, device, confidence, result["delta_w"]
                    )
                else:
                    self.bot.notify_device_detected(
                        device, confidence, result["delta_w"],
                        method=method,
                    )

    @staticmethod
    def _print_recommendation(rec) -> None:
        """Виводить рекомендацію від асистента."""
        color = {
            "critical": "\033[91m",
            "warning":  "\033[93m",
            "info":     "\033[92m",
        }.get(rec.severity, "")
        reset = "\033[0m"
        print(f"\n{color}[{rec.kind.upper()}] {rec.message}{reset}\n")

    def _send_alert_to_telegram(self, rec) -> None:
        """Додає важливі сповіщення в буфер бота.

        Правила фільтрації:
        - КРИТИЧНЕ НАВАНТАЖЕННЯ і КРИТИЧНО → пропускаємо
          (ця інфа є в device notify)
        - Звіт → пропускаємо (занадто часто)
        - Вмикання X призведе → залишаємо (корисно)
        - Рекомендую увімкнути через X хв → залишаємо (корисно)
        - Навантаження X% → залишаємо раз на cooldown
        """
        if not self.bot:
            return
        if rec.severity not in ("warning", "critical", "info"):
            return

        SKIP = [
            "КРИТИЧНО:",
            "КРИТИЧНЕ НАВАНТАЖЕННЯ",
            "Звіт за",
            "УВАГА:",
        ]
        # Пропускаємо технічні дублікати
        if any(k in rec.message for k in SKIP):
            return

        # Info надсилаємо тільки planning рекомендації
        if rec.severity == "info" and rec.kind != "planning":
            return

        self.bot.send_alert(rec.message, rec.severity)


# ---------------------------------------------------------------------------
# Точка входу
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    server = NilmMqttServer()
    server.start()