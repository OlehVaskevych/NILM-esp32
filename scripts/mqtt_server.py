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
        self.prev_power: float   = 0.0
        self.last_edge_realtime: float = 0.0
        # Cooldown 15с — захист від шумових стрибків між реальними подіями
        self.edge_cooldown_s: float = 15.0
        self.pending_edge: dict | None = None
        self.pending_edge_time: float = 0.0
        # Мінімальний delta для реальної події (вище шуму ±50W)
        self.significant_delta_w: float = 200.0

        logger.info(f"NILM модель завантажена. Класів: {len(self.classes)}")
        logger.info(f"Класи: {self.classes}")

    def process(self, power_w: float, timestamp: float) -> list[dict]:
        """
        Обробляє нове вимірювання потужності.

        Логіка:
        1. Тільки значні стрибки (> significant_delta_w=200W) — реальні події
        2. Шум ±30-50W від симулятора/мережі ігнорується
        3. Cooldown 15с між подіями — захист від повторного спрацювання
        4. Pending edge класифікується через 30 реальних секунд
        """
        self.power_buffer.append((timestamp, power_w))
        results = []
        now_real = time.time()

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
                    "buf_len_at_edge":  len(self.power_buffer),
                }
                self.pending_edge_time   = now_real
                self.last_edge_realtime  = now_real
                logger.info(
                    f"Edge виявлено: delta={delta:+.1f}W "
                    f"({'вмикання' if delta > 0 else 'вимикання'}), "
                    f"чекаємо 30с реального часу..."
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

        # buf_len_at_edge — розмір буфера в момент виявлення edge
        # Точки ДО edge: перші buf_len_at_edge елементів поточного буфера
        # Точки ПІСЛЯ edge: решта
        # Буфер — deque(maxlen=BUFFER_SIZE), тому якщо буфер переповнився
        # старі точки витіснились — враховуємо це
        edge_pos = min(buf_len_at_edge, n)
        points_after  = n - edge_pos
        points_before = edge_pos

        if points_before < 5:
            points_before = max(5, n // 3)
            points_after  = n - points_before

        pre  = powers[:points_before]
        post = powers[points_before:]

        logger.info(f"  Pre: {len(pre)} точок ({pre.mean():.1f}W), "
                    f"Post: {len(post)} точок ({post.mean():.1f}W)")

        if len(pre) < 5 or len(post) < 5:
            logger.warning("  Pre або Post занадто малі")
            return None

        # power_before_5s: середнє за 5-10с ДО edge (не кінець pre!)
        # Кінець pre може містити перехідний процес вмикання
        # Беремо точки з середини pre (стабільний фон)
        stable_end = max(5, len(pre) - 5)   # уникаємо останніх 5с pre
        stable_start = max(0, stable_end - 10)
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

        # Нові фічі форми сигналу
        power_range_after = float(post.max() - post.min())
        std_ratio = (post.std() + 1e-6) / (pre.std() + 1e-6)

        loc20 = min(20, len(post))
        rise_time = float(post[:loc20].argmax())

        t_axis = np.arange(len(post), dtype=np.float32)
        t_mean = t_axis.mean()
        t_var  = ((t_axis - t_mean) ** 2).sum()
        post_c = post - post.mean()
        slope  = float((post_c * (t_axis - t_mean)).sum() / (t_var + 1e-6))

        # Часові фічі
        dt = datetime.fromtimestamp(timestamp)
        hour       = dt.hour
        dow        = dt.weekday()
        is_weekend = int(dow >= 5)
        edge_type  = 1 if real_delta > 0 else -1

        # Вектор фічей (17 штук — той самий порядок що і при навчанні)
        feature_vector = np.array([
            real_delta,           # delta_power
            abs(real_delta),      # abs_delta_power
            float(pre.mean()),    # mean_power_before
            float(pre.std() + 1e-6),  # std_power_before
            float(post.mean()),   # mean_power_after
            float(post.std() + 1e-6), # std_power_after
            float(powers.mean()), # mean_power_global
            float(power_before_5s),   # power_before_5s
            float(power_after_5s),    # power_after_5s
            float(edge_type),     # edge_type
            float(hour),          # time_of_day_h
            float(dow),           # day_of_week
            float(is_weekend),    # is_weekend
            power_range_after,    # power_range_after
            float(std_ratio),     # std_ratio
            rise_time,            # rise_time
            slope,                # power_slope_after
        ], dtype=np.float32)

        # Нормалізація (той самий scaler що при навчанні)
        normalized = (feature_vector - self.mean) / self.scale
        X = normalized.reshape(1, -1)

        # Класифікація
        pred_idx  = self.model.predict(X)[0]
        pred_prob = self.model.predict_proba(X)[0]
        confidence = float(pred_prob[pred_idx])
        device     = self.classes[pred_idx]

        # Топ-3 класи за впевненістю
        top3_idx = pred_prob.argsort()[::-1][:3]
        top3_str = "  |  ".join(
            f"{self.classes[i]}: {pred_prob[i]*100:.1f}%"
            for i in top3_idx
        )

        arrow = "↑" if edge_type == 1 else "↓"
        sep = "=" * 55
        logger.info(
            f"\n{sep}\n"
            f"  {arrow} NILM РЕЗУЛЬТАТ: {device.upper()}\n"
            f"  Впевненість : {confidence*100:.1f}%\n"
            f"  Зміна       : {real_delta:+.1f}W\n"
            f"  Топ-3 класи : {top3_str}\n"
            f"{sep}"
        )

        return {
            "device":     device,
            "confidence": round(confidence, 3),
            "delta_w":    round(real_delta, 1),
            "edge_type":  edge_type,
            "power_w":    round(power_w, 1),
            "timestamp":  timestamp,
        }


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

        self.msg_count += 1
        dt_str = datetime.fromtimestamp(timestamp).strftime("%H:%M:%S")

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


# ---------------------------------------------------------------------------
# Точка входу
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    server = NilmMqttServer()
    server.start()