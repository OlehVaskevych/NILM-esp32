"""
assistant.py
============
Головний модуль асистента — зв'язує NILM модель, трекер енергії і рекомендації.

Використання (з реального коду або симуляції):

    assistant = NilmAssistant.from_config("configs/assistant.json")

    # При кожному новому вимірюванні від ESP32:
    assistant.on_power_reading(power_w=1850.0, timestamp=datetime.now())

    # При виявленні події NILM моделлю:
    assistant.on_device_event(device="kettle", power_w=2200.0, edge_type=1)

    # На запит (Telegram команда /status):
    status = assistant.get_status_message()
"""
from __future__ import annotations

import json
import logging
from dataclasses import dataclass, asdict
from datetime import datetime
from pathlib import Path
from typing import Callable, List, Optional

from ai.assistant.energy_analyzer import (
    EnergyAnalyzer, EnergyAnalyzerConfig, DeviceEvent, SystemSnapshot
)
from ai.assistant.priority_manager import PriorityManager
from ai.assistant.recommendations import (
    RecommendationEngine, RecommendationsConfig, Recommendation
)

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Конфіг
# ---------------------------------------------------------------------------

@dataclass
class AssistantConfig:
    power_limit_w:        float = 3500.0
    warning_threshold_pct: float = 80.0
    critical_threshold_pct: float = 95.0
    min_model_confidence: float = 0.5
    analytic_interval_s:  float = 3600.0
    alert_cooldown_s:     float = 300.0
    telegram_token:       Optional[str] = None
    telegram_chat_id:     Optional[str] = None

    @classmethod
    def from_json(cls, path: str) -> "AssistantConfig":
        with open(path) as f:
            data = json.load(f)
        return cls(**{k: v for k, v in data.items()
                      if k in cls.__dataclass_fields__})

    def save_json(self, path: str) -> None:
        with open(path, "w") as f:
            json.dump(asdict(self), f, indent=2)


# ---------------------------------------------------------------------------
# Головний асистент
# ---------------------------------------------------------------------------

class NilmAssistant:
    """
    Центральний вузол системи моніторингу енергоспоживання.

    Отримує:
    - Потужність від ESP32 (кожну секунду)
    - Події від NILM моделі (прилад увімкнено/вимкнено)

    Генерує:
    - Текстові рекомендації
    - Попередження про перевантаження
    - Щогодинні звіти
    """

    def __init__(self, config: Optional[AssistantConfig] = None) -> None:
        self.config = config or AssistantConfig()

        # Ініціалізуємо компоненти
        analyzer_cfg = EnergyAnalyzerConfig(
            power_limit_w=self.config.power_limit_w,
            warning_threshold_pct=self.config.warning_threshold_pct,
            critical_threshold_pct=self.config.critical_threshold_pct,
            min_confidence=self.config.min_model_confidence,
        )
        self.analyzer  = EnergyAnalyzer(analyzer_cfg)
        self.priority  = PriorityManager()

        rec_cfg = RecommendationsConfig(
            analytic_interval_s=self.config.analytic_interval_s,
            alert_cooldown_s=self.config.alert_cooldown_s,
            telegram_token=self.config.telegram_token,
            telegram_chat_id=self.config.telegram_chat_id,
        )
        self.engine = RecommendationEngine(self.priority, rec_cfg)

        # Колбеки для виводу рекомендацій
        self._output_callbacks: List[Callable[[Recommendation], None]] = []

        # Додаємо стандартні виводи
        self._output_callbacks.append(self._log_recommendation)

        if self.config.telegram_token and self.config.telegram_chat_id:
            self._output_callbacks.append(self._send_telegram)

    @classmethod
    def from_config(cls, config_path: str) -> "NilmAssistant":
        cfg = AssistantConfig.from_json(config_path)
        return cls(cfg)

    # ------------------------------------------------------------------ #
    #  ПУБЛІЧНИЙ ІНТЕРФЕЙС                                                 #
    # ------------------------------------------------------------------ #

    def on_power_reading(self, power_w: float, timestamp: Optional[datetime] = None) -> None:
        """
        Викликати при кожному новому вимірюванні потужності від ESP32.
        Частота: 1 Гц (кожну секунду).
        """
        ts = timestamp or datetime.now()
        self.analyzer.update_power_reading(power_w, ts)

        # Щогодинний аналітичний звіт
        snapshot = self.analyzer.get_snapshot()
        recs = self.engine.analyze(snapshot)
        self._dispatch(recs)

    def on_device_event(
        self,
        device: str,
        power_w: float,
        edge_type: int,
        confidence: float = 1.0,
        timestamp: Optional[datetime] = None,
    ) -> None:
        """
        Викликати коли NILM модель виявила подію (прилад увімкнено/вимкнено).

        Args:
            device:     назва приладу ("kettle", "fridge", ...)
            power_w:    потужність стрибку (Вт)
            edge_type:  1 = увімкнення, -1 = вимкнення
            confidence: впевненість моделі (0.0 - 1.0)
        """
        ts = timestamp or datetime.now()
        event = DeviceEvent(
            device=device, power_w=power_w,
            edge_type=edge_type, timestamp=ts,
            confidence=confidence,
        )

        # Оновлюємо трекер
        alert = self.analyzer.process_event(event)
        if alert:
            rec = Recommendation(
                kind="reactive", severity="critical",
                message=alert,
                short_msg=alert[:64],
            )
            self._dispatch([rec])

        # Рекомендації при вмиканні
        if edge_type == 1:
            snapshot = self.analyzer.get_snapshot()
            recs = self.engine.on_device_activated(device, snapshot)
            self._dispatch(recs)

    def get_status_message(self) -> str:
        """
        Повертає поточний статус системи.
        Використовується для Telegram команди /status.
        """
        snap = self.analyzer.get_snapshot()
        active = snap.active_devices

        status_icon = "🟢" if snap.load_pct < 60 else \
                      "🟡" if snap.load_pct < 80 else \
                      "🟠" if snap.load_pct < 95 else "🔴"

        active_str = "\n".join(
            f"  • {self.priority.get_profile(d).description}: {w:.0f}W"
            for d, w in sorted(active.items(), key=lambda x: x[1], reverse=True)
        ) if active else "  (нічого не увімкнено)"

        return (
            f"{status_icon} Стан системи ({snap.timestamp.strftime('%H:%M')})\n\n"
            f"Споживання: {snap.total_power_w:.0f}W / {snap.power_limit_w:.0f}W "
            f"({snap.load_pct:.0f}%)\n\n"
            f"Активні прилади:\n{active_str}\n\n"
            f"Сьогодні: {snap.total_wh_today:.2f} Вт·год"
        )

    def get_daily_summary(self) -> str:
        """Підсумок за день. Telegram команда /summary."""
        snap = self.analyzer.get_snapshot()
        rec = self.engine.generate_daily_summary(snap)
        return rec.message

    def set_power_limit(self, limit_w: float) -> str:
        """Змінює ліміт генератора. Telegram команда /setlimit <Вт>."""
        self.analyzer.set_power_limit(limit_w)
        return f"✅ Ліміт генератора встановлено: {limit_w:.0f}W"

    def add_output_callback(
        self, callback: Callable[[Recommendation], None]
    ) -> None:
        """Додає додатковий канал виводу (наприклад Serial/MQTT)."""
        self._output_callbacks.append(callback)

    # ------------------------------------------------------------------ #
    #  ВИВОДИ                                                              #
    # ------------------------------------------------------------------ #

    def _dispatch(self, recs: List[Recommendation]) -> None:
        """Відправляє рекомендації через всі зареєстровані канали."""
        for rec in recs:
            for callback in self._output_callbacks:
                try:
                    callback(rec)
                except Exception as e:
                    logger.error(f"Output callback error: {e}")

    @staticmethod
    def _log_recommendation(rec: Recommendation) -> None:
        """Стандартний вивід в лог."""
        level = logging.WARNING if rec.severity in ("warning", "critical") \
                else logging.INFO
        logger.log(level, f"[{rec.kind.upper()}] {rec.message}")

    def _send_telegram(self, rec: Recommendation) -> None:
        """Відправляє рекомендацію в Telegram."""
        try:
            import urllib.request
            url = (f"https://api.telegram.org/bot{self.config.telegram_token}"
                   f"/sendMessage")
            data = json.dumps({
                "chat_id": self.config.telegram_chat_id,
                "text": rec.message,
                "parse_mode": "HTML",
            }).encode()
            req = urllib.request.Request(
                url, data=data,
                headers={"Content-Type": "application/json"}
            )
            urllib.request.urlopen(req, timeout=5)
        except Exception as e:
            logger.error(f"Telegram send error: {e}")

    def serial_output_callback(self, rec: Recommendation) -> None:
        """
        Callback для Serial/MQTT виводу.
        Зареєструй через add_output_callback() якщо потрібен Serial вивід.

        Приклад:
            assistant.add_output_callback(assistant.serial_output_callback)
        """
        print(rec.to_serial_json(), flush=True)