"""
recommendations.py
==================
Генератор рекомендацій по оптимізації енергоспоживання.

Три типи порад:
1. Реактивні  — відповідь на подію зараз (перевищення ліміту, небезпечна комбінація)
2. Аналітичні — щогодини або на запит (статистика, найбільші споживачі)
3. Планувальні — на основі патернів (перенести прилад на інший час)

Виводить поради в:
- Telegram бот (через TelegramNotifier)
- Serial / MQTT (JSON рядок для ESP32)
- Локальний лог
"""
from __future__ import annotations

import json
import logging
from dataclasses import dataclass
from datetime import datetime
from typing import List, Optional

from ai.assistant.energy_analyzer import EnergyAnalyzerConfig, SystemSnapshot
from ai.assistant.priority_manager import PriorityManager

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Структура рекомендації
# ---------------------------------------------------------------------------

@dataclass
class Recommendation:
    """Одна рекомендація від асистента."""
    kind:       str      # "reactive" | "analytic" | "planning"
    severity:   str      # "info" | "warning" | "critical"
    message:    str      # текст для Telegram
    short_msg:  str      # короткий текст для Serial/дисплею ESP32 (≤64 символи)
    timestamp:  datetime = None

    def __post_init__(self):
        if self.timestamp is None:
            self.timestamp = datetime.now()

    def to_serial_json(self) -> str:
        """JSON для відправки на ESP32 через Serial/MQTT."""
        return json.dumps({
            "type":     self.kind,
            "severity": self.severity,
            "msg":      self.short_msg[:64],
            "ts":       self.timestamp.strftime("%H:%M"),
        }, ensure_ascii=False)


# ---------------------------------------------------------------------------
# Конфіг
# ---------------------------------------------------------------------------

@dataclass
class RecommendationsConfig:
    # Мінімальний інтервал між аналітичними звітами (секунди)
    analytic_interval_s: float = 3600.0  # 1 година

    # Мінімальний інтервал між однаковими попередженнями
    alert_cooldown_s: float = 300.0  # 5 хвилин

    # Мінімальна кількість Вт·год щоб включити прилад у звіт
    min_wh_for_report: float = 0.1

    # Telegram chat ID (None = не відправляти)
    telegram_chat_id: Optional[str] = None

    # Telegram bot token (None = не відправляти)
    telegram_token: Optional[str] = None


# ---------------------------------------------------------------------------
# Генератор рекомендацій
# ---------------------------------------------------------------------------

class RecommendationEngine:
    """
    Генерує текстові рекомендації на основі стану енергосистеми.

    Використання:
        engine = RecommendationEngine(priority_manager, config)
        recs = engine.analyze(snapshot)
        for rec in recs:
            print(rec.message)
            send_to_telegram(rec.message)
            send_to_serial(rec.to_serial_json())
    """

    def __init__(
        self,
        priority_manager: Optional[PriorityManager] = None,
        config: Optional[RecommendationsConfig] = None,
    ) -> None:
        self.priority  = priority_manager or PriorityManager()
        self.config    = config or RecommendationsConfig()

        self._last_analytic_ts: Optional[datetime] = None
        self._last_alert_msgs: dict = {}  # {msg_key: timestamp}

    # ------------------------------------------------------------------ #
    #  ПУБЛІЧНИЙ ІНТЕРФЕЙС                                                 #
    # ------------------------------------------------------------------ #

    def analyze(self, snapshot: SystemSnapshot) -> List[Recommendation]:
        """
        Аналізує поточний стан і повертає список рекомендацій.
        Викликати при кожній події або за розкладом.
        """
        recs: List[Recommendation] = []

        # 1. Реактивні — перевіряємо кожен раз
        recs.extend(self._reactive_checks(snapshot))

        # 2. Аналітичні — тільки раз на годину
        if self._should_send_analytic(snapshot.timestamp):
            analytic = self._analytic_report(snapshot)
            if analytic:
                recs.append(analytic)
                self._last_analytic_ts = snapshot.timestamp

        return recs

    def on_device_activated(
        self, device: str, snapshot: SystemSnapshot
    ) -> List[Recommendation]:
        """
        Викликати при кожному ввімкненні приладу.
        Повертає рекомендації специфічні для цієї події.
        """
        recs: List[Recommendation] = []

        profile = self.priority.get_profile(device)

        # Перевіряємо конфлікт
        _, conflict_msg = self.priority.estimate_conflict_risk(
            snapshot.active_devices, device, snapshot.power_limit_w
        )
        if conflict_msg and self._check_cooldown(f"conflict_{device}",
                                                  snapshot.timestamp):
            recs.append(Recommendation(
                kind="reactive", severity="warning",
                message=conflict_msg,
                short_msg=f"WARN: {profile.description} перевантаження",
                timestamp=snapshot.timestamp,
            ))

        # Пропонуємо часовий зсув якщо прилад відкладаємий
        hour = snapshot.timestamp.hour
        time_suggestion = self.priority.suggest_time_shift(
            device, hour, active_devices=snapshot.active_devices
        )
        if time_suggestion:
            recs.append(Recommendation(
                kind="planning", severity="info",
                message=time_suggestion,
                short_msg=f"TIP: перенесіть {profile.description[:20]}",
                timestamp=snapshot.timestamp,
            ))

        return recs

    def generate_daily_summary(self, snapshot: SystemSnapshot) -> Recommendation:
        """
        Генерує підсумок за день.
        Викликати о 23:00 або при запиті /summary в Telegram.
        """
        wh = snapshot.wh_today
        total = snapshot.total_wh_today

        if not wh:
            return Recommendation(
                kind="analytic", severity="info",
                message="📊 За сьогодні немає даних про споживання.",
                short_msg="Немає даних за день",
            )

        # Топ-3 споживачі
        top3 = sorted(wh.items(), key=lambda x: x[1], reverse=True)[:3]
        top3_lines = "\n".join(
            f"  • {self.priority.get_profile(d).description}: "
            f"{v:.2f} Вт·год ({v/total*100:.0f}%)"
            for d, v in top3
        )

        msg = (
            f"📊 Підсумок за {snapshot.timestamp.strftime('%d.%m.%Y')}:\n"
            f"Загальне споживання: {total:.2f} Вт·год\n\n"
            f"Топ-3 споживачі:\n{top3_lines}\n\n"
            f"Ліміт генератора: {snapshot.power_limit_w:.0f}W\n"
            f"Пікове навантаження: {snapshot.total_power_w:.0f}W"
        )
        short = f"Загалом: {total:.1f}Вт·год | Пік: {snapshot.total_power_w:.0f}W"

        return Recommendation(
            kind="analytic", severity="info",
            message=msg, short_msg=short,
            timestamp=snapshot.timestamp,
        )

    # ------------------------------------------------------------------ #
    #  ВНУТРІШНІ МЕТОДИ                                                    #
    # ------------------------------------------------------------------ #

    def _reactive_checks(
        self, snapshot: SystemSnapshot
    ) -> List[Recommendation]:
        recs = []
        load = snapshot.load_pct
        limit = snapshot.power_limit_w

        # Критичне перевантаження
        if load >= 95:
            key = "overload_critical"
            if self._check_cooldown(key, snapshot.timestamp):
                deferrable = self.priority.get_deferrable_devices(
                    snapshot.active_devices
                )
                suggestion = ""
                if deferrable:
                    d, w, p = deferrable[0]
                    suggestion = (
                        f"\n💡 Рекомендую вимкнути: "
                        f"{p.description} ({w:.0f}W)"
                    )
                recs.append(Recommendation(
                    kind="reactive", severity="critical",
                    message=(
                        f"🔴 КРИТИЧНЕ НАВАНТАЖЕННЯ: {snapshot.total_power_w:.0f}W "
                        f"/ {limit:.0f}W ({load:.0f}%){suggestion}"
                    ),
                    short_msg=f"CRIT: {snapshot.total_power_w:.0f}W/{limit:.0f}W",
                    timestamp=snapshot.timestamp,
                ))

        # Попередження про навантаження
        elif load >= 80:
            key = "overload_warning"
            if self._check_cooldown(key, snapshot.timestamp):
                recs.append(Recommendation(
                    kind="reactive", severity="warning",
                    message=(
                        f"⚠️ Навантаження {load:.0f}% від ліміту: "
                        f"{snapshot.total_power_w:.0f}W / {limit:.0f}W\n"
                        f"Активні: {self._format_active(snapshot.active_devices)}"
                    ),
                    short_msg=f"WARN: {load:.0f}% ({snapshot.total_power_w:.0f}W)",
                    timestamp=snapshot.timestamp,
                ))

        # Небезпечна комбінація (наприклад чайник + пральна при малому лімітом)
        combo_warning = self._check_dangerous_combo(snapshot)
        if combo_warning:
            recs.append(combo_warning)

        return recs

    def _analytic_report(
        self, snapshot: SystemSnapshot
    ) -> Optional[Recommendation]:
        """Щогодинний аналітичний звіт."""
        wh = snapshot.wh_today
        if not wh:
            return None

        total = snapshot.total_wh_today
        top = sorted(wh.items(), key=lambda x: x[1], reverse=True)[:3]
        top_str = ", ".join(
            f"{self.priority.get_profile(d).description} {v:.1f}Вт·год"
            for d, v in top
        )

        active_str = self._format_active(snapshot.active_devices)

        msg = (
            f"📈 Звіт за {snapshot.timestamp.strftime('%H:%M')}:\n"
            f"Зараз: {snapshot.total_power_w:.0f}W "
            f"({snapshot.load_pct:.0f}% від ліміту)\n"
            f"Активні: {active_str if active_str else 'нічого'}\n"
            f"За сьогодні: {total:.2f} Вт·год\n"
            f"Топ споживачі: {top_str}"
        )
        short = f"{snapshot.total_power_w:.0f}W | {total:.1f}Вт·год сьогодні"

        return Recommendation(
            kind="analytic", severity="info",
            message=msg, short_msg=short,
        )

    def _check_dangerous_combo(
        self, snapshot: SystemSnapshot
    ) -> Optional[Recommendation]:
        """Перевіряє небезпечні комбінації приладів."""
        active = set(snapshot.active_devices.keys())
        limit = snapshot.power_limit_w

        # Список небезпечних пар (при невеликому лімітіі)
        dangerous_pairs = [
            ("kettle",          "washing_machine",  2500),
            ("kettle",          "electric_heater",  3000),
            ("electric_heater", "washing_machine",  3000),
            ("iron",            "washing_machine",  3000),
            ("oven",            "washing_machine",  3000),
        ]

        for dev1, dev2, threshold_w in dangerous_pairs:
            if dev1 in active and dev2 in active and limit <= threshold_w:
                key = f"combo_{dev1}_{dev2}"
                if self._check_cooldown(key, snapshot.timestamp):
                    p1 = self.priority.get_profile(dev1)
                    p2 = self.priority.get_profile(dev2)
                    total_w = (snapshot.active_devices.get(dev1, p1.typical_w) +
                               snapshot.active_devices.get(dev2, p2.typical_w))
                    return Recommendation(
                        kind="reactive", severity="warning",
                        message=(
                            f"⚠️ {p1.description} + {p2.description} = "
                            f"{total_w:.0f}W — небезпечна комбінація "
                            f"при лімітіі {limit:.0f}W\n"
                            f"💡 {p1.description} закінчиться за ~{p1.typical_min} хв"
                        ),
                        short_msg=f"WARN: {p1.description}+{p2.description}",
                    )
        return None

    def _should_send_analytic(self, now: datetime) -> bool:
        if self._last_analytic_ts is None:
            return True
        dt = (now - self._last_analytic_ts).total_seconds()
        return dt >= self.config.analytic_interval_s

    def _check_cooldown(self, key: str, now: datetime) -> bool:
        """Повертає True якщо пройшло достатньо часу з останнього такого alert."""
        last = self._last_alert_msgs.get(key)
        if last is None:
            self._last_alert_msgs[key] = now
            return True
        dt = (now - last).total_seconds()
        if dt >= self.config.alert_cooldown_s:
            self._last_alert_msgs[key] = now
            return True
        return False

    @staticmethod
    def _format_active(active_devices: dict) -> str:
        if not active_devices:
            return "нічого"
        parts = sorted(active_devices.items(), key=lambda x: x[1], reverse=True)
        return ", ".join(f"{d} ({w:.0f}W)" for d, w in parts[:4])