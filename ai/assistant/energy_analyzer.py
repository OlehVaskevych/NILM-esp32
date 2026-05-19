"""
energy_analyzer.py
==================
Трекер стану енергоспоживання в реальному часі.

Отримує події від NILM моделі (прилад увімкнено/вимкнено)
і накопичує статистику для асистента.

Стан який зберігається:
- Які прилади зараз активні і скільки споживають
- Вт·год по кожному приладу за поточну добу
- Загальне поточне споживання vs ліміт генератора
- Історія подій за добу (для патернів)
"""
from __future__ import annotations

import time
from collections import defaultdict
from dataclasses import dataclass, field
from datetime import datetime, timedelta
from typing import Dict, List, Optional, Tuple


# ---------------------------------------------------------------------------
# Типи даних
# ---------------------------------------------------------------------------

@dataclass
class DeviceEvent:
    """Одна подія: прилад увімкнено або вимкнено."""
    device:     str
    power_w:    float
    edge_type:  int           # 1 = увімкнення, -1 = вимкнення
    timestamp:  datetime
    confidence: float = 1.0   # впевненість моделі (0-1)


@dataclass
class DeviceState:
    """Поточний стан одного приладу."""
    device:        str
    is_active:     bool      = False
    current_w:     float     = 0.0
    activated_at:  Optional[datetime] = None
    wh_today:      float     = 0.0     # Вт·год за сьогодні
    activations_today: int   = 0       # кількість увімкнень за добу
    total_active_s: float    = 0.0     # секунд активності за добу


@dataclass
class SystemSnapshot:
    """Поточний знімок всієї системи — передається асистенту."""
    timestamp:       datetime
    total_power_w:   float
    power_limit_w:   float
    active_devices:  Dict[str, float]   # {device: watts}
    wh_today:        Dict[str, float]   # {device: wh}
    total_wh_today:  float
    load_pct:        float              # total_power / limit * 100
    recent_events:   List[DeviceEvent]  # останні N подій


# ---------------------------------------------------------------------------
# Конфіг
# ---------------------------------------------------------------------------

@dataclass
class EnergyAnalyzerConfig:
    # Ліміт генератора/eco-flow (Вт) — налаштовується користувачем
    power_limit_w: float = 3500.0

    # Попереджувальний поріг (% від ліміту)
    warning_threshold_pct: float = 80.0

    # Критичний поріг
    critical_threshold_pct: float = 95.0

    # Мінімальна впевненість моделі щоб враховувати подію
    min_confidence: float = 0.5

    # Скільки останніх подій зберігати
    recent_events_count: int = 20

    # Після скількох секунд без вимкнення вважати прилад завислим
    stale_device_timeout_s: float = 3600.0  # 1 година

    # Типова потужність приладів (Вт) — для оцінки якщо модель не дала значення
    device_typical_power: Dict[str, float] = field(default_factory=lambda: {
        "kettle":           2200.0,
        "washing_machine":  1800.0,
        "washer_dryer":     2000.0,
        "dishwasher":       1500.0,
        "microwave":        1000.0,
        "toaster":          1000.0,
        "electric_heater":  2000.0,
        "hair_dryer":       1500.0,
        "iron":             2000.0,
        "vacuum_cleaner":   1200.0,
        "fridge":            150.0,
        "freezer":           100.0,
        "fridge_freezer":    180.0,
        "tv":                100.0,
        "laptop":             50.0,
        "oven":             2000.0,
        "electric_hob":     2000.0,
        "electric_stove":   2000.0,
        "coffee_machine":   1000.0,
        "other":             200.0,
    })


# ---------------------------------------------------------------------------
# Головний клас
# ---------------------------------------------------------------------------

class EnergyAnalyzer:
    """
    Відстежує стан енергоспоживання в реальному часі.

    Використання:
        analyzer = EnergyAnalyzer(config)
        analyzer.process_event(DeviceEvent(...))
        snapshot = analyzer.get_snapshot()
    """

    def __init__(self, config: Optional[EnergyAnalyzerConfig] = None) -> None:
        self.config = config or EnergyAnalyzerConfig()

        # Стан приладів
        self._devices: Dict[str, DeviceState] = {}

        # Поточне сумарне споживання
        self._total_power_w: float = 0.0

        # Останні події
        self._recent_events: List[DeviceEvent] = []

        # Початок поточної доби (для скидання статистики)
        self._day_start: datetime = self._today_start()

        # Час останнього оновлення
        self._last_update: datetime = datetime.now()

    # ------------------------------------------------------------------ #
    #  ПУБЛІЧНИЙ ІНТЕРФЕЙС                                                 #
    # ------------------------------------------------------------------ #

    def process_event(self, event: DeviceEvent) -> Optional[str]:
        """
        Обробляє подію від NILM моделі.
        Повертає alert-рядок якщо є критична ситуація, інакше None.
        """
        if event.confidence < self.config.min_confidence:
            return None

        # Скидаємо статистику якщо новий день
        self._check_day_rollover(event.timestamp)

        # Ініціалізуємо стан приладу якщо новий
        if event.device not in self._devices:
            self._devices[event.device] = DeviceState(device=event.device)

        state = self._devices[event.device]

        if event.edge_type == 1:
            # Прилад увімкнено
            self._on_device_activated(state, event)
        elif event.edge_type == -1:
            # Прилад вимкнено
            self._on_device_deactivated(state, event)

        # Зберігаємо подію в історії
        self._recent_events.append(event)
        if len(self._recent_events) > self.config.recent_events_count:
            self._recent_events.pop(0)

        self._last_update = event.timestamp

        # Перевіряємо критичні ситуації
        return self._check_alerts()

    def update_power_reading(self, power_w: float, timestamp: datetime) -> None:
        """
        Оновлює поточне сумарне споживання з прямого вимірювання.
        Викликати з кожним новим рядком від ESP32.
        """
        self._check_day_rollover(timestamp)

        # Накопичуємо Вт·год для активних приладів
        dt_s = (timestamp - self._last_update).total_seconds()
        if 0 < dt_s <= 60:  # не більше хвилини між оновленнями
            for state in self._devices.values():
                if state.is_active:
                    state.wh_today += state.current_w * dt_s / 3600.0
                    state.total_active_s += dt_s

        self._total_power_w = power_w
        self._last_update = timestamp

    def get_snapshot(self) -> SystemSnapshot:
        """Повертає поточний стан системи для асистента."""
        active = {
            name: state.current_w
            for name, state in self._devices.items()
            if state.is_active
        }
        wh_today = {
            name: round(state.wh_today, 2)
            for name, state in self._devices.items()
            if state.wh_today > 0
        }
        total_wh = sum(wh_today.values())
        load_pct = (self._total_power_w / self.config.power_limit_w * 100
                    if self.config.power_limit_w > 0 else 0.0)

        return SystemSnapshot(
            timestamp=self._last_update,
            total_power_w=self._total_power_w,
            power_limit_w=self.config.power_limit_w,
            active_devices=active,
            wh_today=wh_today,
            total_wh_today=round(total_wh, 2),
            load_pct=round(load_pct, 1),
            recent_events=list(self._recent_events[-10:]),
        )

    def get_device_stats(self, device: str) -> Optional[DeviceState]:
        """Повертає статистику конкретного приладу."""
        return self._devices.get(device)

    def get_daily_summary(self) -> Dict:
        """Зведення за поточну добу для звіту."""
        summary = {
            "date": self._day_start.strftime("%Y-%m-%d"),
            "total_wh": round(sum(s.wh_today for s in self._devices.values()), 2),
            "peak_power_w": self._total_power_w,
            "devices": {}
        }
        for name, state in self._devices.items():
            if state.activations_today > 0 or state.wh_today > 0:
                summary["devices"][name] = {
                    "wh":          round(state.wh_today, 2),
                    "activations": state.activations_today,
                    "active_min":  round(state.total_active_s / 60, 1),
                }
        return summary

    def set_power_limit(self, limit_w: float) -> None:
        """Змінює ліміт генератора в реальному часі."""
        self.config.power_limit_w = limit_w

    # ------------------------------------------------------------------ #
    #  ВНУТРІШНІ МЕТОДИ                                                    #
    # ------------------------------------------------------------------ #

    def _on_device_activated(
        self, state: DeviceState, event: DeviceEvent
    ) -> None:
        if state.is_active:
            return  # вже активний — ігноруємо дублікат

        power = (event.power_w if event.power_w > 0
                 else self.config.device_typical_power.get(event.device, 200.0))

        state.is_active    = True
        state.current_w    = power
        state.activated_at = event.timestamp
        state.activations_today += 1
        self._total_power_w += power

    def _on_device_deactivated(
        self, state: DeviceState, event: DeviceEvent
    ) -> None:
        if not state.is_active:
            return

        # Рахуємо Вт·год тільки якщо update_power_reading не викликався
        # (тобто акумульований wh_today не оновлювався потоково)
        # Якщо activated_at є — рахуємо за фактичний час сесії
        # мінус те що вже накопичив update_power_reading
        if state.activated_at:
            duration_s = (event.timestamp - state.activated_at).total_seconds()
            state.total_active_s += duration_s

            # Якщо update_power_reading не викликався між activate і deactivate
            # (наприклад в симуляції без потокових вимірювань),
            # то wh_today ще не накопичений — рахуємо зараз
            expected_wh = state.current_w * duration_s / 3600.0
            if state.wh_today < expected_wh * 0.5:
                # wh накопичено менше половини очікуваного → update не викликався
                state.wh_today = expected_wh

        self._total_power_w = max(0.0, self._total_power_w - state.current_w)
        state.is_active    = False
        state.current_w    = 0.0
        state.activated_at = None

    def _check_alerts(self) -> Optional[str]:
        """Перевіряє критичні ситуації і повертає alert або None."""
        limit = self.config.power_limit_w
        if limit <= 0:
            return None

        load_pct = self._total_power_w / limit * 100

        if load_pct >= self.config.critical_threshold_pct:
            active_list = ", ".join(
                f"{d} ({w:.0f}W)"
                for d, w in self._get_active_devices_sorted()
            )
            return (
                f"🔴 КРИТИЧНО: {self._total_power_w:.0f}W / {limit:.0f}W "
                f"({load_pct:.0f}%). Активні: {active_list}"
            )
        elif load_pct >= self.config.warning_threshold_pct:
            return (
                f"⚠️ УВАГА: {self._total_power_w:.0f}W / {limit:.0f}W "
                f"({load_pct:.0f}%) — наближаємось до ліміту"
            )
        return None

    def _get_active_devices_sorted(self) -> List[Tuple[str, float]]:
        """Активні прилади відсортовані за споживанням (найбільші першими)."""
        return sorted(
            [(name, state.current_w)
             for name, state in self._devices.items()
             if state.is_active],
            key=lambda x: x[1],
            reverse=True,
        )

    def _check_day_rollover(self, timestamp: datetime) -> None:
        """Скидає добову статистику якщо настав новий день."""
        today = self._today_start()
        if today > self._day_start:
            self._day_start = today
            for state in self._devices.values():
                state.wh_today        = 0.0
                state.activations_today = 0
                state.total_active_s  = 0.0

    @staticmethod
    def _today_start() -> datetime:
        now = datetime.now()
        return now.replace(hour=0, minute=0, second=0, microsecond=0)