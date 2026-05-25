"""
priority_manager.py
===================
Менеджер пріоритетів приладів.

Знає "важливість" кожного приладу і на основі цього:
- Визначає що можна вимкнути при перевантаженні
- Встановлює час доби коли прилад доречний
- Оцінює ризик одночасного ввімкнення кількох приладів
"""
from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime
from typing import Dict, List, Optional, Tuple


# ---------------------------------------------------------------------------
# Пріоритети
# ---------------------------------------------------------------------------

PRIORITY_CRITICAL = 1   # ніколи не вимикати (холодильник, медичне обладнання)
PRIORITY_HIGH     = 2   # вимикати тільки в крайньому разі
PRIORITY_MEDIUM   = 3   # можна відкласти
PRIORITY_LOW      = 4   # короткочасний, легко відкласти


@dataclass
class DeviceProfile:
    """Профіль приладу для менеджера пріоритетів."""
    device:         str
    priority:       int           # 1=критичний .. 4=низький
    typical_w:      float         # типова потужність (Вт)
    typical_min:    float         # типова тривалість (хвилин)
    can_defer:      bool          # чи можна відкласти вмикання
    can_interrupt:  bool          # чи можна перервати посеред роботи
    peak_hours:     List[int]     # години доби коли зазвичай активний (0-23)
    description:    str           # для повідомлень


# ---------------------------------------------------------------------------
# База знань приладів
# ---------------------------------------------------------------------------

DEVICE_PROFILES: Dict[str, DeviceProfile] = {
    "fridge": DeviceProfile(
        device="fridge", priority=PRIORITY_CRITICAL,
        typical_w=150, typical_min=15, can_defer=False, can_interrupt=False,
        peak_hours=list(range(0, 24)),
        description="холодильник",
    ),
    "freezer": DeviceProfile(
        device="freezer", priority=PRIORITY_CRITICAL,
        typical_w=100, typical_min=20, can_defer=False, can_interrupt=False,
        peak_hours=list(range(0, 24)),
        description="морозильник",
    ),
    "fridge_freezer": DeviceProfile(
        device="fridge_freezer", priority=PRIORITY_CRITICAL,
        typical_w=180, typical_min=20, can_defer=False, can_interrupt=False,
        peak_hours=list(range(0, 24)),
        description="холодильник-морозильник",
    ),
    "washing_machine": DeviceProfile(
        device="washing_machine", priority=PRIORITY_MEDIUM,
        typical_w=1800, typical_min=60, can_defer=True, can_interrupt=False,
        peak_hours=[8, 9, 10, 18, 19, 20],
        description="пральна машина",
    ),
    "washer_dryer": DeviceProfile(
        device="washer_dryer", priority=PRIORITY_MEDIUM,
        typical_w=2000, typical_min=90, can_defer=True, can_interrupt=False,
        peak_hours=[8, 9, 10, 18, 19, 20],
        description="пральна машина-сушарка",
    ),
    "dishwasher": DeviceProfile(
        device="dishwasher", priority=PRIORITY_MEDIUM,
        typical_w=1500, typical_min=60, can_defer=True, can_interrupt=False,
        peak_hours=[19, 20, 21, 22],
        description="посудомийна машина",
    ),
    "kettle": DeviceProfile(
        device="kettle", priority=PRIORITY_LOW,
        typical_w=2200, typical_min=3, can_defer=True, can_interrupt=True,
        peak_hours=[7, 8, 9, 12, 13, 17, 18],
        description="чайник",
    ),
    "microwave": DeviceProfile(
        device="microwave", priority=PRIORITY_LOW,
        typical_w=1000, typical_min=5, can_defer=True, can_interrupt=True,
        peak_hours=[7, 8, 12, 13, 18, 19],
        description="мікрохвильовка",
    ),
    "toaster": DeviceProfile(
        device="toaster", priority=PRIORITY_LOW,
        typical_w=1000, typical_min=3, can_defer=True, can_interrupt=True,
        peak_hours=[7, 8, 9],
        description="тостер",
    ),
    "electric_heater": DeviceProfile(
        device="electric_heater", priority=PRIORITY_HIGH,
        typical_w=2000, typical_min=30, can_defer=True, can_interrupt=True,
        peak_hours=[6, 7, 8, 17, 18, 19, 20, 21],
        description="електрообігрівач",
    ),
    "hair_dryer": DeviceProfile(
        device="hair_dryer", priority=PRIORITY_LOW,
        typical_w=1500, typical_min=5, can_defer=True, can_interrupt=True,
        peak_hours=[7, 8, 9, 18, 19],
        description="фен",
    ),
    "iron": DeviceProfile(
        device="iron", priority=PRIORITY_LOW,
        typical_w=2000, typical_min=15, can_defer=True, can_interrupt=True,
        peak_hours=[8, 9, 17, 18, 19],
        description="праска",
    ),
    "vacuum_cleaner": DeviceProfile(
        device="vacuum_cleaner", priority=PRIORITY_LOW,
        typical_w=1200, typical_min=20, can_defer=True, can_interrupt=True,
        peak_hours=[9, 10, 11, 15, 16],
        description="пилосос",
    ),
    "tv": DeviceProfile(
        device="tv", priority=PRIORITY_LOW,
        typical_w=100, typical_min=120, can_defer=True, can_interrupt=True,
        peak_hours=[18, 19, 20, 21, 22],
        description="телевізор",
    ),
    "laptop": DeviceProfile(
        device="laptop", priority=PRIORITY_HIGH,
        typical_w=50, typical_min=180, can_defer=False, can_interrupt=False,
        peak_hours=list(range(8, 23)),
        description="ноутбук",
    ),
    "oven": DeviceProfile(
        device="oven", priority=PRIORITY_MEDIUM,
        typical_w=2000, typical_min=45, can_defer=True, can_interrupt=False,
        peak_hours=[11, 12, 13, 17, 18, 19],
        description="духовка",
    ),
    "electric_hob": DeviceProfile(
        device="electric_hob", priority=PRIORITY_MEDIUM,
        typical_w=2000, typical_min=20, can_defer=True, can_interrupt=False,
        peak_hours=[7, 8, 11, 12, 13, 17, 18, 19],
        description="електрична плита",
    ),
    "electric_stove": DeviceProfile(
        device="electric_stove", priority=PRIORITY_MEDIUM,
        typical_w=2000, typical_min=20, can_defer=True, can_interrupt=False,
        peak_hours=[7, 8, 11, 12, 13, 17, 18, 19],
        description="електрична плита",
    ),
    "coffee_machine": DeviceProfile(
        device="coffee_machine", priority=PRIORITY_LOW,
        typical_w=1000, typical_min=5, can_defer=True, can_interrupt=True,
        peak_hours=[7, 8, 9, 12, 13],
        description="кавомашина",
    ),
    "other": DeviceProfile(
        device="other", priority=PRIORITY_MEDIUM,
        typical_w=200, typical_min=30, can_defer=True, can_interrupt=True,
        peak_hours=list(range(0, 24)),
        description="невідомий прилад",
    ),
}

# Профіль за замовчуванням для нових/невідомих приладів
DEFAULT_PROFILE = DeviceProfile(
    device="unknown", priority=PRIORITY_MEDIUM,
    typical_w=500, typical_min=30, can_defer=True, can_interrupt=True,
    peak_hours=list(range(0, 24)),
    description="прилад",
)


# ---------------------------------------------------------------------------
# Менеджер пріоритетів
# ---------------------------------------------------------------------------

class PriorityManager:
    """
    Керує пріоритетами приладів і дає рекомендації при перевантаженні.
    """

    def __init__(
        self,
        custom_profiles: Optional[Dict[str, DeviceProfile]] = None
    ) -> None:
        self._profiles = dict(DEVICE_PROFILES)
        if custom_profiles:
            self._profiles.update(custom_profiles)

    def get_profile(self, device: str) -> DeviceProfile:
        return self._profiles.get(device, DEFAULT_PROFILE)

    def get_deferrable_devices(
        self, active_devices: Dict[str, float]
    ) -> List[Tuple[str, float, DeviceProfile]]:
        """
        Повертає список приладів які можна вимкнути/відкласти,
        відсортованих від найменш важливих до найважливіших.
        """
        result = []
        for device, power_w in active_devices.items():
            profile = self.get_profile(device)
            if profile.can_defer or profile.can_interrupt:
                result.append((device, power_w, profile))

        # Сортуємо: спочатку найменш пріоритетні і найбільш потужні
        result.sort(key=lambda x: (-x[2].priority, -x[1]))
        return result

    def estimate_conflict_risk(
        self,
        active_devices: Dict[str, float],
        new_device: str,
        power_limit_w: float,
    ) -> Tuple[float, str]:
        """
        Оцінює ризик вмикання нового приладу.
        Повертає (new_total_w, risk_message).
        """
        current_total = sum(active_devices.values())
        new_device_power = self.get_profile(new_device).typical_w
        new_total = current_total + new_device_power
        load_pct = new_total / power_limit_w * 100 if power_limit_w > 0 else 0

        if load_pct >= 95:
            msg = (f"🔴 Вмикання {self.get_profile(new_device).description} "
                   f"(+{new_device_power:.0f}W) призведе до перевантаження! "
                   f"{new_total:.0f}W / {power_limit_w:.0f}W ({load_pct:.0f}%)")
        elif load_pct >= 80:
            msg = (f"⚠️ {self.get_profile(new_device).description} (+{new_device_power:.0f}W) "
                   f"підніме навантаження до {load_pct:.0f}% від ліміту")
        else:
            msg = ""

        return new_total, msg

    def suggest_time_shift(
        self,
        device: str,
        current_hour: int,
        active_devices: Optional[Dict[str, float]] = None,
    ) -> Optional[str]:
        """
        Динамічна порада — коли краще увімкнути прилад.

        Якщо є активні прилади — чекаємо поки вони завершать роботу.
        Інакше пропонуємо найближчий непіковий час.
        """
        from datetime import datetime, timedelta

        profile = self.get_profile(device)
        if not profile.can_defer:
            return None

        now = datetime.now()

        # Якщо є активні прилади — визначаємо коли вони закінчать
        if active_devices:
            # Знаходимо прилад що закінчить найраніше
            soonest_end = None
            for active_dev in active_devices:
                active_profile = self.get_profile(active_dev)
                # Типова тривалість роботи приладу
                end_time = now + timedelta(minutes=active_profile.typical_min)
                if soonest_end is None or end_time < soonest_end:
                    soonest_end = end_time

            if soonest_end:
                # Округляємо до 5 хвилин
                minutes_left = int((soonest_end - now).total_seconds() / 60) + 2
                if minutes_left < 60:
                    return (
                        f"💡 Рекомендую увімкнути {profile.description} "
                        f"через ~{minutes_left} хв — після завершення активних приладів"
                    )
                else:
                    end_str = soonest_end.strftime("%H:%M")
                    return (
                        f"💡 Рекомендую увімкнути {profile.description} "
                        f"після {end_str} — менше навантаження на генератор"
                    )

        # Немає активних — пропонуємо непіковий час
        off_peak = [0, 1, 2, 3, 4, 5, 10, 11, 13, 14, 15, 16]
        if current_hour not in off_peak:
            # Знаходимо найближчий непіковий час
            for delta_h in range(1, 12):
                candidate = (current_hour + delta_h) % 24
                if candidate in off_peak:
                    best_hour = candidate
                    break
            else:
                best_hour = 14

            return (
                f"💡 Рекомендую перенести {profile.description} "
                f"на {best_hour:02d}:00 — менше навантаження на генератор"
            )
        return None