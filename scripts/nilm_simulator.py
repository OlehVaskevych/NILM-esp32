"""
nilm_simulator.py
=================
Симулятор ESP32 для тестування NILM-сервера без Wokwi.

Генерує реалістичні сигнали потужності та публікує їх через MQTT
з правильними часовими вікнами (60с pre + 120с post).

Запуск:
    python scripts/nilm_simulator.py                    # інтерактивне меню
    python scripts/nilm_simulator.py --scenario kettle  # конкретний сценарій
    python scripts/nilm_simulator.py --list             # список сценаріїв

Паралельно запускай mqtt_server.py щоб бачити класифікацію.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
import math
import random
import threading
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import List, Optional

import paho.mqtt.client as mqtt
from dotenv import load_dotenv

load_dotenv(Path(__file__).resolve().parents[1] / ".env")

# ---------------------------------------------------------------------------
# MQTT конфіг
# ---------------------------------------------------------------------------
MQTT_BROKER   = os.getenv("MQTT_BROKER")
MQTT_PORT     = int(os.getenv("MQTT_PORT", "8883"))
MQTT_USER     = os.getenv("MQTT_PUBLISHER_USER")
MQTT_PASSWORD = os.getenv("MQTT_PUBLISHER_PASSWORD")
TOPIC_DATA    = "energy/monitor/data"

DEVICE_ID     = "simulator_v1"

# ---------------------------------------------------------------------------
# Кольори
# ---------------------------------------------------------------------------
R = "\033[91m"; Y = "\033[93m"; G = "\033[92m"
B = "\033[94m"; C = "\033[96m"; W = "\033[0m"; BOLD = "\033[1m"


# ---------------------------------------------------------------------------
# Профілі приладів — реалістичні характеристики сигналу
# ---------------------------------------------------------------------------

@dataclass
class ApplianceProfile:
    name:          str
    power_w:       float        # типова потужність
    noise_pct:     float = 0.02 # шум ±%
    rise_s:        float = 1.0  # секунд до стабільного стану
    has_cycles:    bool  = False # чи є циклічні коливання (пральна)
    cycle_amp:     float = 0.0  # амплітуда циклів (Вт)
    cycle_period:  float = 0.0  # період циклів (секунди)
    label:         str   = ""

    def __post_init__(self):
        if not self.label:
            self.label = self.name


# Потужності відповідають UK-DALE (220-240V UK мережа)
PROFILES: dict[str, ApplianceProfile] = {
    "kettle": ApplianceProfile(
        name="kettle", power_w=2800, noise_pct=0.01,
        rise_s=0.3,   # дуже різке вмикання, ідеально стабільний
        label="kettle"
    ),
    "washing_machine": ApplianceProfile(
        name="washing_machine", power_w=2500, noise_pct=0.12,
        rise_s=10.0,  # повільний набір, великий шум (помпа)
        has_cycles=True, cycle_amp=800, cycle_period=25,
        label="washing_machine"
    ),
    "microwave": ApplianceProfile(
        name="microwave", power_w=1000, noise_pct=0.02,
        rise_s=0.3,   # різке вмикання, стабільний сигнал
        label="microwave"
    ),
    "dishwasher": ApplianceProfile(
        name="dishwasher", power_w=1800, noise_pct=0.08,
        rise_s=4.0,
        has_cycles=True, cycle_amp=400, cycle_period=40,
        label="dishwasher"
    ),
    "toaster": ApplianceProfile(
        name="toaster", power_w=1100, noise_pct=0.01,
        rise_s=0.5,   # стабільний нагрівач
        label="toaster"
    ),
    "vacuum_cleaner": ApplianceProfile(
        name="vacuum_cleaner", power_w=1200, noise_pct=0.15,
        rise_s=2.5,   # повільне вмикання, великий шум мотора
        has_cycles=True, cycle_amp=250, cycle_period=4,
        label="vacuum_cleaner"
    ),
    "electric_heater": ApplianceProfile(
        name="electric_heater", power_w=2000, noise_pct=0.005,
        rise_s=0.3,   # миттєве, найстабільніший сигнал
        label="electric_heater"
    ),
    "fridge": ApplianceProfile(
        name="fridge", power_w=150, noise_pct=0.06,
        rise_s=3.0,
        label="fridge"
    ),
    "hair_dryer": ApplianceProfile(
        name="hair_dryer", power_w=1600, noise_pct=0.06,
        rise_s=0.8,
        has_cycles=True, cycle_amp=100, cycle_period=8,
        label="hair_dryer"
    ),
    "iron": ApplianceProfile(
        name="iron", power_w=2000, noise_pct=0.02,
        rise_s=0.5,
        has_cycles=True, cycle_amp=1200, cycle_period=18,
        label="iron"
    ),
}

# Базове споживання будинку — UK-DALE будинки мають ~2000W постійного фону
# (комп'ютери, телевізори, світло, бойлер, холодильник тощо)
# Це критично для правильної нормалізації фічей моделлю
BASELINE_W        = 200.0   # холодильник + освітлення
BASELINE_NOISE    = 0.02    # 2% шум — стабільний фон
# Реалістичний фон будинку як в UK-DALE (~2000W)
BACKGROUND_POWER  = 1800.0  # бойлер + ПК + телевізор
BACKGROUND_NOISE  = 0.02    # 2% коливання (не 15%!)


# ---------------------------------------------------------------------------
# Генератор сигналу
# ---------------------------------------------------------------------------

def generate_power(
    active_appliances: dict[str, float],
    t_since_last_event: float,
    last_event_profile: Optional[ApplianceProfile],
) -> float:
    """
    Генерує реалістичне значення потужності з шумом та перехідними процесами.
    active_appliances: {name: target_power}
    """
    # Реалістичний шум baseline (~8%) для ненульового std_power_before
    baseline_noise   = BASELINE_W * BASELINE_NOISE * (random.random() * 2 - 1)
    background_noise = BACKGROUND_POWER * BACKGROUND_NOISE * (random.random() * 2 - 1)
    total = BASELINE_W + baseline_noise + BACKGROUND_POWER + background_noise

    for name, target_power in active_appliances.items():
        profile = PROFILES.get(name)
        if profile is None:
            total += target_power
            continue

        # Перехідний процес (rise)
        if t_since_last_event < profile.rise_s:
            ratio = t_since_last_event / profile.rise_s
            # S-подібна крива
            ratio = 3 * ratio**2 - 2 * ratio**3
        else:
            ratio = 1.0

        power = target_power * ratio

        # Циклічні коливання
        if profile.has_cycles and profile.cycle_period > 0:
            cycle = profile.cycle_amp * math.sin(
                2 * math.pi * time.time() / profile.cycle_period
            )
            power += cycle * ratio

        # Шум
        noise = power * profile.noise_pct * (random.random() * 2 - 1)
        total += max(0, power + noise)

    return round(total, 1)


# ---------------------------------------------------------------------------
# Сценарії
# ---------------------------------------------------------------------------

@dataclass
class Step:
    """Один крок сценарію."""
    action:   str        # "on" | "off" | "wait" | "comment"
    appliance: str = ""
    duration:  int = 0   # секунди
    message:   str = ""


@dataclass
class Scenario:
    name:        str
    description: str
    steps:       List[Step]
    pre_fill_s:  int = 65
    sim_hour:    int | None = None  # підміна години для ML (None = реальний час)


SCENARIOS: dict[str, Scenario] = {

    "kettle": Scenario(
        name="kettle",
        description="Чайник — одиночний прилад з чітким сигналом",
        steps=[
            Step("comment", message="Заповнюємо pre-вікно (65с фону)..."),
            Step("wait",    duration=65),
            Step("comment", message="Вмикаємо чайник"),
            Step("on",      appliance="kettle"),
            Step("wait",    duration=130),  # post-вікно для rising edge
            Step("comment", message="Вимикаємо чайник"),
            Step("off",     appliance="kettle"),
            Step("wait",    duration=70),   # post-вікно для falling edge (було 30)
        ]
    ),

    "washing": Scenario(
        name="washing",
        description="Пральна машина — циклічний сигнал",
        steps=[
            Step("wait",    duration=65),
            Step("comment", message="Вмикаємо пральну машину"),
            Step("on",      appliance="washing_machine"),
            Step("wait",    duration=130),
            Step("comment", message="Вимикаємо пральну машину"),
            Step("off",     appliance="washing_machine"),
            Step("wait",    duration=70),
        ]
    ),

    "overload": Scenario(
        name="overload",
        description="Перевантаження — чайник + пральна при ліміті 3500W",
        steps=[
            Step("wait",    duration=65),
            Step("comment", message="Вмикаємо пральну машину (1800W)"),
            Step("on",      appliance="washing_machine"),
            Step("wait",    duration=130),
            Step("comment", message="Вмикаємо чайник (2200W) → разом 4150W!"),
            Step("on",      appliance="kettle"),
            Step("wait",    duration=130),
            Step("comment", message="Вимикаємо чайник"),
            Step("off",     appliance="kettle"),
            Step("wait",    duration=30),
            Step("comment", message="Вимикаємо пральну машину"),
            Step("off",     appliance="washing_machine"),
            Step("wait",    duration=30),
        ]
    ),

    "morning": Scenario(
        name="morning",
        description="Ранковий сценарій — послідовне вмикання приладів",
        sim_hour=8,  # симулюємо 8 ранку — типовий час UK-DALE для кухонних приладів
        steps=[
            Step("wait",    duration=65),
            Step("comment", message="Вмикаємо чайник"),
            Step("on",      appliance="kettle"),
            Step("wait",    duration=130),
            Step("comment", message="Вимикаємо чайник"),
            Step("off",     appliance="kettle"),
            Step("wait",    duration=30),
            Step("comment", message="Вмикаємо тостер"),
            Step("on",      appliance="toaster"),
            Step("wait",    duration=130),
            Step("comment", message="Вимикаємо тостер"),
            Step("off",     appliance="toaster"),
            Step("wait",    duration=30),
            Step("comment", message="Вмикаємо мікрохвильовку"),
            Step("on",      appliance="microwave"),
            Step("wait",    duration=130),
            Step("comment", message="Вимикаємо мікрохвильовку"),
            Step("off",     appliance="microwave"),
            Step("wait",    duration=70),
        ]
    ),

    "multi": Scenario(
        name="multi",
        description="Кілька приладів одночасно — тест на точність",
        steps=[
            Step("wait",    duration=65),
            Step("comment", message="Вмикаємо посудомийну машину"),
            Step("on",      appliance="dishwasher"),
            Step("wait",    duration=130),
            Step("comment", message="Вмикаємо пилосос поки посудомийна працює"),
            Step("on",      appliance="vacuum_cleaner"),
            Step("wait",    duration=130),
            Step("comment", message="Вимикаємо пилосос"),
            Step("off",     appliance="vacuum_cleaner"),
            Step("wait",    duration=30),
            Step("comment", message="Вимикаємо посудомийну"),
            Step("off",     appliance="dishwasher"),
            Step("wait",    duration=30),
        ]
    ),

    "all": Scenario(
        name="all",
        description="Повний тест — всі основні прилади по черзі",
        pre_fill_s=65,
        steps=[
            Step("wait", duration=65),
        ] + [
            step
            for appliance in ["kettle", "washing_machine", "microwave",
                               "dishwasher", "toaster", "vacuum_cleaner",
                               "electric_heater"]
            for step in [
                Step("comment", message=f"Тестуємо: {appliance}"),
                Step("on",      appliance=appliance),
                Step("wait",    duration=130),
                Step("off",     appliance=appliance),
                Step("wait",    duration=45),
            ]
        ]
    ),

    "quick": Scenario(
        name="quick",
        description="Швидкий тест (прискорений режим 3x) — чайник і пральна",
        steps=[
            Step("comment", message="Швидкий тест: прискорено в 3 рази"),
            Step("wait",    duration=22),   # 65/3
            Step("comment", message="ON: kettle"),
            Step("on",      appliance="kettle"),
            Step("wait",    duration=44),   # 130/3
            Step("comment", message="OFF: kettle"),
            Step("off",     appliance="kettle"),
            Step("wait",    duration=11),
            Step("comment", message="ON: washing_machine"),
            Step("on",      appliance="washing_machine"),
            Step("wait",    duration=44),
            Step("comment", message="OFF: washing_machine"),
            Step("off",     appliance="washing_machine"),
            Step("wait",    duration=11),
        ]
    ),
}


# ---------------------------------------------------------------------------
# Симулятор
# ---------------------------------------------------------------------------

class NilmSimulator:
    def __init__(self, speed: float = 1.0) -> None:
        self.speed = speed  # 1.0=нормально, 3.0=прискорено
        self.active: dict[str, float] = {}
        self.last_event_t = time.time()
        self.last_event_profile: Optional[ApplianceProfile] = None
        self.sample_id = 0
        self.running = False
        self._client: Optional[mqtt.Client] = None
        self._connected = False

    # ── MQTT ────────────────────────────────────────────────────────────

    def connect(self) -> bool:
        self._client = mqtt.Client(
            client_id="nilm_simulator",
            protocol=mqtt.MQTTv5,
        )
        self._client.username_pw_set(MQTT_USER, MQTT_PASSWORD)
        self._client.tls_set()
        self._client.on_connect    = self._on_connect
        self._client.on_disconnect = self._on_disconnect

        print(f"{B}Підключення до {MQTT_BROKER}:{MQTT_PORT}...{W}")
        try:
            self._client.connect(MQTT_BROKER, MQTT_PORT, keepalive=60)
            self._client.loop_start()
            # чекаємо підключення
            for _ in range(30):
                if self._connected:
                    break
                time.sleep(0.5)
            return self._connected
        except Exception as e:
            print(f"{R}Помилка підключення: {e}{W}")
            return False

    def _on_connect(self, client, userdata, flags, rc, props=None):
        if rc == 0:
            self._connected = True
            print(f"{G}✓ MQTT підключено{W}")
        else:
            print(f"{R}✗ MQTT помилка: {rc}{W}")

    def _on_disconnect(self, client, userdata, rc, props=None):
        self._connected = False

    def _publish(self, power: float, sim_hour: int | None = None) -> None:
        self.sample_id += 1
        # Якщо вказано sim_hour — підміняємо timestamp щоб сервер
        # бачив реалістичний час доби (morning=8, evening=18 тощо).
        # Це потрібно для правильної ML-класифікації без зміни коду сервера.
        if sim_hour is not None:
            now = datetime.now()
            from datetime import datetime as dt2
            fake_dt = now.replace(hour=sim_hour, minute=now.minute, second=now.second)
            import calendar
            ts = float(calendar.timegm(fake_dt.timetuple()))
        else:
            ts = time.time()
        payload = {
            "device_id":   DEVICE_ID,
            "sample_id":   self.sample_id,
            "power":       power,
            "current_rms": round(power / 220.0, 3),
            "voltage":     220.0,
            "timestamp":   ts,
        }
        self._client.publish(TOPIC_DATA, json.dumps(payload))

    # ── Потік публікації ─────────────────────────────────────────────────

    def _publish_loop(self, sim_hour: int | None = None) -> None:
        """Публікує вимірювання кожну секунду (з урахуванням швидкості)."""
        interval = 1.0 / self.speed
        while self.running:
            t_since = time.time() - self.last_event_t
            power = generate_power(self.active, t_since, self.last_event_profile)
            self._publish(power, sim_hour=sim_hour)
            time.sleep(interval)

    # ── Виконання сценарію ───────────────────────────────────────────────

    def run_scenario(self, scenario: Scenario) -> None:
        self.running = True
        pub_thread = threading.Thread(
            target=self._publish_loop,
            kwargs={"sim_hour": scenario.sim_hour},
            daemon=True,
        )
        pub_thread.start()

        total_s = sum(s.duration for s in scenario.steps if s.action == "wait")
        adjusted = total_s / self.speed

        print(f"\n{BOLD}{C}{'='*55}{W}")
        print(f"{BOLD}{C}  Сценарій: {scenario.name.upper()}{W}")
        print(f"{C}  {scenario.description}{W}")
        print(f"{C}  Загальний час: ~{adjusted:.0f}с (швидкість {self.speed}x){W}")
        print(f"{BOLD}{C}{'='*55}{W}\n")
        print(f"{Y}Починаємо через 3с...{W}")
        time.sleep(3)

        try:
            for step in scenario.steps:

                if step.action == "comment":
                    ts = datetime.now().strftime("%H:%M:%S")
                    print(f"{Y}[{ts}] ▶ {step.message}{W}")

                elif step.action == "on":
                    profile = PROFILES.get(step.appliance)
                    power   = profile.power_w if profile else 500.0
                    self.active[step.appliance] = power
                    self.last_event_t       = time.time()
                    self.last_event_profile = profile
                    ts = datetime.now().strftime("%H:%M:%S")
                    print(f"{G}[{ts}] ⬆ ON:  {step.appliance:<20} +{power:.0f}W  "
                          f"(total ≈ {sum(self.active.values()) + BASELINE_W:.0f}W){W}")

                elif step.action == "off":
                    power = self.active.pop(step.appliance, 0)
                    self.last_event_t       = time.time()
                    self.last_event_profile = PROFILES.get(step.appliance)
                    ts = datetime.now().strftime("%H:%M:%S")
                    print(f"{R}[{ts}] ⬇ OFF: {step.appliance:<20} -{power:.0f}W  "
                          f"(total ≈ {sum(self.active.values()) + BASELINE_W:.0f}W){W}")

                elif step.action == "wait":
                    dur = step.duration / self.speed
                    self._wait_with_progress(dur, step.duration)

        except KeyboardInterrupt:
            print(f"\n{Y}Сценарій перервано користувачем.{W}")
        finally:
            self.running = False
            pub_thread.join(timeout=3)

        print(f"\n{G}{'='*55}{W}")
        print(f"{G}  Сценарій завершено. Відправлено {self.sample_id} вимірювань.{W}")
        print(f"{G}{'='*55}{W}\n")

    def _wait_with_progress(self, real_s: float, sim_s: int) -> None:
        """Чекає з прогрес-баром (оновлює той самий рядок)."""
        bar_w = 40
        start = time.time()
        while True:
            elapsed = time.time() - start
            if elapsed >= real_s:
                break
            pct       = min(elapsed / real_s, 1.0)
            filled    = int(bar_w * pct)
            bar       = "\u2588" * filled + "\u2591" * (bar_w - filled)
            remaining = real_s - elapsed
            print(
                f"  [{bar}] {elapsed:.0f}/{real_s:.0f}\u0441  "
                f"(~{remaining:.0f}\u0441 \u0437\u0430\u043b\u0438\u0448\u0438\u043b\u043e\u0441\u044c)  ",
                end="\r", flush=True,
            )
            time.sleep(0.5)
        print(" " * 75, end="\r", flush=True)


# ---------------------------------------------------------------------------
# Інтерактивне меню
# ---------------------------------------------------------------------------

def interactive_menu(simulator: NilmSimulator) -> None:
    while True:
        print(f"\n{BOLD}{B}{'='*55}{W}")
        print(f"{BOLD}{B}  NILM Simulator — інтерактивне меню{W}")
        print(f"{B}  Швидкість: {simulator.speed}x{W}")
        print(f"{BOLD}{B}{'='*55}{W}")

        print(f"\n{BOLD}Доступні сценарії:{W}")
        for i, (key, sc) in enumerate(SCENARIOS.items(), 1):
            total_s = sum(s.duration for s in sc.steps if s.action == "wait")
            adj     = int(total_s / simulator.speed)
            print(f"  {G}{i}.{W} {key:<15} — {sc.description} (~{adj}с)")

        print(f"\n  {Y}s.{W} Змінити швидкість (поточна: {simulator.speed}x)")
        print(f"  {R}q.{W} Вийти")

        choice = input(f"\n{BOLD}Вибір: {W}").strip().lower()

        if choice == "q":
            print(f"{Y}До побачення!{W}")
            break
        elif choice == "s":
            try:
                spd = float(input("Нова швидкість (1=нормально, 3=швидко, 0.5=повільно): "))
                simulator.speed = max(0.1, min(10.0, spd))
                print(f"{G}Швидкість встановлена: {simulator.speed}x{W}")
            except ValueError:
                print(f"{R}Некоректне значення{W}")
        else:
            # Пошук за номером або назвою
            sc = None
            keys = list(SCENARIOS.keys())
            if choice.isdigit():
                idx = int(choice) - 1
                if 0 <= idx < len(keys):
                    sc = SCENARIOS[keys[idx]]
            elif choice in SCENARIOS:
                sc = SCENARIOS[choice]

            if sc:
                simulator.run_scenario(sc)
            else:
                print(f"{R}Невідомий вибір: {choice}{W}")


# ---------------------------------------------------------------------------
# Точка входу
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(
        description="NILM Simulator — симуляція ESP32 для тестування NILM-сервера"
    )
    parser.add_argument("--scenario", "-s", help="Назва сценарію для запуску")
    parser.add_argument("--speed",    "-x", type=float, default=1.0,
                        help="Швидкість симуляції (1=нормально, 3=швидко)")
    parser.add_argument("--list",     "-l", action="store_true",
                        help="Показати список сценаріїв")
    args = parser.parse_args()

    if args.list:
        print(f"\n{BOLD}Доступні сценарії:{W}")
        for key, sc in SCENARIOS.items():
            total_s = sum(s.duration for s in sc.steps if s.action == "wait")
            print(f"  {G}{key:<15}{W} — {sc.description} (~{total_s}с)")
        print(f"\nЗапуск: python scripts/nilm_simulator.py --scenario <назва>")
        return

    sim = NilmSimulator(speed=args.speed)

    if not sim.connect():
        print(f"{R}Не вдалося підключитися до MQTT. Перевір .env{W}")
        sys.exit(1)

    if args.scenario:
        sc = SCENARIOS.get(args.scenario)
        if not sc:
            print(f"{R}Невідомий сценарій: {args.scenario}{W}")
            print(f"Доступні: {', '.join(SCENARIOS.keys())}")
            sys.exit(1)
        sim.run_scenario(sc)
    else:
        interactive_menu(sim)

    sim._client.loop_stop()
    sim._client.disconnect()


if __name__ == "__main__":
    main()
