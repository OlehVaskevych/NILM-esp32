"""
telegram_bot.py
===============
Telegram бот для системи моніторингу енергоспоживання.

Команди:
    /status      — поточне навантаження і активні прилади
    /summary     — підсумок за день
    /setlimit N  — встановити ліміт генератора (Вт)
    /devices     — список всіх відомих приладів
    /profiles    — переглянути/оновити профілі потужності
    /help        — список команд

Active Learning:
    При впевненості ML < 60% бот запитує користувача який прилад
    і зберігає відповідь для покращення профілів.

Запуск (окремий процес поруч з mqtt_server.py):
    python scripts/telegram_bot.py

Або інтегровано в mqtt_server.py через TelegramBot.start_polling().
"""
from __future__ import annotations

import json
import logging
import os
import threading
import time
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Optional
import urllib.request
import urllib.parse

logger = logging.getLogger(__name__)

PROJECT_ROOT = Path(__file__).resolve().parents[1]
FEEDBACK_FILE = PROJECT_ROOT / "models" / "user_feedback.json"
USER_POWER_TABLE_FILE = PROJECT_ROOT / "models" / "user_power_table.json"


# ---------------------------------------------------------------------------
# Профілі приладів (українські назви)
# ---------------------------------------------------------------------------
DEVICE_NAMES_UA = {
    "kettle":          "🫖 Чайник",
    "washing_machine": "🫧 Пральна машина",
    "microwave":       "📡 Мікрохвильовка",
    "dishwasher":      "🍽️ Посудомийна машина",
    "toaster":         "🍞 Тостер",
    "vacuum_cleaner":  "🌀 Пилосос",
    "electric_heater": "🔥 Обігрівач",
    "hair_dryer":      "💨 Фен",
    "iron":            "👔 Праска",
    "fridge":          "🧊 Холодильник",
    "freezer":         "❄️ Морозильник",
    "washer_dryer":    "🧺 Пральна-сушарка",
    "oven":            "🍕 Духовка",
    "tv":              "📺 Телевізор",
    "laptop":          "💻 Ноутбук",
    "other":           "❓ Невідомий прилад",
}


# ---------------------------------------------------------------------------
# Telegram API клієнт (без зовнішніх залежностей)
# ---------------------------------------------------------------------------

class TelegramAPI:
    """Мінімальний Telegram Bot API клієнт через urllib."""

    def __init__(self, token: str) -> None:
        self.token   = token
        self.base    = f"https://api.telegram.org/bot{token}"
        self.offset  = 0

    def _post(self, method: str, data: dict) -> dict:
        url     = f"{self.base}/{method}"
        payload = json.dumps(data).encode()
        req     = urllib.request.Request(
            url, data=payload,
            headers={"Content-Type": "application/json"},
        )
        try:
            with urllib.request.urlopen(req, timeout=35) as resp:
                return json.loads(resp.read())
        except Exception as e:
            if "timed out" not in str(e).lower():
                logger.error(f"Telegram API error ({method}): {e}")
            return {}

    def send_message(
        self,
        chat_id: str,
        text: str,
        reply_markup: Optional[dict] = None,
        parse_mode: str = "HTML",
    ) -> dict:
        data: dict = {
            "chat_id":    chat_id,
            "text":       text,
            "parse_mode": parse_mode,
        }
        if reply_markup:
            data["reply_markup"] = reply_markup
        return self._post("sendMessage", data)

    def get_updates(self, timeout: int = 25) -> list:
        data = {
            "offset":  self.offset,
            "timeout": timeout,
            "allowed_updates": ["message", "callback_query"],
        }
        result = self._post("getUpdates", data)
        updates = result.get("result", [])
        if updates:
            self.offset = updates[-1]["update_id"] + 1
        return updates

    def answer_callback_query(self, callback_query_id: str, text: str = "") -> None:
        self._post("answerCallbackQuery", {
            "callback_query_id": callback_query_id,
            "text": text,
        })


# ---------------------------------------------------------------------------
# Telegram бот
# ---------------------------------------------------------------------------

class TelegramBot:
    """
    Telegram бот для NILM системи.

    Підтримує команди і Active Learning через inline кнопки.
    """

    def __init__(
        self,
        token: str,
        chat_id: str,
        assistant=None,          # NilmAssistant або None
        profiles_path: Optional[Path] = None,
    ) -> None:
        self.api       = TelegramAPI(token)
        self.chat_id   = str(chat_id)
        self.assistant = assistant
        self.profiles_path = profiles_path or (PROJECT_ROOT / "models" / "device_profiles.json")

        # Очікуємо підтвердження: {message_id: {delta_w, ml_device}}
        self._pending_confirmations: dict = {}

        # Буфер для об'єднання повідомлень (затримка 2с)
        self._msg_buffer: list = []
        self._buffer_timer: Optional[threading.Timer] = None
        self._buffer_lock = threading.Lock()

        # Завантажуємо або створюємо файл відповідей
        self._load_feedback()
        self._load_user_power_table()

        self._running = False
        logger.info("Telegram бот ініціалізовано")

    # ── Запуск ──────────────────────────────────────────────────────────

    def start_polling(self) -> None:
        """Запускає polling у фоновому потоці."""
        self._running = True
        t = threading.Thread(target=self._polling_loop, daemon=True)
        t.start()
        logger.info("Telegram polling запущено")

    def stop(self) -> None:
        self._running = False

    def _polling_loop(self) -> None:
        while self._running:
            try:
                updates = self.api.get_updates(timeout=20)
                for update in updates:
                    self._handle_update(update)
            except Exception as e:
                logger.error(f"Polling error: {e}")
                time.sleep(5)

    # ── Обробка оновлень ────────────────────────────────────────────────

    def _handle_update(self, update: dict) -> None:
        if "message" in update:
            self._handle_message(update["message"])
        elif "callback_query" in update:
            self._handle_callback(update["callback_query"])

    def _handle_message(self, msg: dict) -> None:
        chat_id = str(msg.get("chat", {}).get("id", ""))
        text    = msg.get("text", "").strip()

        if not text.startswith("/"):
            return

        parts   = text.split()
        command = parts[0].lower()

        if command == "/start" or command == "/help":
            self._cmd_help(chat_id)
        elif command == "/status":
            self._cmd_status(chat_id)
        elif command == "/summary":
            self._cmd_summary(chat_id)
        elif command == "/devices":
            self._cmd_devices(chat_id)
        elif command == "/setlimit":
            limit = float(parts[1]) if len(parts) > 1 else None
            self._cmd_setlimit(chat_id, limit)
        elif command == "/profiles":
            self._cmd_profiles(chat_id)
        elif command == "/feedback":
            self._cmd_show_feedback(chat_id)
        else:
            self.send(chat_id, "❓ Невідома команда. Напиши /help")

    def _handle_callback(self, cb: dict) -> None:
        """Обробляє натискання inline кнопок (Active Learning)."""
        query_id = cb["id"]
        chat_id  = str(cb["message"]["chat"]["id"])
        data     = cb.get("data", "")

        self.api.answer_callback_query(query_id)

        if data.startswith("confirm_"):
            # confirm_kettle_2800
            parts  = data.split("_")
            device = parts[1]
            delta  = float(parts[2]) if len(parts) > 2 else 0

            self._save_feedback(device, delta, confirmed=True)
            ua_name = DEVICE_NAMES_UA.get(device, device)
            self.send(chat_id, f"✅ Дякую! Записав: {ua_name} (~{delta:.0f}W)")

        elif data.startswith("reject_"):
            # reject_kettle_2800 → показуємо список для вибору
            parts = data.split("_")
            delta = float(parts[2]) if len(parts) > 2 else 0
            self._ask_correct_device(chat_id, delta)

        elif data.startswith("select_"):
            # select_microwave_1100
            parts  = data.split("_")
            device = parts[1]
            delta  = float(parts[2]) if len(parts) > 2 else 0

            self._save_feedback(device, delta, confirmed=True)
            ua_name = DEVICE_NAMES_UA.get(device, device)
            self.send(chat_id, f"✅ Записав: {ua_name} (~{delta:.0f}W)\nДякую за навчання системи! 🤖")

    # ── Команди ─────────────────────────────────────────────────────────

    def _cmd_help(self, chat_id: str) -> None:
        self.send(chat_id,
            "🤖 <b>NILM Energy Monitor</b>\n\n"
            "Доступні команди:\n"
            "/status — поточне навантаження\n"
            "/summary — підсумок за день\n"
            "/devices — активні прилади\n"
            "/setlimit 3500 — ліміт генератора (Вт)\n"
            "/profiles — профілі потужності\n"
            "/feedback — статистика навчання\n"
            "/help — ця довідка"
        )

    def _cmd_status(self, chat_id: str) -> None:
        if self.assistant:
            self.send(chat_id, self.assistant.get_status_message())
        else:
            self.send(chat_id, "⚠️ Асистент не підключено")

    def _cmd_summary(self, chat_id: str) -> None:
        if self.assistant:
            self.send(chat_id, self.assistant.get_daily_summary())
        else:
            self.send(chat_id, "⚠️ Асистент не підключено")

    def _cmd_devices(self, chat_id: str) -> None:
        if not self.assistant:
            self.send(chat_id, "⚠️ Асистент не підключено")
            return
        snap   = self.assistant.analyzer.get_snapshot()
        active = snap.active_devices
        if not active:
            self.send(chat_id, "💤 Зараз жодного приладу не активно")
            return
        lines = [f"🔌 <b>Активні прилади:</b>\n"]
        for device, power in sorted(active.items(), key=lambda x: x[1], reverse=True):
            ua = DEVICE_NAMES_UA.get(device, device)
            lines.append(f"  • {ua}: {power:.0f}W")
        lines.append(f"\n📊 Всього: {snap.total_power_w:.0f}W / {snap.power_limit_w:.0f}W")
        self.send(chat_id, "\n".join(lines))

    def _cmd_setlimit(self, chat_id: str, limit: Optional[float]) -> None:
        if limit is None:
            self.send(chat_id, "❌ Вкажи ліміт: /setlimit 3500")
            return
        if limit < 500 or limit > 15000:
            self.send(chat_id, "❌ Ліміт має бути від 500 до 15000 Вт")
            return
        if self.assistant:
            msg = self.assistant.set_power_limit(limit)
            self.send(chat_id, msg)
            # Оновлюємо user_power_table
            self._user_power_table["generator_limit_w"] = limit
            self._save_user_power_table()
        else:
            self.send(chat_id, f"✅ Ліміт: {limit:.0f}W (асистент не підключено)")

    def _cmd_profiles(self, chat_id: str) -> None:
        """Показує поточні профілі потужності."""
        if not self.profiles_path.exists():
            self.send(chat_id, "❌ Профілі не знайдено. Запусти build_profiles.py")
            return
        with open(self.profiles_path, encoding="utf-8") as f:
            data = json.load(f)
        profiles = data.get("profiles", {})
        lines = ["📋 <b>Профілі приладів:</b>\n"]
        for device, info in sorted(profiles.items(),
                                   key=lambda x: x[1]["abs_delta_median_w"],
                                   reverse=True):
            ua      = DEVICE_NAMES_UA.get(device, device)
            median  = info["abs_delta_median_w"]
            p25     = info.get("abs_delta_p25_w", 0)
            p75     = info.get("abs_delta_p75_w", 0)
            n       = info.get("n_samples", 0)
            lines.append(f"  {ua}: {median:.0f}W [{p25:.0f}-{p75:.0f}W] (n={n})")
        # Користувацька таблиця
        if self._user_power_table.get("overrides"):
            lines.append("\n🔧 <b>Користувацькі налаштування:</b>")
            for device, ranges in self._user_power_table["overrides"].items():
                ua = DEVICE_NAMES_UA.get(device, device)
                lines.append(f"  {ua}: {ranges[0]}-{ranges[1]}W")
        self.send(chat_id, "\n".join(lines))

    def _cmd_show_feedback(self, chat_id: str) -> None:
        """Показує статистику зібраного feedback."""
        total = len(self._feedback.get("responses", []))
        if total == 0:
            self.send(chat_id,
                "📊 Ще немає підтверджень від користувача.\n"
                "Система буде запитувати вас коли впевненість ML < 60%."
            )
            return
        from collections import Counter
        counts = Counter(r["device"] for r in self._feedback["responses"])
        lines  = [f"📊 <b>Статистика навчання ({total} відповідей):</b>\n"]
        for device, cnt in counts.most_common(10):
            ua = DEVICE_NAMES_UA.get(device, device)
            lines.append(f"  {ua}: {cnt} підтверджень")
        if total >= 50:
            lines.append(
                "\n💡 Накопичено достатньо даних!\n"
                "Запусти: <code>python scripts/build_profiles.py</code>"
            )
        else:
            lines.append(f"\n⏳ Прогрес: {total}/50 для оновлення профілів")
        self.send(chat_id, "\n".join(lines))

    # ── Active Learning ─────────────────────────────────────────────────

    def ask_confirm_device(
        self,
        chat_id: str,
        device: str,
        confidence: float,
        delta_w: float,
    ) -> None:
        """
        Запитує користувача чи правильно визначено прилад.
        Викликається з mqtt_server при confidence < 0.60.
        """
        ua_name = DEVICE_NAMES_UA.get(device, device)
        delta_str = f"{delta_w:.0f}"

        keyboard = {
            "inline_keyboard": [[
                {
                    "text": f"✅ Так, це {ua_name}",
                    "callback_data": f"confirm_{device}_{delta_str}",
                },
                {
                    "text": "❌ Ні, інший прилад",
                    "callback_data": f"reject_{device}_{delta_str}",
                },
            ]]
        }
        self.send(
            chat_id,
            f"❓ <b>Визначено прилад</b>\n\n"
            f"Прилад: {ua_name}\n"
            f"Зміна потужності: ~{delta_w:.0f}W\n"
            f"Впевненість ML: {confidence:.0%}\n\n"
            f"Це правильно?",
            reply_markup=keyboard,
        )

    def notify_device_detected(
        self,
        device: str,
        confidence: float,
        delta_w: float,
        method: str = "ML",
    ) -> None:
        """Сповіщення про виявлений прилад (тільки при впевненості > 60%)."""
        ua_name  = DEVICE_NAMES_UA.get(device, device)
        icon     = "↑" if delta_w > 0 else "↓"
        action   = "увімкнено" if delta_w > 0 else "вимкнено"

        self.send(
            self.chat_id,
            f"{icon} <b>{ua_name}</b> {action}\n"
            f"Потужність: {abs(delta_w):.0f}W | {method} {confidence:.0%}",
        )

    def _ask_correct_device(self, chat_id: str, delta_w: float) -> None:
        """Показує список приладів для вибору правильного."""
        delta_str = f"{delta_w:.0f}"
        # Показуємо найбільш ймовірні прилади по потужності
        buttons = []
        row = []
        for device, ua_name in list(DEVICE_NAMES_UA.items())[:12]:
            if device == "other":
                continue
            row.append({
                "text": ua_name,
                "callback_data": f"select_{device}_{delta_str}",
            })
            if len(row) == 2:
                buttons.append(row)
                row = []
        if row:
            buttons.append(row)

        self.send(
            chat_id,
            f"🔍 Який прилад було увімкнено (~{delta_w:.0f}W)?",
            reply_markup={"inline_keyboard": buttons},
        )

    # ── Сповіщення ──────────────────────────────────────────────────────

    def send_alert(self, message: str, severity: str = "info") -> None:
        """Додає alert до буфера — надсилається разом з device notify."""
        icons = {"critical": "🔴", "warning": "🟡", "info": "🟢"}
        icon  = icons.get(severity, "ℹ️")
        # Фільтруємо технічні дублікати
        SKIP = [
            "КРИТИЧНЕ НАВАНТАЖЕННЯ",
            "КРИТИЧНО:",
        ]
        if any(s in message for s in SKIP):
            return  # ці покриваються device notify
        with self._buffer_lock:
            self._msg_buffer.append(("alert", severity, f"{icon} {message}"))
            self._schedule_flush()

    def notify_device_detected(
        self,
        device: str,
        confidence: float,
        delta_w: float,
        method: str = "ML",
        extra_alerts: Optional[list] = None,
    ) -> None:
        """Додає сповіщення про прилад до буфера."""
        ua_name  = DEVICE_NAMES_UA.get(device, device)
        icon     = "↑" if delta_w > 0 else "↓"
        action   = "увімкнено" if delta_w > 0 else "вимкнено"
        with self._buffer_lock:
            self._msg_buffer.append((
                "device", device, delta_w, confidence, method,
                f"{icon} {ua_name} {action} | {abs(delta_w):.0f}W | {method} {confidence:.0%}"
            ))
            self._schedule_flush()

    def _schedule_flush(self) -> None:
        """Планує відправку буфера через 2с."""
        if self._buffer_timer:
            self._buffer_timer.cancel()
        self._buffer_timer = threading.Timer(2.0, self._flush_buffer)
        self._buffer_timer.daemon = True
        self._buffer_timer.start()

    def _flush_buffer(self) -> None:
        """Об'єднує і відправляє всі накопичені повідомлення."""
        with self._buffer_lock:
            if not self._msg_buffer:
                return
            buffer = self._msg_buffer.copy()
            self._msg_buffer.clear()
            self._buffer_timer = None

        # Групуємо: device + alerts разом
        device_lines = []
        alert_lines  = []
        seen_alerts  = set()  # для дедублікації

        for item in buffer:
            if item[0] == "device":
                device_lines.append(item[5])
            elif item[0] == "alert":
                line = item[2]
                # Дедублікація по ключовим словам
                key = line[2:50]  # без іконки, перші 50 символів
                if key not in seen_alerts:
                    seen_alerts.add(key)
                    alert_lines.append(line)

        # Для alerts залишаємо тільки найважливіші
        # (перевантаження + рекомендація, без дублів)
        filtered_alerts = []
        has_overload = False
        has_plan     = False
        for line in alert_lines:
            if "призведе до перевантаження" in line and not has_overload:
                has_overload = True
                filtered_alerts.append(line)
            elif "Рекомендую" in line and not has_plan:
                has_plan = True
                filtered_alerts.append(line)
            elif "УВАГА" in line or "наближаємось" in line:
                filtered_alerts.append(line)

        # Об'єднуємо в одне повідомлення
        SEP = "\n"
        if device_lines and filtered_alerts:
            text = SEP.join(device_lines) + SEP + SEP.join(filtered_alerts)
            self.send(self.chat_id, text)
        elif device_lines:
            self.send(self.chat_id, SEP.join(device_lines))
        elif filtered_alerts:
            # Тільки alerts без device
            self.send(self.chat_id, SEP.join(filtered_alerts[:2]))

    def send(self, chat_id: str, text: str,
             reply_markup: Optional[dict] = None) -> None:
        """Відправляє повідомлення."""
        self.api.send_message(chat_id, text, reply_markup=reply_markup)

    # ── Feedback / User Power Table ──────────────────────────────────────

    def _load_feedback(self) -> None:
        if FEEDBACK_FILE.exists():
            with open(FEEDBACK_FILE, encoding="utf-8") as f:
                self._feedback = json.load(f)
        else:
            self._feedback = {"responses": []}

    def _save_feedback(
        self, device: str, delta_w: float, confirmed: bool
    ) -> None:
        self._feedback["responses"].append({
            "device":    device,
            "delta_w":   delta_w,
            "confirmed": confirmed,
            "timestamp": datetime.now().isoformat(),
        })
        FEEDBACK_FILE.parent.mkdir(parents=True, exist_ok=True)
        with open(FEEDBACK_FILE, "w", encoding="utf-8") as f:
            json.dump(self._feedback, f, indent=2, ensure_ascii=False)

        # Оновлюємо user_power_table
        self._update_user_power_table(device, delta_w)

        # Якщо накопичилось 50+ — повідомляємо
        total = len(self._feedback["responses"])
        if total in (50, 100, 200):
            self.send(
                self.chat_id,
                f"🎉 Накопичено {total} підтверджень!\n"
                f"Запусти для оновлення профілів:\n"
                f"<code>python scripts/build_profiles.py</code>",
            )

    def _load_user_power_table(self) -> None:
        if USER_POWER_TABLE_FILE.exists():
            with open(USER_POWER_TABLE_FILE, encoding="utf-8") as f:
                self._user_power_table = json.load(f)
        else:
            self._user_power_table = {"overrides": {}, "generator_limit_w": 3500}

    def _save_user_power_table(self) -> None:
        USER_POWER_TABLE_FILE.parent.mkdir(parents=True, exist_ok=True)
        with open(USER_POWER_TABLE_FILE, "w", encoding="utf-8") as f:
            json.dump(self._user_power_table, f, indent=2, ensure_ascii=False)

    def _update_user_power_table(self, device: str, delta_w: float) -> None:
        """
        Оновлює користувацьку таблицю потужності на основі підтверджень.
        Варіант 3: звужуємо діапазон по мірі накопичення даних.
        """
        overrides = self._user_power_table.setdefault("overrides", {})

        if device not in overrides:
            # Перший раз — широкий діапазон ±30%
            overrides[device] = [delta_w * 0.7, delta_w * 1.3]
        else:
            # Звужуємо діапазон на основі нових даних
            current_min, current_max = overrides[device]
            # Розширюємо якщо нове значення виходить за межі
            new_min = min(current_min, delta_w * 0.9)
            new_max = max(current_max, delta_w * 1.1)
            # Але не дозволяємо занадто широкий діапазон
            center = (new_min + new_max) / 2
            width  = min(new_max - new_min, center * 0.6)
            overrides[device] = [center - width/2, center + width/2]

        self._save_user_power_table()
        logger.info(f"User power table updated: {device} → {overrides[device]}")


# ---------------------------------------------------------------------------
# Інтеграція в mqtt_server
# ---------------------------------------------------------------------------

def create_bot_from_env() -> Optional[TelegramBot]:
    """Створює бота з .env змінних. Повертає None якщо не налаштовано."""
    from dotenv import load_dotenv
    load_dotenv(PROJECT_ROOT / ".env")

    token   = os.getenv("TELEGRAM_TOKEN")
    chat_id = os.getenv("TELEGRAM_CHAT_ID")

    if not token or not chat_id:
        logger.warning(
            "Telegram не налаштовано. "
            "Додай TELEGRAM_TOKEN і TELEGRAM_CHAT_ID в .env"
        )
        return None

    return TelegramBot(token=token, chat_id=chat_id)


# ---------------------------------------------------------------------------
# Standalone запуск для тестування
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(message)s",
        datefmt="%H:%M:%S",
    )

    bot = create_bot_from_env()
    if not bot:
        print("Встанови TELEGRAM_TOKEN і TELEGRAM_CHAT_ID в .env")
        exit(1)

    print("Telegram бот запущено. Напиши /help в Telegram.")
    print("Ctrl+C для зупинки.")

    bot.start_polling()

    # Тестове сповіщення
    bot.send(bot.chat_id,
        "🤖 <b>NILM Energy Monitor запущено!</b>\n\n"
        "Система моніторингу активна.\n"
        "Напиши /help для списку команд."
    )

    try:
        while True:
            time.sleep(1)
    except KeyboardInterrupt:
        bot.stop()
        print("Бот зупинено.")