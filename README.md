# NILM ESP32 — Non-Intrusive Load Monitoring System

> A software-hardware system for automatic recognition of household electrical appliances using a single aggregated power consumption signal (NILM — Non-Intrusive Load Monitoring), based on XGBoost machine learning. Specifically designed for autonomous power sources — generators and portable battery stations such as EcoFlow and Bluetti.

[![Python](https://img.shields.io/badge/Python-3.11-blue?logo=python)](https://python.org)
[![MicroPython](https://img.shields.io/badge/MicroPython-ESP32-green)](https://micropython.org)
[![XGBoost](https://img.shields.io/badge/XGBoost-2.0-orange)](https://xgboost.readthedocs.io)
[![MQTT](https://img.shields.io/badge/MQTT-TLS%208883-red)](https://hivemq.com)
[![macro F1](https://img.shields.io/badge/macro%20F1-0.705-brightgreen)](https://scikit-learn.org)
[![License](https://img.shields.io/badge/License-MIT-yellow)](LICENSE)

---

## Table of Contents

- [Overview](#overview)
- [How It Works](#how-it-works)
- [Key Features](#key-features)
- [Architecture](#architecture)
- [Model Performance](#model-performance)
- [Project Structure](#project-structure)
- [Requirements](#requirements)
- [Installation](#installation)
- [Configuration](#configuration)
- [Running the System](#running-the-system)
- [Testing Scenarios](#testing-scenarios)
- [Datasets](#datasets)
- [Hardware Setup](#hardware-setup)
- [Wokwi Simulation](#wokwi-simulation)
- [Telegram Bot](#telegram-bot)
- [Known Limitations](#known-limitations)
- [Future Work](#future-work)

---

## Overview

Traditional energy monitoring systems require a separate smart plug or sensor for each appliance — expensive, complex to install, and difficult to scale. This project implements **Non-Intrusive Load Monitoring (NILM)**, first proposed by G. Hart in 1992, which identifies individual appliances from a single power measurement point at the building entry or generator output.

The key challenge this project solves — and that no commercial product currently addresses — is **adaptation to autonomous power supply conditions**. Training datasets (REDD, UK-DALE) were collected under stable grid conditions with a baseline consumption of ~2000W (always-on fridge, boiler, PC, lights). When running from a generator, the baseline drops to 150–400W, creating a fundamental mismatch between training data and real-world signal. The developed **adaptive normalization mechanism** compensates for this difference.

**Why this matters for Ukraine:** Following systematic damage to energy infrastructure, 30–70% of households in some regions have relied on autonomous power sources. Simultaneous activation of a kettle (2800W) and microwave (1000W) on a 3500W generator causes overload and emergency shutdown. This system prevents that by monitoring load in real time and providing proactive recommendations.

---

## How It Works

1. **ESP32 measures power** at 1 Hz using ACS712 (current) and ZMPT101B (voltage) sensors, computing active power P = U × I × cos(φ)
2. **Data is published** via MQTT/TLS to HiveMQ Cloud broker as JSON: `{device_id, sample_id, power, voltage, timestamp}`
3. **NILM server subscribes** and maintains a sliding buffer of 190 samples (~3 minutes)
4. **Edge detection** fires when power changes by more than 800W (appliance ON/OFF event)
5. **Feature extraction** computes 17 features from pre/post event windows: statistical (mean, std), temporal (rise_time, slope), contextual (hour of day, day of week)
6. **Adaptive normalization** shifts baseline from generator level (~200W) to UK-DALE level (~2032W) and scales delta to dataset median for the detected appliance class
7. **XGBoost classifies** the event into one of 20 appliance classes
8. **AI assistant** compares total load against generator limit and generates recommendations
9. **Telegram bot** sends notifications with <2s latency; if ML confidence < 60%, asks user for confirmation (Active Learning)

---

## Key Features

- **20-class appliance recognition** — kettle, washing machine, microwave, dishwasher, toaster, vacuum cleaner, electric heater, hair dryer, iron, fridge, freezer, washer-dryer, oven, TV, laptop, coffee machine, electric hob, electric stove, fridge-freezer, other
- **Adaptive normalization** — unique mechanism for generator/battery station operation, not found in any commercial solution
- **Hybrid classification** — ML (XGBoost) primary + Rule-based fallback, ensuring correct identification even when ML confidence is low
- **Active Learning** — Telegram bot collects user confirmations, builds personalized appliance profiles without full model retraining
- **Real-time recommendations** — three types: reactive (overload warning), planning (suggest delay), analytic (hourly consumption report)
- **Full hardware simulation** — Wokwi platform with real MQTT/TLS connection, no physical hardware required for testing
- **Streaming data processing** — handles 5GB+ dataset files without loading into RAM

---

## Architecture

```
┌─────────────────────────────────────────────────────────────────────┐
│                         MEASUREMENT LAYER                           │
│                                                                     │
│  ACS712 ──┐                                                         │
│           ├──► ESP32-WROOM-32 ──► MQTT/TLS ──► HiveMQ Cloud        │
│  ZMPT101B─┘    (MicroPython)       8883          Broker            │
│                1 Hz sampling                                        │
└─────────────────────────────────────────────────────────────────────┘
									│
									▼ JSON payload
┌─────────────────────────────────────────────────────────────────────┐
│                         ANALYSIS LAYER                              │
│                                                                     │
│  mqtt_server.py                                                     │
│  ├── Sliding buffer (190 points = ~3 min)                          │
│  ├── Edge detector (|Δpower| > 800W, cooldown 15s)                 │
│  ├── Feature extractor (17 features)                               │
│  ├── Adaptive normalizer (baseline shift + delta scaling)          │
│  └── XGBoost classifier (20 classes, macro F1=0.705)               │
│                                                                     │
└─────────────────────────────────────────────────────────────────────┘
									│
									▼ classification result
┌─────────────────────────────────────────────────────────────────────┐
│                       INTERACTION LAYER                             │
│                                                                     │
│  NilmAssistant                                                      │
│  ├── Power tracker (active appliances + total load)                │
│  ├── Reactive recommendations (overload warnings)                  │
│  ├── Planning recommendations (optimal activation time)            │
│  └── Analytic recommendations (hourly reports)                     │
│                                                                     │
│  TelegramBot                                                        │
│  ├── /status — current load and active appliances                  │
│  ├── Device detection notifications                                │
│  └── Active Learning confirmation buttons                          │
└─────────────────────────────────────────────────────────────────────┘
```

---

## Model Performance

### Training Results

| Metric | Value |
|--------|-------|
| Macro F1 | **0.705** |
| Weighted F1 | **0.881** |
| Number of classes | 20 |
| Test set size | 104,165 examples |
| Training set size | 734,715 examples (after augmentation) |
| Model size | 68 MB |
| Inference time | < 2 ms |
| Training time | 13 min 22 sec (12-core CPU) |

### Per-Class F1 Scores (top and bottom)

| Appliance | F1 Score |
|-----------|----------|
| electric_heater | 0.87 |
| dishwasher | 0.82 |
| washer_dryer | 0.83 |
| kettle | 0.79 |
| microwave | 0.69 |
| toaster | 0.72 |
| washing_machine | 0.67 |
| tv | 0.52 |
| freezer | 0.58 |

### Model Evolution

| Version | Algorithm | Trees | Features | Training Examples | Macro F1 | Model Size |
|---------|-----------|-------|----------|-------------------|----------|------------|
| v1 | Random Forest | depth=30 | 13 | 186k | 0.08* | 2.3 GB |
| v2 | Random Forest | depth=30 | 13 | 486k | 0.50 | 2.3 GB |
| v3 | XGBoost | 300 | 13 | 486k | 0.60 | 17 MB |
| v4 | XGBoost | 600 | 17 | 486k | 0.66 | 35 MB |
| v5 | XGBoost | 1200 | 17 | 734k | **0.705** | **68 MB** |

*v1 used house-based split causing class leakage; fixed with stratified split in v2+

---

## Project Structure

```
nilm-esp32/
│
├── scripts/
│   ├── mqtt_server.py          # Main NILM server: MQTT subscriber + pipeline
│   ├── nilm_simulator.py       # ESP32 simulator with realistic power profiles
│   ├── telegram_bot.py         # Telegram bot: notifications + Active Learning
│   ├── build_profiles.py       # Build device_profiles.json from datasets
│   └── augment_features.py     # Data augmentation for generator baselines
│
├── ai/
│   └── assistant/
│       └── assistant.py        # NilmAssistant: load tracking + recommendations
│
├── parsers/
│   ├── redd_parser.py          # REDD dataset parser (streaming, 7-day windows)
│   └── ukdale_parser.py        # UK-DALE dataset parser (h5 format)
│
├── features/
│   └── feature_extractor.py   # 17-feature extraction with NumPy vectorization
│
├── training/
│   └── train_model.py          # XGBoost training with stratified split
│
├── wokwi/
│   ├── main.py                 # ESP32 MicroPython firmware
│   └── diagram.json            # Wokwi circuit: ESP32 + 6 slide switches + LED
│
├── data/
│   ├── features/
│   │   ├── scaler_params.json  # StandardScaler mean/scale for 17 features
│   │   └── features.parquet    # Extracted features dataset
│   └── raw/                    # Place REDD and UK-DALE datasets here
│
├── models/
│   ├── nilm_rf_model.pkl       # Trained XGBoost model (joblib format)
│   ├── device_profiles.json    # Per-appliance norm targets for adaptation
│   └── user_power_table.json   # User-specific power ranges (Active Learning)
│
├── .env.example                # Environment variables template
├── requirements.txt            # Python dependencies
└── README.md
```

---

## Requirements

### Software

- Python 3.11+
- pip packages: see `requirements.txt`

### Hardware (for real deployment)

- ESP32-WROOM-32 (~$4)
- ACS712-20A current sensor (~$2)
- ZMPT101B voltage sensor (~$1)
- Total hardware cost: **~$15**

### Cloud Services (free tiers)

- [HiveMQ Cloud](https://www.hivemq.com/cloud/) — MQTT broker (free: 100 connections, TLS)
- [Telegram](https://core.telegram.org/bots) — Bot API (free)

---

## Installation

```bash
# Clone repository
git clone https://github.com/<your-username>/nilm-esp32.git
cd nilm-esp32

# Create virtual environment
python -m venv .venv

# Activate (Windows)
.\.venv\Scripts\activate

# Activate (Linux/Mac)
source .venv/bin/activate

# Install dependencies
pip install -r requirements.txt
```

---

## Configuration

Copy `.env.example` to `.env` and fill in your credentials:

```env
# HiveMQ Cloud MQTT Broker
MQTT_BROKER=your-cluster-id.s1.eu.hivemq.cloud
MQTT_PORT=8883
MQTT_USER=nilm-server
MQTT_PASSWORD=your-server-password

# Separate publisher credentials for simulator/ESP32
MQTT_PUBLISHER_USER=esp32-device
MQTT_PUBLISHER_PASSWORD=your-device-password

# Telegram Bot
TELEGRAM_TOKEN=1234567890:ABCdefGHIjklMNOpqrSTUvwxYZ
TELEGRAM_CHAT_ID=123456789

# Generator/battery station limit in Watts
POWER_LIMIT_W=3500

# Warning thresholds (% of limit)
WARNING_THRESHOLD_PCT=80
CRITICAL_THRESHOLD_PCT=95
```

---

## Running the System

### Option 1 — Simulator (no hardware required)

Open two terminals:

```bash
# Terminal 1: Start NILM server
python scripts/mqtt_server.py
# Wait for: "MQTT connected. Subscribed to: energy/monitor/data"

# Terminal 2: Start simulator
python scripts/nilm_simulator.py
```

Available scenarios in simulator menu:

| # | Scenario | Description | Duration |
|---|----------|-------------|----------|
| 1 | `kettle` | Single kettle ON/OFF | ~4 min |
| 2 | `washing` | Washing machine (cyclic signal) | ~4 min |
| 3 | `overload` | Kettle + washing machine (overload test) | ~6 min |
| 4 | `morning` | Sequential: kettle → toaster → microwave | ~10 min |
| 5 | `multi` | Dishwasher + vacuum cleaner simultaneously | ~6 min |
| 6 | `all` | All major appliances sequentially | ~20 min |
| 7 | `quick` | Accelerated 3x speed test | ~2 min |

### Option 2 — Wokwi Simulation (ESP32 simulation)

1. Open [wokwi.com](https://wokwi.com) and create a new ESP32 project
2. Copy contents of `wokwi/main.py` as `main.py`
3. Copy contents of `wokwi/diagram.json` as `diagram.json`
4. Click **Start Simulation** — ESP32 connects to HiveMQ and publishes at 1 Hz
5. Toggle slide switches to simulate appliance ON/OFF events:
   - GPIO 32 → kettle (2800W)
   - GPIO 33 → dishwasher (1800W)
   - GPIO 25 → microwave (1000W)
   - GPIO 26 → toaster (1100W)
   - GPIO 27 → vacuum cleaner (1200W)
   - GPIO 14 → washing machine (2500W)
6. Run `python scripts/mqtt_server.py` to receive and classify events

### Option 3 — Real ESP32

```bash
# Install mpremote
pip install mpremote

# Flash MicroPython firmware to ESP32 (download from micropython.org)
esptool.py --chip esp32 erase_flash
esptool.py --chip esp32 write_flash -z 0x1000 esp32-firmware.bin

# Upload main.py
mpremote connect /dev/ttyUSB0 cp wokwi/main.py :main.py
mpremote connect /dev/ttyUSB0 reset
```

---

## Testing Scenarios

### Morning Scenario Results

| Event | Appliance | Method | Confidence |
|-------|-----------|--------|------------|
| ON (+2789W) | Kettle | Rule-based | 87.7% |
| OFF (−2789W) | Kettle | Rule-based | 87.8% |
| ON (+1041W) | Toaster | Rule-based | 68.5% |
| OFF (−1041W) | Toaster | Rule-based | 68.5% |
| ON (+1005W) | Microwave | **ML** | **60.3%** |
| OFF (−1005W) | Microwave | Rule-based | 78.1% |

### Server Log Example

```
01:25:52 [INFO] Edge detected: delta=+2789.0W (ON), waiting 60s...
01:26:53 [INFO]   Pre: 65 points (2039.0W), Post: 61 points (4797.8W)
01:26:53 [INFO]   Delta normalization: 2789W → 304W (hint=kettle)
01:26:53 [INFO]   Adaptation: baseline 2001→2032W, delta 2789→304W
01:26:53 [INFO]
=======================================================
  ↑ RESULT       : KETTLE [Rule-based]
  Confidence   : 87.7%
  Delta        : +2789.0W
  ── ML ──────────────────────────────────────
  ML result    : WASHING_MACHINE (42.6%)
  ML top-3     : washing_machine: 42.6% | toaster: 15.5% | kettle: 11.4%
  ── Rule-based ──────────────────────────────
  RB result    : KETTLE (87.7%)
=======================================================
```

---

## Datasets

The model was trained on two public datasets:

### REDD (Reference Energy Disaggregation Dataset)
- **Source:** Kolter J.Z., Jaakkola T. — MIT, 2011
- **URL:** http://redd.csail.mit.edu
- **Size:** ~1.5M measurements, 6 houses, USA
- **Frequency:** 1 Hz (mains), 1/3 Hz (sub-meters)

### UK-DALE (UK Domestic Appliance-Level Electricity)
- **Source:** Kelly J., Knottenbelt W. — Imperial College London, 2015
- **URL:** https://jack-kelly.com/data
- **Size:** ~178M measurements, 5 houses, UK
- **Duration:** 6 months to 3 years per house
- **Frequency:** 1 Hz (mains)

**Note:** Datasets are not included in this repository due to their large size (~5GB combined). Download and place them in `data/raw/redd/` and `data/raw/ukdale/` respectively.

---

## Hardware Setup

```
220V AC ──── ACS712-20A ──────────────── GPIO 34 (ADC)
			  (Hall effect,               │
			   galvanic isolation)        │
										  ESP32-WROOM-32
220V AC ──── ZMPT101B ────────────────── GPIO 35 (ADC)
			  (transformer,               │
			   galvanic isolation)        │
										  GPIO 2 → LED (MQTT indicator)
										  │
										  WiFi → HiveMQ Cloud → NILM Server
```

**Bill of Materials:**

| Component | Specification | Cost |
|-----------|--------------|------|
| ESP32-WROOM-32 | 240 MHz, 520KB RAM, WiFi | ~$4 |
| ACS712-20A | ±20A, 100mV/A, 5V | ~$2 |
| ZMPT101B | 220V AC, 0.5% accuracy | ~$1 |
| 4.7kΩ / 10kΩ resistors | voltage divider 5V→3.3V | <$1 |
| **Total** | | **~$8** |

---

## Wokwi Simulation

The Wokwi simulation replicates the full hardware behavior:

- ESP32-WROOM-32 running MicroPython firmware
- 6 slide switches connected to GPIOs via PULL_DOWN
- LED on GPIO 2 blinks on each MQTT publish
- Real WiFi connection (Wokwi-GUEST network)
- Real MQTT/TLS connection to HiveMQ Cloud

Each switch simulates an appliance with realistic noise:

| Switch GPIO | Appliance | Power | Noise |
|-------------|-----------|-------|-------|
| 32 | Kettle | 2800W | ±1% |
| 33 | Dishwasher | 1800W | ±8% |
| 25 | Microwave | 1000W | ±2% |
| 26 | Toaster | 1100W | ±1% |
| 27 | Vacuum cleaner | 1200W | ±15% |
| 14 | Washing machine | 2500W | ±12% |

---

## Telegram Bot

### Commands

| Command | Description |
|---------|-------------|
| `/status` | Current load, active appliances, today's consumption |
| `/help` | Available commands |

### Notifications

The bot sends automatic notifications when:
- An appliance is detected (ML confidence ≥ 60%)
- Load exceeds warning threshold (80% of generator limit)
- Load exceeds critical threshold (95% of generator limit)
- Simultaneous activation would cause overload

### Active Learning

When ML confidence < 60%, the bot asks:

```
❓ Appliance detected
Appliance: 🫖 Kettle
Power change: ~2789W
ML confidence: 42.6%

Is this correct?
[✅ Yes, kettle]  [❌ No, other appliance]
```

User confirmations are saved to `models/user_power_table.json` and used to adapt classification thresholds for the specific household.

---

## Known Limitations

- **Simultaneous appliances:** When multiple appliances turn on within the 15-second cooldown window, only the first event is classified. The combined power delta may not match any single appliance profile.
- **Cold start:** Active Learning requires accumulation of user feedback before achieving optimal personalization. Initial accuracy may be lower for appliances with similar power profiles.
- **Dataset coverage:** The model was trained on UK/US appliances. Ukrainian-specific models (e.g., certain heating systems, inverters) may not be accurately classified.
- **1 Hz limitation:** Harmonic-based features (reactive power, current waveform) are not available at 1 Hz, limiting discrimination between appliances with similar active power.

---

## Future Work

- Increase measurement frequency to 6+ Hz for harmonic feature extraction
- Implement online learning via `XGBoost.update()` for incremental model adaptation
- Integration with smart plugs (Shelly Plus 1, Tasmota) for automatic load shedding
- Collect Ukrainian household dataset for improved local accuracy
- Mobile app as alternative to Telegram bot

---

## License

MIT License — see [LICENSE](LICENSE) for details.

---

## Citation

If you use this work in your research, please cite:

```
Vaskevych O.O. Software and Hardware System for Electrical Appliance Recognition
Using Power Consumption Signals Based on Machine Learning.
Bachelor's Qualification Thesis. Lviv Polytechnic National University, 2026.
```
