# Multi-Agent Trading Desk

An autonomous overnight quantitative trading and research pipeline combining global macro intelligence, candlestick foundation-model forecasting, adversarial committee deliberation, strict mathematical risk management, and broker-staged bracket execution.

---

## Architecture Overview

```mermaid
flowchart TD
    Scout["01:00 World Monitor Scout<br/>Macro Regime & News Catalysts"] --> Forecaster["02:00 Kronos Forecaster<br/>Monte Carlo Candlestick Trajectories"]
    Forecaster -->|"Consensus >= Gate"| Committee["03:00 TradingAgents Committee<br/>Bull vs. Bear Adversarial Debate"]
    Forecaster -.->|"Below Consensus Gate"| Cash["No Trade / Capital Preservation"]
    Committee --> Risk["05:00 Risk Manager<br/>Equity Sizing & R:R Validation"]
    Risk --> Brief["07:30 Morning Brief<br/>Executive Summary & Blueprints"]
    Brief --> Exec["09:25 Execution Desk<br/>Alpaca Paper Bracket Orders"]
```

### Core Components

| Subsystem | Module | Role |
| :--- | :--- | :--- |
| **World Monitor Scout** | [`modules/world_monitor/scout.py`](modules/world_monitor/scout.py) | Aggregates macro headlines via World Monitor SDK, Finnhub, and RSS feeds to classify overnight market regime and geopolitical risk. |
| **Kronos Forecaster** | [`modules/kronos_engine/forecaster.py`](modules/kronos_engine/forecaster.py) | Runs autoregressive Monte Carlo trajectory sampling with `NeoQuasar/Kronos-base` to compute directional consensus and quantile targets. |
| **Trading Committee** | [`modules/trading_agents/committee.py`](modules/trading_agents/committee.py) | Conducts Bull vs. Bear deliberation, synthesizes Entry / Stop Loss / TP1–TP3 levels, and documents invalidation conditions. |
| **Risk & Execution Desk** | [`modules/execution/risk_and_order.py`](modules/execution/risk_and_order.py) | Enforces risk sizing, minimum reward-to-risk thresholds, morning brief generation, and Alpaca Paper bracket order staging. |
| **Dukascopy Backtester** | [`modules/backtester/dukascopy_engine.py`](modules/backtester/dukascopy_engine.py) | Replays historical institutional candlestick data from Dukascopy across multi-month and multi-year evaluation windows. |

See [`AGENTS.md`](AGENTS.md) for the full agent specification, decision rules, and operational schedule.

---

## Repository Layout

```text
.
├── AGENTS.md                        # Agent personas, protocols, and daily cadence
├── config/
│   └── settings.py                  # Typed environment & pipeline configuration
├── modules/
│   ├── world_monitor/scout.py       # 01:00 Macro & geopolitical scout
│   ├── kronos_engine/forecaster.py  # 02:00 Kronos foundation model forecaster
│   ├── trading_agents/committee.py  # 03:00 Bull vs. Bear committee debate
│   ├── execution/risk_and_order.py  # 05:00–09:25 Risk sizing, brief & Alpaca orders
│   └── backtester/dukascopy_engine.py # Historical simulation engine
├── scripts/
│   ├── verify_environment.py        # Dependency, model, and API diagnostics
│   ├── run_pipeline.py              # Single-pass overnight pipeline runner
│   ├── schedule_pipeline.py         # Scheduled 24/7 overnight desk runner
│   ├── backtest_gold.py             # Extended XAU/USD backtest runner
│   ├── test_dukascopy_backtest.py   # General instrument Dukascopy backtester
│   └── test_historical_events.py    # Historical volatility event replay
└── tests/                           # Unit & integration test suite
```

---

## Setup & Installation

### 1. Prerequisites
- Python **3.11+**
- Git
- External vendor repositories cloned into `vendor/` (excluded from version control):
  ```powershell
  git clone https://github.com/shiyu-coder/Kronos.git vendor/Kronos
  git clone https://github.com/TauricResearch/TradingAgents.git vendor/TradingAgents
  ```
- Install dependencies into `.venv` (via `uv` or `pip`), including `torch`, `einops`, `safetensors`, `huggingface_hub`, `dukascopy-python`, `alpaca-py`, `langchain-google-genai`, `langchain-anthropic`, `langgraph`, `stockstats`, `yfinance`, and `python-dotenv`.

### 2. Configure Environment Variables
Copy `.env.example` to `.env` and populate only the credentials you need (`.env` is gitignored):

```powershell
Copy-Item .env.example .env
```

Key settings in [`.env.example`](.env.example):
- **LLM Committee**: `ANTHROPIC_API_KEY`, `GEMINI_API_KEY`, `OPENAI_API_KEY`, or `OLLAMA_BASE_URL`
- **Macro Intelligence**: `FINNHUB_API_KEY` and optional `WORLDMONITOR_API_KEY` (falls back to open RSS)
- **Paper Execution**: `ALPACA_API_KEY` & `ALPACA_SECRET_KEY` (`ALPACA_PAPER=true`)
- **Model Weights**: `HF_TOKEN` (optional, speeds up `NeoQuasar/Kronos-base` download)

### 3. Verify Environment
```powershell
.\.venv\Scripts\python.exe scripts/verify_environment.py
```

---

## Usage

### Run the Live / Paper Pipeline (Single Run)
```powershell
.\.venv\Scripts\python.exe scripts/run_pipeline.py --tickers EURUSD GBPUSD USDJPY XAUUSD SPY --sample-count 100
```

### Run the Scheduled Overnight Desk
Maps the automated daily cadence (`01:00` Scout $\to$ `02:00` Forecaster $\to$ `03:00` Committee $\to$ `05:00` Risk $\to$ `07:30` Brief $\to$ `09:25` Staging):
```powershell
.\.venv\Scripts\python.exe scripts/schedule_pipeline.py --run-now
```

### Run Dukascopy Backtests
```powershell
# Extended XAU/USD walk-forward evaluation
.\.venv\Scripts\python.exe scripts/backtest_gold.py --days 90 --step-bars 24 --sample-count 20 --pred-len 12

# Historical macro shock event replay
.\.venv\Scripts\python.exe scripts/test_historical_events.py --event 2
```

### Run Tests
```powershell
.\.venv\Scripts\python.exe -m pytest tests/
```

---

## Disclaimer

This software is for quantitative research, historical simulation, and **paper trading** evaluation only. Nothing in this repository constitutes financial advice or a recommendation for live capital deployment.
