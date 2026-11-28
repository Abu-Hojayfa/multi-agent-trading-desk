# Multi-Agent Trading Desk

An autonomous overnight quantitative trading and research pipeline combining global macro intelligence, candlestick foundation-model forecasting, adversarial committee deliberation, strict mathematical risk management, and broker-staged bracket execution.

---

## Architecture Overview

```mermaid
flowchart TD
    Scout["01:00 World Monitor Scout<br/>Macro Regime & News Catalysts"] --> Forecaster["02:00 Kronos Forecaster<br/>Monte Carlo Chaos & Tail-Risk Filter"]
    Forecaster --> Committee["03:00 TradingAgents Committee<br/>Daily-ATR Momentum + Bull/Bear Debate"]
    Committee -.->|"Momentum / Chaos Veto"| Cash["No Trade / Capital Preservation"]
    Committee --> Risk["05:00 Risk Manager<br/>1% Sizing, 1:2.2 R:R & DD Cooldown"]
    Risk --> Brief["07:30 Morning Brief & Web Ledger<br/>Prediction vs. Reality Snapshot"]
    Brief --> Exec["09:25 Execution Desk<br/>Alpaca Paper Bracket Orders"]
```

### Core Components

| Subsystem | Module | Role |
| :--- | :--- | :--- |
| **World Monitor Scout** | [`modules/world_monitor/scout.py`](modules/world_monitor/scout.py) | Aggregates macro headlines via World Monitor SDK, Finnhub, and RSS feeds to classify overnight market regime and geopolitical risk (strictly causal in backtesting). |
| **Kronos Forecaster** | [`modules/kronos_engine/forecaster.py`](modules/kronos_engine/forecaster.py) | Runs KV-cached autoregressive Monte Carlo trajectory sampling with `NeoQuasar/Kronos-base` for chaos/tail-risk filtering and quantile targets. |
| **Trading Committee** | [`modules/trading_agents/committee.py`](modules/trading_agents/committee.py) | Combines Daily-ATR Momentum (`EMA10d/30d/60d` + 72h momentum) with Bull vs. Bear deliberation, Kronos chaos vetoes, and invalidation levels. |
| **Risk & Execution Desk** | [`modules/execution/risk_and_order.py`](modules/execution/risk_and_order.py) | Enforces 1% equity risk sizing, leverage/correlation caps, drawdown circuit breaker with cooldown recovery, morning brief generation, and Alpaca Paper bracket orders. |
| **Dukascopy Backtester** | [`modules/backtester/dukascopy_engine.py`](modules/backtester/dukascopy_engine.py) | Unified parity simulator with dual BID+ASK Dukascopy V1 data, next-bar execution, spread/slippage/commission/swap modeling, and daily MTM metrics. |
| **Validation Suite** | [`modules/backtester/validation.py`](modules/backtester/validation.py) | Non-overlapping 3Y IS / 2Y OOS split verification, 1,000-sim bootstrap Monte Carlo, 1x–5x cost stress testing, and regime breakdown. |
| **Live Web Dashboard** | [`web/app.py`](web/app.py) | FastAPI + SQLite Prediction vs. Reality ledger serving real-time overnight calls, historical outcome resolution, and validation telemetry. |

See [`AGENTS.md`](AGENTS.md) for the full agent specification, ablation evidence, decision rules, and operational schedule.

---

## 5-Year Quantitative Validation (XAU/USD)

Evaluated on 5 years of hourly Dukascopy V1 BID+ASK data with realistic spread, slippage, commission, and overnight swap costs (`eval_hour_utc=13`, `max_holding_bars=360`, 1,000-simulation bootstrap Monte Carlo):

| Metric | Kronos-Only (3Y IS) | Kronos-Only (2Y OOS) | **Upgraded Momentum + Kronos (3Y IS)** | **Upgraded Momentum + Kronos (2Y OOS)** |
| :--- | :---: | :---: | :---: | :---: |
| **Window** | 2021-11 – 2024-10 | 2024-11 – 2026-11 | 2021-11 – 2024-10 | 2024-11 – 2026-11 |
| **Trades Executed** | 39 | 42 | 69 | 48 |
| **Win Rate** | 33.33% | 33.33% | 47.83% | **60.42%** |
| **Profit Factor** | 0.33 | 0.49 | **1.43** | **2.57** |
| **Net PnL (\$100k)** | -\$10,369 (-10.37%) | -\$9,781 (-9.78%) | **+\$14,931 (+14.93%)** | **+\$33,009 (+33.01%)** |
| **Max Drawdown** | 10.58% | 10.36% | 7.08% | **4.94%** |
| **Daily MTM Sharpe** | -1.38 | — | 0.75 | **1.94** |
| **MC P(Negative Return)** | — | 97.0% | 8.7% | **0.2%** |
| **MC 95% Tail DD** | — | 17.9% | 13.44% | **7.87%** |

- **Cost Stress Resilience (2Y OOS XAUUSD)**: Remains profitable at **5.0x transaction costs** (PF **1.76**, Net **+\$19,933**, MaxDD **5.93%**).

### Cross-Asset Validation Summary

| Asset | Window | Trades | Win Rate | Profit Factor | Net PnL | Max DD | MC P(Neg) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **XAUUSD** | IS 3Y | 69 | 47.83% | **1.43** | **+\$14,931** | 7.08% | 8.7% |
| **XAUUSD** | OOS 2Y | 48 | **60.42%** | **2.57** | **+\$33,009** | **4.94%** | **0.2%** |
| **EURUSD** | IS 3Y | 50 | 54.00% | 1.37 | +\$8,277 | 4.20% | 19.0% |
| **EURUSD** | OOS 2Y | 23 | 47.83% | 1.00 | -\$18 | 5.00% | 49.6% |
| **USDJPY** | IS 3Y | — | — | 0.90 | -\$3,439 | — | — |
| **USDJPY** | OOS 2Y | — | — | 0.68 | -\$5,870 | — | 81.9% |

**Key findings:**
- **XAUUSD is the primary validated instrument.** The Daily-ATR Momentum parameters were calibrated on gold and show exceptional OOS generalisation (PF 2.57, MC P(Neg) 0.2%).
- **EURUSD IS shows promise** (PF 1.37, 54% WR) but OOS degrades to breakeven (PF 1.00). EURUSD requires narrower ATR multipliers or a mean-reversion entry overlay — the gold trend-following params overfit to gold's regime.
- **USDJPY requires a dedicated breakout + trailing-stop strategy.** Applying XAUUSD momentum params directly produces consistent losses. Per-symbol `StrategyConfig` overrides are on the roadmap.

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
│   ├── trading_agents/committee.py  # 03:00 Momentum + Bull vs. Bear committee
│   ├── execution/risk_and_order.py  # 05:00–09:25 Risk sizing, brief & Alpaca orders
│   └── backtester/
│       ├── data_loader.py           # Dukascopy V1 BID+ASK loader & UTC cache
│       ├── dukascopy_engine.py      # Unified parity backtester
│       └── validation.py            # IS/OOS split, Monte Carlo & cost stress
├── web/
│   ├── app.py                       # FastAPI Prediction vs. Reality server
│   ├── ledger.py                    # SQLite snapshot & outcome resolver
│   └── templates/index.html         # Live dashboard UI
├── scripts/
│   ├── verify_environment.py        # Dependency, model, and API diagnostics
│   ├── fetch_historical_data.py     # 5-year Dukascopy V1 historical downloader
│   ├── run_pipeline.py              # Single-pass overnight pipeline runner
│   ├── schedule_pipeline.py         # Scheduled 24/7 overnight desk runner
│   ├── run_validation_suite.py      # 5Y IS/OOS + 1,000-sim Monte Carlo CLI
│   ├── run_dashboard.py             # FastAPI dashboard launcher
│   ├── backtest_gold.py             # Extended XAU/USD backtest runner
│   ├── test_dukascopy_backtest.py   # General instrument Dukascopy backtester
│   └── test_historical_events.py    # Historical volatility event replay
└── tests/                           # Unit, parity, dashboard & 4-tier E2E suite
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

### Run the Live Prediction vs. Reality Dashboard
```powershell
.\.venv\Scripts\python.exe scripts/run_dashboard.py --host 127.0.0.1 --port 8000
```
Open `http://127.0.0.1:8000` to view live overnight market regime calls, staged blueprints, and resolved Prediction vs. Reality accuracy.

### Run Multi-Year Validation & Monte Carlo Suite
```powershell
.\.venv\Scripts\python.exe scripts/run_validation_suite.py --symbol XAUUSD --sample-count 20 --pred-len 12 --n-simulations 1000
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

## 🌐 Deploying the Dashboard (Public URL)

The FastAPI dashboard can be hosted for free on [Railway](https://railway.app) or [Render](https://render.com) — the repo already contains the deployment config files.

### Railway (Recommended — ~2 min setup)

1. Go to [railway.app](https://railway.app) → **New Project → Deploy from GitHub repo**
2. Select `Abu-Hojayfa/multi-agent-trading-desk` — Railway auto-detects `railway.toml` + `nixpacks.toml`
3. In **Variables** tab, add:

   | Variable | Value |
   |---|---|
   | `ALPACA_API_KEY` | your paper API key |
   | `ALPACA_SECRET_KEY` | your paper secret |
   | `ALPACA_PAPER` | `true` |
   | `FINNHUB_API_KEY` | your Finnhub key |
   | `WORLDMONITOR_API_KEY` | your World Monitor key |

4. Click **Deploy** → get a public URL like `https://multi-agent-trading-desk.up.railway.app`

The `PORT` environment variable is injected automatically; `run_dashboard.py` reads it.

### Render (Alternative)

Same steps — `render.yaml` is pre-configured. Note: Render's free tier sleeps after 15 min of inactivity.

### Available Endpoints

| Path | Description |
|---|---|
| `/` | Live dark-themed dashboard |
| `/api/health` | Health check (`{"status":"ok"}`) |
| `/api/overview` | Latest run, staged orders, win rate |
| `/api/predictions` | Full Prediction vs. Reality ledger |
| `/api/validation` | Backtest validation telemetry |

---

## Disclaimer

This software is for quantitative research, historical simulation, and **paper trading** evaluation only. Nothing in this repository constitutes financial advice or a recommendation for live capital deployment.
