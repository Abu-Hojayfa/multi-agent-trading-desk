# Multi-Agent Trading Desk

An autonomous overnight quantitative research and paper-execution pipeline combining causal macro intelligence, candlestick foundation-model tail-risk filtering, structured committee deliberation, and mathematical risk sizing.

---

## Architecture

```mermaid
flowchart TD
    Scout["01:00 Macro Scout<br/>Regime & Catalyst Classification"] --> Forecaster["02:00 Kronos Forecaster<br/>Monte Carlo Chaos & Tail-Risk Filter"]
    Forecaster --> Committee["03:00 Trading Committee<br/>Daily-ATR Momentum + Adversarial Debate"]
    Committee -.->|"Momentum / Chaos Veto"| Cash["Cash Allocation"]
    Committee --> Risk["05:00 Risk Manager<br/>1% Equity Risk, R:R >= 2.0, DD Cooldown"]
    Risk --> Brief["07:30 Morning Brief & Web Ledger<br/>Live Desk & Prediction History"]
    Brief --> Exec["09:25 Execution Desk<br/>Alpaca Paper Bracket Orders"]
```

### Subsystems

| Component | Module | Responsibility |
| :--- | :--- | :--- |
| **Macro Scout** | [`modules/world_monitor/scout.py`](modules/world_monitor/scout.py) | Aggregates macro feeds (World Monitor SDK, Finnhub, RSS) to classify market regime and geopolitical risk; strictly causal in backtests. |
| **Kronos Forecaster** | [`modules/kronos_engine/forecaster.py`](modules/kronos_engine/forecaster.py) | Autoregressive KV-cached Monte Carlo sampling (`NeoQuasar/Kronos-base`) used for path-spread chaos vetoes and quantile targets. |
| **Trading Committee** | [`modules/trading_agents/committee.py`](modules/trading_agents/committee.py) | Evaluates per-symbol Daily-ATR Momentum or Donchian Breakout signals (`StrategyConfig.for_symbol`) with Bull/Bear thesis synthesis. |
| **Risk & Execution** | [`modules/execution/risk_and_order.py`](modules/execution/risk_and_order.py) | Enforces 1% equity risk sizing, leverage/correlation caps, 10% drawdown cooldown recovery, and Alpaca Paper bracket order staging. |
| **Backtest Engine** | [`modules/backtester/dukascopy_engine.py`](modules/backtester/dukascopy_engine.py) | Dual BID+ASK Dukascopy V1 simulator with next-bar execution, spread, slippage, commission, overnight swaps, and daily MTM tracking. |
| **Validation Suite** | [`modules/backtester/validation.py`](modules/backtester/validation.py) | Non-overlapping 3Y in-sample / 2Y frozen out-of-sample evaluation, 1,000-simulation bootstrap Monte Carlo, and 1x–5x cost stress tests. |
| **Web Dashboard** | [`web/app.py`](web/app.py) | FastAPI server with Live Desk (`/`) and History & Backtest (`/history`) views backed by MongoDB, PostgreSQL, or SQLite. |

For agent personas, mathematical rules, and ablation logs, see [`AGENTS.md`](AGENTS.md).

---

## 5-Year Quantitative Validation

Evaluated on hourly Dukascopy V1 BID+ASK data (`2021-11` to `2026-11`) with realistic spread, slippage, commission, and swap costs (`eval_hour_utc=13`, `max_holding_bars=360`, 1,000-sim bootstrap Monte Carlo).

### XAU/USD Ablation & Out-of-Sample Results

| Metric | Kronos-Only (3Y IS) | Kronos-Only (2Y OOS) | Momentum + Kronos (3Y IS) | Momentum + Kronos (2Y OOS) |
| :--- | :---: | :---: | :---: | :---: |
| **Trades Executed** | 39 | 42 | 69 | 48 |
| **Win Rate** | 33.33% | 33.33% | 47.83% | **60.42%** |
| **Profit Factor** | 0.33 | 0.49 | **1.43** | **2.57** |
| **Net PnL (\$100k)** | -\$10,369 (-10.37%) | -\$9,781 (-9.78%) | **+\$14,931 (+14.93%)** | **+\$33,009 (+33.01%)** |
| **Max Drawdown** | 10.58% | 10.36% | 7.08% | **4.94%** |
| **Daily MTM Sharpe** | -1.38 | — | 0.75 | **1.94** |
| **MC P(Negative Return)** | — | 97.0% | 8.7% | **0.2%** |
| **MC 95% Tail DD** | — | 17.9% | 13.44% | **7.87%** |

- **Transaction Cost Stress (XAU/USD 2Y OOS)**: Remains profitable at **5.0x costs** (PF **1.76**, Net **+\$19,933**, MaxDD **5.93%**).

### Cross-Asset Baseline Comparison (Pre-Calibration)

| Asset | Window | Trades | Win Rate | Profit Factor | Net PnL | Max DD | MC P(Neg) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **XAUUSD** | IS 3Y / OOS 2Y | 69 / 48 | 47.83% / 60.42% | 1.43 / **2.57** | +\$14,931 / **+\$33,009** | 7.08% / 4.94% | 8.7% / **0.2%** |
| **EURUSD** | IS 3Y / OOS 2Y | 50 / 23 | 54.00% / 47.83% | 1.37 / 1.00 | +\$8,277 / -\$18 | 4.20% / 5.00% | 19.0% / 49.6% |
| **USDJPY** | IS 3Y / OOS 2Y | — | — | 0.90 / 0.68 | -\$3,439 / -\$5,870 | — | — / 81.9% |

`StrategyConfig.for_symbol()` in [`config/settings.py`](config/settings.py) provides per-symbol calibration overrides (`USDJPY` Donchian 10-day breakout with `3.0R` target; `EURUSD` tighter `48h` momentum and `1.2x` ATR stop).

---

## Quick Start

### 1. Prerequisites
- Python **3.11+**
- External model/agent repositories cloned into `vendor/` (gitignored):
  ```powershell
  git clone https://github.com/shiyu-coder/Kronos.git vendor/Kronos
  git clone https://github.com/TauricResearch/TradingAgents.git vendor/TradingAgents
  ```
- Copy [`.env.example`](.env.example) to `.env` and set only the credentials you need:
  ```powershell
  Copy-Item .env.example .env
  ```
- Verify environment:
  ```powershell
  .\.venv\Scripts\python.exe scripts/verify_environment.py
  ```

### 2. Run Commands

```powershell
# Single-pass overnight pipeline
.\.venv\Scripts\python.exe scripts/run_pipeline.py --tickers EURUSD GBPUSD USDJPY XAUUSD SPY --sample-count 100

# Scheduled daily cadence (01:00 -> 09:25)
.\.venv\Scripts\python.exe scripts/schedule_pipeline.py --run-now

# Local web dashboard (Live Desk at / and History & Backtest at /history)
.\.venv\Scripts\python.exe scripts/run_dashboard.py --host 127.0.0.1 --port 8000

# 5-year IS/OOS validation + 1,000-sim Monte Carlo
.\.venv\Scripts\python.exe scripts/run_validation_suite.py --symbol XAUUSD --sample-count 20 --pred-len 12 --n-simulations 1000

# Test suite
.\.venv\Scripts\python.exe -m pytest tests/
```

---

## Web Dashboard & Deployment

[`web/ledger.py`](web/ledger.py) automatically selects persistence in priority order:
1. **MongoDB** (`MONGODB_URI` or `MONGO_URL`, optional `MONGODB_DB`)
2. **PostgreSQL** (`DATABASE_URL`)
3. **SQLite** (local fallback at `data/predictions.db`)

### Railway / Render Setup
Pre-configured via [`railway.toml`](railway.toml), [`nixpacks.toml`](nixpacks.toml), [`render.yaml`](render.yaml), [`Procfile`](Procfile), and lightweight [`requirements-web.txt`](requirements-web.txt).

1. Connect `Abu-Hojayfa/multi-agent-trading-desk` in Railway or Render.
2. Add environment variables: `ALPACA_API_KEY`, `ALPACA_SECRET_KEY`, `ALPACA_PAPER=true`, `FINNHUB_API_KEY`, and `MONGODB_URI` (or `DATABASE_URL`).
3. Generate a public domain; `/api/health` is configured as the health check.

### HTTP Endpoints

| Route | Description |
| :--- | :--- |
| `/` | Live Desk (macro regime, overnight headlines, next signals, morning brief) |
| `/history` | History & Backtest (Prediction vs. Reality ledger and multi-year validation) |
| `/api/health` | Service health check |
| `/api/overview` | Latest run snapshot, staged setups, and live statistics |
| `/api/predictions` | Prediction ledger records (`?ticker=...&limit=...`) |
| `/api/resolve` | `POST` endpoint to resolve matured predictions against market bars |
| `/api/validation` | Multi-year validation JSON payload |

---

## Repository Structure

```text
.
├── AGENTS.md                        # Agent specifications, ablation evidence, and cadence
├── config/settings.py               # Typed configuration & per-symbol StrategyConfig
├── modules/
│   ├── world_monitor/scout.py       # Macro & geopolitical regime classifier
│   ├── kronos_engine/forecaster.py  # KV-cached Kronos Monte Carlo forecaster
│   ├── trading_agents/committee.py  # Momentum / Breakout + Bull/Bear committee
│   ├── execution/risk_and_order.py  # Risk sizing, morning brief & Alpaca Paper execution
│   └── backtester/
│       ├── data_loader.py           # Dukascopy V1 BID+ASK loader & UTC cache
│       ├── dukascopy_engine.py      # Parity backtest simulator
│       └── validation.py            # IS/OOS, Monte Carlo & cost stress runner
├── web/
│   ├── app.py                       # FastAPI server
│   ├── ledger.py                    # MongoDB / PostgreSQL / SQLite ledger
│   └── templates/index.html         # Live Desk & History UI
├── scripts/                         # CLI runners for pipeline, dashboard & validation
└── tests/                           # Unit, parity, dashboard & 4-tier E2E test suite
```

---

## Disclaimer

This software is intended strictly for quantitative research, historical simulation, and **paper trading** evaluation. Nothing in this repository constitutes financial advice or a recommendation for live capital deployment.
