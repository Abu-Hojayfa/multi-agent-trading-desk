<div align="center">

# Multi-Agent Trading Desk

**An autonomous overnight quantitative research and paper-trading pipeline — macro intelligence, a candlestick foundation model, a deliberating trading committee, and hard mathematical risk limits, working the night shift so the morning starts with a decision, not a data hunt.**

![Python](https://img.shields.io/badge/Python-3.11%2B-3776AB?logo=python&logoColor=white)
![FastAPI](https://img.shields.io/badge/Dashboard-FastAPI-009688?logo=fastapi&logoColor=white)
![Tests](https://img.shields.io/badge/Tests-164%20passing-brightgreen)
![Mode](https://img.shields.io/badge/Mode-Paper%20Trading%20Only-orange)
![Data](https://img.shields.io/badge/Backtest%20Data-Dukascopy%20BID%2BASK%20·%205%20Years-blue)
[![Live Dashboard](https://img.shields.io/badge/Live%20Dashboard-Railway-0B0D0E?logo=railway&logoColor=white)](https://web-production-f34859ff.up.railway.app/)

**Live Dashboard:** https://web-production-f34859ff.up.railway.app/

</div>

> **The headline result — and the honest one.** On a frozen 2-year out-of-sample window (XAU/USD, hourly Dukascopy BID+ASK data, realistic spread / slippage / commission / swaps), the full system returned **+33.0% with a 2.57 profit factor and 4.94% max drawdown**. The foundation model *on its own* lost money (profit factor 0.49). The edge is not the model — it is the discipline around it: momentum decides direction, the model is only allowed to veto chaos, and risk rules are never negotiable. The full ablation, including the assets where it does **not** work yet, is in [Validation](#5-year-quantitative-validation) below.

---

## Contents

- [Why this exists](#why-this-exists)
- [Architecture](#architecture)
- [How one night runs](#how-one-night-runs)
- [Subsystems](#subsystems)
- [5-Year Quantitative Validation](#5-year-quantitative-validation)
- [Quick Start](#quick-start)
- [Configuration](#configuration)
- [Web Dashboard & Deployment](#web-dashboard--deployment)
- [Repository Structure](#repository-structure)
- [Testing](#testing)
- [Limitations](#limitations)
- [Disclaimer](#disclaimer)

---

## Why this exists

Most retail-style trading bots fail in predictable ways: they peek at future data in backtests, ignore transaction costs, let a single confident model trade unchecked, and size positions by gut feel. This desk was built to attack exactly those failure modes:

| Failure mode | How this desk addresses it |
| :--- | :--- |
| **Look-ahead bias** | The Macro Scout is strictly causal in backtests — it only sees information available at decision time. |
| **Fantasy backtest fills** | Dual BID+ASK simulation with next-bar execution, spread, slippage, commission, and overnight swaps. |
| **One model, total trust** | Kronos forecasts are a *tail-risk veto*, never the signal. Direction comes from Daily-ATR Momentum / Donchian Breakout rules. |
| **Cherry-picked results** | Non-overlapping 3-year in-sample / 2-year **frozen** out-of-sample split, 1,000-simulation bootstrap Monte Carlo, and 1×–5× cost stress tests. |
| **Blow-up risk** | 1% equity risk per trade, minimum 1:2.0 reward-to-risk, leverage and correlation caps, and a 10% drawdown circuit breaker with recovery mode. |
| **Real-money accidents** | Paper execution only. Alpaca keys point at paper endpoints; with no keys, orders are staged as local dry-run logs. |

---

## Architecture

```mermaid
flowchart LR
    subgraph DATA["Data Layer"]
        direction TB
        DUKA["Dukascopy<br/>Hourly BID + ASK"]
        NEWS["World Monitor · Finnhub · RSS<br/>Macro & News Feeds"]
        MKT["Alpaca<br/>Paper Market Data"]
    end

    subgraph AGENTS["Overnight Agents"]
        direction TB
        SCOUT["01:00 · Macro Scout<br/>Regime & catalyst<br/>classification"]
        KRONOS["02:00 · Kronos Forecaster<br/>Monte Carlo paths<br/>Chaos & tail-risk filter"]
        COMMITTEE["03:00 · Trading Committee<br/>Daily-ATR Momentum / Breakout<br/>Bull–Bear deliberation"]
        RISK["05:00 · Risk Manager<br/>1% equity risk · R:R ≥ 2.0<br/>Leverage, correlation & DD caps"]
    end

    subgraph OUTPUT["Morning Output"]
        direction TB
        LEDGER[("Prediction Ledger<br/>MongoDB / PostgreSQL / SQLite")]
        DASH["07:30 · Web Dashboard<br/>Live Desk · History & Backtest"]
        EXEC["09:25 · Execution Desk<br/>Alpaca Paper bracket orders"]
    end

    NEWS --> SCOUT
    DUKA --> KRONOS
    SCOUT -->|"Regime context"| COMMITTEE
    KRONOS -->|"Quantile targets<br/>or CHAOS VETO"| COMMITTEE
    COMMITTEE -->|"Approved setups only"| RISK
    COMMITTEE -.->|"Vetoed / no edge"| CASH(["Cash — no trade"])
    RISK -->|"Sized, staged orders"| LEDGER
    LEDGER --> DASH
    LEDGER --> EXEC
    MKT -.->|"Execution prices"| EXEC
    EXEC -.->|"Fills resolve predictions"| LEDGER

    classDef data fill:#1f3a5f,stroke:#4a7dbb,color:#fff
    classDef agent fill:#14532d,stroke:#22c55e,color:#fff
    classDef out fill:#581c87,stroke:#a855f7,color:#fff
    classDef cash fill:#7f1d1d,stroke:#ef4444,color:#fff
    class DUKA,NEWS,MKT data
    class SCOUT,KRONOS,COMMITTEE,RISK agent
    class LEDGER,DASH,EXEC out
    class CASH cash
```

**Read the diagram left to right:** data feeds two independent views of the market — *what is happening* (Scout) and *how dangerous the path ahead looks* (Kronos). The Committee may only propose trades that agree with both. The Risk Manager can shrink or reject anything the Committee proposes, but can never enlarge it. Everything that survives is written to the ledger *before* execution, which is what makes the dashboard's Prediction-vs-Reality tracking honest: predictions are timestamped first and resolved against real bars later.

---

## How one night runs

| Time | Stage | What happens |
| :---: | :--- | :--- |
| **01:00** | Macro Scout | Classifies the market regime and geopolitical risk from overnight macro and news flow. |
| **02:00** | Kronos Forecaster | Samples Monte Carlo price paths (KV-cached, `NeoQuasar/Kronos-base`); flags chaos via path spread and quantile dispersion. |
| **03:00** | Trading Committee | Applies per-symbol Daily-ATR Momentum or Donchian Breakout signals; Bull/Bear thesis synthesis; Kronos chaos can veto. |
| **05:00** | Risk Manager | Sizes each surviving setup to 1% of equity, enforces R:R ≥ 2.0, leverage / correlation caps, and the drawdown circuit breaker. |
| **07:30** | Morning Brief | Publishes the brief and staged setups to the web ledger — Live Desk and Prediction History update. |
| **09:25** | Execution Desk | Stages Alpaca Paper bracket orders for the session open. |

The default universe is `EURUSD, GBPUSD, USDJPY, XAUUSD, SPY, QQQ, NVDA, BTCUSD`, with per-symbol strategy calibration via `StrategyConfig.for_symbol()`.

---

## Subsystems

| Component | Module | Responsibility |
| :--- | :--- | :--- |
| **Macro Scout** | [`modules/world_monitor/scout.py`](modules/world_monitor/scout.py) | Aggregates macro feeds (World Monitor SDK, Finnhub, RSS) to classify market regime and geopolitical risk; strictly causal in backtests. |
| **Kronos Forecaster** | [`modules/kronos_engine/forecaster.py`](modules/kronos_engine/forecaster.py) | Autoregressive KV-cached Monte Carlo sampling (`NeoQuasar/Kronos-base`) used for path-spread chaos vetoes and quantile targets. |
| **Trading Committee** | [`modules/trading_agents/committee.py`](modules/trading_agents/committee.py) | Evaluates per-symbol Daily-ATR Momentum or Donchian Breakout signals (`StrategyConfig.for_symbol`) with Bull/Bear thesis synthesis. |
| **Risk & Execution** | [`modules/execution/risk_and_order.py`](modules/execution/risk_and_order.py) | Enforces 1% equity risk sizing, leverage/correlation caps, 10% drawdown cooldown recovery, and Alpaca Paper bracket order staging. |
| **Backtest Engine** | [`modules/backtester/dukascopy_engine.py`](modules/backtester/dukascopy_engine.py) | Dual BID+ASK Dukascopy V1 simulator with next-bar execution, spread, slippage, commission, overnight swaps, and daily MTM tracking. |
| **Validation Suite** | [`modules/backtester/validation.py`](modules/backtester/validation.py) | Non-overlapping 3Y in-sample / 2Y frozen out-of-sample evaluation, 1,000-simulation bootstrap Monte Carlo, and 1×–5× cost stress tests. |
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
| **Net PnL ($100k)** | -$10,369 (-10.37%) | -$9,781 (-9.78%) | **+$14,931 (+14.93%)** | **+$33,009 (+33.01%)** |
| **Max Drawdown** | 10.58% | 10.36% | 7.08% | **4.94%** |
| **Daily MTM Sharpe** | -1.38 | — | 0.75 | **1.94** |
| **MC P(Negative Return)** | — | 97.0% | 8.7% | **0.2%** |
| **MC 95% Tail DD** | — | 17.9% | 13.44% | **7.87%** |

- **Transaction Cost Stress (XAU/USD 2Y OOS)**: Remains profitable at **5.0× costs** (PF **1.76**, Net **+$19,933**, MaxDD **5.93%**).

### How to read this

- **The ablation is the finding.** Kronos-only trading loses in both windows. Using the same model purely as a chaos veto on top of a momentum signal flips the OOS profit factor from 0.49 to 2.57. Model-as-oracle fails; model-as-filter works.
- **Out-of-sample is the only column that counts.** The OOS window was frozen — no parameter was tuned on it. In-sample numbers are shown for context, not as evidence.
- **Monte Carlo P(Neg) = 0.2%** means that in 1,000 bootstrap resamples of the OOS trade sequence, only 0.2% ended negative — a statement about robustness of the trade distribution, not a guarantee about the future.

### Cross-Asset Baseline Comparison (Pre-Calibration)

| Asset | Window | Trades | Win Rate | Profit Factor | Net PnL | Max DD | MC P(Neg) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **XAUUSD** | IS 3Y / OOS 2Y | 69 / 48 | 47.83% / 60.42% | 1.43 / **2.57** | +$14,931 / **+$33,009** | 7.08% / 4.94% | 8.7% / **0.2%** |
| **EURUSD** | IS 3Y / OOS 2Y | 50 / 23 | 54.00% / 47.83% | 1.37 / 1.00 | +$8,277 / -$18 | 4.20% / 5.00% | 19.0% / 49.6% |
| **USDJPY** | IS 3Y / OOS 2Y | — | — | 0.90 / 0.68 | -$3,439 / -$5,870 | — | — / 81.9% |

`StrategyConfig.for_symbol()` in [`config/settings.py`](config/settings.py) provides per-symbol calibration overrides (`USDJPY` Donchian 10-day breakout with `3.0R` target; `EURUSD` tighter `48h` momentum and `1.2×` ATR stop) — these exist precisely because the baseline above shows one calibration does not fit all assets.

---

## Quick Start

### Track A — Dashboard only (about 5 minutes)

The dashboard is a lightweight, read-only web app. This is the fastest way to see the desk.

```bash
git clone https://github.com/Abu-Hojayfa/multi-agent-trading-desk.git
cd multi-agent-trading-desk

python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate

pip install -r requirements-web.txt
cp .env.example .env             # optional — the dashboard runs with no keys, on SQLite

python scripts/run_dashboard.py --host 127.0.0.1 --port 8000
# → Live Desk: http://127.0.0.1:8000   ·   History: http://127.0.0.1:8000/history
```

### Track B — Full pipeline

The full overnight pipeline additionally needs the external model/agent repositories and their dependencies (PyTorch, LangGraph, the Kronos and TradingAgents codebases):

```bash
git clone https://github.com/shiyu-coder/Kronos.git vendor/Kronos
git clone https://github.com/TauricResearch/TradingAgents.git vendor/TradingAgents

cp .env.example .env             # set at least one LLM key, plus Alpaca paper keys if executing
python scripts/verify_environment.py
```

```bash
# Single-pass overnight pipeline
python scripts/run_pipeline.py --tickers EURUSD GBPUSD USDJPY XAUUSD SPY --sample-count 100

# Scheduled daily cadence (01:00 → 09:25)
python scripts/schedule_pipeline.py --run-now

# 5-year IS/OOS validation + 1,000-sim Monte Carlo
python scripts/run_validation_suite.py --symbol XAUUSD --sample-count 20 --pred-len 12 --n-simulations 1000
```

> **Prerequisite:** Python **3.11+**. On Windows, replace `source .venv/bin/activate` and `python` invocations with `.venv\Scripts\python.exe` equivalents.

---

## Configuration

All configuration is typed in [`config/settings.py`](config/settings.py) and driven by environment variables (see [`.env.example`](.env.example) for the annotated full list). Only set what you use — every integration degrades gracefully:

| Group | Key variables | If unset |
| :--- | :--- | :--- |
| **LLM Committee** | `TRADINGAGENTS_LLM_PROVIDER` (`anthropic` / `google` / `openai` / `ollama`), `ANTHROPIC_API_KEY`, `GEMINI_API_KEY`, `OPENAI_API_KEY` | Provide at least one provider, or run Ollama locally. |
| **Macro Scout** | `WORLDMONITOR_API_KEY`, `FINNHUB_API_KEY` | Falls back to free open news feeds and RSS. |
| **Paper Execution** | `ALPACA_API_KEY`, `ALPACA_SECRET_KEY`, `ALPACA_PAPER=true` | Orders are staged in local dry-run logs; no broker is called. |
| **Kronos** | `HF_TOKEN`, `KRONOS_MODEL_NAME`, `KRONOS_MIN_CONSENSUS_PCT` (default `0.70`) | Model downloads anonymously; consensus gate stays at 70%. |
| **Risk Limits** | `PORTFOLIO_EQUITY`, `MAX_RISK_PER_TRADE_PCT` (`0.01`), `MIN_REWARD_TO_RISK` (`2.0`), `DRAWDOWN_CIRCUIT_BREAKER_PCT` (`0.10`) | Sensible institutional defaults from `config/settings.py`. |
| **Ledger** | `MONGODB_URI` / `MONGO_URL`, or `DATABASE_URL` | Local SQLite at `data/predictions.db`. |

---

## Web Dashboard & Deployment

**Live Dashboard:** [https://web-production-f34859ff.up.railway.app/](https://web-production-f34859ff.up.railway.app/)

The dashboard is a single-file terminal UI (`web/templates/index.html`, no build step, no framework) styled after real desk software — Bloomberg / TWS / TradingView conventions: flat black panels, hairline borders, square tags, dense tabular numbers, and colour only where it carries meaning (long / short / warning / selected).

**Live Desk (`/`)**

- **Signal tape + status strip** — last ledger signal per symbol, regime, segmented geopolitical-risk meter, total staged risk, run age (flagged stale past 24h).
- **Watchlist rail** — per-symbol direction, Kronos consensus bar with the pass-gate tick, decision, and resolved win rate; clicking a symbol filters the blotter, ladder and ledger.
- **Order blotter + price ladder** — staged brackets, with the selected order's stop / entry / TP1–TP3 drawn to scale, risk and reward distances, and its recorded "why this could fail" note.
- **Sessions & pipeline rail** — live cash-session clocks (New York, London, Tokyo, Sydney, Dhaka DSE) and the 01:00 → 09:25 ET overnight pipeline with done / next state read off the New York clock.
- **Desk exposure** — staged count, total and largest $ risk, long/short split.
- **Morning brief & macro wire** — copy the brief or save it as Markdown.

**Ledger / Validation (`/history`)**

- **Prediction vs. Reality ledger** — full-text search, symbol/status filters, sortable columns, click-to-expand records (Kronos P10/P50/P90 band, expected return, all targets, invalidation note), CSV export, and computed statistics for the filtered set: win rate, expectancy, profit factor, net PnL %, current streak.
- **Validation tearsheet** — IS / frozen OOS / Monte Carlo panels, daily-MTM equity curve with drawdown ticks, the OOS signal funnel (evaluated → Kronos-filtered → committee-vetoed → risk-rejected → executed), OOS results by regime, cost-stress table, and parameter sensitivity.

Auto-refresh runs every 30s (toggle in the top bar). Keyboard: `1` desk, `2` ledger, `R` sync, `/` search.

[`web/ledger.py`](web/ledger.py) automatically selects persistence in priority order:

1. **MongoDB** (`MONGODB_URI` or `MONGO_URL`, optional `MONGODB_DB`)
2. **PostgreSQL** (`DATABASE_URL`)
3. **SQLite** (local fallback at `data/predictions.db`)

### Railway / Render

Pre-configured via [`railway.toml`](railway.toml), [`nixpacks.toml`](nixpacks.toml), [`render.yaml`](render.yaml), [`Procfile`](Procfile), and the lightweight [`requirements-web.txt`](requirements-web.txt).

1. Connect `Abu-Hojayfa/multi-agent-trading-desk` in Railway or Render.
2. Add environment variables: `MONGODB_URI`, `MONGODB_DB=trading_desk` (or `DATABASE_URL`).
3. Generate a public domain; `/api/health` is configured as the health check.

### Autonomous Cloud Analyzer (GitHub Actions)
[`.github/workflows/daily_pipeline.yml`](.github/workflows/daily_pipeline.yml) runs `scripts/run_pipeline.py` (with full Kronos weights on 7 GB free GitHub runners) Monday–Friday at **13:00 UTC** and writes directly to MongoDB so Railway stays lightweight and up to date without a local PC.

Add these in **GitHub Repo → Settings → Secrets and variables → Actions**:
- Required for cloud persistence: `MONGODB_URI`, `MONGODB_DB` (`trading_desk`)
- Optional execution & data keys: `ALPACA_API_KEY`, `ALPACA_SECRET_KEY`, `ALPACA_PAPER` (`true`), `FINNHUB_API_KEY`, `GEMINI_API_KEY` / `ANTHROPIC_API_KEY` / `OPENAI_API_KEY`

> **Deployment note:** `scripts/run_dashboard.py` reads the platform-assigned `PORT` from the environment itself. Do **not** append `--port $PORT` to the start command — Railway executes the start command without a shell, so `$PORT` would be passed literally and crash the argument parser.

### HTTP Endpoints

| Route | Description |
| :--- | :--- |
| `/` | Live Desk (macro regime, overnight headlines, next signals, morning brief) |
| `/history` | Ledger / Validation (Prediction vs. Reality ledger and multi-year validation tearsheet) |
| `/api/health` | Service health check |
| `/api/overview` | Latest run snapshot, staged setups, and live statistics |
| `/api/predictions` | Prediction ledger records (`?ticker=...&limit=...`) |
| `/api/resolve` | `POST` endpoint to resolve matured predictions against market bars |
| `/api/validation` | Multi-year validation JSON payload |
| `/api/validations` | All bundled validation snapshots, keyed by symbol |
| `/api/alpaca` | Alpaca paper snapshot for the F3 view: account, positions, orders, fills, 1M equity history, market clock. Returns `{"available": false, "reason": "not_configured"}` when `ALPACA_API_KEY` / `ALPACA_SECRET_KEY` are not set on the server — the F3 view explains what to configure instead of showing fake data |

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

## Testing

```bash
python -m pytest tests/
```

164 tests, organised to mirror the trust story of the system:

- **Unit & parity** — backtest engine parity, Kronos inference, pipeline components, web dashboard.
- **Tier 1 · Core contracts** — each module honours its interface in isolation.
- **Tier 2 · Adversarial edge cases** — malformed data, extreme volatility, missing feeds.
- **Tier 3 · Pairwise integrations** — Scout→Committee, Kronos→Risk, Ledger→Dashboard hand-offs.
- **Tier 4 · End-to-end scenarios** — full overnight runs from raw data to staged orders.

---

## Limitations

Stated plainly, because a research tool that hides its weak spots is not trustworthy:

- **One asset carries the headline.** The strong OOS result is XAU/USD. EUR/USD is roughly break-even OOS (PF 1.00) and USD/JPY was negative pre-calibration — per-symbol calibration is in progress, not proven.
- **Historical, not forward, evidence.** All validation is on 2021–2026 history. Past out-of-sample performance does not guarantee future results; regime change is the standing risk.
- **Paper execution only.** Slippage and fill quality in live markets will differ from both the simulator and Alpaca paper fills.
- **Overnight cadence by design.** This is a daily, hourly-bar research desk — not a scalping or high-frequency system, and it makes no attempt to be one.

---

## Disclaimer

This software is intended strictly for quantitative research, historical simulation, and **paper trading** evaluation. Nothing in this repository constitutes financial advice or a recommendation for live capital deployment.
