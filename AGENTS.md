# Multi-Agent Quantitative Trading Firm Architecture & Agent Specification

This specification document details the personas, mathematical decision protocols, daily operational cadence, and agent communication channels governing the autonomous overnight trading desk.

---

## 1. System Architecture & Information Flow

```mermaid
flowchart TD
    Scout["🌐 01:00 Scout<br/>Global Intelligence & Macro Analyst"] -->|Macro Brief & Ticker Universe| Forecaster["📈 02:00 Forecaster<br/>Kronos K-Line Foundation Model"]
    Forecaster -->|Monte Carlo 100-Path Consensus >= 70%| Committee["🗣️ 03:00 Multi-Agent Committee"]
    Forecaster -.->|Consensus < 70%| Filtered["⛔ Discard / Noise Filter<br/>Preserve Capital (No Trade)"]

    subgraph Committee["03:00 Deliberation Committee (Bull vs. Bear Debate)"]
        Bull["🐂 Bull Researcher<br/>Momentum & Catalysts"] <-->|Two-Round Debate| Bear["🐻 Bear Researcher<br/>Structural Risks & Failure Modes"]
        Bull --> Trader["🎯 Lead Trader<br/>Order Blueprint Synthesis"]
        Bear --> Trader
    end

    Trader --> Risk["⚖️ 05:00 Head Risk Manager<br/>1.0% Equity Sizing & 1:2 R:R Validation"]
    Risk --> Brief["📑 07:30 Morning Brief<br/>5-Line World Brief + Top 3 Blueprints"]
    Brief --> Broker["⚡ 09:25 Order Execution Desk<br/>Staged Bracket Orders (Alpaca Paper / Broker API)"]
```

---

## 2. Daily Operational Schedule: 01:00 to 09:25

| Time (EST) | Agent / Subsystem | Function & Automated Deliverable |
| :--- | :--- | :--- |
| **01:00** | **The Scout** | Scans real-time global news, central bank statements, energy feeds, and geopolitical updates via World Monitor SDK and Finnhub. Produces the `MacroBrief`. |
| **02:00** | **The Forecaster** | Evaluates candidate candlestick charts using `NeoQuasar/Kronos-base`. Samples 100 Monte Carlo paths per ticker and applies the $\ge 70\%$ agreement gate. |
| **03:00** | **The Committee** | Bull and Bear analysts conduct a 2-round adversarial debate on candidate setups that survived the 70% consensus gate. Produces the trade proposal. |
| **05:00** | **Risk Manager** | Sizes candidate positions strictly to 1.0% of portfolio equity, validates a minimum 1:2.0 Reward-to-Risk ratio, and checks portfolio correlation. |
| **07:30** | **Morning Brief** | Delivers an executive briefing to your terminal / messaging channel: 5 lines on the world, top 3 ideas with entry/stop/TP1/TP2/TP3, and "WHY THIS COULD FAIL". |
| **09:25** | **Execution Desk** | Automatically stages bracket limit orders (Take Profit + Stop Loss) on Alpaca Paper 5 minutes before the opening bell. |

---

## 3. Specialized Agent Personas & Mathematical Directives

### 🌐 Agent 1: The Scout (Macro & Global Intelligence)
- **Engine**: World Monitor SDK (`worldmonitor-sdk`) + Finnhub Real-Time Wire + Institutional RSS feeds.
- **Role**: Identifies overnight geopolitical shifts, central bank rhetoric, interest rate developments, and commodity shocks before market open.
- **Core Directive**: Categorize the overnight environment into one of four regimes:
  1. `Risk-On`: Equity/commodity upside momentum, bond yields stabilizing.
  2. `Risk-Off`: Geopolitical escalation, flight to safe havens (Gold, USD, Treasuries).
  3. `Inflation Shock`: Crude oil spikes, commodity supply constraints, hawkish rate pressures.
  4. `Neutral / Chop`: Absence of major catalysts; high probability of range-bound noise.
- **Contract Output**:
  - `market_regime`: String (`Risk-On`, `Risk-Off`, `Neutral`, `Inflation Shock`)
  - `geopolitical_risk_score`: Float between $0.0$ (calm) and $1.0$ (critical escalation)
  - `flagged_tickers`: List of symbols directly impacted by news events.

---

### 📈 Agent 2: The Forecaster (Kronos K-Line Foundation Model)
- **Engine**: `NeoQuasar/Kronos-base` (Decoder-only Transformer trained on 12B+ candlestick tokens across 45+ global exchanges).
- **Role**: Quantitative trajectory modeling via autoregressive Monte Carlo sampling.
- **The 70% Consensus Gate**:
  - Kronos autoregressively generates $S$ future price trajectories ($S = 20$ to $100$) over a forecast horizon $P$ (12 to 60 bars).
  - Terminal close prices are evaluated against the current close $C_0$:
    $$\text{Bullish Paths} = \sum_{s=1}^S \mathbb{I}(C_{s, P} > C_0)$$
    $$\text{Bearish Paths} = \sum_{s=1}^S \mathbb{I}(C_{s, P} < C_0)$$
    $$\text{Consensus Score} = \frac{\max(\text{Bullish Paths}, \text{Bearish Paths})}{S}$$
  - **The Filter Rule**:
    $$\text{If } \text{Consensus Score} < 0.70 \implies \mathbf{REJECT \ (NO \ TRADE)}$$
    Any asset displaying high path entropy (divergent trajectories) is categorized as noise and filtered out.

---

### 🐂 Agent 3: Bull Researcher
- **Directive**: Argues the long continuation thesis based on foundation model trajectory consensus, positive expected return ($\mathbb{E}[R] > 0$), and favorable macro regime alignment.
- **Responsibilities**:
  - Identify primary catalyst driving upside continuation.
  - Pinpoint intermediate and stretch targets based on the model's 50th and 90th percentile distributions ($P_{50}$ and $P_{90}$).

---

### 🐻 Agent 4: Bear Researcher
- **Directive**: Adversarially attacks the trade proposal. Looks for structural liquidity sweeps, bull traps, overhead order blocks, and unexpected macro headline risks.
- **Responsibilities**:
  - Identify the exact invalidation level where the thesis collapses.
  - Formulate the required deliverable: **"WHY THIS COULD FAIL"**.

---

### ⚖️ Agent 5: Head Risk Manager
- **Directive**: Enforces mathematical capital preservation above all else. No trade reaches execution without passing both risk constraints.
- **Constraint 1: The 1.0% Equity Risk Rule**:
  $$\text{Dollar Risk} = \text{Portfolio Equity} \times 0.01$$
  $$\text{Position Units} = \frac{\text{Dollar Risk}}{|\text{Entry Price} - \text{Stop Loss}|}$$
- **Constraint 2: Minimum 1:2.0 Reward-to-Risk (R:R) Ratio**:
  $$\text{Reward-to-Risk} = \frac{|\text{Take Profit 1} - \text{Entry}|}{|\text{Entry} - \text{Stop Loss}|} \ge 2.0$$
  If $\text{R:R} < 2.0$, the setup is rejected or the target is widened to maintain positive mathematical expectancy.

---

### 🎯 Agent 6: CIO / Lead Trader (Synthesizer)
- **Directive**: Merges the Bull and Bear arguments into a cohesive execution blueprint:
  - Definitive action: `BUY`, `SELL`, or `HOLD`
  - Limit Entry, Bracket Stop Loss, Take Profit 1 (2.0R), Take Profit 2 (3.0R), Take Profit 3 (Stretch target)
  - Final verdict and risk warning.

---

## 4. Trading Cadence: Daily Evaluation vs. Selective Execution

### Does this system trade daily or once in a while?
> **The system EVALUATES the market DAILY, but EXECUTES SELECTIVELY.**

### 1. Why Were There Only 4 Trades in the Initial Smoke Test?
In the initial 20-day smoke test:
1. `step_bars` was set to `48` hours (evaluating only once every 2 days instead of every day).
2. Lookback buffer required 120 bars out of 500 total bars, leaving only ~15 evaluation checkpoints total.
3. Out of 15 opportunities, 4 passed the strict $\ge 70\%$ Kronos consensus filter.

### 2. Single Asset vs. Portfolio Universe Frequency
- **Single Instrument (e.g. Gold XAU/USD alone)**:
  - Evaluated every 24 hours (daily overnight routine).
  - Yields **10 to 18 high-conviction trades per month**.
  - On days when the market is consolidating or waiting for Federal Reserve / CPI releases, Kronos paths diverge and the system prudently sits in cash.
- **Portfolio Universe (e.g. 5 assets: Gold, EURUSD, USDJPY, SPY, NVDA)**:
  - Evaluates $5 \text{ tickers} \times 22 \text{ trading days} = 110 \text{ sessions/month}$.
  - At a typical 25%–35% consensus pass rate, the desk executes **25 to 38 high-conviction trades per month** (1 to 2 staged bracket orders nearly every trading morning).

### 3. The "Cash is a Position" Principle
Unlike retail bots that trade every hour to generate turnover, institutional quantitative models treat **cash as an active risk-management allocation**. Skipping choppy sessions protects capital from whipsaw drawdowns and bid-ask spread erosion.

---

## 5. Live Deliberation Transcript Example

The following transcript demonstrates the actual output generated during the 03:00 Committee debate:

```
┌─ 🗣️  COMMITTEE DEBATE: XAUUSD (BULLISH Consensus 85.0%)
│  🐂 [Bull Analyst]: Kronos 100-path Monte Carlo consensus confirms strong BULLISH directional flow (85.0% agreement).
│  🐂 [Bull Analyst]: Expected return profile is +0.52% with median target 4351.21.
│  🐻 [Bear Analyst]: Tight stop loss at 4312.07 leaves only 0.17% wiggle room against liquidity hunts.
│  🐻 [Bear Analyst]: Alternative path tail risk (10th-90th percentile spread) spans 54.75.
│  ⚠️  [Risk Invalidation]: Break of the 4312.07 invalidation band driven by unexpected macro headlines or session liquidity spikes.
└─ 🎯 [Lead Trader]: Approved BUY @ 4319.40 | SL: 4312.07 | TP1: 4334.07 (R:R 1:2.0)
```

---

## 6. Execution Desk Bracket Order Payload

At 09:25, the Head Risk Manager and Lead Trader pass the finalized blueprint to Alpaca Paper Trading via `alpaca-py`:

```json
{
  "symbol": "XAUUSD",
  "qty": 2.73,
  "side": "buy",
  "type": "limit",
  "limit_price": 4319.40,
  "time_in_force": "day",
  "order_class": "bracket",
  "take_profit": {
    "limit_price": 4334.07
  },
  "stop_loss": {
    "stop_price": 4312.07
  }
}
```
