"""
TradingAgents Committee Module.
Conducts multi-agent deliberation:
- Macro & Technical Analysts
- Bull vs. Bear Researcher Debate (2 rounds)
- Trader synthesis & 'Why This Could Fail' analysis
"""

from dataclasses import dataclass, field
from typing import Dict, List, Optional
import os
import json

from config.settings import LLMConfig, get_config
from modules.world_monitor.scout import MacroBrief
from modules.kronos_engine.forecaster import ForecastConsensus


@dataclass
class TradeProposal:
    ticker: str
    decision: str  # "BUY", "SELL", "HOLD"
    confidence_score: float  # 0.0 to 1.0
    entry_price: float
    stop_loss: float
    take_profit_1: float
    take_profit_2: float
    take_profit_3: float
    reward_to_risk: float
    bull_arguments: List[str]
    bear_arguments: List[str]
    why_this_could_fail: str
    committee_verdict_summary: str


class TradingCommittee:
    """Multi-agent trading committee managing the Bull vs. Bear debate."""

    def __init__(self, config: Optional[LLMConfig] = None):
        cfg = get_config()
        self.config = config or cfg.llm
        self.client = self._init_llm_client()

    def _init_llm_client(self):
        """Initialize appropriate LLM client based on environment configuration."""
        provider = self.config.provider.lower()

        try:
            if provider == "anthropic" and (self.config.anthropic_api_key or os.getenv("ANTHROPIC_API_KEY")):
                from langchain_anthropic import ChatAnthropic
                model = self.config.model_name or "claude-3-5-sonnet-20241022"
                return ChatAnthropic(
                    model=model,
                    api_key=self.config.anthropic_api_key or os.getenv("ANTHROPIC_API_KEY"),
                    temperature=0.2
                )
            elif (provider in ("google", "gemini")) and (self.config.gemini_api_key or os.getenv("GEMINI_API_KEY") or os.getenv("GOOGLE_API_KEY")):
                from langchain_google_genai import ChatGoogleGenerativeAI
                key = self.config.gemini_api_key or os.getenv("GEMINI_API_KEY") or os.getenv("GOOGLE_API_KEY")
                model = self.config.model_name or "gemini-flash-latest"
                return ChatGoogleGenerativeAI(
                    model=model,
                    google_api_key=key,
                    temperature=0.2,
                    timeout=15.0,
                    max_retries=1
                )
            elif provider == "openai" and (self.config.openai_api_key or os.getenv("OPENAI_API_KEY")):
                from langchain_openai import ChatOpenAI
                model = self.config.model_name or "gpt-4o"
                return ChatOpenAI(
                    model=model,
                    api_key=self.config.openai_api_key or os.getenv("OPENAI_API_KEY"),
                    temperature=0.2
                )
        except Exception as e:
            print(f"[Committee] Note: LLM client initialization returned {e}. Running deterministic quantitative committee mode.")

        return None

    def evaluate_candidate(
        self,
        ticker: str,
        macro_brief: MacroBrief,
        forecast: ForecastConsensus,
        force_deterministic: bool = False
    ) -> TradeProposal:
        """Run Bull vs. Bear committee debate on a candidate ticker surviving Kronos consensus."""
        print(f"[03:00 Committee] Debating candidate {ticker} (Kronos consensus: {forecast.consensus_score*100:.1f}% {forecast.consensus_direction})...")

        if self.client is not None and not force_deterministic:
            try:
                return self._run_llm_debate(ticker, macro_brief, forecast)
            except Exception as e:
                print(f"[Committee] LLM debate notice ({e}). Running algorithmic committee evaluation.")

        return self._run_deterministic_committee(ticker, macro_brief, forecast)

    def _run_llm_debate(
        self,
        ticker: str,
        macro: MacroBrief,
        forecast: ForecastConsensus
    ) -> TradeProposal:
        """Execute 2-round Bull vs. Bear debate using the LLM client."""
        from langchain_core.messages import SystemMessage, HumanMessage

        prompt = f"""
You are the Executive Investment Committee of a quantitative hedge fund.
Evaluate the following trade setup:

TICKER: {ticker}
CURRENT PRICE: {forecast.last_close:.4f}
KRONOS FOUNDATION FORECAST:
- Direction: {forecast.consensus_direction}
- 100-Path Monte Carlo Agreement: {forecast.consensus_score*100:.1f}%
- Bullish paths: {forecast.bullish_paths}/100, Bearish paths: {forecast.bearish_paths}/100
- Expected return: {forecast.expected_return_pct:+.2f}%
- Quantiles: P10={forecast.p10_price:.4f}, P50={forecast.p50_price:.4f}, P90={forecast.p90_price:.4f}

WORLD MONITOR MACRO INTELLIGENCE:
- Market Regime: {macro.market_regime}
- Geopolitical Risk: {macro.geopolitical_risk_score}
- Headlines:
{chr(10).join(macro.headline_summary)}

TASK:
1. BULL RESEARCHER: Present the high-probability long/short thesis aligned with the Kronos consensus.
2. BEAR RESEARCHER: Aggressively attack the thesis with 2 counter-arguments and invalidation levels.
3. TRADER SYNTHESIS: Make the final decision ("BUY", "SELL", or "HOLD"), fine-tune Entry, Stop Loss, TP1, TP2, TP3, and explain 'WHY THIS COULD FAIL'.

Respond in strict valid JSON format with keys:
"decision", "confidence_score", "entry_price", "stop_loss", "take_profit_1", "take_profit_2", "take_profit_3", "bull_arguments", "bear_arguments", "why_this_could_fail", "committee_verdict_summary"
"""

        messages = [
            SystemMessage(content="You are a strict quantitative risk committee. Return only valid JSON."),
            HumanMessage(content=prompt)
        ]

        response = self.client.invoke(messages)
        content = response.content.strip()

        # Clean JSON markdown fences if present
        if content.startswith("```"):
            lines = content.split("\n")
            if lines[0].startswith("```"):
                lines = lines[1:]
            if lines and lines[-1].startswith("```"):
                lines = lines[:-1]
            content = "\n".join(lines).strip()

        data = json.loads(content)

        entry = float(data.get("entry_price", forecast.suggested_entry))
        stop = float(data.get("stop_loss", forecast.suggested_stop_loss))
        tp1 = float(data.get("take_profit_1", forecast.suggested_tp1))
        risk_dist = abs(entry - stop)
        reward_dist = abs(tp1 - entry)
        rr = round(reward_dist / (risk_dist + 1e-6), 2)

        # Print formatted readable debate log
        print(f"  ┌─ 🗣️  COMMITTEE DEBATE: {ticker} ({forecast.consensus_direction} Consensus {forecast.consensus_score*100:.0f}%)", flush=True)
        for b_arg in bull_args[:2]:
            print(f"  │  🐂 [Bull Analyst]: {b_arg}", flush=True)
        for be_arg in bear_args[:2]:
            print(f"  │  🐻 [Bear Analyst]: {be_arg}", flush=True)
        print(f"  │  ⚠️  [Risk Invalidation]: {why_fail}", flush=True)
        print(f"  └─ 🎯 [Lead Trader]: Approved {decision} @ {entry:.5f} | SL: {stop:.5f} | TP1: {tp1:.5f} (R:R 1:{rr})", flush=True)

        return TradeProposal(
            ticker=ticker,
            decision=data.get("decision", "BUY" if forecast.consensus_direction == "BULLISH" else "SELL"),
            confidence_score=float(data.get("confidence_score", forecast.consensus_score)),
            entry_price=entry,
            stop_loss=stop,
            take_profit_1=tp1,
            take_profit_2=float(data.get("take_profit_2", forecast.suggested_tp2)),
            take_profit_3=float(data.get("take_profit_3", forecast.suggested_tp3)),
            reward_to_risk=rr,
            bull_arguments=data.get("bull_arguments", ["Kronos foundation model 100-path consensus confirmation"]),
            bear_arguments=data.get("bear_arguments", ["Potential volatility spike around session open"]),
            why_this_could_fail=data.get("why_this_could_fail", "Sudden macro geopolitical reversal breaks support band."),
            committee_verdict_summary=data.get("committee_verdict_summary", "Approved with high multi-path consensus.")
        )

    def _run_deterministic_committee(
        self,
        ticker: str,
        macro: MacroBrief,
        forecast: ForecastConsensus
    ) -> TradeProposal:
        """Deterministic algorithmic committee fallback when LLM API keys are not supplied."""
        is_bullish = forecast.consensus_direction == "BULLISH"
        decision = "BUY" if is_bullish else "SELL"

        entry = forecast.suggested_entry
        stop = forecast.suggested_stop_loss
        tp1 = forecast.suggested_tp1
        tp2 = forecast.suggested_tp2
        tp3 = forecast.suggested_tp3

        risk_dist = abs(entry - stop)
        reward_dist = abs(tp1 - entry)
        rr = round(reward_dist / (risk_dist + 1e-6), 2)

        bull_args = [
            f"Kronos 100-path Monte Carlo consensus confirms strong {forecast.consensus_direction} directional flow ({forecast.consensus_score*100:.1f}% agreement).",
            f"Expected return profile is {forecast.expected_return_pct:+.2f}% with median target {forecast.p50_price:.4f}.",
            f"Macro regime is '{macro.market_regime}' with baseline risk score {macro.geopolitical_risk_score:.2f}."
        ]

        bear_args = [
            f"Tight stop loss at {stop:.4f} leaves only {abs(entry - stop)/entry*100:.2f}% wiggle room against liquidity hunts.",
            f"Alternative path tail risk (10th-90th percentile spread) spans {abs(forecast.p90_price - forecast.p10_price):.4f}."
        ]

        why_fail = (
            f"Break of the {stop:.4f} invalidation band driven by unexpected macro headlines or session liquidity spikes."
        )

        summary = (
            f"Committee approves {decision} on {ticker} based on {forecast.consensus_score*100:.1f}% Kronos path consensus "
            f"with minimum 1:{rr} initial Risk-to-Reward ratio."
        )

        # Print formatted readable debate log
        print(f"  ┌─ 🗣️  COMMITTEE DEBATE: {ticker} ({forecast.consensus_direction} Consensus {forecast.consensus_score*100:.0f}%)", flush=True)
        for b_arg in bull_args[:2]:
            print(f"  │  🐂 [Bull Analyst]: {b_arg}", flush=True)
        for be_arg in bear_args[:2]:
            print(f"  │  🐻 [Bear Analyst]: {be_arg}", flush=True)
        print(f"  │  ⚠️  [Risk Invalidation]: {why_fail}", flush=True)
        print(f"  └─ 🎯 [Lead Trader]: Approved {decision} @ {entry:.5f} | SL: {stop:.5f} | TP1: {tp1:.5f} (R:R 1:{rr})", flush=True)

        return TradeProposal(
            ticker=ticker,
            decision=decision,
            confidence_score=forecast.consensus_score,
            entry_price=entry,
            stop_loss=stop,
            take_profit_1=tp1,
            take_profit_2=tp2,
            take_profit_3=tp3,
            reward_to_risk=rr,
            bull_arguments=bull_args,
            bear_arguments=bear_args,
            why_this_could_fail=why_fail,
            committee_verdict_summary=summary
        )

