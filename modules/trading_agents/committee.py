"""
TradingAgents Committee Module.
Conducts multi-agent deliberation:
- Macro & Technical Analysts
- Bull vs. Bear Researcher Debate (2 rounds)
- Trader synthesis & 'Why This Could Fail' analysis
"""

from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple
import json
import math
import re

from config.settings import KronosConfig, LLMConfig, RiskConfig, get_config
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
    veto_reason: str = ""

    @property
    def action(self) -> str:
        return self.decision

    @property
    def consensus_score(self) -> float:
        return self.confidence_score

    @property
    def bull_thesis(self) -> List[str]:
        return self.bull_arguments

    @property
    def bear_thesis(self) -> List[str]:
        return self.bear_arguments

    @property
    def final_verdict(self) -> str:
        return self.committee_verdict_summary

    @property
    def confidence_label(self) -> str:
        if self.decision == "HOLD":
            return "VETOED"
        if self.confidence_score >= 0.80:
            return "HIGH"
        if self.confidence_score >= 0.70:
            return "MODERATE"
        return "LOW"


class TradingCommittee:
    """Multi-agent trading committee managing the Bull vs. Bear debate."""

    def __init__(
        self,
        config: Optional[LLMConfig] = None,
        risk_config: Optional[RiskConfig] = None,
        kronos_config: Optional[KronosConfig] = None,
        strategy_config: Optional[Any] = None,
    ):
        cfg = get_config()
        self.config = config or cfg.llm
        self.risk_config = risk_config or cfg.risk
        self.kronos_config = kronos_config or cfg.kronos
        self.strategy_config = strategy_config or getattr(cfg, "strategy", None)
        self.client = self._init_llm_client()

    def _init_llm_client(self):
        """Initialize appropriate LLM client based on configuration."""
        provider = (self.config.provider or "none").lower().strip()
        if provider in ("none", "deterministic", "off", ""):
            return None

        try:
            if provider == "anthropic" and self.config.anthropic_api_key:
                from langchain_anthropic import ChatAnthropic
                model = self.config.model_name or "claude-3-5-sonnet-20241022"
                return ChatAnthropic(
                    model=model,
                    api_key=self.config.anthropic_api_key,
                    temperature=0.2,
                )
            elif provider in ("google", "gemini") and self.config.gemini_api_key:
                from langchain_google_genai import ChatGoogleGenerativeAI
                model = self.config.model_name or "gemini-flash-latest"
                return ChatGoogleGenerativeAI(
                    model=model,
                    google_api_key=self.config.gemini_api_key,
                    temperature=0.2,
                    timeout=15.0,
                    max_retries=1,
                )
            elif provider == "openai" and self.config.openai_api_key:
                from langchain_openai import ChatOpenAI
                model = self.config.model_name or "gpt-4o"
                return ChatOpenAI(
                    model=model,
                    api_key=self.config.openai_api_key,
                    temperature=0.2,
                )
            elif provider == "ollama":
                from langchain_openai import ChatOpenAI
                model = self.config.model_name or "llama3.1"
                return ChatOpenAI(
                    model=model,
                    api_key="ollama",
                    base_url=self.config.ollama_base_url,
                    temperature=0.2,
                )
        except Exception as e:
            print(f"[Committee] Note: LLM client initialization returned {e}. Running deterministic quantitative committee mode.")

        return None

    @staticmethod
    def _extract_response_text(response: Any) -> str:
        content = getattr(response, "content", response)
        if isinstance(content, list):
            parts = []
            for block in content:
                if isinstance(block, dict) and "text" in block:
                    parts.append(str(block["text"]))
                else:
                    parts.append(str(block))
            return "\n".join(parts).strip()
        return str(content).strip()

    @classmethod
    def _parse_json_response(cls, response: Any) -> Dict[str, Any]:
        content = cls._extract_response_text(response)
        if content.startswith("```"):
            lines = content.splitlines()
            if lines and lines[0].startswith("```"):
                lines = lines[1:]
            if lines and lines[-1].strip().startswith("```"):
                lines = lines[:-1]
            content = "\n".join(lines).strip()

        try:
            parsed = json.loads(content)
            if isinstance(parsed, dict):
                return parsed
        except json.JSONDecodeError:
            pass

        match = re.search(r"\{.*\}", content, re.DOTALL)
        if match:
            parsed = json.loads(match.group(0))
            if isinstance(parsed, dict):
                return parsed

        raise ValueError("LLM response did not contain a valid JSON object")

    @staticmethod
    def _coerce_float(value: Any, default: float) -> float:
        if value is None or isinstance(value, bool):
            return float(default)
        try:
            num = float(value)
        except (TypeError, ValueError):
            return float(default)
        if not math.isfinite(num):
            return float(default)
        return num

    @staticmethod
    def _finite_float_or_none(value: Any) -> Optional[float]:
        if value is None or isinstance(value, bool):
            return None
        try:
            num = float(value)
        except (TypeError, ValueError):
            return None
        return num if math.isfinite(num) else None

    @staticmethod
    def _normalize_arg_list(value: Any, fallback: List[str]) -> List[str]:
        if isinstance(value, list):
            cleaned = [str(item).strip() for item in value if str(item).strip()]
            return cleaned or fallback
        if isinstance(value, str) and value.strip():
            return [value.strip()]
        return fallback

    def _evaluate_quantitative_gates(
        self,
        ticker: str,
        macro: MacroBrief,
        forecast: ForecastConsensus,
        candidate_decision: str,
        entry: float,
        stop: float,
        tp1: float,
    ) -> Tuple[str, str, float]:
        """Enforce identical quantitative, cost, SNR, ATR, and macro regime gates across LLM & deterministic modes."""
        decision = str(candidate_decision or "HOLD").upper().strip()
        entry_val = self._finite_float_or_none(entry)
        stop_val = self._finite_float_or_none(stop)
        tp1_val = self._finite_float_or_none(tp1)
        if entry_val is not None and stop_val is not None and tp1_val is not None:
            risk_dist = abs(entry_val - stop_val)
            reward_dist = abs(tp1_val - entry_val)
            rr = round(reward_dist / risk_dist, 2) if risk_dist > 1e-9 else 0.0
        else:
            risk_dist = 0.0
            reward_dist = 0.0
            rr = 0.0

        if decision not in ("BUY", "SELL"):
            return "HOLD", "Committee synthesis recommended HOLD", rr

        if entry_val is None or stop_val is None or tp1_val is None:
            return "HOLD", "Non-finite SL/TP geometry levels (entry/stop/tp1)", rr

        # 1. Consensus & filter verification
        cons_score = self._finite_float_or_none(getattr(forecast, "consensus_score", None))
        if cons_score is None:
            return "HOLD", "Non-finite or missing Kronos consensus_score telemetry", rr

        min_cons = float(self.kronos_config.min_consensus_pct)
        if (
            not getattr(forecast, "passes_filter", True)
            or forecast.consensus_direction not in ("BULLISH", "BEARISH")
            or cons_score < min_cons
        ):
            return (
                "HOLD",
                f"Kronos consensus ({cons_score:.2f} {forecast.consensus_direction}) below filter threshold {min_cons:.2f}",
                rr,
            )

        if (forecast.consensus_direction == "BULLISH" and decision == "SELL") or (
            forecast.consensus_direction == "BEARISH" and decision == "BUY"
        ):
            return (
                "HOLD",
                f"Proposed {decision} conflicts with Kronos {forecast.consensus_direction} consensus",
                rr,
            )

        # 2. Geometry & R:R check
        if entry_val <= 0.0 or stop_val <= 0.0 or tp1_val <= 0.0 or risk_dist <= 1e-9:
            return "HOLD", "Invalid SL/TP geometry (non-positive levels or zero stop distance)", rr

        if decision == "BUY" and not (stop_val < entry_val < tp1_val):
            return "HOLD", "Invalid BUY directional SL/TP ordering (require stop < entry < tp1)", rr
        if decision == "SELL" and not (tp1_val < entry_val < stop_val):
            return "HOLD", "Invalid SELL directional SL/TP ordering (require tp1 < entry < stop)", rr

        min_rr = float(self.risk_config.min_reward_to_risk)
        if rr < min_rr:
            return "HOLD", f"Reward-to-Risk {rr:.2f} below minimum {min_rr:.2f}", rr

        # 3. ATR stop floor (when ATR telemetry is supplied)
        raw_atr_attr = getattr(forecast, "atr_14", 0.0)
        if raw_atr_attr is None:
            atr_14 = 0.0
        else:
            atr_val = self._finite_float_or_none(raw_atr_attr)
            if atr_val is None:
                return "HOLD", "Non-finite Kronos atr_14 telemetry", rr
            atr_14 = atr_val

        min_atr_mult = float(getattr(self.risk_config, "min_atr_stop_mult", self.kronos_config.min_atr_stop_mult))
        if atr_14 > 0.0 and (risk_dist + 1e-9) < (min_atr_mult * atr_14):
            return (
                "HOLD",
                f"Stop distance {risk_dist:.5f} below {min_atr_mult:.2f}x ATR({atr_14:.5f}) noise floor",
                rr,
            )

        # 4. Path Signal-to-Noise Ratio (SNR)
        min_snr = float(getattr(self.risk_config, "min_path_snr", self.kronos_config.min_path_snr))
        raw_snr_attr = getattr(forecast, "path_snr", 0.0)
        if raw_snr_attr is None:
            raw_snr = 0.0
        else:
            raw_snr_val = self._finite_float_or_none(raw_snr_attr)
            if raw_snr_val is None:
                return "HOLD", "Non-finite Kronos path_snr telemetry", rr
            raw_snr = raw_snr_val

        p10_val = self._finite_float_or_none(getattr(forecast, "p10_price", None))
        p50_val = self._finite_float_or_none(getattr(forecast, "p50_price", None))
        p90_val = self._finite_float_or_none(getattr(forecast, "p90_price", None))
        last_close_val = self._finite_float_or_none(getattr(forecast, "last_close", None))
        if p10_val is None or p50_val is None or p90_val is None or last_close_val is None:
            return "HOLD", "Non-finite or missing Kronos price quantile telemetry (last_close/p10/p50/p90)", rr

        if raw_snr > 0.0:
            path_snr = raw_snr
        else:
            spread = abs(p90_val - p10_val)
            path_snr = abs(p50_val - last_close_val) / spread if spread > 1e-9 else 0.0

        if not math.isfinite(path_snr) or path_snr < min_snr:
            return "HOLD", f"Path SNR {path_snr:.3f} below minimum {min_snr:.3f}", rr

        # 5. Net-of-cost expected return check
        min_net_ret = float(
            getattr(self.risk_config, "min_net_expected_return_pct", self.kronos_config.min_net_expected_return_pct)
        )
        exp_ret_val = self._finite_float_or_none(getattr(forecast, "expected_return_pct", None))
        if exp_ret_val is None:
            return "HOLD", "Non-finite or missing Kronos expected_return_pct telemetry", rr

        raw_cost_attr = getattr(forecast, "estimated_cost_pct", 0.0)
        if raw_cost_attr is None:
            est_cost = 0.0
        else:
            est_cost_val = self._finite_float_or_none(raw_cost_attr)
            if est_cost_val is None:
                return "HOLD", "Non-finite Kronos estimated_cost_pct telemetry", rr
            est_cost = est_cost_val

        dir_sign = 1.0 if forecast.consensus_direction == "BULLISH" else -1.0
        dir_gross = exp_ret_val * dir_sign

        raw_net_attr = getattr(forecast, "net_expected_return_pct", None)
        if raw_net_attr is None:
            net_ret = dir_gross - est_cost
        else:
            raw_net_val = self._finite_float_or_none(raw_net_attr)
            if raw_net_val is None:
                return "HOLD", "Non-finite Kronos net_expected_return_pct telemetry", rr
            if raw_net_val == 0.0 and est_cost == 0.0:
                net_ret = dir_gross - est_cost
            else:
                net_ret = raw_net_val

        if not math.isfinite(net_ret) or net_ret < min_net_ret:
            return (
                "HOLD",
                f"Net expected return {net_ret:+.3f}% below minimum {min_net_ret:+.3f}%",
                rr,
            )

        # 6. Macro & Volatility Regime Alignment
        regime = str(getattr(macro, "market_regime", "Neutral") or "Neutral")
        geo_risk = self._coerce_float(getattr(macro, "geopolitical_risk_score", 0.0), 0.0)
        features = getattr(macro, "regime_features", None) or {}
        t_up = ticker.upper()
        risk_assets = {"SPY", "QQQ", "NVDA", "BTCUSD"}
        cyclical_fx = {"EURUSD", "GBPUSD"}
        safe_havens = {"XAUUSD"}

        vol_pctile = self._coerce_float(
            features.get("realized_vol_percentile", features.get("realized_vol_pct", features.get("vol_percentile", 0.5))),
            0.5,
        )
        vol_exp = self._coerce_float(features.get("vol_expansion_ratio", 1.0), 1.0)
        trend_z = self._coerce_float(features.get("trend_zscore", features.get("trend_slope_zscore", 0.0)), 0.0)

        if geo_risk >= 0.85 and decision == "BUY" and t_up in (risk_assets | cyclical_fx):
            return "HOLD", f"Extreme geopolitical risk ({geo_risk:.2f}) blocks long {t_up}", rr

        if regime == "Risk-Off":
            if decision == "BUY" and t_up in risk_assets and (geo_risk >= 0.55 or trend_z <= -0.75):
                return (
                    "HOLD",
                    f"Risk-Off regime (geo_risk={geo_risk:.2f}, trend_z={trend_z:+.2f}) vetoes long risk asset {t_up}",
                    rr,
                )
            if decision == "SELL" and t_up in safe_havens and geo_risk >= 0.65:
                return "HOLD", f"Risk-Off safe-haven regime (geo_risk={geo_risk:.2f}) vetoes short {t_up}", rr

        if regime == "Inflation Shock":
            if decision == "BUY" and t_up in {"SPY", "QQQ", "NVDA"}:
                return "HOLD", f"Inflation Shock regime vetoes long equity/duration exposure on {t_up}", rr

        if regime == "Neutral":
            if cons_score < (min_cons + 0.05) and path_snr < (min_snr * 1.25):
                return (
                    "HOLD",
                    f"Neutral chop regime requires elevated consensus ({min_cons + 0.05:.2f}) or SNR ({min_snr * 1.25:.3f})",
                    rr,
                )

        if (vol_pctile >= 0.95 or vol_exp >= 2.5) and atr_14 > 0.0 and (risk_dist + 1e-9) < max(min_atr_mult, 1.25) * atr_14:
            return (
                "HOLD",
                f"Extreme volatility expansion ({vol_exp:.2f}x, {vol_pctile:.2f} pct) invalidates tight stop",
                rr,
            )

        if decision == "BUY" and trend_z <= -2.0 and regime == "Risk-Off":
            return "HOLD", f"Severe macro downtrend (trend_z={trend_z:+.2f}) in Risk-Off vetoes counter-trend BUY", rr

        if decision == "SELL" and trend_z >= 2.0 and regime == "Risk-On":
            return "HOLD", f"Severe macro uptrend (trend_z={trend_z:+.2f}) in Risk-On vetoes counter-trend SELL", rr

        return decision, "", rr

    def _resolve_strategy(self, ticker: str) -> Any:
        sc = self.strategy_config
        if sc is not None and hasattr(sc, "for_symbol"):
            return sc.for_symbol(ticker)
        return sc

    def compute_momentum_signal(self, history_df: Any, ticker: str = "") -> Optional[Dict[str, float]]:
        """Compute Daily-ATR Momentum or Donchian Breakout signal per symbol calibration."""
        if history_df is None or len(history_df) < 1440:
            return None
        sc = self._resolve_strategy(ticker)
        signal_mode = str(getattr(sc, "signal_mode", "momentum")).lower()
        lb_bars = int(getattr(sc, "momentum_lookback_bars", 72))
        min_ret = float(getattr(sc, "momentum_min_return_pct", 0.008))
        breakout_bars = int(getattr(sc, "breakout_lookback_days", 10)) * 24
        if len(history_df) <= max(lb_bars, breakout_bars) + 1:
            return None

        closes = history_df["close"].astype(float)
        highs = history_df["high"].astype(float)
        lows = history_df["low"].astype(float)

        ema10d = float(closes.ewm(span=240, adjust=False).mean().iloc[-1])
        ema30d = float(closes.ewm(span=720, adjust=False).mean().iloc[-1])
        ema60d = float(closes.ewm(span=1440, adjust=False).mean().iloc[-1])
        c_now = float(closes.iloc[-1])
        c_prev = float(closes.iloc[-1 - lb_bars])
        if c_prev <= 0 or not math.isfinite(c_now):
            return None
        r72 = (c_now / c_prev) - 1.0

        # 14-day rolling 24h range as daily ATR
        h24 = highs.rolling(24).max()
        l24 = lows.rolling(24).min()
        daily_ranges = (h24 - l24).dropna()
        if len(daily_ranges) >= 24 * 14:
            daily_atr = float(daily_ranges.iloc[-24 * 14 :: 24].mean())
        elif len(daily_ranges) > 0:
            daily_atr = float(daily_ranges.iloc[::24].mean())
        else:
            daily_atr = 0.0

        if not math.isfinite(daily_atr) or daily_atr <= 0.0:
            return None

        if signal_mode == "breakout":
            ch_high = float(highs.iloc[-breakout_bars - 1 : -1].max())
            ch_low = float(lows.iloc[-breakout_bars - 1 : -1].min())
            if c_now > ch_high and ema10d > ema30d:
                direction = 1.0
            elif c_now < ch_low and ema10d < ema30d:
                direction = -1.0
            else:
                direction = 0.0
        else:
            if ema10d > ema30d > ema60d and r72 > min_ret:
                direction = 1.0
            elif ema10d < ema30d < ema60d and r72 < -min_ret:
                direction = -1.0
            else:
                direction = 0.0

        return {
            "direction": direction,
            "entry": c_now,
            "daily_atr": daily_atr,
            "r72": r72,
            "ema10d": ema10d,
            "ema30d": ema30d,
            "ema60d": ema60d,
        }

    def _evaluate_momentum_override(
        self,
        ticker: str,
        macro: MacroBrief,
        forecast: ForecastConsensus,
        history_df: Any,
    ) -> TradeProposal:
        """Daily-ATR momentum/breakout committee synthesis using Kronos as a chaos/extremes filter."""
        sig = self.compute_momentum_signal(history_df, ticker=ticker)
        sc = self._resolve_strategy(ticker)
        sl_mult = float(getattr(sc, "daily_atr_sl_mult", 1.5))
        rr_target = float(getattr(sc, "momentum_rr_target", 2.2))
        chaos_mult = float(getattr(sc, "kronos_chaos_atr_mult", 4.0))
        contrary_veto = float(getattr(sc, "kronos_contrary_veto_pct", 0.95))

        if sig is None or sig["direction"] == 0.0:
            entry = float(getattr(forecast, "suggested_entry", 0.0) or 0.0)
            return TradeProposal(
                ticker=ticker,
                decision="HOLD",
                confidence_score=0.0,
                entry_price=entry,
                stop_loss=entry,
                take_profit_1=entry,
                take_profit_2=entry,
                take_profit_3=entry,
                reward_to_risk=0.0,
                bull_arguments=["Awaiting EMA10d/30d/60d + 72h momentum alignment."],
                bear_arguments=["VETO: Daily-ATR momentum alignment not met"],
                why_this_could_fail="Choppy / non-trending regime.",
                committee_verdict_summary=f"HOLD ({ticker}): Daily-ATR momentum alignment not met.",
                veto_reason="Daily-ATR momentum alignment not met",
            )

        is_buy = sig["direction"] > 0.0
        decision = "BUY" if is_buy else "SELL"
        entry = sig["entry"]
        daily_atr = sig["daily_atr"]
        sl_dist = daily_atr * sl_mult
        stop = entry - sl_dist if is_buy else entry + sl_dist
        tp1 = entry + rr_target * sl_dist if is_buy else entry - rr_target * sl_dist
        tp2 = entry + 3.0 * sl_dist if is_buy else entry - 3.0 * sl_dist
        tp3 = entry + 4.0 * sl_dist if is_buy else entry - 4.0 * sl_dist
        rr = round(rr_target, 2)

        veto_reason = ""
        # Kronos chaos / extreme contrary veto
        p10 = self._finite_float_or_none(getattr(forecast, "p10_price", None))
        p90 = self._finite_float_or_none(getattr(forecast, "p90_price", None))
        if p10 is not None and p90 is not None and abs(p90 - p10) > chaos_mult * daily_atr:
            veto_reason = f"Kronos chaos filter: path spread {abs(p90 - p10):.2f} > {chaos_mult:.1f}x daily ATR ({daily_atr:.2f})"
        else:
            cons = self._coerce_float(getattr(forecast, "consensus_score", 0.0), 0.0)
            cdir = str(getattr(forecast, "consensus_direction", "") or "")
            if cons >= contrary_veto and ((is_buy and cdir == "BEARISH") or ((not is_buy) and cdir == "BULLISH")):
                veto_reason = f"Kronos extreme contrary consensus ({cons*100:.1f}% {cdir})"

        final_dec = "HOLD" if veto_reason else decision
        bull_args = [
            f"Daily-ATR Momentum aligned {decision}: EMA10d={sig['ema10d']:.2f}, EMA30d={sig['ema30d']:.2f}, EMA60d={sig['ema60d']:.2f}, 72h={sig['r72']*100:+.2f}%.",
            f"Daily ATR(14d)={daily_atr:.2f}; SL={sl_mult:.2f}x ATR ({sl_dist:.2f}), TP1={rr:.2f}R.",
        ]
        bear_args = [
            f"Macro regime '{macro.market_regime}' (geo={macro.geopolitical_risk_score:.2f}) monitored for trend reversal.",
        ]
        if veto_reason:
            bear_args.append(f"VETO: {veto_reason}")

        return TradeProposal(
            ticker=ticker,
            decision=final_dec,
            confidence_score=max(0.75, self._coerce_float(getattr(forecast, "consensus_score", 0.75), 0.75)),
            entry_price=entry,
            stop_loss=stop,
            take_profit_1=tp1,
            take_profit_2=tp2,
            take_profit_3=tp3,
            reward_to_risk=rr,
            bull_arguments=bull_args,
            bear_arguments=bear_args,
            why_this_could_fail=f"Break of {stop:.4f} ({sl_mult:.2f}x daily ATR) invalidates {decision} momentum.",
            committee_verdict_summary=(
                f"HOLD ({ticker}): Vetoed — {veto_reason}"
                if veto_reason
                else f"Committee approves {decision} on {ticker} via Daily-ATR Momentum (R:R 1:{rr})."
            ),
            veto_reason=veto_reason,
        )

    def evaluate_candidate(
        self,
        ticker: str,
        macro_brief: MacroBrief,
        forecast: ForecastConsensus,
        force_deterministic: bool = False,
        history_df: Any = None,
    ) -> TradeProposal:
        """Run Bull vs. Bear committee debate on a candidate ticker surviving Kronos consensus."""
        if (
            history_df is not None
            and len(history_df) >= 1440
            and bool(getattr(self.strategy_config, "use_momentum_override", False))
        ):
            return self._evaluate_momentum_override(ticker, macro_brief, forecast, history_df)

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
        forecast: ForecastConsensus,
    ) -> TradeProposal:
        """Execute structured multi-round Bull vs. Bear debate + Lead Trader synthesis using the LLM client."""
        from langchain_core.messages import SystemMessage, HumanMessage

        rounds = max(1, int(getattr(self.config, "max_debate_rounds", 2)))
        headlines_text = "\n".join(getattr(macro, "headline_summary", []) or getattr(macro, "headlines", []))
        features = getattr(macro, "regime_features", None) or {}
        atr_14 = float(getattr(forecast, "atr_14", 0.0) or 0.0)
        path_snr = float(getattr(forecast, "path_snr", 0.0) or 0.0)
        net_ret = float(getattr(forecast, "net_expected_return_pct", forecast.expected_return_pct) or 0.0)

        context_block = (
            f"TICKER: {ticker}\n"
            f"CURRENT PRICE: {forecast.last_close:.4f}\n"
            f"KRONOS FORECAST: dir={forecast.consensus_direction}, consensus={forecast.consensus_score*100:.1f}%, "
            f"bull={forecast.bullish_paths}/{forecast.total_paths}, bear={forecast.bearish_paths}/{forecast.total_paths}, "
            f"exp_ret={forecast.expected_return_pct:+.2f}%, net_ret={net_ret:+.2f}%, path_snr={path_snr:.3f}, atr_14={atr_14:.4f}, "
            f"P10={forecast.p10_price:.4f}, P50={forecast.p50_price:.4f}, P90={forecast.p90_price:.4f}, "
            f"suggested_entry={forecast.suggested_entry:.4f}, suggested_sl={forecast.suggested_stop_loss:.4f}, suggested_tp1={forecast.suggested_tp1:.4f}\n"
            f"MACRO BRIEF: regime={macro.market_regime}, geo_risk={macro.geopolitical_risk_score:.2f}, features={features}\n"
            f"HEADLINES:\n{headlines_text}"
        )

        bull_history: List[str] = []
        bear_history: List[str] = []
        transcript_lines: List[str] = []

        for round_idx in range(1, rounds + 1):
            prior_bear = "\n".join(f"- {a}" for a in bear_history) if bear_history else "None yet."
            bull_prompt = (
                f"Round {round_idx}/{rounds} — Role: BULL RESEARCHER.\n"
                f"{context_block}\n"
                f"Prior Bear Rebuttals to address:\n{prior_bear}\n\n"
                f'Return strict JSON: {{"arguments": ["point 1", "point 2"]}}'
            )
            bull_resp = self.client.invoke([
                SystemMessage(content="You are the Bull Researcher on a quantitative trading committee. Return only valid JSON."),
                HumanMessage(content=bull_prompt),
            ])
            bull_data = self._parse_json_response(bull_resp)
            round_bull = self._normalize_arg_list(
                bull_data.get("arguments") or bull_data.get("bull_arguments"),
                [f"Round {round_idx}: Kronos consensus {forecast.consensus_score*100:.1f}% {forecast.consensus_direction}."],
            )
            bull_history.extend(round_bull)
            transcript_lines.append(f"Round {round_idx} Bull: " + " | ".join(round_bull))

            prior_bull = "\n".join(f"- {a}" for a in bull_history)
            prior_bear_self = "\n".join(f"- {a}" for a in bear_history) if bear_history else "None yet."
            bear_prompt = (
                f"Round {round_idx}/{rounds} — Role: BEAR RESEARCHER.\n"
                f"{context_block}\n"
                f"Bull Arguments to attack:\n{prior_bull}\n"
                f"Your prior Bear points:\n{prior_bear_self}\n\n"
                f'Return strict JSON: {{"arguments": ["risk 1", "risk 2"], "invalidation": "key risk level"}}'
            )
            bear_resp = self.client.invoke([
                SystemMessage(content="You are the Bear Researcher on a quantitative trading committee. Return only valid JSON."),
                HumanMessage(content=bear_prompt),
            ])
            bear_data = self._parse_json_response(bear_resp)
            round_bear = self._normalize_arg_list(
                bear_data.get("arguments") or bear_data.get("bear_arguments"),
                [f"Round {round_idx}: Volatility and macro invalidation risk around {forecast.suggested_stop_loss:.4f}."],
            )
            bear_history.extend(round_bear)
            transcript_lines.append(f"Round {round_idx} Bear: " + " | ".join(round_bear))

        synth_prompt = (
            f"Role: LEAD TRADER / CIO SYNTHESIS.\n"
            f"{context_block}\n"
            f"DEBATE TRANSCRIPT ({rounds} rounds):\n" + "\n".join(transcript_lines) + "\n\n"
            f'Synthesize the final decision ("BUY", "SELL", or "HOLD") and bracket levels.\n'
            f'Return strict JSON with keys: "decision", "confidence_score", "entry_price", "stop_loss", '
            f'"take_profit_1", "take_profit_2", "take_profit_3", "bull_arguments", "bear_arguments", '
            f'"why_this_could_fail", "committee_verdict_summary".'
        )
        synth_resp = self.client.invoke([
            SystemMessage(content="You are the Lead Trader & CIO of a strict quantitative risk committee. Return only valid JSON."),
            HumanMessage(content=synth_prompt),
        ])
        data = self._parse_json_response(synth_resp)

        raw_dec_val = data.get("decision")
        if raw_dec_val is None or not str(raw_dec_val).strip():
            raw_decision = "BUY" if forecast.consensus_direction == "BULLISH" else "SELL"
        else:
            raw_decision = str(raw_dec_val).upper().strip()

        entry = self._coerce_float(data.get("entry_price"), forecast.suggested_entry)
        stop = self._coerce_float(data.get("stop_loss"), forecast.suggested_stop_loss)
        tp1 = self._coerce_float(data.get("take_profit_1"), forecast.suggested_tp1)
        tp2 = self._coerce_float(data.get("take_profit_2"), forecast.suggested_tp2)
        tp3 = self._coerce_float(data.get("take_profit_3"), forecast.suggested_tp3)
        conf_score = self._coerce_float(
            data.get("confidence_score"),
            self._coerce_float(forecast.consensus_score, 0.0),
        )

        decision, veto_reason, rr = self._evaluate_quantitative_gates(
            ticker=ticker,
            macro=macro,
            forecast=forecast,
            candidate_decision=raw_decision,
            entry=entry,
            stop=stop,
            tp1=tp1,
        )

        bull_args = self._normalize_arg_list(data.get("bull_arguments"), bull_history[-3:])
        bear_args = self._normalize_arg_list(data.get("bear_arguments"), bear_history[-3:])
        raw_why = data.get("why_this_could_fail")
        why_fail = (
            str(raw_why).strip()
            if raw_why is not None and str(raw_why).strip()
            else "Sudden macro geopolitical reversal breaks support band."
        )
        raw_summary = data.get("committee_verdict_summary")
        summary = (
            str(raw_summary).strip()
            if raw_summary is not None and str(raw_summary).strip()
            else f"Evaluated {ticker} across {rounds} debate rounds."
        )

        if raw_decision not in ("BUY", "SELL"):
            decision = "HOLD"
            if raw_why is not None and str(raw_why).strip():
                veto_reason = str(raw_why).strip()
            elif raw_summary is not None and str(raw_summary).strip():
                veto_reason = str(raw_summary).strip()
            else:
                veto_reason = "Vetoed by LLM Lead Trader (HOLD)"

        if decision == "HOLD" and veto_reason:
            if veto_reason not in bear_args:
                bear_args = bear_args + [f"VETO: {veto_reason}"]
            summary = f"HOLD ({ticker}): Vetoed — {veto_reason}. {summary}".strip()

        print(f"  ┌─ 🗣️  COMMITTEE DEBATE: {ticker} ({forecast.consensus_direction} Consensus {forecast.consensus_score*100:.0f}%)", flush=True)
        for b_arg in bull_args[:2]:
            print(f"  │  🐂 [Bull Analyst]: {b_arg}", flush=True)
        for be_arg in bear_args[:2]:
            print(f"  │  🐻 [Bear Analyst]: {be_arg}", flush=True)
        print(f"  │  ⚠️  [Risk Invalidation]: {why_fail}", flush=True)
        if decision == "HOLD":
            print(f"  └─ ⛔ [Lead Trader]: VETOED HOLD | Reason: {veto_reason}", flush=True)
        else:
            print(f"  └─ 🎯 [Lead Trader]: Approved {decision} @ {entry:.5f} | SL: {stop:.5f} | TP1: {tp1:.5f} (R:R 1:{rr})", flush=True)

        return TradeProposal(
            ticker=ticker,
            decision=decision,
            confidence_score=conf_score,
            entry_price=entry,
            stop_loss=stop,
            take_profit_1=tp1,
            take_profit_2=tp2,
            take_profit_3=tp3,
            reward_to_risk=rr,
            bull_arguments=bull_args,
            bear_arguments=bear_args,
            why_this_could_fail=why_fail,
            committee_verdict_summary=summary,
            veto_reason=veto_reason,
        )

    def _run_deterministic_committee(
        self,
        ticker: str,
        macro: MacroBrief,
        forecast: ForecastConsensus,
    ) -> TradeProposal:
        """Deterministic algorithmic committee maintaining full parity with quantitative risk gates."""
        is_bullish = forecast.consensus_direction == "BULLISH"
        raw_decision = "BUY" if is_bullish else "SELL"

        entry = float(forecast.suggested_entry)
        stop = float(forecast.suggested_stop_loss)
        tp1 = float(forecast.suggested_tp1)
        tp2 = float(forecast.suggested_tp2)
        tp3 = float(forecast.suggested_tp3)

        decision, veto_reason, rr = self._evaluate_quantitative_gates(
            ticker=ticker,
            macro=macro,
            forecast=forecast,
            candidate_decision=raw_decision,
            entry=entry,
            stop=stop,
            tp1=tp1,
        )

        wiggle_pct = (abs(entry - stop) / entry * 100.0) if entry > 0 else 0.0
        bull_args = [
            f"Kronos 100-path Monte Carlo consensus confirms strong {forecast.consensus_direction} directional flow ({forecast.consensus_score*100:.1f}% agreement).",
            f"Expected return profile is {forecast.expected_return_pct:+.2f}% with median target {forecast.p50_price:.4f}.",
            f"Macro regime is '{macro.market_regime}' with baseline risk score {macro.geopolitical_risk_score:.2f}.",
        ]

        bear_args = [
            f"Stop loss at {stop:.4f} provides {wiggle_pct:.2f}% buffer against session liquidity sweeps.",
            f"Alternative path tail risk (10th-90th percentile spread) spans {abs(forecast.p90_price - forecast.p10_price):.4f}.",
        ]

        why_fail = (
            f"Break of the {stop:.4f} invalidation band driven by unexpected macro headlines or session liquidity spikes."
        )

        if decision == "HOLD":
            bear_args.append(f"VETO: {veto_reason}")
            summary = f"Committee VETOED {raw_decision} on {ticker} -> HOLD ({veto_reason})."
        else:
            summary = (
                f"Committee approves {decision} on {ticker} based on {forecast.consensus_score*100:.1f}% Kronos path consensus "
                f"with minimum 1:{rr} initial Risk-to-Reward ratio."
            )

        print(f"  ┌─ 🗣️  COMMITTEE DEBATE: {ticker} ({forecast.consensus_direction} Consensus {forecast.consensus_score*100:.0f}%)", flush=True)
        for b_arg in bull_args[:2]:
            print(f"  │  🐂 [Bull Analyst]: {b_arg}", flush=True)
        for be_arg in bear_args[:2]:
            print(f"  │  🐻 [Bear Analyst]: {be_arg}", flush=True)
        print(f"  │  ⚠️  [Risk Invalidation]: {why_fail}", flush=True)
        if decision == "HOLD":
            print(f"  └─ ⛔ [Lead Trader]: VETOED HOLD | Reason: {veto_reason}", flush=True)
        else:
            print(f"  └─ 🎯 [Lead Trader]: Approved {decision} @ {entry:.5f} | SL: {stop:.5f} | TP1: {tp1:.5f} (R:R 1:{rr})", flush=True)

        return TradeProposal(
            ticker=ticker,
            decision=decision,
            confidence_score=self._coerce_float(forecast.consensus_score, 0.0),
            entry_price=entry,
            stop_loss=stop,
            take_profit_1=tp1,
            take_profit_2=tp2,
            take_profit_3=tp3,
            reward_to_risk=rr,
            bull_arguments=bull_args,
            bear_arguments=bear_args,
            why_this_could_fail=why_fail,
            committee_verdict_summary=summary,
            veto_reason=veto_reason,
        )

