"""
Deterministic, Zero-Network Unit & Integration Tests for Pipeline Components (Milestone M2).
"""

from datetime import datetime, timedelta, timezone
import json
import os
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import MagicMock, patch

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from config.settings import AlpacaConfig, KronosConfig, LLMConfig, RiskConfig, get_config
from modules.execution.risk_and_order import (
    RiskAndOrderManager,
    SizedTradeOrder,
    stage_alpaca_bracket_order,
)
from modules.kronos_engine.forecaster import ForecastConsensus
from modules.trading_agents.committee import TradeProposal, TradingCommittee
from modules.world_monitor.scout import MacroBrief, WorldMonitorScout


def _make_legacy_forecast(**overrides) -> ForecastConsensus:
    defaults = dict(
        ticker="EURUSD",
        last_close=1.08500,
        consensus_direction="BULLISH",
        consensus_score=0.82,
        bullish_paths=82,
        bearish_paths=18,
        total_paths=100,
        passes_filter=True,
        expected_return_pct=0.45,
        median_return_pct=0.42,
        p10_price=1.08150,
        p50_price=1.08950,
        p90_price=1.09450,
        suggested_entry=1.08500,
        suggested_stop_loss=1.07850,  # 0.60% stop -> 1.67x leverage at 1% risk
        suggested_tp1=1.09800,        # 2.0R
        suggested_tp2=1.10450,
        suggested_tp3=1.11100,
        median_path=pd.DataFrame(),
        all_paths=np.zeros((100, 24, 4)),
    )
    defaults.update(overrides)
    return ForecastConsensus(**defaults)


def _make_bars(
    n: int = 200,
    start: str = "2024-01-01 00:00:00",
    drift_per_bar: float = 0.0,
    vol: float = 0.002,
    seed: int = 42,
    tz: str = "UTC",
    as_column: bool = False,
) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    idx = pd.date_range(start=start, periods=n, freq="1h", tz=tz)
    rets = drift_per_bar + rng.normal(0.0, vol, size=n)
    # Ramp volatility at the end if requested externally; here keep smooth
    closes = 2000.0 * np.exp(np.cumsum(rets))
    df = pd.DataFrame(
        {
            "open": closes * 0.9995,
            "high": closes * 1.001,
            "low": closes * 0.999,
            "close": closes,
            "volume": np.full(n, 1000.0),
        },
        index=idx,
    )
    if as_column:
        out = df.reset_index().rename(columns={"index": "timestamps"})
        return out
    return df


class TestConfigSettings(unittest.TestCase):
    def test_defaults_and_runtime_env_override(self):
        cfg = get_config()
        self.assertEqual(cfg.alpaca.broker_symbol_map["XAUUSD"], "GLD")
        self.assertEqual(cfg.alpaca.symbol_map["EURUSD"], "FXE")
        self.assertEqual(cfg.alpaca.order_tif, "gtc")
        self.assertTrue(cfg.alpaca.use_limit_orders)
        self.assertTrue(cfg.kronos.use_kv_cache)
        self.assertAlmostEqual(cfg.risk.max_leverage_per_trade, 2.0)
        self.assertAlmostEqual(cfg.risk.max_portfolio_leverage, 4.0)
        self.assertEqual(cfg.risk.max_concurrent_positions, 4)
        self.assertAlmostEqual(cfg.backtest.spread_bps, 2.5)
        self.assertAlmostEqual(cfg.backtest.commission_bps, 0.35)

        with patch.dict(
            os.environ,
            {
                "MAX_LEVERAGE_PER_TRADE": "3.5",
                "MAX_CONCURRENT_POSITIONS": "6",
                "KRONOS_USE_KV_CACHE": "false",
                "MIN_PATH_SNR": "0.28",
                "ALPACA_ORDER_TIF": "day",
                "BACKTEST_SLIPPAGE_BPS": "1.75",
            },
        ):
            overridden = get_config()
            self.assertAlmostEqual(overridden.risk.max_leverage_per_trade, 3.5)
            self.assertEqual(overridden.risk.max_concurrent_positions, 6)
            self.assertFalse(overridden.kronos.use_kv_cache)
            self.assertAlmostEqual(overridden.kronos.min_path_snr, 0.28)
            self.assertAlmostEqual(overridden.risk.min_path_snr, 0.28)
            self.assertEqual(overridden.alpaca.order_tif, "day")
            self.assertAlmostEqual(overridden.backtest.slippage_bps, 1.75)


class TestScoutHistoricalAndLive(unittest.TestCase):
    def test_historical_regime_strict_causality_and_schemas(self):
        scout = WorldMonitorScout()
        bars_past = _make_bars(n=180, drift_per_bar=0.0012, vol=0.002, seed=7, as_column=True)
        as_of = pd.Timestamp(bars_past["timestamps"].iloc[-1])

        # Append violent future crash after as_of_ts and shuffle all rows
        future_idx = pd.date_range(start=as_of + pd.Timedelta(hours=1), periods=48, freq="1h", tz="UTC")
        future_closes = np.linspace(float(bars_past["close"].iloc[-1]), 900.0, 48)
        bars_future = pd.DataFrame(
            {
                "timestamps": future_idx,
                "open": future_closes,
                "high": future_closes * 1.01,
                "low": future_closes * 0.99,
                "close": future_closes,
                "volume": np.full(48, 5000.0),
            }
        )
        combined_shuffled = pd.concat([bars_past, bars_future], ignore_index=True).sample(frac=1.0, random_state=11)

        with patch("modules.world_monitor.scout.requests.get", side_effect=AssertionError("Network forbidden in historical mode")):
            brief_clean = scout.assess_historical_regime(bars_past, as_of_ts=as_of)
            brief_with_future = scout.assess_historical_regime(
                combined_shuffled,
                as_of_ts=as_of.tz_localize(None),  # also verify naive as_of_ts handling
            )

        self.assertEqual(brief_clean.market_regime, brief_with_future.market_regime)
        self.assertEqual(brief_clean.geopolitical_risk_score, brief_with_future.geopolitical_risk_score)
        self.assertEqual(brief_clean.regime_features, brief_with_future.regime_features)
        self.assertGreaterEqual(brief_clean.geopolitical_risk_score, 0.0)
        self.assertLessEqual(brief_clean.geopolitical_risk_score, 1.0)
        for key in (
            "realized_vol_percentile",
            "trend_slope_bps",
            "trend_zscore",
            "vol_expansion_ratio",
            "drawdown_pct",
            "max_bar_shock_z",
            "realized_vol_ann",
        ):
            self.assertIn(key, brief_clean.regime_features)
        self.assertEqual(brief_clean.headlines, brief_clean.headline_summary)

    def test_historical_regime_emits_all_four_regimes(self):
        scout = WorldMonitorScout()

        # 1. Risk-On: steady uptrend, low/calm recent vol
        risk_on_df = _make_bars(n=200, drift_per_bar=0.0015, vol=0.0015, seed=10)
        as_of_on = risk_on_df.index[-1]
        b_on = scout.assess_historical_regime(risk_on_df, as_of_on)
        self.assertEqual(b_on.market_regime, "Risk-On")

        # 2. Risk-Off: sharp selloff + vol spike at tail
        ro_df = _make_bars(n=170, drift_per_bar=0.0001, vol=0.0012, seed=20)
        tail_idx = pd.date_range(ro_df.index[-1] + pd.Timedelta(hours=1), periods=30, freq="1h", tz="UTC")
        rng = np.random.default_rng(21)
        tail_rets = -0.004 + rng.normal(0.0, 0.006, size=30)
        tail_closes = float(ro_df["close"].iloc[-1]) * np.exp(np.cumsum(tail_rets))
        ro_tail = pd.DataFrame(
            {"open": tail_closes, "high": tail_closes * 1.005, "low": tail_closes * 0.995, "close": tail_closes, "volume": 1000.0},
            index=tail_idx,
        )
        risk_off_df = pd.concat([ro_df, ro_tail])
        b_off = scout.assess_historical_regime(risk_off_df, risk_off_df.index[-1])
        self.assertEqual(b_off.market_regime, "Risk-Off")

        # 3. Neutral: range-bound oscillation
        idx_n = pd.date_range("2024-03-01", periods=200, freq="1h", tz="UTC")
        flat_closes = 2000.0 + 3.0 * np.sin(np.linspace(0, 16 * np.pi, 200))
        neutral_df = pd.DataFrame(
            {"open": flat_closes, "high": flat_closes + 1.0, "low": flat_closes - 1.0, "close": flat_closes, "volume": 1000.0},
            index=idx_n,
        )
        b_neu = scout.assess_historical_regime(neutral_df, neutral_df.index[-1])
        self.assertEqual(b_neu.market_regime, "Neutral")

        # 4. Inflation Shock: commodity surge + equity weakness via macro_proxy_bars
        eq_df = _make_bars(n=160, drift_per_bar=-0.0015, vol=0.0025, seed=30)
        oil_df = _make_bars(n=160, drift_per_bar=0.0030, vol=0.0050, seed=31)
        b_inf = scout.assess_historical_regime(
            oil_df,
            oil_df.index[-1],
            macro_proxy_bars={"SPY": eq_df, "WTI": oil_df},
        )
        self.assertEqual(b_inf.market_regime, "Inflation Shock")
        self.assertGreater(b_off.geopolitical_risk_score, b_on.geopolitical_risk_score)

    def test_live_scout_rss_clickbait_filter_and_non_starvation(self):
        rss_xml = b"""<?xml version="1.0" encoding="UTF-8"?>
        <rss version="2.0"><channel>
          <item><title>My wife cried when I found out she had only $80,000 in her 401(k)</title><description>Moneyist column</description></item>
          <item><title>Caregiver used father's debit card for DoorDash orders</title><description>Personal finance</description></item>
          <item><title>Grand Theft Callout: GTA 6 fans missing work</title><description>Gaming</description></item>
          <item><title>Nvidia rallies as Nasdaq and S&amp;P 500 surge on cooling CPI inflation</title><description>NVDA and QQQ lead equity rally after Fed dovish rate cut outlook</description></item>
          <item><title>Bitcoin ETF inflows lift crypto market risk appetite</title><description>BTC gains alongside SPY</description></item>
          <item><title>Fed signals steady rate path as payroll growth stays resilient</title><description>Treasury yields stabilize</description></item>
        </channel></rss>"""

        mock_resp = MagicMock(status_code=200, content=rss_xml)
        scout = WorldMonitorScout()
        scout.config.api_key = None
        scout.config.finnhub_api_key = None

        with patch("modules.world_monitor.scout.requests.get", return_value=mock_resp):
            brief = scout.run_scout(watchlist=["EURUSD", "GBPUSD", "USDJPY", "XAUUSD", "SPY", "QQQ", "NVDA", "BTCUSD"])

        joined = " ".join(brief.headline_summary).lower()
        self.assertNotIn("401(k)", joined)
        self.assertNotIn("doordash", joined)
        self.assertNotIn("gta 6", joined)
        self.assertIn("nvidia", joined)
        self.assertEqual(brief.market_regime, "Risk-On")
        for non_fx in ("SPY", "QQQ", "NVDA", "BTCUSD"):
            self.assertIn(non_fx, brief.flagged_tickers)

    def test_live_scout_finnhub_error_dict_and_worldmonitor_mcp(self):
        # 1. Finnhub returns dict error -> clean fallback to Neutral when RSS also fails
        scout = WorldMonitorScout()
        scout.config.api_key = None
        scout.config.finnhub_api_key = "fake-key"

        finnhub_err = MagicMock(status_code=200)
        finnhub_err.json.return_value = {"error": "API limit reached"}
        rss_fail = MagicMock(status_code=503, content=b"")

        with patch("modules.world_monitor.scout.requests.get", side_effect=[finnhub_err, rss_fail, rss_fail]):
            brief = scout.run_scout(watchlist=["XAUUSD", "SPY", "NVDA"])
        self.assertEqual(brief.market_regime, "Neutral")

        # 2. WorldMonitor SDK MCP envelope parsing (Inflation Shock)
        mcp_payload = {
            "isError": False,
            "structuredContent": {
                "hotspots": [
                    {"name": "Crude Oil Supply Shock", "summary": "OPEC cuts lift Brent crude and CPI inflation expectations"},
                    {"name": "Hawkish Fed Yields", "summary": "Hotter PPI inflation drives treasury yield surge"},
                ]
            },
        }
        wm_brief = scout._parse_worldmonitor_brief(mcp_payload, ["EURUSD", "XAUUSD", "SPY", "NVDA"])
        self.assertEqual(wm_brief.market_regime, "Inflation Shock")
        self.assertGreater(wm_brief.geopolitical_risk_score, 0.25)
        self.assertIn("NVDA", wm_brief.flagged_tickers)

    def test_live_scout_word_boundary_no_substring_false_positives(self):
        scout = WorldMonitorScout()
        benign_items = [
            {
                "title": "Forward guidance backdrop stable as software firms report steady earnings",
                "summary": "Retail sales unchanged; global shipping normalizes with no turmoil in corporate bonds.",
            }
        ]
        regime, risk_score = scout._classify_text_regime(benign_items)
        self.assertEqual(regime, "Neutral")
        self.assertLess(risk_score, 0.30)

        # Ensure "warnings" does not trigger "war" in macro headline filter
        warning_only = [{"title": "Software warnings weigh on hardware retail margins", "summary": "Corporate backdrop steady"}]
        self.assertEqual(scout._filter_macro_headlines(warning_only), [])

        # Ensure "ai"/"ppi"/"oil"/"war" do not falsely match inside "retail"/"shipping"/"turmoil"/"software"
        flagged_clean = scout._select_flagged_tickers(["NVDA", "XAUUSD", "SPY"], benign_items, "Neutral")
        self.assertEqual(flagged_clean, ["NVDA", "XAUUSD", "SPY"])

    def test_constant_price_zero_variance_is_neutral(self):
        scout = WorldMonitorScout()
        idx = pd.date_range("2025-01-01 00:00:00", periods=50, freq="1h", tz="UTC")
        const_df = pd.DataFrame(
            {
                "open": np.full(50, 2000.0),
                "high": np.full(50, 2000.0),
                "low": np.full(50, 2000.0),
                "close": np.full(50, 2000.0),
                "volume": np.full(50, 100.0),
            },
            index=idx,
        )
        brief = scout.assess_historical_regime(const_df, idx[-1])
        self.assertEqual(brief.market_regime, "Neutral")
        self.assertEqual(brief.regime_features["realized_vol_percentile"], 0.0)
        self.assertEqual(brief.geopolitical_risk_score, 0.0)

    def test_non_finite_bars_filtered_and_keyword_inflections(self):
        scout = WorldMonitorScout()
        df = _make_bars(n=80, drift_per_bar=0.001, vol=0.002, seed=99)
        df.iloc[10, df.columns.get_loc("close")] = float("inf")
        df.iloc[20, df.columns.get_loc("close")] = float("-inf")
        df.iloc[30, df.columns.get_loc("high")] = float("inf")
        df.iloc[40, df.columns.get_loc("open")] = float("nan")
        brief = scout.assess_historical_regime(df, df.index[-1])
        self.assertTrue(np.isfinite(brief.geopolitical_risk_score))
        for k, v in brief.regime_features.items():
            self.assertTrue(np.isfinite(v), f"Non-finite feature {k}: {v}")
        self.assertEqual(brief.regime_features["causal_bar_count"], 76.0)

        regime_on, _ = scout._classify_text_regime([{"title": "Equities rallied sharply on cooling CPI", "summary": ""}])
        self.assertEqual(regime_on, "Risk-On")
        regime_off, _ = scout._classify_text_regime([{"title": "Banking crises deepen as index drops", "summary": ""}])
        self.assertEqual(regime_off, "Risk-Off")

    def test_historical_regime_raises_value_error_on_insufficient_causal_bars(self):
        scout = WorldMonitorScout()

        # 1. 0 causal bars <= as_of_ts (all bars strictly in the future)
        future_df = _make_bars(n=30, start="2025-02-01 00:00:00")
        with self.assertRaises(ValueError):
            scout.assess_historical_regime(future_df, pd.Timestamp("2025-01-01T00:00:00Z"))

        # 2. Empty DataFrame
        empty_df = pd.DataFrame(columns=["open", "high", "low", "close", "volume"])
        with self.assertRaises(ValueError):
            scout.assess_historical_regime(empty_df, pd.Timestamp("2025-01-01T00:00:00Z"))

        # 3. All-NaN close bars
        nan_df = _make_bars(n=20, start="2025-01-01 00:00:00")
        nan_df["close"] = float("nan")
        with self.assertRaises(ValueError):
            scout.assess_historical_regime(nan_df, nan_df.index[-1])

        # 4. Exactly 1 causal bar <= as_of_ts
        one_bar_df = _make_bars(n=10, start="2025-01-01 00:00:00")
        with self.assertRaises(ValueError):
            scout.assess_historical_regime(one_bar_df, one_bar_df.index[0])

        # 5. Short valid history (2..19 bars) preserves warm-up Neutral fallback
        short_df = _make_bars(n=5, start="2025-01-01 00:00:00")
        brief = scout.assess_historical_regime(short_df, short_df.index[-1])
        self.assertEqual(brief.market_regime, "Neutral")
        self.assertEqual(brief.geopolitical_risk_score, 0.25)


class TestCommitteeAndRiskSizing(unittest.TestCase):
    def test_llm_debate_two_rounds_and_properties(self):
        mock_client = MagicMock()
        mock_client.invoke.side_effect = [
            MagicMock(content=json.dumps({"arguments": ["R1 Bull: 82% Kronos consensus"]})),
            MagicMock(content=json.dumps({"arguments": ["R1 Bear: Resistance near 1.0950"]})),
            MagicMock(content=json.dumps({"arguments": ["R2 Bull: Rebuts resistance with +0.45% expected return"]})),
            MagicMock(content=json.dumps({"arguments": ["R2 Bear: Session open liquidity sweep risk"]})),
            MagicMock(
                content=json.dumps(
                    {
                        "decision": "BUY",
                        "confidence_score": 0.84,
                        "entry_price": 1.08500,
                        "stop_loss": 1.07850,
                        "take_profit_1": 1.09800,
                        "take_profit_2": 1.10450,
                        "take_profit_3": 1.11100,
                        "bull_arguments": ["82% consensus", "Risk-On alignment"],
                        "bear_arguments": ["Stop hunt risk"],
                        "why_this_could_fail": "Surprise hawkish central bank speech",
                        "committee_verdict_summary": "Approved BUY with 1:2.0 R:R",
                    }
                )
            ),
        ]

        committee = TradingCommittee(config=LLMConfig(provider="none"))
        committee.client = mock_client

        forecast = _make_legacy_forecast()
        brief = MacroBrief(
            timestamp="2026-11-02T00:00:00+00:00",
            headline_summary=["- Macro: Fed signals stability"],
            geopolitical_risk_score=0.35,
            market_regime="Risk-On",
            flagged_tickers=["EURUSD"],
        )

        proposal = committee.evaluate_candidate("EURUSD", brief, forecast, force_deterministic=False)
        self.assertEqual(mock_client.invoke.call_count, 5)
        self.assertEqual(proposal.decision, "BUY")
        self.assertEqual(proposal.action, "BUY")
        self.assertEqual(proposal.veto_reason, "")
        self.assertEqual(proposal.bull_thesis, proposal.bull_arguments)
        self.assertEqual(proposal.bear_thesis, proposal.bear_arguments)
        self.assertEqual(proposal.final_verdict, proposal.committee_verdict_summary)

    def test_committee_veto_parity_llm_and_deterministic(self):
        scenarios = [
            (
                "Risk-Off blocks long NVDA",
                "NVDA",
                MacroBrief("2026-11-02T00:00:00Z", ["- War escalation"], 0.72, "Risk-Off", ["NVDA"]),
                _make_legacy_forecast(
                    ticker="NVDA",
                    last_close=140.0,
                    p10_price=136.0,
                    p50_price=144.0,
                    p90_price=149.0,
                    suggested_entry=140.0,
                    suggested_stop_loss=137.0,
                    suggested_tp1=146.0,
                    suggested_tp2=149.0,
                    suggested_tp3=152.0,
                ),
            ),
            (
                "Inflation Shock blocks long QQQ",
                "QQQ",
                MacroBrief("2026-11-02T00:00:00Z", ["- CPI spikes"], 0.55, "Inflation Shock", ["QQQ"]),
                _make_legacy_forecast(
                    ticker="QQQ",
                    last_close=500.0,
                    p10_price=490.0,
                    p50_price=510.0,
                    p90_price=520.0,
                    suggested_entry=500.0,
                    suggested_stop_loss=492.0,
                    suggested_tp1=516.0,
                    suggested_tp2=524.0,
                    suggested_tp3=532.0,
                ),
            ),
            (
                "Low path SNR vetoed",
                "XAUUSD",
                MacroBrief("2026-11-02T00:00:00Z", ["- Steady"], 0.30, "Risk-On", ["XAUUSD"]),
                _make_legacy_forecast(
                    ticker="XAUUSD",
                    last_close=2600.0,
                    p10_price=2560.0,
                    p50_price=2602.0,
                    p90_price=2650.0,
                    suggested_entry=2600.0,
                    suggested_stop_loss=2570.0,
                    suggested_tp1=2660.0,
                    suggested_tp2=2690.0,
                    suggested_tp3=2720.0,
                    path_snr=0.04,
                ),
            ),
            (
                "Negative net expected return vetoed",
                "XAUUSD",
                MacroBrief("2026-11-02T00:00:00Z", ["- Steady"], 0.30, "Risk-On", ["XAUUSD"]),
                _make_legacy_forecast(
                    ticker="XAUUSD",
                    last_close=2600.0,
                    p10_price=2570.0,
                    p50_price=2620.0,
                    p90_price=2650.0,
                    suggested_entry=2600.0,
                    suggested_stop_loss=2570.0,
                    suggested_tp1=2660.0,
                    suggested_tp2=2690.0,
                    suggested_tp3=2720.0,
                    path_snr=0.40,
                    net_expected_return_pct=-0.02,
                    estimated_cost_pct=0.06,
                ),
            ),
            (
                "Sub-ATR stop floor vetoed",
                "XAUUSD",
                MacroBrief("2026-11-02T00:00:00Z", ["- Steady"], 0.30, "Risk-On", ["XAUUSD"]),
                _make_legacy_forecast(
                    ticker="XAUUSD",
                    last_close=2600.0,
                    p10_price=2595.0,
                    p50_price=2625.0,
                    p90_price=2650.0,
                    suggested_entry=2600.0,
                    suggested_stop_loss=2595.0,  # $5 stop < $20 ATR
                    suggested_tp1=2615.0,
                    suggested_tp2=2625.0,
                    suggested_tp3=2635.0,
                    atr_14=20.0,
                    path_snr=0.45,
                    net_expected_return_pct=0.35,
                ),
            ),
            (
                "Bad R:R vetoed",
                "EURUSD",
                MacroBrief("2026-11-02T00:00:00Z", ["- Steady"], 0.30, "Risk-On", ["EURUSD"]),
                _make_legacy_forecast(suggested_tp1=1.08800),  # R:R < 2.0
            ),
        ]

        committee = TradingCommittee(config=LLMConfig(provider="none"))

        for label, ticker, brief, forecast in scenarios:
            det_prop = committee.evaluate_candidate(ticker, brief, forecast, force_deterministic=True)
            self.assertEqual(det_prop.decision, "HOLD", f"Deterministic failed to veto: {label}")
            self.assertTrue(len(det_prop.veto_reason) > 0, f"Empty veto_reason: {label}")

            # Mock an aggressive LLM trying to force BUY anyway -> quantitative gate must still veto
            mock_client = MagicMock()
            mock_client.invoke.side_effect = [
                MagicMock(content=json.dumps({"arguments": ["Bull point"]})),
                MagicMock(content=json.dumps({"arguments": ["Bear point"]})),
                MagicMock(content=json.dumps({"arguments": ["Bull rebuttal"]})),
                MagicMock(content=json.dumps({"arguments": ["Bear rebuttal"]})),
                MagicMock(
                    content=json.dumps(
                        {
                            "decision": "BUY",
                            "confidence_score": 0.85,
                            "entry_price": forecast.suggested_entry,
                            "stop_loss": forecast.suggested_stop_loss,
                            "take_profit_1": forecast.suggested_tp1,
                            "take_profit_2": forecast.suggested_tp2,
                            "take_profit_3": forecast.suggested_tp3,
                        }
                    )
                ),
            ]
            committee.client = mock_client
            llm_prop = committee.evaluate_candidate(ticker, brief, forecast, force_deterministic=False)
            committee.client = None
            self.assertEqual(llm_prop.decision, "HOLD", f"LLM failed to veto: {label}")
            self.assertTrue(len(llm_prop.veto_reason) > 0)

    def test_llm_hold_with_null_prices_preserved_without_deterministic_override(self):
        mock_client = MagicMock()
        mock_client.invoke.side_effect = [
            MagicMock(content=json.dumps({"arguments": ["R1 Bull"]})),
            MagicMock(content=json.dumps({"arguments": ["R1 Bear"]})),
            MagicMock(content=json.dumps({"arguments": ["R2 Bull"]})),
            MagicMock(content=json.dumps({"arguments": ["R2 Bear"]})),
            MagicMock(
                content=json.dumps(
                    {
                        "decision": "HOLD",
                        "confidence_score": None,
                        "entry_price": None,
                        "stop_loss": None,
                        "take_profit_1": None,
                        "take_profit_2": None,
                        "take_profit_3": None,
                        "why_this_could_fail": "Pre-CPI event risk warrants standing aside",
                        "committee_verdict_summary": "Abstain ahead of macro print",
                    }
                )
            ),
        ]
        committee = TradingCommittee(config=LLMConfig(provider="none"))
        committee.client = mock_client

        # Valid BEARISH forecast that deterministic mode would normally approve as SELL
        bear_forecast = _make_legacy_forecast(
            ticker="XAUUSD",
            last_close=2600.0,
            consensus_direction="BEARISH",
            consensus_score=0.85,
            bullish_paths=15,
            bearish_paths=85,
            expected_return_pct=-0.50,
            median_return_pct=-0.45,
            p10_price=2570.0,
            p50_price=2588.0,
            p90_price=2610.0,
            suggested_entry=2600.0,
            suggested_stop_loss=2620.0,
            suggested_tp1=2560.0,
            suggested_tp2=2540.0,
            suggested_tp3=2520.0,
            atr_14=15.0,
            path_snr=0.30,
            net_expected_return_pct=0.40,
        )
        brief = MacroBrief("2026-11-02T00:00:00Z", ["- Steady"], 0.30, "Risk-On", ["XAUUSD"])
        prop = committee.evaluate_candidate("XAUUSD", brief, bear_forecast, force_deterministic=False)
        self.assertEqual(prop.decision, "HOLD")
        self.assertIn("Pre-CPI", prop.veto_reason)
        self.assertTrue(np.isfinite(prop.entry_price))

    def test_risk_off_trend_z_vetoes_equity_buy_even_with_low_georisk(self):
        committee = TradingCommittee(config=LLMConfig(provider="none"))
        brief = MacroBrief(
            timestamp="2026-11-02T00:00:00Z",
            headline_summary=["- Equity selloff"],
            geopolitical_risk_score=0.40,
            market_regime="Risk-Off",
            flagged_tickers=["SPY"],
            regime_features={"trend_zscore": -0.85, "realized_vol_percentile": 0.70, "vol_expansion_ratio": 1.3},
        )
        spy_forecast = _make_legacy_forecast(
            ticker="SPY",
            last_close=500.0,
            p10_price=492.0,
            p50_price=508.0,
            p90_price=515.0,
            suggested_entry=500.0,
            suggested_stop_loss=494.0,
            suggested_tp1=512.0,
            suggested_tp2=518.0,
            suggested_tp3=524.0,
            atr_14=5.0,
            path_snr=0.35,
            net_expected_return_pct=0.30,
        )
        prop = committee.evaluate_candidate("SPY", brief, spy_forecast, force_deterministic=True)
        self.assertEqual(prop.decision, "HOLD")
        self.assertIn("trend_z", prop.veto_reason)

    def test_committee_vetoes_non_finite_forecast_telemetry(self):
        committee = TradingCommittee(config=LLMConfig(provider="none"))
        brief = MacroBrief("2026-11-02T00:00:00Z", ["- Steady"], 0.30, "Risk-On", ["XAUUSD"])
        base_kwargs = dict(
            ticker="XAUUSD",
            last_close=2600.0,
            p10_price=2570.0,
            p50_price=2620.0,
            p90_price=2650.0,
            suggested_entry=2600.0,
            suggested_stop_loss=2570.0,
            suggested_tp1=2660.0,
            suggested_tp2=2690.0,
            suggested_tp3=2720.0,
            atr_14=15.0,
            path_snr=0.40,
            net_expected_return_pct=0.35,
            passes_filter=True,
        )

        # Sanity check: valid baseline passes as BUY
        valid_prop = committee.evaluate_candidate(
            "XAUUSD", brief, _make_legacy_forecast(**base_kwargs), force_deterministic=True
        )
        self.assertEqual(valid_prop.decision, "BUY")

        bad_cases = [
            ("consensus_score=nan", {"consensus_score": float("nan")}),
            ("consensus_score=inf", {"consensus_score": float("inf")}),
            ("path_snr=nan,p50=nan", {"path_snr": float("nan"), "p50_price": float("nan")}),
            ("path_snr=inf", {"path_snr": float("inf")}),
            ("p50_price=nan", {"p50_price": float("nan")}),
            ("net_expected_return_pct=nan", {"net_expected_return_pct": float("nan")}),
            ("net_expected_return_pct=-inf", {"net_expected_return_pct": float("-inf")}),
            ("expected_return_pct=nan", {"expected_return_pct": float("nan")}),
            ("estimated_cost_pct=nan", {"estimated_cost_pct": float("nan")}),
            ("atr_14=nan", {"atr_14": float("nan")}),
            ("atr_14=inf", {"atr_14": float("inf")}),
        ]

        for label, overrides in bad_cases:
            fc = _make_legacy_forecast(**{**base_kwargs, **overrides})
            det_prop = committee.evaluate_candidate("XAUUSD", brief, fc, force_deterministic=True)
            self.assertEqual(det_prop.decision, "HOLD", f"Deterministic failed to veto {label}")
            self.assertTrue(len(det_prop.veto_reason) > 0, f"Empty veto_reason for {label}")
            self.assertTrue(np.isfinite(det_prop.confidence_score), f"Non-finite confidence_score for {label}")

            # Verify mocked LLM synthesis cannot bypass non-finite telemetry gates either
            mock_client = MagicMock()
            mock_client.invoke.side_effect = [
                MagicMock(content=json.dumps({"arguments": ["Bull"]})),
                MagicMock(content=json.dumps({"arguments": ["Bear"]})),
                MagicMock(content=json.dumps({"arguments": ["Bull R2"]})),
                MagicMock(content=json.dumps({"arguments": ["Bear R2"]})),
                MagicMock(
                    content=json.dumps(
                        {
                            "decision": "BUY",
                            "confidence_score": 0.90,
                            "entry_price": 2600.0,
                            "stop_loss": 2570.0,
                            "take_profit_1": 2660.0,
                        }
                    )
                ),
            ]
            committee.client = mock_client
            llm_prop = committee.evaluate_candidate("XAUUSD", brief, fc, force_deterministic=False)
            committee.client = None
            self.assertEqual(llm_prop.decision, "HOLD", f"LLM failed to veto {label}")
            self.assertTrue(len(llm_prop.veto_reason) > 0, f"Empty LLM veto_reason for {label}")

    def test_risk_sizing_guards_leverage_and_tempdir_isolation(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            tmp_path = Path(tmpdir)
            risk_mgr = RiskAndOrderManager(
                risk_config=RiskConfig(
                    portfolio_equity=100000.0,
                    max_risk_pct=0.01,
                    min_reward_to_risk=2.0,
                    max_leverage_per_trade=2.0,
                    max_portfolio_leverage=4.0,
                    max_concurrent_positions=4,
                    max_correlated_usd_risk_pct=0.02,
                    drawdown_circuit_breaker_pct=0.10,
                ),
                alpaca_config=AlpacaConfig(api_key=None, secret_key=None),
                data_dir=tmp_path,
                use_alpaca_client=False,
            )

            # 1. Valid >= 0.5% stop -> exact 1% risk ($1,000)
            brief = MacroBrief("2026-11-02T00:00:00Z", ["- Steady"], 0.30, "Risk-On", ["EURUSD"])
            committee = TradingCommittee(config=LLMConfig(provider="none"))
            prop_full = committee.evaluate_candidate("EURUSD", brief, _make_legacy_forecast(), force_deterministic=True)
            self.assertEqual(prop_full.decision, "BUY")

            order_full = risk_mgr.size_trade(prop_full)
            self.assertIsNotNone(order_full)
            self.assertAlmostEqual(order_full.dollar_risk, 1000.0, delta=1.0)

            # 2. Tight 0.32% stop -> notional capped at 2.0x equity ($200,000), dollar_risk reduced proportionally
            tight_prop = TradeProposal(
                ticker="EURUSD",
                decision="BUY",
                confidence_score=0.82,
                entry_price=1.08500,
                stop_loss=1.08150,
                take_profit_1=1.09200,
                take_profit_2=1.09550,
                take_profit_3=1.09900,
                reward_to_risk=2.0,
                bull_arguments=["Consensus"],
                bear_arguments=["Tight stop"],
                why_this_could_fail="Whipsaw",
                committee_verdict_summary="Approved",
            )
            order_capped = risk_mgr.size_trade(tight_prop)
            self.assertIsNotNone(order_capped)
            self.assertLessEqual(order_capped.quantity * order_capped.entry_price, 200000.0 + 1e-2)
            self.assertLess(order_capped.dollar_risk, 700.0)

            # 3. HOLD -> None, R:R < 2.0 -> None, bad geometry -> None
            self.assertIsNone(risk_mgr.size_trade(TradeProposal("EURUSD", "HOLD", 0.8, 1.085, 1.08, 1.095, 1.1, 1.105, 2.0, [], [], "x", "hold")))
            self.assertIsNone(risk_mgr.size_trade(TradeProposal("EURUSD", "BUY", 0.8, 1.085, 1.08, 1.090, 1.1, 1.105, 1.0, [], [], "x", "low rr")))
            self.assertIsNone(risk_mgr.size_trade(TradeProposal("EURUSD", "BUY", 0.8, 1.085, 1.090, 1.095, 1.1, 1.105, 2.0, [], [], "x", "bad sl")))

            # 4. Drawdown circuit breaker -> None
            self.assertIsNone(risk_mgr.size_trade(prop_full, current_drawdown_pct=0.10))
            self.assertIsNone(risk_mgr.size_trade(prop_full, current_drawdown_pct=12.0))

            # 5. Max concurrent positions & duplicate ticker -> None
            four_positions = [
                {"ticker": "SPY", "action": "BUY", "notional": 20000.0, "dollar_risk": 500.0},
                {"ticker": "QQQ", "action": "BUY", "notional": 20000.0, "dollar_risk": 500.0},
                {"ticker": "NVDA", "action": "BUY", "notional": 20000.0, "dollar_risk": 500.0},
                {"ticker": "XAUUSD", "action": "SELL", "notional": 20000.0, "dollar_risk": 500.0},
            ]
            self.assertIsNone(risk_mgr.size_trade(prop_full, open_positions=four_positions))
            self.assertIsNone(risk_mgr.size_trade(prop_full, open_positions=[{"ticker": "EURUSD", "action": "BUY", "notional": 50000.0}]))

            # 6. Correlated USD exposure guard -> blocks 3rd short-USD trade
            two_short_usd = [
                {"ticker": "GBPUSD", "action": "BUY", "notional": 50000.0, "dollar_risk": 1000.0},
                {"ticker": "XAUUSD", "action": "BUY", "notional": 50000.0, "dollar_risk": 1000.0},
            ]
            self.assertIsNone(risk_mgr.size_trade(prop_full, open_positions=two_short_usd))

            # 7. File output isolated in TemporaryDirectory
            brief_txt = risk_mgr.generate_morning_brief(brief, [order_full])
            self.assertIn("07:30 QUANTITATIVE DESK MORNING BRIEF", brief_txt)
            staged = risk_mgr.stage_bracket_orders([order_full], dry_run=True, proxy_prices={"EURUSD": 102.0})
            self.assertEqual(staged[0].status, "SIMULATED")
            self.assertTrue((tmp_path / "staged_bracket_orders.json").exists())
            brief_files = list(tmp_path.glob("morning_brief_*.txt"))
            self.assertEqual(len(brief_files), 1)

    def test_broker_symbol_duplicate_check_and_fxy_usd_direction(self):
        risk_mgr = RiskAndOrderManager(
            risk_config=RiskConfig(portfolio_equity=100000.0),
            alpaca_config=AlpacaConfig(api_key=None, secret_key=None),
            use_alpaca_client=False,
        )
        self.assertEqual(risk_mgr._usd_direction("FXY", "BUY"), -1)
        self.assertEqual(risk_mgr._usd_direction("FXY", "long"), -1)
        self.assertEqual(risk_mgr._usd_direction("FXY", "SELL"), 1)
        self.assertEqual(risk_mgr._usd_direction("USDJPY", "BUY"), 1)

        xau_prop = TradeProposal(
            ticker="XAUUSD",
            decision="BUY",
            confidence_score=0.85,
            entry_price=2600.0,
            stop_loss=2574.0,
            take_profit_1=2652.0,
            take_profit_2=2678.0,
            take_profit_3=2704.0,
            reward_to_risk=2.0,
            bull_arguments=["Consensus"],
            bear_arguments=["Risk"],
            why_this_could_fail="USD rally",
            committee_verdict_summary="Approved",
        )
        blocked = risk_mgr.size_trade(
            xau_prop,
            open_positions=[{"symbol": "GLD", "side": "long", "notional": 50000.0, "dollar_risk": 1000.0}],
        )
        self.assertIsNone(blocked)


class TestAlpacaBracketStaging(unittest.TestCase):
    def test_xauusd_maps_to_gld_bracket_limit_day_and_validates_with_alpaca_py(self):
        from alpaca.trading.requests import LimitOrderRequest
        from alpaca.trading.enums import OrderClass

        order = SizedTradeOrder(
            ticker="XAUUSD",
            action="BUY",
            order_type="BRACKET",
            quantity=10.0,
            entry_price=2600.0,
            stop_loss=2574.0,
            take_profit_1=2652.0,
            take_profit_2=2678.0,
            take_profit_3=2704.0,
            dollar_risk=1000.0,
            reward_to_risk=2.0,
            why_this_could_fail="USD spike",
            staged_at=datetime.now(timezone.utc).isoformat(),
            status="STAGED",
        )

        res = stage_alpaca_bracket_order(order, dry_run=True, proxy_price=245.0, current_price=2602.0)
        self.assertEqual(res["status"], "SIMULATED")
        payload = res["payload"]
        self.assertEqual(payload["symbol"], "GLD")
        self.assertEqual(payload["order_class"], "bracket")
        self.assertEqual(payload["type"], "limit")
        self.assertEqual(payload["time_in_force"], "gtc")
        self.assertIsInstance(res["request"], LimitOrderRequest)
        self.assertEqual(res["request"].order_class, OrderClass.BRACKET)
        self.assertGreaterEqual(int(payload["qty"]), 1)
        self.assertGreater(payload["take_profit"]["limit_price"], payload["limit_price"])
        self.assertGreater(payload["limit_price"], payload["stop_loss"]["stop_price"])

    def test_staleness_crypto_and_mocked_submit_order(self):
        from alpaca.trading.requests import LimitOrderRequest
        from alpaca.trading.enums import OrderClass

        now = datetime.now(timezone.utc)
        fresh_order = SizedTradeOrder(
            ticker="SPY",
            action="BUY",
            order_type="BRACKET",
            quantity=20.0,
            entry_price=500.0,
            stop_loss=495.0,
            take_profit_1=510.0,
            take_profit_2=515.0,
            take_profit_3=520.0,
            dollar_risk=100.0,
            reward_to_risk=2.0,
            why_this_could_fail="Macro shock",
            staged_at=now.isoformat(),
            status="STAGED",
        )

        # Drift > max_entry_drift_pct (1.5%) -> SKIPPED_STALE
        drift_res = stage_alpaca_bracket_order(fresh_order, dry_run=True, current_price=512.0, now_utc=now)
        self.assertEqual(drift_res["status"], "SKIPPED_STALE")

        # Stop already breached -> SKIPPED_STALE
        breach_res = stage_alpaca_bracket_order(fresh_order, dry_run=True, current_price=494.0, now_utc=now)
        self.assertEqual(breach_res["status"], "SKIPPED_STALE")

        # Expired signal age -> SKIPPED_STALE
        expired_order = SizedTradeOrder(**{**fresh_order.__dict__, "staged_at": (now - timedelta(hours=24)).isoformat()})
        age_res = stage_alpaca_bracket_order(expired_order, dry_run=True, current_price=500.5, now_utc=now)
        self.assertEqual(age_res["status"], "SKIPPED_STALE")

        # Crypto bracket unsupported
        btc_order = SizedTradeOrder(**{**fresh_order.__dict__, "ticker": "BTCUSD", "staged_at": now.isoformat()})
        btc_res = stage_alpaca_bracket_order(btc_order, dry_run=True)
        self.assertEqual(btc_res["status"], "UNSUPPORTED")

        # Mocked Alpaca client receives LimitOrderRequest with OrderClass.BRACKET
        mgr = RiskAndOrderManager(alpaca_config=AlpacaConfig(api_key=None, secret_key=None), use_alpaca_client=False)
        mgr.alpaca_client = MagicMock()
        mgr.alpaca_client.submit_order.return_value = MagicMock(id="alpaca-ord-123")
        submit_res = mgr.stage_alpaca_bracket_order(fresh_order, dry_run=False, current_price=500.5, now_utc=now)
        self.assertEqual(submit_res["status"], "SUBMITTED")
        self.assertEqual(submit_res["broker_order_id"], "alpaca-ord-123")
        submitted_req = mgr.alpaca_client.submit_order.call_args.kwargs["order_data"]
        self.assertIsInstance(submitted_req, LimitOrderRequest)
        self.assertEqual(submitted_req.order_class, OrderClass.BRACKET)

    def test_usdjpy_to_fxy_inverse_bracket_mapping_and_proxy_price_guards(self):
        from alpaca.trading.requests import LimitOrderRequest
        from alpaca.trading.enums import OrderClass

        now = datetime.now(timezone.utc)

        # 1. BUY USDJPY -> SELL FXY with reciprocal TP/SL (tp < limit < sl)
        jpy_buy = SizedTradeOrder(
            ticker="USDJPY",
            action="BUY",
            order_type="BRACKET",
            quantity=666.0,
            entry_price=150.00,
            stop_loss=149.00,
            take_profit_1=152.00,
            take_profit_2=153.00,
            take_profit_3=154.00,
            dollar_risk=1000.0,
            reward_to_risk=2.0,
            why_this_could_fail="BoJ intervention",
            staged_at=now.isoformat(),
            status="STAGED",
        )
        res_buy = stage_alpaca_bracket_order(jpy_buy, dry_run=True, proxy_price=61.0, current_price=150.10, now_utc=now)
        self.assertEqual(res_buy["status"], "SIMULATED")
        p_buy = res_buy["payload"]
        self.assertEqual(p_buy["symbol"], "FXY")
        self.assertEqual(p_buy["side"], "sell")
        self.assertIsInstance(res_buy["request"], LimitOrderRequest)
        self.assertEqual(res_buy["request"].order_class, OrderClass.BRACKET)
        self.assertLess(p_buy["take_profit"]["limit_price"], p_buy["limit_price"])
        self.assertGreater(p_buy["stop_loss"]["stop_price"], p_buy["limit_price"])

        # 2. SELL USDJPY -> BUY FXY with reciprocal TP/SL (sl < limit < tp)
        jpy_sell = SizedTradeOrder(
            ticker="USDJPY",
            action="SELL",
            order_type="BRACKET",
            quantity=666.0,
            entry_price=150.00,
            stop_loss=151.00,
            take_profit_1=148.00,
            take_profit_2=147.00,
            take_profit_3=146.00,
            dollar_risk=1000.0,
            reward_to_risk=2.0,
            why_this_could_fail="Yields surge",
            staged_at=now.isoformat(),
            status="STAGED",
        )
        res_sell = stage_alpaca_bracket_order(jpy_sell, dry_run=True, proxy_price=61.0, current_price=149.90, now_utc=now)
        self.assertEqual(res_sell["status"], "SIMULATED")
        p_sell = res_sell["payload"]
        self.assertEqual(p_sell["symbol"], "FXY")
        self.assertEqual(p_sell["side"], "buy")
        self.assertLess(p_sell["stop_loss"]["stop_price"], p_sell["limit_price"])
        self.assertGreater(p_sell["take_profit"]["limit_price"], p_sell["limit_price"])

        # 3. Mapped broker symbol without proxy_price -> REJECTED (prevents unscaled spot limit price)
        xau_order = SizedTradeOrder(
            ticker="XAUUSD",
            action="BUY",
            order_type="BRACKET",
            quantity=38.0,
            entry_price=2600.0,
            stop_loss=2574.0,
            take_profit_1=2652.0,
            take_profit_2=2678.0,
            take_profit_3=2704.0,
            dollar_risk=1000.0,
            reward_to_risk=2.0,
            why_this_could_fail="USD spike",
            staged_at=now.isoformat(),
            status="STAGED",
        )
        rej_res = stage_alpaca_bracket_order(xau_order, dry_run=True, proxy_price=None, now_utc=now)
        self.assertEqual(rej_res["status"], "REJECTED")
        self.assertIn("proxy_price", rej_res["reason"])

        # 4. stage_bracket_orders forwards proxy_prices per ticker cleanly
        with tempfile.TemporaryDirectory() as tmpdir:
            mgr = RiskAndOrderManager(alpaca_config=AlpacaConfig(api_key=None, secret_key=None), data_dir=Path(tmpdir), use_alpaca_client=False)
            staged_list = mgr.stage_bracket_orders([xau_order], dry_run=True, proxy_prices={"XAUUSD": 245.0})
            self.assertEqual(staged_list[0].status, "SIMULATED")
            with open(Path(tmpdir) / "staged_bracket_orders.json", "r", encoding="utf-8") as f:
                saved = json.load(f)
            self.assertEqual(saved[0]["broker_symbol"], "GLD")

        # 5. Equity tick precision: >= $1.00 uses 2 decimals (Reg NMS) with explicit broker_symbol_map entry
        soun_cfg = AlpacaConfig(
            api_key=None,
            secret_key=None,
            broker_symbol_map={**AlpacaConfig().broker_symbol_map, "SOUN": "SOUN"},
        )
        low_eq = SizedTradeOrder(
            ticker="SOUN",
            action="BUY",
            order_type="BRACKET",
            quantity=200.0,
            entry_price=5.254,
            stop_loss=4.956,
            take_profit_1=5.854,
            take_profit_2=6.154,
            take_profit_3=6.454,
            dollar_risk=60.0,
            reward_to_risk=2.0,
            why_this_could_fail="Dilution",
            staged_at=now.isoformat(),
            status="STAGED",
        )
        eq_res = stage_alpaca_bracket_order(low_eq, dry_run=True, now_utc=now, alpaca_config=soun_cfg)
        self.assertEqual(eq_res["status"], "SIMULATED")
        self.assertEqual(eq_res["payload"]["limit_price"], 5.25)
        self.assertEqual(eq_res["payload"]["stop_loss"]["stop_price"], 4.96)
        self.assertEqual(eq_res["payload"]["take_profit"]["limit_price"], 5.85)

    def test_nan_inf_guards_in_size_trade_and_bracket_staging(self):
        now = datetime.now(timezone.utc)
        risk_mgr = RiskAndOrderManager(
            risk_config=RiskConfig(portfolio_equity=100000.0),
            alpaca_config=AlpacaConfig(api_key=None, secret_key=None),
            use_alpaca_client=False,
        )

        valid_prop = TradeProposal(
            ticker="EURUSD",
            decision="BUY",
            confidence_score=0.85,
            entry_price=1.08500,
            stop_loss=1.07850,
            take_profit_1=1.09800,
            take_profit_2=1.10450,
            take_profit_3=1.11100,
            reward_to_risk=2.0,
            bull_arguments=["Consensus"],
            bear_arguments=["Risk"],
            why_this_could_fail="Macro shock",
            committee_verdict_summary="Approved",
        )

        # size_trade: NaN/inf equity, NaN proposal prices, NaN open_positions fields -> None without ValueError
        self.assertIsNone(risk_mgr.size_trade(valid_prop, equity=float("nan")))
        self.assertIsNone(risk_mgr.size_trade(valid_prop, equity=float("inf")))
        self.assertIsNone(risk_mgr.size_trade(valid_prop, current_drawdown_pct=float("nan")))
        nan_entry_prop = TradeProposal(**{**valid_prop.__dict__, "entry_price": float("nan")})
        self.assertIsNone(risk_mgr.size_trade(nan_entry_prop))
        self.assertIsNone(
            risk_mgr.size_trade(
                valid_prop,
                open_positions=[{"ticker": "SPY", "action": "BUY", "notional": float("nan"), "dollar_risk": 500.0}],
            )
        )
        self.assertIsNone(
            risk_mgr.size_trade(
                valid_prop,
                open_positions=[{"ticker": "SPY", "action": "BUY", "qty": float("nan"), "entry_price": 500.0}],
            )
        )
        self.assertIsNone(
            risk_mgr.size_trade(
                valid_prop,
                open_positions=[{"ticker": "GBPUSD", "action": "BUY", "notional": 50000.0, "dollar_risk": float("nan")}],
            )
        )

        # stage_alpaca_bracket_order: NaN/inf/bad proxy_price on mapped XAUUSD -> REJECTED, payload=None
        xau_order = SizedTradeOrder(
            ticker="XAUUSD",
            action="BUY",
            order_type="BRACKET",
            quantity=50.0,
            entry_price=2650.0,
            stop_loss=2630.0,
            take_profit_1=2690.0,
            take_profit_2=2710.0,
            take_profit_3=2730.0,
            dollar_risk=1000.0,
            reward_to_risk=2.0,
            why_this_could_fail="USD spike",
            staged_at=now.isoformat(),
            status="STAGED",
        )
        for bad_proxy in (float("nan"), float("inf"), float("-inf"), "bad", -10.0):
            res_p = stage_alpaca_bracket_order(xau_order, dry_run=True, proxy_price=bad_proxy, now_utc=now, use_alpaca_client=False)
            self.assertEqual(res_p["status"], "REJECTED", f"Failed to reject proxy_price={bad_proxy!r}")
            self.assertIsNone(res_p["payload"])

        # stage_alpaca_bracket_order: NaN/inf/bad current_price on SPY -> SKIPPED_STALE, payload=None
        spy_order = SizedTradeOrder(
            ticker="SPY",
            action="BUY",
            order_type="BRACKET",
            quantity=200.0,
            entry_price=500.0,
            stop_loss=495.0,
            take_profit_1=510.0,
            take_profit_2=515.0,
            take_profit_3=520.0,
            dollar_risk=1000.0,
            reward_to_risk=2.0,
            why_this_could_fail="Selloff",
            staged_at=now.isoformat(),
            status="STAGED",
        )
        for bad_cp in (float("nan"), float("inf"), float("-inf"), "bad", 0.0):
            res_c = stage_alpaca_bracket_order(spy_order, dry_run=True, current_price=bad_cp, now_utc=now, use_alpaca_client=False)
            self.assertEqual(res_c["status"], "SKIPPED_STALE", f"Failed to skip current_price={bad_cp!r}")
            self.assertIsNone(res_c["payload"])

        # stage_alpaca_bracket_order: non-finite order levels / dollar_risk -> REJECTED, payload=None
        bad_risk_order = SizedTradeOrder(**{**spy_order.__dict__, "dollar_risk": float("nan")})
        res_dr = stage_alpaca_bracket_order(bad_risk_order, dry_run=True, now_utc=now, use_alpaca_client=False)
        self.assertEqual(res_dr["status"], "REJECTED")
        self.assertIsNone(res_dr["payload"])

        bad_tp_order = SizedTradeOrder(**{**spy_order.__dict__, "take_profit_1": float("inf")})
        res_tp = stage_alpaca_bracket_order(bad_tp_order, dry_run=True, now_utc=now, use_alpaca_client=False)
        self.assertEqual(res_tp["status"], "REJECTED")
        self.assertIsNone(res_tp["payload"])

    def test_rejects_unmapped_invalid_symbols_and_hold_action(self):
        now = datetime.now(timezone.utc)
        mgr = RiskAndOrderManager(
            alpaca_config=AlpacaConfig(api_key=None, secret_key=None),
            use_alpaca_client=False,
        )
        mgr.alpaca_client = MagicMock()

        # 1. Strict broker_symbol_map enforcement rejects unknown, malformed, and unmapped symbols
        for bad_sym in ("UNKNOWN_XYZ", "", "   ", "BAD SYMBOL!", "12345", "AUDUSD"):
            bad_order = SizedTradeOrder(
                ticker=bad_sym,
                action="BUY",
                order_type="BRACKET",
                quantity=10.0,
                entry_price=100.0,
                stop_loss=95.0,
                take_profit_1=110.0,
                take_profit_2=115.0,
                take_profit_3=120.0,
                dollar_risk=50.0,
                reward_to_risk=2.0,
                why_this_could_fail="Unknown",
                staged_at=now.isoformat(),
                status="STAGED",
            )
            res = mgr.stage_alpaca_bracket_order(bad_order, dry_run=False, current_price=100.0, now_utc=now)
            self.assertEqual(res["status"], "REJECTED", f"Failed to reject symbol {bad_sym!r}")
            self.assertIsNone(res["broker_symbol"])
            self.assertIsNone(res["payload"])
            self.assertEqual(bad_order.status, "REJECTED")
            self.assertEqual(mgr.alpaca_client.submit_order.call_count, 0)

        # 2. action="HOLD" on inverse-mapped USDJPY must be REJECTED before proxy branch (never BUY FXY)
        hold_jpy = SizedTradeOrder(
            ticker="USDJPY",
            action="HOLD",
            order_type="BRACKET",
            quantity=666.0,
            entry_price=150.00,
            stop_loss=151.00,
            take_profit_1=148.00,
            take_profit_2=147.00,
            take_profit_3=146.00,
            dollar_risk=1000.0,
            reward_to_risk=2.0,
            why_this_could_fail="Vetoed",
            staged_at=now.isoformat(),
            status="STAGED",
        )
        res_hold_dry = mgr.stage_alpaca_bracket_order(hold_jpy, dry_run=True, proxy_price=61.0, now_utc=now)
        self.assertEqual(res_hold_dry["status"], "REJECTED")
        self.assertIsNone(res_hold_dry["broker_symbol"])
        self.assertIsNone(res_hold_dry["payload"])
        self.assertEqual(hold_jpy.status, "REJECTED")

        res_hold_live = mgr.stage_alpaca_bracket_order(hold_jpy, dry_run=False, proxy_price=61.0, now_utc=now)
        self.assertEqual(res_hold_live["status"], "REJECTED")
        self.assertIsNone(res_hold_live["payload"])
        self.assertEqual(mgr.alpaca_client.submit_order.call_count, 0)

        # 3. Arbitrary invalid action on mapped equity must also be REJECTED
        bad_act_spy = SizedTradeOrder(
            ticker="SPY",
            action="INVALID",
            order_type="BRACKET",
            quantity=10.0,
            entry_price=500.0,
            stop_loss=495.0,
            take_profit_1=510.0,
            take_profit_2=515.0,
            take_profit_3=520.0,
            dollar_risk=50.0,
            reward_to_risk=2.0,
            why_this_could_fail="Bad action",
            staged_at=now.isoformat(),
            status="STAGED",
        )
        res_bad_act = mgr.stage_alpaca_bracket_order(bad_act_spy, dry_run=False, now_utc=now)
        self.assertEqual(res_bad_act["status"], "REJECTED")
        self.assertIsNone(res_bad_act["payload"])
        self.assertEqual(mgr.alpaca_client.submit_order.call_count, 0)


if __name__ == "__main__":
    unittest.main()
