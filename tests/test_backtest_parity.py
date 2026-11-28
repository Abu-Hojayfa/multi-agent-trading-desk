"""
Deterministic, Zero-Network Unit & Parity Tests for Milestone M3:
- Unified DukascopyBacktestEngine parity with live pipeline components
- TradeResult / BacktestSummary positional & field compatibility
- HOLD never shorted
- Fixed UTC clock session scheduling (no 23h/50h rollover drift)
- Realistic next-bar open, BID/ASK spread, slippage, commission, swap, gap-through SL, SL-before-TP
- Daily MTM equity curve, Sharpe, Sortino, Calmar, Max Drawdown
- Thin CLI delegation & live pipeline (--dry-run, proxy_prices, T3-03 guard, error propagation)
"""

from datetime import datetime, timedelta, timezone
import json
import os
import sys
import tempfile
from pathlib import Path
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from config.settings import BacktestCostConfig, KronosConfig, RiskConfig, get_config
from modules.backtester.dukascopy_engine import (
    BacktestSummary,
    DukascopyBacktestEngine,
    TradeResult,
)
from modules.kronos_engine.forecaster import ForecastConsensus
from modules.world_monitor.scout import MacroBrief


def _make_fx_calendar_df(
    n_bars: int = 400,
    start: str = "2024-01-01 00:00:00",
    base_price: float = 2400.0,
    drift: float = 0.0,
    half_spread: float = 0.0,
) -> pd.DataFrame:
    """Create UTC-indexed OHLCV + BID/ASK bars with realistic 23h days (21:00 UTC skipped) & weekends."""
    cur = pd.Timestamp(start, tz="UTC")
    stamps = []
    while len(stamps) < n_bars:
        wd = cur.day_of_week
        hr = cur.hour
        if not (wd == 5 or (wd == 4 and hr >= 21) or (wd == 6 and hr < 22) or hr == 21):
            stamps.append(cur)
        cur += pd.Timedelta(hours=1)

    idx = pd.DatetimeIndex(stamps, tz="UTC", name="timestamp")
    closes = base_price * np.exp(np.arange(n_bars, dtype=np.float64) * drift)
    opens = np.roll(closes, 1)
    opens[0] = base_price
    highs = np.maximum(opens, closes) + 1.0
    lows = np.minimum(opens, closes) - 1.0
    vols = np.full(n_bars, 1000.0, dtype=np.float64)

    return pd.DataFrame(
        {
            "open": opens,
            "high": highs,
            "low": lows,
            "close": closes,
            "volume": vols,
            "bid_open": opens - half_spread,
            "bid_high": highs - half_spread,
            "bid_low": lows - half_spread,
            "bid_close": closes - half_spread,
            "ask_open": opens + half_spread,
            "ask_high": highs + half_spread,
            "ask_low": lows + half_spread,
            "ask_close": closes + half_spread,
            "spread": np.full(n_bars, 2.0 * half_spread, dtype=np.float64),
        },
        index=idx,
        dtype=np.float64,
    )


def _stub_forecast(
    ticker: str = "XAUUSD",
    last_close: float = 2400.0,
    direction: str = "BULLISH",
    consensus_score: float = 0.85,
    passes_filter: bool = True,
    entry: float = 2400.0,
    sl: float = 2390.0,
    tp1: float = 2420.0,
    atr_14: float = 8.0,
    path_snr: float = 0.40,
    net_ret: float = 0.35,
) -> ForecastConsensus:
    return ForecastConsensus(
        ticker=ticker,
        last_close=last_close,
        consensus_direction=direction,
        consensus_score=consensus_score,
        bullish_paths=85 if direction == "BULLISH" else 15,
        bearish_paths=15 if direction == "BULLISH" else 85,
        total_paths=100,
        passes_filter=passes_filter,
        expected_return_pct=0.40 if direction == "BULLISH" else -0.40,
        median_return_pct=0.35 if direction == "BULLISH" else -0.35,
        p10_price=sl,
        p50_price=entry + 8.0 if direction == "BULLISH" else entry - 8.0,
        p90_price=tp1,
        suggested_entry=entry,
        suggested_stop_loss=sl,
        suggested_tp1=tp1,
        suggested_tp2=tp1 + 10.0 if direction == "BULLISH" else tp1 - 10.0,
        suggested_tp3=tp1 + 20.0 if direction == "BULLISH" else tp1 - 20.0,
        median_path=pd.DataFrame(),
        all_paths=np.zeros((20, 12, 4)),
        atr_14=atr_14,
        volatility_pct=(atr_14 / max(last_close, 1.0)) * 100.0,
        path_snr=path_snr,
        estimated_cost_pct=0.05,
        net_expected_return_pct=net_ret,
        seed=42,
    )


class TestBacktestParityAndRealism(unittest.TestCase):
    def test_trade_result_14_positional_fields_backward_compatible(self) -> None:
        tr = TradeResult(
            1,
            "XAUUSD",
            "BUY",
            "2024-01-01T00:00:00+00:00",
            "2024-01-01T05:00:00+00:00",
            2400.0,
            2420.0,
            2390.0,
            2420.0,
            0.83,
            2000.0,
            "WIN_TP",
            0.85,
            5,
        )
        self.assertEqual(tr.trade_id, 1)
        self.assertEqual(tr.regime, "Neutral")
        self.assertEqual(tr.market_regime, "Neutral")
        self.assertEqual(tr.transaction_cost_dollars, 0.0)

    def test_hold_veto_never_shorted_and_tracked(self) -> None:
        df = _make_fx_calendar_df(n_bars=200)
        zero_cost = BacktestCostConfig(0.0, 0.0, 0.0, 0.0, use_bid_ask_spread=False)
        engine = DukascopyBacktestEngine(cost_config=zero_cost, deterministic=True)
        # Low R:R (1.2 < 2.0) forces Committee to veto to HOLD
        engine.forecaster = SimpleNamespace(
            config=KronosConfig(lookback_bars=120),
            run_100_paths=lambda **kw: _stub_forecast(entry=2400.0, sl=2390.0, tp1=2412.0),
        )
        summary = engine.run_backtest(
            symbol="XAUUSD",
            start_date=df.index[0].to_pydatetime(),
            end_date=df.index[-1].to_pydatetime(),
            step_bars=24,
            sample_count=10,
            pred_len=12,
            lookback_bars=120,
            df_override=df,
        )
        self.assertEqual(summary.trades_executed, 0)
        self.assertGreater(summary.signals_vetoed_by_committee, 0)
        self.assertEqual(summary.total_pnl_dollars, 0.0)
        self.assertEqual(summary.profit_factor, 0.0)

    def test_fixed_utc_clock_prevents_23h_rollover_drift(self) -> None:
        df = _make_fx_calendar_df(n_bars=400)
        seen_hours = []

        def _spy_run(**kwargs):
            hist = kwargs["history_df"]
            seen_hours.append(pd.Timestamp(hist.index[-1]).hour)
            return _stub_forecast(passes_filter=False)

        engine = DukascopyBacktestEngine(deterministic=True)
        engine.forecaster = SimpleNamespace(config=KronosConfig(lookback_bars=120), run_100_paths=_spy_run)
        summary = engine.run_backtest(
            symbol="XAUUSD",
            start_date=df.index[0].to_pydatetime(),
            end_date=df.index[-1].to_pydatetime(),
            step_bars=24,
            sample_count=10,
            pred_len=12,
            lookback_bars=120,
            session_hour_utc=0,
            df_override=df,
        )
        self.assertGreaterEqual(len(seen_hours), 10)
        self.assertEqual(set(seen_hours), {0})
        self.assertEqual(summary.signals_filtered_by_kronos, len(seen_hours))

    def test_next_bar_gap_sl_tiebreak_and_costs_reconciled(self) -> None:
        df = _make_fx_calendar_df(n_bars=160, base_price=2400.0, half_spread=0.20)
        # Bar 120 opens up at 2402.0 (ask_open=2402.20), stays within SL/TP
        df.iloc[120, df.columns.get_loc("open")] = 2402.0
        df.iloc[120, df.columns.get_loc("ask_open")] = 2402.20
        df.iloc[120, df.columns.get_loc("bid_open")] = 2401.80
        df.iloc[120, df.columns.get_loc("high")] = 2405.0
        df.iloc[120, df.columns.get_loc("bid_high")] = 2404.80
        df.iloc[120, df.columns.get_loc("low")] = 2398.0
        df.iloc[120, df.columns.get_loc("bid_low")] = 2397.80
        # Bar 121 gaps down past SL=2390 to bid_open=2375.0
        df.iloc[121, df.columns.get_loc("open")] = 2375.20
        df.iloc[121, df.columns.get_loc("bid_open")] = 2375.0
        df.iloc[121, df.columns.get_loc("ask_open")] = 2375.40
        df.iloc[121, df.columns.get_loc("low")] = 2374.0
        df.iloc[121, df.columns.get_loc("bid_low")] = 2373.80

        cost_cfg = BacktestCostConfig(
            spread_bps=0.0,
            slippage_bps=10.0,  # 0.10%
            commission_bps=5.0,  # 0.05%
            swap_bps_per_night=2.0,
            use_bid_ask_spread=True,
        )
        engine = DukascopyBacktestEngine(
            initial_capital=100000.0,
            risk_per_trade_pct=0.01,
            cost_config=cost_cfg,
            deterministic=True,
        )
        engine.risk_manager.risk_config.max_leverage_per_trade = 5.0
        call_n = {"i": 0}

        def _only_first(**kw):
            call_n["i"] += 1
            if call_n["i"] == 1:
                return _stub_forecast(entry=2400.0, sl=2390.0, tp1=2420.0)
            return _stub_forecast(passes_filter=False)

        engine.forecaster = SimpleNamespace(config=KronosConfig(lookback_bars=120), run_100_paths=_only_first)
        summary = engine.run_backtest(
            symbol="XAUUSD",
            start_date=df.index[0].to_pydatetime(),
            end_date=df.index[-1].to_pydatetime(),
            step_bars=24,
            sample_count=10,
            pred_len=12,
            lookback_bars=120,
            df_override=df,
        )
        self.assertEqual(summary.trades_executed, 1)
        tr = summary.trade_log[0]
        self.assertEqual(tr.outcome, "LOSS_SL")
        # Entry on bar 120 ask_open * (1 + 0.001)
        self.assertAlmostEqual(tr.entry_price, 2402.20 * 1.001, places=3)
        # Gap-through SL on bar 121 bid_open * (1 - 0.001)
        self.assertAlmostEqual(tr.exit_price, 2375.0 * 0.999, places=3)
        self.assertGreater(tr.commission_dollars, 0.0)
        self.assertGreater(tr.slippage_dollars, 0.0)
        self.assertLess(tr.dollar_pnl, -2500.0)

    def test_daily_mtm_sharpe_deflated_vs_per_trade_and_sortino_calmar_populated(self) -> None:
        df = _make_fx_calendar_df(n_bars=720, base_price=2400.0, half_spread=0.0)
        # Bar 120 hits TP=2420 cleanly (+$2000), bar ~360 hits SL=2390 (-$1000)
        df.iloc[120, df.columns.get_loc("high")] = 2425.0
        df.iloc[120, df.columns.get_loc("bid_high")] = 2425.0
        for k in range(300, 420):
            df.iloc[k, df.columns.get_loc("low")] = 2385.0
            df.iloc[k, df.columns.get_loc("bid_low")] = 2385.0

        zero_cost = BacktestCostConfig(0.0, 0.0, 0.0, 0.0, use_bid_ask_spread=False)
        engine = DukascopyBacktestEngine(
            initial_capital=100000.0,
            risk_per_trade_pct=0.01,
            cost_config=zero_cost,
            deterministic=True,
        )
        engine.risk_manager.risk_config.max_leverage_per_trade = 5.0
        seen = {"n": 0}

        def _two_signals(**kw):
            seen["n"] += 1
            if seen["n"] == 1:
                return _stub_forecast(entry=2400.0, sl=2390.0, tp1=2420.0)
            if seen["n"] == 15:
                return _stub_forecast(entry=2400.0, sl=2390.0, tp1=2420.0)
            return _stub_forecast(passes_filter=False)

        engine.forecaster = SimpleNamespace(config=KronosConfig(lookback_bars=120), run_100_paths=_two_signals)
        summary = engine.run_backtest(
            symbol="XAUUSD",
            start_date=df.index[0].to_pydatetime(),
            end_date=df.index[-1].to_pydatetime(),
            step_bars=24,
            sample_count=10,
            pred_len=12,
            lookback_bars=120,
            df_override=df,
        )
        self.assertEqual(summary.trades_executed, 2)
        self.assertGreater(len(summary.daily_equity_curve), 15)
        self.assertEqual(len(summary.daily_returns), len(summary.daily_equity_curve))
        # Naive per-trade Sharpe on (+0.02, -0.01) is ~5.29; daily MTM Sharpe includes flat days and is much lower
        naive_rets = [t.dollar_pnl / 100000.0 for t in summary.trade_log]
        naive_sharpe = (np.mean(naive_rets) / np.std(naive_rets)) * np.sqrt(252.0)
        self.assertLess(summary.sharpe_ratio, naive_sharpe * 0.5)
        self.assertTrue(np.isfinite(summary.sortino_ratio))
        self.assertTrue(np.isfinite(summary.calmar_ratio))

    def test_backtester_rejects_naive_dates_and_synthetic_fallback_by_default(self) -> None:
        engine = DukascopyBacktestEngine()
        with self.assertRaises(ValueError):
            engine.fetch_dukascopy_data("XAUUSD", datetime(2024, 1, 1), datetime(2024, 1, 10))
        with patch("modules.backtester.data_loader.dukascopy_python.fetch_candles", side_effect=ConnectionError("down")), \
                patch("modules.backtester.data_loader.time.sleep"):
            with self.assertRaises(RuntimeError):
                engine.fetch_dukascopy_data(
                    "XAUUSD",
                    datetime(2024, 1, 1, tzinfo=timezone.utc),
                    datetime(2024, 1, 10, tzinfo=timezone.utc),
                    use_cache=False,
                    allow_synthetic=False,
                )

    def test_live_vs_backtest_component_parity(self) -> None:
        df = _make_fx_calendar_df(n_bars=150, drift=0.0005)
        engine = DukascopyBacktestEngine(initial_capital=100000.0, risk_per_trade_pct=0.01, deterministic=True)
        slice_df = df.iloc[:120].copy()
        as_of = pd.Timestamp(slice_df.index[-1])

        fc = _stub_forecast(entry=float(slice_df["close"].iloc[-1]), sl=float(slice_df["close"].iloc[-1]) * 0.99, tp1=float(slice_df["close"].iloc[-1]) * 1.02)
        macro_bt = engine.scout.assess_historical_regime(df, as_of_ts=as_of, tickers=["XAUUSD"])
        macro_direct = engine.scout.assess_historical_regime(slice_df, as_of_ts=as_of, tickers=["XAUUSD"])
        self.assertEqual(macro_bt.market_regime, macro_direct.market_regime)
        self.assertAlmostEqual(macro_bt.geopolitical_risk_score, macro_direct.geopolitical_risk_score, places=6)

        prop_a = engine.committee.evaluate_candidate("XAUUSD", macro_bt, fc, force_deterministic=True)
        prop_b = engine.committee.evaluate_candidate("XAUUSD", macro_direct, fc, force_deterministic=True)
        self.assertEqual(prop_a.decision, prop_b.decision)
        self.assertEqual(prop_a.entry_price, prop_b.entry_price)
        self.assertEqual(prop_a.stop_loss, prop_b.stop_loss)
        self.assertEqual(prop_a.take_profit_1, prop_b.take_profit_1)

    def test_cli_delegation_and_pipeline_dry_run_t3_03_proxy_parity(self) -> None:
        import scripts.backtest_gold as gold_cli
        import scripts.run_pipeline as pipe_mod

        with tempfile.TemporaryDirectory() as tmpdir:
            tmp_path = Path(tmpdir)
            stub_summary = BacktestSummary(
                ticker="XAUUSD",
                start_date="2024-01-01",
                end_date="2024-01-10",
                total_bars=200,
                signals_evaluated=5,
                signals_filtered_by_kronos=2,
                trades_executed=0,
                winning_trades=0,
                losing_trades=0,
                win_rate_pct=0.0,
                gross_profit=0.0,
                gross_loss=0.0,
                profit_factor=0.0,
                total_pnl_dollars=0.0,
                total_return_pct=0.0,
                max_drawdown_pct=0.0,
                sharpe_ratio=0.0,
                kronos_consensus_accuracy_pct=0.0,
                trade_log=[],
            )
            cfg_override = get_config()
            cfg_override.data_dir = tmp_path
            with patch.object(gold_cli, "get_config", return_value=cfg_override), \
                    patch.object(DukascopyBacktestEngine, "run_backtest", return_value=stub_summary) as mock_run:
                res = gold_cli.run_gold_backtest(days=10, sample_count=5, pred_len=6)
                self.assertEqual(mock_run.call_count, 1)
                self.assertEqual(res.ticker, "XAUUSD")

            # Pipeline dry-run with T3-03 price gap (df close=120, forecast last_close=2500) + XAUUSD->GLD proxy
            fake_df = _make_fx_calendar_df(n_bars=120, base_price=120.0)
            gld_df = _make_fx_calendar_df(n_bars=10, base_price=230.0)
            fake_macro = MacroBrief(
                timestamp=datetime.now(timezone.utc).isoformat(),
                headline_summary=["Test headline"],
                geopolitical_risk_score=0.3,
                market_regime="Risk-On",
                flagged_tickers=["XAUUSD"],
                raw_intelligence=[],
                narrative_summary="Test",
            )
            fake_fc = _stub_forecast(ticker="XAUUSD", last_close=2500.0, entry=2500.0, sl=2470.0, tp1=2560.0, atr_14=15.0)
            with patch.object(pipe_mod, "get_config", return_value=cfg_override), \
                    patch("modules.execution.risk_and_order.get_config", return_value=cfg_override), \
                    patch.object(pipe_mod.WorldMonitorScout, "run_scout", return_value=fake_macro), \
                    patch.object(pipe_mod, "fetch_recent_market_data", return_value=fake_df), \
                    patch.object(pipe_mod.KronosPathForecaster, "run_100_paths", return_value=fake_fc), \
                    patch.object(pipe_mod.yf, "download", return_value=gld_df):
                out = pipe_mod.run_overnight_pipeline(
                    tickers=["XAUUSD"],
                    sample_count=5,
                    pred_len=6,
                    dry_run=True,
                    deterministic=True,
                )
                staged_file = tmp_path / "staged_bracket_orders.json"
                self.assertTrue(staged_file.exists())
                orders = json.loads(staged_file.read_text(encoding="utf-8"))
                self.assertEqual(len(orders), 1)
                self.assertEqual(orders[0]["status"], "SIMULATED")
                self.assertEqual(orders[0]["broker_symbol"], "GLD")
                self.assertEqual(len(out["staged_orders"]), 1)


if __name__ == "__main__":
    unittest.main()
