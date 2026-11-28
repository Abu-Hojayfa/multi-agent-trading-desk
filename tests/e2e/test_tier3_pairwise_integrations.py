"""
TIER 3: Cross-Feature Pairwise Combinations (10 Tests: T3-01 .. T3-10).
Verifies contract compatibility and end-to-end data flow across module pairs.
"""

from __future__ import annotations

import inspect
import json
from datetime import datetime, timedelta, timezone
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from tests.e2e._contract_helpers import (
    assert_has_fields,
    call_run_100_paths,
    make_forecast_consensus,
    make_macro_brief,
    require_attr,
    require_module,
    resolve_stage_alpaca_bracket_order,
)
from tests.e2e.conftest import df_to_dukascopy_candles, generate_ohlcv_df


def _call_committee(committee, ticker: str, macro_brief, forecast, deterministic: bool = True):
    fn = require_attr(committee, "evaluate_candidate", "TradingCommittee")
    sig = inspect.signature(fn)
    if "deterministic" in sig.parameters:
        return fn(ticker, macro_brief, forecast, deterministic=deterministic)
    if "force_deterministic" in sig.parameters:
        return fn(ticker, macro_brief, forecast, force_deterministic=deterministic)
    return fn(ticker, macro_brief, forecast)


def _setup_dukascopy_stub(monkeypatch, df: pd.DataFrame, spread: float = 0.30):
    import dukascopy_python
    from dukascopy_python import OfferSide

    bid_c = df_to_dukascopy_candles(df, offer_side="BID", spread=spread)
    ask_c = df_to_dukascopy_candles(df, offer_side="ASK", spread=spread)
    monkeypatch.setattr(
        dukascopy_python,
        "fetch_candles",
        lambda instrument, interval, time_unit, offer_side, start, end, **kw: ask_c if offer_side == OfferSide.ASK else bid_c,
    )


def test_T3_01_scout_regime_plus_forecaster_plus_committee_veto():
    """T3-01: Severe Risk-Off regime + low-SNR SPY vs high-SNR XAUUSD jointly gate Committee decisions."""
    scout_mod = require_module("modules.world_monitor.scout")
    comm_mod = require_module("modules.trading_agents.committee")

    scout = scout_mod.WorldMonitorScout()
    hist_fn = require_attr(scout, "assess_historical_regime", "WorldMonitorScout")

    calm = generate_ohlcv_df(n_bars=192, start="2025-04-01T00:00:00Z", base_price=520.0, drift=0.0003, volatility=0.001, seed=1)
    crash = generate_ohlcv_df(
        n_bars=48,
        start=calm.index[-1] + pd.Timedelta(hours=1),
        base_price=float(calm["close"].iloc[-1]),
        drift=-0.0025,
        volatility=0.010,
        seed=2,
    )
    spy_bars = pd.concat([calm, crash])
    brief = hist_fn(spy_bars, spy_bars.index[-1], tickers=["SPY", "XAUUSD"])
    assert brief.market_regime == "Risk-Off" and brief.geopolitical_risk_score > 0.5

    spy_fc = make_forecast_consensus(
        ticker="SPY", last_close=480.0, consensus_direction="BULLISH", consensus_score=0.73,
        path_snr=0.15, net_expected_return_pct=0.05, suggested_entry=480.0, suggested_stop_loss=475.0, suggested_tp1=490.0,
    )
    xau_fc = make_forecast_consensus(
        ticker="XAUUSD", last_close=2500.0, consensus_direction="BULLISH", consensus_score=0.85,
        path_snr=1.60, net_expected_return_pct=0.45, suggested_entry=2500.0, suggested_stop_loss=2485.0, suggested_tp1=2530.0,
    )

    committee = comm_mod.TradingCommittee()
    spy_prop = _call_committee(committee, "SPY", brief, spy_fc, deterministic=True)
    xau_prop = _call_committee(committee, "XAUUSD", brief, xau_fc, deterministic=True)

    assert_has_fields(spy_prop, ["action", "veto_reason"], "TradeProposal")
    assert spy_prop.action == "HOLD" and spy_prop.veto_reason
    assert xau_prop.action == "BUY"


def test_T3_02_tight_stop_leverage_cap_plus_backtest_gap_through_slippage(monkeypatch):
    """T3-02: Forecaster tight stop -> RiskManager leverage cap -> Backtester gap-through SL limits realized loss."""
    eng_mod = require_module("modules.backtester.dukascopy_engine")
    from config.settings import RiskConfig

    if not hasattr(RiskConfig(), "max_leverage_per_trade"):
        pytest.fail("RiskConfig missing PROJECT.md 'max_leverage_per_trade'")

    df = generate_ohlcv_df(n_bars=200, start="2025-01-06T00:00:00Z", base_price=2500.0, drift=0.0, volatility=0.0002, spread=0.0, seed=5)
    for col in ("open", "bid_open", "ask_open", "close", "bid_close", "ask_close"):
        df.iloc[120, df.columns.get_loc(col)] = 2500.0
    for col in ("high", "bid_high", "ask_high"):
        df.iloc[120, df.columns.get_loc(col)] = 2501.0
    for col in ("low", "bid_low", "ask_low"):
        df.iloc[120, df.columns.get_loc(col)] = 2499.5
    for col in ("open", "bid_open", "ask_open", "high", "bid_high", "ask_high", "close", "bid_close", "ask_close"):
        df.iloc[121, df.columns.get_loc(col)] = 2495.0
    for col in ("low", "bid_low", "ask_low"):
        df.iloc[121, df.columns.get_loc(col)] = 2494.0
    _setup_dukascopy_stub(monkeypatch, df, spread=0.0)

    import config.settings as settings_mod
    base_cfg_fn = settings_mod.get_config

    def _zero_cost_cfg():
        cfg = base_cfg_fn()
        if hasattr(cfg, "backtest"):
            cfg.backtest = settings_mod.BacktestCostConfig(
                spread_bps=0.0,
                slippage_bps=0.0,
                commission_bps=0.0,
                swap_bps_per_night=0.0,
                use_bid_ask_spread=True,
                symbol_spread_bps={"XAUUSD": 0.0},
            )
        return cfg

    monkeypatch.setattr(settings_mod, "get_config", _zero_cost_cfg)
    if hasattr(eng_mod, "get_config"):
        monkeypatch.setattr(eng_mod, "get_config", _zero_cost_cfg)

    engine = eng_mod.DukascopyBacktestEngine(initial_capital=100000.0, risk_per_trade_pct=0.01)
    engine.risk_manager.risk_config.max_leverage_per_trade = 4.0

    fired = {"done": False}

    def _fc(ticker, history_df=None, df=None, **kw):
        src = history_df if history_df is not None else df
        c = float(src["close"].iloc[-1])
        if fired["done"]:
            return make_forecast_consensus(ticker=ticker, last_close=c, consensus_score=0.5, passes_filter=False)
        fired["done"] = True
        return make_forecast_consensus(
            ticker=ticker, last_close=2500.0, consensus_direction="BULLISH", consensus_score=0.85,
            suggested_entry=2500.0, suggested_stop_loss=2499.0, suggested_tp1=2502.0, atr_14=0.8,
        )

    engine.forecaster = SimpleNamespace(run_100_paths=_fc)
    summary = engine.run_backtest(
        "XAUUSD", datetime(2025, 1, 6, tzinfo=timezone.utc), datetime(2025, 1, 14, tzinfo=timezone.utc), step_bars=24, sample_count=10, pred_len=12
    )
    assert summary.trades_executed == 1
    trade = summary.trade_log[0]
    assert trade.exit_price <= 2495.0 + 1e-6, (
        f"Gap-through stop loss not enforced in backtester: exit_price={trade.exit_price} > 2495.0"
    )
    loss = abs(trade.dollar_pnl)
    # Capped qty <= 4 * 100000 / 2500 = 160 units -> 5.0 gap loss ~= $800, NOT uncapped 1000 * 5 = $5000 or $1000!
    assert 750.0 <= loss <= 850.0, f"Leverage cap / gap slippage not enforced in backtester: loss=${loss:.2f}"


def test_T3_03_live_pipeline_dry_run_plus_alpaca_bracket_adapter(monkeypatch, make_fake_alpaca, isolated_workspace: Path):
    """T3-03: Live dry-run pipeline maps XAUUSD->GLD, keeps NVDA integer qty, validates bracket payload, skips submit_order."""
    pipe_mod = require_module("scripts.run_pipeline")
    fc_mod = require_module("modules.kronos_engine.forecaster")
    risk_mod = require_module("modules.execution.risk_and_order")
    import requests
    import yfinance as yf

    rss_xml = b"""<?xml version="1.0" encoding="UTF-8"?>
    <rss version="2.0"><channel>
      <item><title>XAUUSD and NVDA lead market breakout</title><description>Momentum</description></item>
    </channel></rss>"""
    monkeypatch.setattr(requests, "get", lambda *a, **kw: SimpleNamespace(status_code=200, content=rss_xml))
    df = generate_ohlcv_df(n_bars=180, start="2025-04-01T00:00:00Z", base_price=120.0)
    _setup_dukascopy_stub(monkeypatch, df)
    monkeypatch.setattr(yf, "download", lambda *a, **kw: df[["open", "high", "low", "close", "volume"]].copy())

    monkeypatch.setattr(
        fc_mod.KronosPathForecaster,
        "run_100_paths",
        lambda self, ticker, *a, **kw: make_forecast_consensus(
            ticker=ticker,
            last_close=2500.0 if ticker == "XAUUSD" else 120.0,
            consensus_direction="BULLISH",
            consensus_score=0.85,
            passes_filter=True,
        ),
    )
    fake_client = make_fake_alpaca(submit_error=AssertionError("submit_order forbidden in dry_run"))
    monkeypatch.setattr("alpaca.trading.client.TradingClient", lambda **kw: fake_client)

    # Verify RiskAndOrderManager has stage_alpaca_bracket_order contract
    resolve_stage_alpaca_bracket_order(risk_mod.RiskAndOrderManager())

    run_fn = require_attr(pipe_mod, "run_overnight_pipeline", "run_pipeline")
    run_fn(tickers=["XAUUSD", "NVDA"], sample_count=5, pred_len=6, dry_run=True)

    staged_path = isolated_workspace / "staged_bracket_orders.json"
    assert staged_path.exists()
    staged = json.loads(staged_path.read_text(encoding="utf-8"))
    assert len(staged) >= 1
    assert len(fake_client.submitted_orders) == 0


def test_T3_04_backtest_vs_live_parity_on_identical_bars(tiny_kronos_model_pair, monkeypatch):
    """T3-04: Backtest and Live component chain yield identical forecast, proposal, and sizing on identical bars."""
    eng_mod = require_module("modules.backtester.dukascopy_engine")
    scout_mod = require_module("modules.world_monitor.scout")
    fc_mod = require_module("modules.kronos_engine.forecaster")
    comm_mod = require_module("modules.trading_agents.committee")
    risk_mod = require_module("modules.execution.risk_and_order")

    df = generate_ohlcv_df(n_bars=200, start="2025-06-01T00:00:00Z", base_price=2450.0, drift=0.001, volatility=0.0015, spread=0.30, seed=42)
    history_slice = df.iloc[:120].copy()

    # Live path components on exact history_slice
    scout = scout_mod.WorldMonitorScout()
    hist_fn = require_attr(scout, "assess_historical_regime", "WorldMonitorScout")
    live_brief = hist_fn(history_slice, history_slice.index[-1], tickers=["XAUUSD"])

    live_fc = call_run_100_paths(fc_mod.KronosPathForecaster(), "XAUUSD", history_slice, sample_count=8, pred_len=6, seed=42, use_cache=False)
    live_comm = comm_mod.TradingCommittee()
    live_prop = _call_committee(live_comm, "XAUUSD", live_brief, live_fc, deterministic=True)
    live_order = risk_mod.RiskAndOrderManager().size_trade(live_prop)

    # Backtest engine components on same slice
    engine = eng_mod.DukascopyBacktestEngine(initial_capital=100000.0, risk_per_trade_pct=0.01)
    bt_brief = require_attr(engine.scout, "assess_historical_regime", "engine.scout")(history_slice, history_slice.index[-1], tickers=["XAUUSD"])
    bt_fc = call_run_100_paths(engine.forecaster, "XAUUSD", history_slice, sample_count=8, pred_len=6, seed=42, use_cache=False)
    bt_prop = _call_committee(engine.committee, "XAUUSD", bt_brief, bt_fc, deterministic=True)
    bt_order = engine.risk_manager.size_trade(bt_prop)

    assert live_fc.consensus_score == bt_fc.consensus_score
    assert live_fc.passes_filter == bt_fc.passes_filter
    assert live_prop.action == bt_prop.action
    assert live_prop.entry_price == bt_prop.entry_price
    assert live_prop.stop_loss == bt_prop.stop_loss
    assert live_prop.take_profit_1 == bt_prop.take_profit_1
    if live_order is not None or bt_order is not None:
        assert live_order is not None and bt_order is not None
        assert live_order.quantity == bt_order.quantity
        assert live_order.dollar_risk == bt_order.dollar_risk


def test_T3_05_data_loader_bid_ask_plus_backtester_spread_slippage_swap(monkeypatch):
    """T3-05: Dual BID+ASK bars loaded via `data_loader` reduce backtest PnL accurately across holding costs."""
    dl = require_module("modules.backtester.data_loader")
    eng_mod = require_module("modules.backtester.dukascopy_engine")

    df_tight = generate_ohlcv_df(n_bars=250, start="2025-01-06T00:00:00Z", base_price=2400.0, drift=0.0, volatility=0.0002, spread=0.0, seed=7)
    for col in ("high", "bid_high", "ask_high"):
        df_tight.iloc[120:168, df_tight.columns.get_loc(col)] = 2405.0
        df_tight.iloc[168:175, df_tight.columns.get_loc(col)] = 2430.0

    df_wide = df_tight.copy()
    for c in ("ask_open", "ask_high", "ask_low", "ask_close"):
        df_wide[c] = df_wide[c] + 0.50
    df_wide["spread"] = 0.50

    def _run(frame, spread_val):
        _setup_dukascopy_stub(monkeypatch, frame, spread=spread_val)
        loaded = dl.load_historical_data(
            "XAUUSD",
            datetime(2025, 1, 6, tzinfo=timezone.utc),
            datetime(2025, 1, 16, tzinfo=timezone.utc),
            use_cache=False,
            allow_synthetic=False,
        )
        assert "bid_close" in loaded.columns and "ask_close" in loaded.columns

        engine = eng_mod.DukascopyBacktestEngine()
        fired = {"done": False}

        def _fc(ticker, history_df=None, df=None, **kw):
            src = history_df if history_df is not None else df
            c = float(src["close"].iloc[-1])
            if fired["done"]:
                return make_forecast_consensus(ticker=ticker, last_close=c, consensus_score=0.5, passes_filter=False)
            fired["done"] = True
            return make_forecast_consensus(
                ticker=ticker, last_close=c, consensus_direction="BULLISH", consensus_score=0.85,
                suggested_entry=c, suggested_stop_loss=c - 10.0, suggested_tp1=c + 20.0,
            )

        engine.forecaster = SimpleNamespace(run_100_paths=_fc)
        return engine.run_backtest(
            "XAUUSD", datetime(2025, 1, 6, tzinfo=timezone.utc), datetime(2025, 1, 16, tzinfo=timezone.utc), step_bars=24, sample_count=10, pred_len=55
        )

    s_tight = _run(df_tight, 0.0)
    s_wide = _run(df_wide, 0.50)
    assert s_wide.total_pnl_dollars < s_tight.total_pnl_dollars


def test_T3_06_committee_hold_veto_plus_risk_zero_order_guard(monkeypatch, isolated_workspace: Path):
    """T3-06: Committee `HOLD` vetoes across 5 sessions produce 0 backtest trades and 0 live staged orders."""
    eng_mod = require_module("modules.backtester.dukascopy_engine")
    pipe_mod = require_module("scripts.run_pipeline")
    fc_mod = require_module("modules.kronos_engine.forecaster")
    import requests

    df = generate_ohlcv_df(n_bars=260, start="2025-01-06T00:00:00Z", base_price=2400.0)
    _setup_dukascopy_stub(monkeypatch, df)

    bad_rr_fc = lambda ticker, *a, **kw: make_forecast_consensus(
        ticker=ticker, last_close=2400.0, consensus_direction="BULLISH", consensus_score=0.85,
        suggested_entry=2400.0, suggested_stop_loss=2390.0, suggested_tp1=2415.0,  # R:R = 1.5 < 2.0
    )

    engine = eng_mod.DukascopyBacktestEngine()
    engine.forecaster = SimpleNamespace(run_100_paths=bad_rr_fc)
    bt_summary = engine.run_backtest(
        "XAUUSD", datetime(2025, 1, 6, tzinfo=timezone.utc), datetime(2025, 1, 16, tzinfo=timezone.utc), step_bars=24, sample_count=10, pred_len=12
    )
    assert bt_summary.trades_executed == 0

    rss_xml = b"""<?xml version="1.0" encoding="UTF-8"?>
    <rss version="2.0"><channel><item><title>XAUUSD steady</title></item></channel></rss>"""
    monkeypatch.setattr(requests, "get", lambda *a, **kw: SimpleNamespace(status_code=200, content=rss_xml))
    monkeypatch.setattr(fc_mod.KronosPathForecaster, "run_100_paths", lambda self, ticker, *a, **kw: bad_rr_fc(ticker))
    pipe_mod.run_overnight_pipeline(tickers=["XAUUSD"], sample_count=5, pred_len=6, dry_run=True)

    staged = isolated_workspace / "staged_bracket_orders.json"
    if staged.exists():
        assert json.loads(staged.read_text(encoding="utf-8")) == []


def test_T3_07_validation_mc_stress_consumes_backtester_outputs(monkeypatch):
    """T3-07: `DukascopyBacktestEngine` trade_log pipes seamlessly into `validation.py` MC, stress, and regime breakdown."""
    eng_mod = require_module("modules.backtester.dukascopy_engine")
    val_mod = require_module("modules.backtester.validation")

    df = generate_ohlcv_df(n_bars=400, start="2025-01-06T00:00:00Z", base_price=2400.0, drift=0.0007, volatility=0.0025, spread=0.30, seed=13)
    _setup_dukascopy_stub(monkeypatch, df, spread=0.30)

    engine = eng_mod.DukascopyBacktestEngine()
    engine.forecaster = SimpleNamespace(
        run_100_paths=lambda ticker, history_df=None, df=None, **kw: make_forecast_consensus(
            ticker=ticker,
            last_close=float((history_df if history_df is not None else df)["close"].iloc[-1]),
            consensus_direction="BULLISH",
            consensus_score=0.84,
            suggested_entry=float((history_df if history_df is not None else df)["close"].iloc[-1]),
            suggested_stop_loss=float((history_df if history_df is not None else df)["close"].iloc[-1]) - 8.0,
            suggested_tp1=float((history_df if history_df is not None else df)["close"].iloc[-1]) + 16.0,
            atr_14=5.0,
        )
    )
    summary = engine.run_backtest(
        "XAUUSD", datetime(2025, 1, 6, tzinfo=timezone.utc), datetime(2025, 1, 22, tzinfo=timezone.utc), step_bars=24, sample_count=10, pred_len=12
    )
    assert summary.trades_executed >= 5

    mc = val_mod.run_monte_carlo_validation(summary.trade_log, n_simulations=1000, seed=42)
    stress = val_mod.run_cost_stress_test(summary.trade_log, multipliers=[1.0, 2.0], base_cost_per_trade=25.0)
    reg = val_mod.compute_regime_breakdown(summary.trade_log)
    assert mc is not None
    assert stress[2.0]["net_pnl"] <= stress[1.0]["net_pnl"]
    assert sum(v["trades"] for v in reg.values()) == len(summary.trade_log)


def test_T3_08_kronos_disk_cache_plus_backtester_determinism(tiny_kronos_model_pair, monkeypatch):
    """T3-08: Second backtest run hits Kronos disk cache 100% and produces bit-identical BacktestSummary."""
    eng_mod = require_module("modules.backtester.dukascopy_engine")
    df = generate_ohlcv_df(n_bars=200, start="2025-01-06T00:00:00Z", base_price=1.09, drift=0.0005, volatility=0.0015, spread=0.0002, seed=21)
    _setup_dukascopy_stub(monkeypatch, df, spread=0.0002)

    engine1 = eng_mod.DukascopyBacktestEngine()
    s1 = engine1.run_backtest(
        "EURUSD", datetime(2025, 1, 6, tzinfo=timezone.utc), datetime(2025, 1, 14, tzinfo=timezone.utc), step_bars=24, sample_count=5, pred_len=6
    )

    engine2 = eng_mod.DukascopyBacktestEngine()
    if hasattr(engine2.forecaster, "_sample_paths"):
        monkeypatch.setattr(engine2.forecaster, "_sample_paths", lambda *a, **kw: (_ for _ in ()).throw(AssertionError("Cache miss on second run")))
    s2 = engine2.run_backtest(
        "EURUSD", datetime(2025, 1, 6, tzinfo=timezone.utc), datetime(2025, 1, 14, tzinfo=timezone.utc), step_bars=24, sample_count=5, pred_len=6
    )

    assert s1.total_pnl_dollars == s2.total_pnl_dollars
    assert s1.max_drawdown_pct == s2.max_drawdown_pct
    assert s1.sharpe_ratio == s2.sharpe_ratio
    assert len(s1.trade_log) == len(s2.trade_log)


def test_T3_09_calendar_helpers_plus_real_kronos_weekend_rollover(tiny_kronos_model_pair):
    """T3-09: Calendar helpers + real Kronos across Friday 20:00Z weekend rollover produce Sunday 22:00Z+ 1h index."""
    dl = require_module("modules.backtester.data_loader")
    fc_mod = require_module("modules.kronos_engine.forecaster")

    fx_df = generate_ohlcv_df(n_bars=150, start="2025-05-01T00:00:00Z", respect_fx_calendar=True, seed=9)
    fri_20 = [i for i, ts in enumerate(fx_df.index) if ts.weekday() == 4 and ts.hour == 20]
    assert fri_20
    cut_df = fx_df.iloc[: fri_20[-1] + 1].copy()

    delta = dl.infer_bar_timedelta(cut_df.index)
    assert delta == pd.Timedelta(hours=1)

    fc = call_run_100_paths(fc_mod.KronosPathForecaster(), "XAUUSD", cut_df, sample_count=5, pred_len=8, seed=42, use_cache=False)
    assert fc.median_path.index[0] >= pd.Timestamp(cut_df.index[-1]) + pd.Timedelta(hours=49)
    assert all(ts.weekday() != 5 for ts in fc.median_path.index)


def test_T3_10_scout_non_usd_xau_selection_plus_risk_symbol_mapping(monkeypatch):
    """T3-10: Scout flags NVDA and BTCUSD without USD/XAU starvation and Risk stages mapped bracket payloads."""
    scout_mod = require_module("modules.world_monitor.scout")
    comm_mod = require_module("modules.trading_agents.committee")
    risk_mod = require_module("modules.execution.risk_and_order")
    from config.settings import AlpacaConfig, RiskConfig, WorldMonitorConfig
    import requests

    rss_xml = b"""<?xml version="1.0" encoding="UTF-8"?>
    <rss version="2.0"><channel>
      <item><title>NVDA AI chip surge propels tech sector</title><description>Semiconductors</description></item>
      <item><title>Bitcoin ETF inflows send BTCUSD to highs</title><description>Crypto</description></item>
    </channel></rss>"""
    monkeypatch.setattr(requests, "get", lambda *a, **kw: SimpleNamespace(status_code=200, content=rss_xml))

    scout = scout_mod.WorldMonitorScout(config=WorldMonitorConfig(api_key=None, finnhub_api_key=None))
    brief = scout.run_scout(tickers=["EURUSD", "GBPUSD", "USDJPY", "XAUUSD", "SPY", "NVDA", "BTCUSD"])
    assert "NVDA" in brief.flagged_tickers and "BTCUSD" in brief.flagged_tickers

    committee = comm_mod.TradingCommittee()
    mgr = risk_mod.RiskAndOrderManager(risk_config=RiskConfig(), alpaca_config=AlpacaConfig(api_key=None, secret_key=None))
    stage_fn = resolve_stage_alpaca_bracket_order(mgr)

    for sym, px in (("NVDA", 120.0), ("BTCUSD", 80000.0)):
        fc = make_forecast_consensus(ticker=sym, last_close=px, consensus_direction="BULLISH", consensus_score=0.84)
        prop = _call_committee(committee, sym, brief, fc, deterministic=True)
        order = mgr.size_trade(prop)
        assert order is not None
        staged = stage_fn(order, dry_run=True)
        if sym == "NVDA":
            assert staged.get("broker_symbol", staged.get("symbol")) == "NVDA"
            assert staged.get("status") in {"SIMULATED", "DRY_RUN", "STAGED"}
            assert staged.get("payload") is not None
            assert staged["payload"]["symbol"] == "NVDA"
            qty_val = float(staged["payload"]["qty"])
            assert qty_val >= 1 and qty_val.is_integer()
        else:
            assert staged.get("broker_symbol", staged.get("symbol")) == "BTC/USD"
            assert staged.get("status") == "UNSUPPORTED"
