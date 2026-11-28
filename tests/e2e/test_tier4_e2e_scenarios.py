"""
TIER 4: Real-World Application Scenarios (5 Scenarios: T4-01 .. T4-05).
End-to-end validation of multi-year IS/OOS non-leakage, multi-regime replay,
1,000-sim MC + 2x stress, 5-asset live dry-run pipeline, and cascading outage resilience.
"""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from tests.e2e._contract_helpers import (
    make_forecast_consensus,
    make_sized_order,
    require_attr,
    require_module,
)
from tests.e2e.conftest import df_to_dukascopy_candles, generate_ohlcv_df


def _call_committee(committee, ticker: str, macro_brief, forecast, deterministic: bool = True):
    import inspect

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


def test_T4_01_end_to_end_3y_is_vs_frozen_2y_oos_split_and_non_leakage(monkeypatch):
    """
    T4-01: End-to-End 3Y IS (`2021-11-01`..`2024-10-31`) vs Frozen 2Y OOS (`2024-11-01`..`2026-11-01`)
    split validation, temporal non-overlap, and zero causal leakage.
    """
    val_mod = require_module("modules.backtester.validation")
    eng_mod = require_module("modules.backtester.dukascopy_engine")

    split_fn = require_attr(val_mod, "validate_is_oos_split", "validation")
    is_start = datetime(2021, 11, 1, 0, 0, tzinfo=timezone.utc)
    is_end = datetime(2024, 10, 31, 23, 0, tzinfo=timezone.utc)
    oos_start = datetime(2024, 11, 1, 0, 0, tzinfo=timezone.utc)
    oos_end = datetime(2026, 11, 1, 0, 0, tzinfo=timezone.utc)
    split_fn(is_start=is_start, is_end=is_end, oos_start=oos_start, oos_end=oos_end)

    # Condensed realistic IS + OOS series preserving the exact 2024-10-31 / 2024-11-01 boundary
    is_df = generate_ohlcv_df(n_bars=260, start="2024-10-10T00:00:00Z", base_price=2400.0, drift=0.0008, volatility=0.0018, spread=0.30, seed=1)
    oos_df = generate_ohlcv_df(n_bars=260, start="2024-11-01T00:00:00Z", base_price=float(is_df["close"].iloc[-1]), drift=0.0007, volatility=0.0018, spread=0.30, seed=2)

    def _run_window(window_df, start_dt, end_dt):
        _setup_dukascopy_stub(monkeypatch, window_df, spread=0.30)
        engine = eng_mod.DukascopyBacktestEngine(initial_capital=100000.0, risk_per_trade_pct=0.01)
        engine.forecaster = SimpleNamespace(
            run_100_paths=lambda ticker, history_df=None, df=None, **kw: make_forecast_consensus(
                ticker=ticker,
                last_close=float((history_df if history_df is not None else df)["close"].iloc[-1]),
                consensus_direction="BULLISH",
                consensus_score=0.84,
                suggested_entry=float((history_df if history_df is not None else df)["close"].iloc[-1]),
                suggested_stop_loss=float((history_df if history_df is not None else df)["close"].iloc[-1]) - 10.0,
                suggested_tp1=float((history_df if history_df is not None else df)["close"].iloc[-1]) + 20.0,
                atr_14=5.0,
            )
        )
        return engine.run_backtest("XAUUSD", start_dt, end_dt, step_bars=24, sample_count=10, pred_len=12)

    is_summary = _run_window(is_df, datetime(2024, 10, 10, tzinfo=timezone.utc), is_end)
    oos_summary = _run_window(oos_df, oos_start, datetime(2024, 11, 12, tzinfo=timezone.utc))

    assert is_summary.trades_executed >= 1 and oos_summary.trades_executed >= 1
    max_is_time = max(pd.Timestamp(t.exit_time) for t in is_summary.trade_log)
    min_oos_time = min(pd.Timestamp(t.entry_time) for t in oos_summary.trade_log)
    assert max_is_time <= min_oos_time or max(pd.Timestamp(t.entry_time) for t in is_summary.trade_log) < min_oos_time

    eval_fn = require_attr(val_mod, "evaluate_in_sample_and_oos", "validation")
    report = eval_fn(is_summary=is_summary, oos_summary=oos_summary)
    assert "in_sample" in report and "out_of_sample" in report


def test_T4_02_multi_regime_historical_replay(monkeypatch):
    """
    T4-02: Continuous 90-day (2,160h) multi-regime dataset (Bull Risk-On -> Shock -> Choppy Neutral).
    Verifies regime transitions, chop filtering, regime breakdown reconciliation, and DD protection.
    """
    eng_mod = require_module("modules.backtester.dukascopy_engine")
    val_mod = require_module("modules.backtester.validation")
    scout_mod = require_module("modules.world_monitor.scout")

    phase_a = generate_ohlcv_df(n_bars=720, start="2025-01-01T00:00:00Z", base_price=2300.0, drift=0.0008, volatility=0.0014, spread=0.30, seed=10)
    phase_b = generate_ohlcv_df(
        n_bars=720,
        start=phase_a.index[-1] + pd.Timedelta(hours=1),
        base_price=float(phase_a["close"].iloc[-1]),
        drift=-0.0008,
        volatility=0.0075,
        spread=0.40,
        seed=11,
    )
    idx_c = pd.date_range(phase_b.index[-1] + pd.Timedelta(hours=1), periods=720, freq="1h", tz="UTC")
    wave_c = float(phase_b["close"].iloc[-1]) + 1.5 * np.sin(np.linspace(0, 30 * np.pi, 720))
    phase_c = pd.DataFrame(
        {
            "open": wave_c,
            "high": wave_c + 0.6,
            "low": wave_c - 0.6,
            "close": wave_c,
            "volume": np.full(720, 1200.0),
            "bid_open": wave_c - 0.15,
            "bid_high": wave_c + 0.45,
            "bid_low": wave_c - 0.75,
            "bid_close": wave_c - 0.15,
            "ask_open": wave_c + 0.15,
            "ask_high": wave_c + 0.75,
            "ask_low": wave_c - 0.45,
            "ask_close": wave_c + 0.15,
            "spread": np.full(720, 0.30),
        },
        index=idx_c,
    )
    full_df = pd.concat([phase_a, phase_b, phase_c])
    _setup_dukascopy_stub(monkeypatch, full_df, spread=0.30)

    scout = scout_mod.WorldMonitorScout()
    hist_fn = require_attr(scout, "assess_historical_regime", "WorldMonitorScout")
    reg_a = hist_fn(full_df, phase_a.index[-1], tickers=["XAUUSD"]).market_regime
    reg_b = hist_fn(full_df, phase_b.index[-1], tickers=["XAUUSD"]).market_regime
    reg_c = hist_fn(full_df, phase_c.index[-1], tickers=["XAUUSD"]).market_regime
    assert len({reg_a, reg_b, reg_c}) >= 2, f"Expected regime transitions across phases, got {(reg_a, reg_b, reg_c)}"

    engine = eng_mod.DukascopyBacktestEngine(initial_capital=100000.0, risk_per_trade_pct=0.01)

    def _regime_aware_fc(ticker, history_df=None, df=None, **kw):
        src = history_df if history_df is not None else df
        c = float(src["close"].iloc[-1])
        recent_range = (float(src["high"].iloc[-24:].max()) - float(src["low"].iloc[-24:].min())) / c
        if recent_range < 0.002:
            return make_forecast_consensus(ticker=ticker, last_close=c, consensus_score=0.55, passes_filter=False, path_snr=0.1)
        return make_forecast_consensus(
            ticker=ticker, last_close=c, consensus_direction="BULLISH", consensus_score=0.82,
            suggested_entry=c, suggested_stop_loss=c - 12.0, suggested_tp1=c + 24.0,
        )

    engine.forecaster = SimpleNamespace(run_100_paths=_regime_aware_fc)
    summary = engine.run_backtest(
        "XAUUSD", full_df.index[0].to_pydatetime(), full_df.index[-1].to_pydatetime(), step_bars=24, sample_count=10, pred_len=12
    )
    assert summary.signals_filtered_by_kronos >= 10
    assert summary.max_drawdown_pct < 25.0

    reg_fn = require_attr(val_mod, "compute_regime_breakdown", "validation")
    breakdown = reg_fn(summary.trade_log)
    assert sum(v["trades"] for v in breakdown.values()) == summary.trades_executed


def test_T4_03_1000_sim_monte_carlo_plus_2x_cost_stress(monkeypatch):
    """T4-03: Realistic multi-trade backtest log executes 1,000 MC sims + 1.5x/2.0x cost stress cleanly."""
    eng_mod = require_module("modules.backtester.dukascopy_engine")
    val_mod = require_module("modules.backtester.validation")

    df = generate_ohlcv_df(n_bars=900, start="2025-01-01T00:00:00Z", base_price=2400.0, drift=0.0005, volatility=0.003, spread=0.30, seed=33)
    _setup_dukascopy_stub(monkeypatch, df, spread=0.30)

    engine = eng_mod.DukascopyBacktestEngine(initial_capital=100000.0, risk_per_trade_pct=0.01)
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
        "XAUUSD", df.index[0].to_pydatetime(), df.index[-1].to_pydatetime(), step_bars=24, sample_count=10, pred_len=12
    )
    assert summary.trades_executed >= 25

    mc = val_mod.run_monte_carlo_validation(summary.trade_log, n_simulations=1000, seed=42)
    d = mc if isinstance(mc, dict) else vars(mc)
    assert d["n_simulations"] == 1000
    assert d["dd_50_pct"] <= d["dd_95_pct"] <= d["dd_99_pct"]
    assert 0.0 <= d["prob_negative_return"] <= 1.0

    stress = val_mod.run_cost_stress_test(summary.trade_log, multipliers=[1.0, 1.5, 2.0], base_cost_per_trade=30.0)
    assert stress[2.0]["net_pnl"] < stress[1.0]["net_pnl"]
    assert stress[2.0]["profit_factor"] <= stress[1.0]["profit_factor"]


def test_T4_04_live_overnight_dry_run_5_asset_universe(monkeypatch, tiny_kronos_model_pair, isolated_workspace: Path):
    """
    T4-04: Live overnight dry-run pipeline across 5-asset universe (`XAUUSD`, `EURUSD`, `SPY`, `NVDA`, `BTCUSD`)
    using real `KronosPathForecaster`, `TradingCommittee`, and `RiskAndOrderManager`.
    """
    pipe_mod = require_module("scripts.run_pipeline")
    import requests
    import yfinance as yf

    rss_xml = b"""<?xml version="1.0" encoding="UTF-8"?>
    <rss version="2.0"><channel>
      <item><title>XAUUSD and EURUSD steady ahead of central bank speakers</title><description>FX</description></item>
      <item><title>SPY and NVDA climb on semiconductor earnings strength</title><description>Equities</description></item>
      <item><title>BTCUSD climbs on sustained institutional ETF demand</title><description>Crypto</description></item>
    </channel></rss>"""
    monkeypatch.setattr(requests, "get", lambda *a, **kw: SimpleNamespace(status_code=200, content=rss_xml))

    bars = generate_ohlcv_df(n_bars=180, start="2025-04-01T00:00:00Z", base_price=2400.0, drift=0.001, volatility=0.0015, spread=0.30, seed=42)
    _setup_dukascopy_stub(monkeypatch, bars, spread=0.30)
    monkeypatch.setattr(yf, "download", lambda *a, **kw: bars[["open", "high", "low", "close", "volume"]].copy())

    run_fn = require_attr(pipe_mod, "run_overnight_pipeline", "run_pipeline")
    run_fn(tickers=["XAUUSD", "EURUSD", "SPY", "NVDA", "BTCUSD"], sample_count=8, pred_len=6, dry_run=True)

    briefs = list(isolated_workspace.glob("morning_brief_*.txt"))
    assert len(briefs) == 1
    brief_text = briefs[0].read_text(encoding="utf-8")
    assert "THE WORLD IN 5 LINES" in brief_text


def test_T4_05_cascading_outage_resilience_no_silent_synthetic_poisoning(monkeypatch, make_fake_alpaca, isolated_workspace: Path):
    """
    T4-05: Cascading network outage test:
    (a) `load_historical_data(..., allow_synthetic=False)` raises `RuntimeError` on Dukascopy outage;
    (b) `run_scout` degrades safely on Finnhub 503 + RSS failure;
    (c) live pipeline skips failed ticker without fabricating prices while processing healthy ticker;
    (d) Alpaca `submit_order` timeout records local journal safely without crashing.
    """
    dl = require_module("modules.backtester.data_loader")
    scout_mod = require_module("modules.world_monitor.scout")
    pipe_mod = require_module("scripts.run_pipeline")
    fc_mod = require_module("modules.kronos_engine.forecaster")
    risk_mod = require_module("modules.execution.risk_and_order")
    from config.settings import AlpacaConfig, RiskConfig, WorldMonitorConfig
    import dukascopy_python
    import requests
    import yfinance as yf

    # (a) Dukascopy outage -> RuntimeError (zero silent synthetic)
    monkeypatch.setattr(dukascopy_python, "fetch_candles", lambda *a, **kw: (_ for _ in ()).throw(ConnectionError("outage")))
    with pytest.raises(RuntimeError):
        dl.load_historical_data(
            "XAUUSD",
            datetime(2025, 1, 6, tzinfo=timezone.utc),
            datetime(2025, 1, 8, tzinfo=timezone.utc),
            use_cache=False,
            allow_synthetic=False,
        )

    # (b) Finnhub 503 + RSS failure -> clean bounded MacroBrief
    monkeypatch.setattr(requests, "get", lambda *a, **kw: SimpleNamespace(status_code=503, content=b""))
    brief = scout_mod.WorldMonitorScout(WorldMonitorConfig(api_key=None, finnhub_api_key="k")).run_scout(tickers=["XAUUSD", "SPY"])
    assert 0.0 <= brief.geopolitical_risk_score <= 1.0

    # (c) Partial live outage: BAD_ASSET fails, NVDA succeeds via yfinance
    rss_xml = b"""<?xml version="1.0" encoding="UTF-8"?>
    <rss version="2.0"><channel>
      <item><title>NVDA and BAD_ASSET earnings catalysts dominate session</title><description>Equities</description></item>
    </channel></rss>"""
    monkeypatch.setattr(requests, "get", lambda *a, **kw: SimpleNamespace(status_code=200, content=rss_xml))
    good_nvda = generate_ohlcv_df(n_bars=160, start="2025-04-01T00:00:00Z", base_price=120.0)
    monkeypatch.setattr(
        yf,
        "download",
        lambda sym, *a, **kw: pd.DataFrame() if "BAD_ASSET" in str(sym) else good_nvda[["open", "high", "low", "close", "volume"]].copy(),
    )
    processed = []

    def _fc_spy(self, ticker, *a, **kw):
        processed.append(ticker)
        return make_forecast_consensus(ticker=ticker, last_close=120.0, consensus_score=0.85, passes_filter=True)

    monkeypatch.setattr(fc_mod.KronosPathForecaster, "run_100_paths", _fc_spy)
    pipe_mod.run_overnight_pipeline(tickers=["BAD_ASSET", "NVDA"], sample_count=5, pred_len=6, dry_run=True)
    assert "NVDA" in processed and "BAD_ASSET" not in processed

    # (d) Alpaca submit timeout does not crash and writes staged journal safely
    fake_client = make_fake_alpaca(submit_error=TimeoutError("Alpaca timeout"))
    monkeypatch.setattr("alpaca.trading.client.TradingClient", lambda **kw: fake_client)
    mgr = risk_mod.RiskAndOrderManager(RiskConfig(), AlpacaConfig(api_key="k", secret_key="s", paper=True))
    mgr.alpaca_client = fake_client
    prop = _call_committee(
        require_module("modules.trading_agents.committee").TradingCommittee(),
        "NVDA",
        brief,
        make_forecast_consensus(ticker="NVDA", last_close=120.0),
        deterministic=True,
    )
    order = mgr.size_trade(prop)
    if order is None:
        order = make_sized_order(
            ticker="NVDA",
            action="BUY",
            quantity=25.0,
            entry_price=120.0,
            stop_loss=116.0,
            take_profit_1=128.0,
        )
    res = mgr.stage_bracket_orders([order])
    assert len(res) == 1
    assert res[0].status in {"SIMULATED", "STAGED", "ERROR", "FAILED"}
    assert (isolated_workspace / "staged_bracket_orders.json").exists()
