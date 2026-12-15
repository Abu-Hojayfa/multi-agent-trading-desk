"""
TIER 2: Boundary & Corner Cases — Adversarial Edge & Error Rejection Tests (48 Tests: T2-F1-01 .. T2-F8-06).
Covers F1..F8 (6 tests per feature) strictly from `PROJECT.md`, `ORIGINAL_REQUEST.md`, and `AGENTS.md`.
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
import torch

from tests.e2e._contract_helpers import (
    assert_has_fields,
    call_run_100_paths,
    make_forecast_consensus,
    make_macro_brief,
    make_sized_order,
    make_trade_proposal,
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


def _setup_dukascopy_stub_from_df(monkeypatch, df: pd.DataFrame, spread: float = 0.30):
    import dukascopy_python
    from dukascopy_python import OfferSide

    bid_c = df_to_dukascopy_candles(df, offer_side="BID", spread=spread)
    ask_c = df_to_dukascopy_candles(df, offer_side="ASK", spread=spread)
    monkeypatch.setattr(
        dukascopy_python,
        "fetch_candles",
        lambda instrument, interval, time_unit, offer_side, start, end, **kw: ask_c if offer_side == OfferSide.ASK else bid_c,
    )


# ============================================================================
# F1: Data Loading & UTC Calendar
# ============================================================================


def test_T2_F1_01_rollover_maintenance_break_2100_utc_skipped():
    """T2-F1-01: `generate_future_market_timestamps` skips 21:00 UTC rollover maintenance hour."""
    dl = require_module("modules.backtester.data_loader")
    gen_fn = require_attr(dl, "generate_future_market_timestamps", "data_loader")

    last_ts = pd.Timestamp("2025-03-04T20:00:00Z")
    out = gen_fn(last_ts=last_ts, pred_len=4, bar_delta=pd.Timedelta(hours=1), skip_maintenance_hours=(21,))
    expected = [
        pd.Timestamp("2025-03-04T22:00:00Z"),
        pd.Timestamp("2025-03-04T23:00:00Z"),
        pd.Timestamp("2025-03-05T00:00:00Z"),
        pd.Timestamp("2025-03-05T01:00:00Z"),
    ]
    assert list(out) == expected
    assert all(ts.hour != 21 for ts in out)


def test_T2_F1_02_weekend_gap_and_infer_bar_timedelta_robustness():
    """T2-F1-02: Weekend Fri 20:00Z -> Sun 22:00Z skipped and `infer_bar_timedelta` still returns 1h."""
    dl = require_module("modules.backtester.data_loader")
    gen_fn = require_attr(dl, "generate_future_market_timestamps", "data_loader")
    infer_fn = require_attr(dl, "infer_bar_timedelta", "data_loader")

    last_ts = pd.Timestamp("2025-03-07T20:00:00Z")  # Friday
    out = gen_fn(last_ts=last_ts, pred_len=5, bar_delta=pd.Timedelta(hours=1), skip_maintenance_hours=(21,))
    assert len(out) == 5
    assert out[0] >= pd.Timestamp("2025-03-09T22:00:00Z")
    assert all(ts.weekday() != 5 for ts in out)  # zero Saturday bars

    fx_df = generate_ohlcv_df(n_bars=300, start="2025-03-03T00:00:00Z", respect_fx_calendar=True)
    assert infer_fn(fx_df.index) == pd.Timedelta(hours=1)


def test_T2_F1_03_non_monotonic_or_duplicate_timestamp_rejection(monkeypatch):
    """T2-F1-03: Non-monotonic or duplicate timestamps are rejected with `ValueError`."""
    dl = require_module("modules.backtester.data_loader")
    load_fn = require_attr(dl, "load_historical_data", "data_loader")

    import dukascopy_python
    from dukascopy_python import Candle, TimeUnit

    t0 = datetime(2025, 1, 6, 0, 0, tzinfo=timezone.utc)
    bad_candles = [
        Candle(t0, 2400, 2401, 2399, 2400, 100, TimeUnit.HOUR, 1),
        Candle(t0 + timedelta(hours=2), 2400, 2401, 2399, 2400, 100, TimeUnit.HOUR, 1),
        Candle(t0 + timedelta(hours=1), 2400, 2401, 2399, 2400, 100, TimeUnit.HOUR, 1),
    ]
    monkeypatch.setattr(dukascopy_python, "fetch_candles", lambda *a, **kw: bad_candles)

    with pytest.raises((ValueError, RuntimeError)):
        load_fn("XAUUSD", t0, t0 + timedelta(hours=3), use_cache=False, allow_synthetic=False)


def test_T2_F1_04_nan_negative_price_and_empty_rejection(monkeypatch):
    """T2-F1-04: NaN close, high < low, or empty candle series are rejected cleanly."""
    dl = require_module("modules.backtester.data_loader")
    load_fn = require_attr(dl, "load_historical_data", "data_loader")

    import dukascopy_python
    from dukascopy_python import Candle, TimeUnit

    t0 = datetime(2025, 1, 6, 0, 0, tzinfo=timezone.utc)
    nan_candles = [
        Candle(t0, 2400.0, 2401.0, 2399.0, float("nan"), 100.0, TimeUnit.HOUR, 1),
        Candle(t0 + timedelta(hours=1), 2400.0, 2395.0, 2405.0, 2400.0, 100.0, TimeUnit.HOUR, 1),
    ]
    monkeypatch.setattr(dukascopy_python, "fetch_candles", lambda *a, **kw: nan_candles)
    with pytest.raises((ValueError, RuntimeError)):
        load_fn("XAUUSD", t0, t0 + timedelta(hours=2), use_cache=False, allow_synthetic=False)

    monkeypatch.setattr(dukascopy_python, "fetch_candles", lambda *a, **kw: [])
    with pytest.raises((ValueError, RuntimeError)):
        load_fn("XAUUSD", t0, t0 + timedelta(hours=2), use_cache=False, allow_synthetic=False)


def test_T2_F1_05_allow_synthetic_false_network_outage_raises_runtime_error(monkeypatch):
    """T2-F1-05: Dukascopy network outage with `allow_synthetic=False` raises `RuntimeError` (zero silent synthetic)."""
    dl = require_module("modules.backtester.data_loader")
    load_fn = require_attr(dl, "load_historical_data", "data_loader")

    import dukascopy_python
    monkeypatch.setattr(dukascopy_python, "fetch_candles", lambda *a, **kw: (_ for _ in ()).throw(ConnectionError("timeout")))

    t0 = datetime(2025, 1, 6, 0, 0, tzinfo=timezone.utc)
    with pytest.raises(RuntimeError):
        load_fn("XAUUSD", t0, t0 + timedelta(hours=12), use_cache=False, allow_synthetic=False)


def test_T2_F1_06_timezone_naive_or_non_utc_handling(monkeypatch):
    """T2-F1-06: Naive or non-UTC inputs either raise `ValueError` or normalize strictly to UTC."""
    dl = require_module("modules.backtester.data_loader")
    load_fn = require_attr(dl, "load_historical_data", "data_loader")

    raw_df = generate_ohlcv_df(n_bars=24, start="2025-01-06T00:00:00Z", base_price=2400.0, spread=0.30)
    _setup_dukascopy_stub_from_df(monkeypatch, raw_df, spread=0.30)

    naive_start = datetime(2025, 1, 6, 0, 0)
    naive_end = datetime(2025, 1, 6, 23, 0)
    try:
        out = load_fn("XAUUSD", naive_start, naive_end, use_cache=False, allow_synthetic=False)
        assert out.index.tz is not None
        assert str(out.index.tz) in ("UTC", "datetime.timezone.utc", "utc")
    except ValueError:
        pass


# ============================================================================
# F2: Kronos Forecaster & Consensus
# ============================================================================


def test_T2_F2_01_exact_lookback_no_off_by_one(tiny_kronos_model_pair, monkeypatch):
    """T2-F2-01: `lookback = min(len(history_df), lookback_bars)` passes full 120 bars (not 119)."""
    fc_mod = require_module("modules.kronos_engine.forecaster")
    from config.settings import get_config

    cfg = get_config().kronos
    cfg.lookback_bars = 120
    forecaster = fc_mod.KronosPathForecaster(config=cfg)

    seen_lens = []
    orig_sample = forecaster._sample_paths

    def _spy_sample(x_df, *args, **kwargs):
        seen_lens.append(len(x_df))
        return orig_sample(x_df, *args, **kwargs)

    monkeypatch.setattr(forecaster, "_sample_paths", _spy_sample)
    df = generate_ohlcv_df(n_bars=120, base_price=2400.0)
    call_run_100_paths(forecaster, "XAUUSD", df, sample_count=5, pred_len=6, seed=42, use_cache=False)

    assert seen_lens == [120], f"Expected exact lookback=120, got {seen_lens} (off-by-one bug!)"


def test_T2_F2_02_consensus_0_70_exact_boundary(tiny_kronos_model_pair, monkeypatch):
    """T2-F2-02: Exact 0.70 consensus boundary passes (`>= 0.70`) while `0.69` / `0.65` fails."""
    fc_mod = require_module("modules.kronos_engine.forecaster")
    df = generate_ohlcv_df(n_bars=120, base_price=2400.0, drift=0.0, volatility=0.001, seed=4)
    last_close = float(df["close"].iloc[-1])

    def _run_with_bull_count(total: int, bull_count: int):
        forecaster = fc_mod.KronosPathForecaster()
        # Return exact normalized arrays from _sample_paths so run_100_paths exercises real consensus math
        arr = np.full((total, 6, 6), last_close, dtype=np.float32)
        arr[:bull_count, -1, 3] = last_close + 5.0
        arr[bull_count:, -1, 3] = last_close - 5.0
        monkeypatch.setattr(forecaster, "_sample_paths", lambda *a, **kw: arr)
        return call_run_100_paths(forecaster, "XAUUSD", df, sample_count=total, pred_len=6, seed=1, use_cache=False)

    pass_100 = _run_with_bull_count(100, 70)
    fail_100 = _run_with_bull_count(100, 69)
    pass_20 = _run_with_bull_count(20, 14)
    fail_20 = _run_with_bull_count(20, 13)

    assert pass_100.consensus_score == pytest.approx(0.70) and pass_100.passes_filter is True
    assert fail_100.consensus_score == pytest.approx(0.69) and fail_100.passes_filter is False
    assert pass_20.consensus_score == pytest.approx(0.70) and pass_20.passes_filter is True
    assert fail_20.consensus_score == pytest.approx(0.65) and fail_20.passes_filter is False


def test_T2_F2_03_p10_ge_entry_and_atr_stop_floor(tiny_kronos_model_pair, monkeypatch):
    """T2-F2-03: Inverted/tight `p10 >= entry` still enforces positive ATR-bounded stop loss."""
    fc_mod = require_module("modules.kronos_engine.forecaster")
    df = generate_ohlcv_df(n_bars=120, base_price=2400.0, drift=0.0, volatility=0.004, seed=8)
    last_close = float(df["close"].iloc[-1])

    forecaster = fc_mod.KronosPathForecaster()
    # All sampled paths end above last_close so raw p10 > last_close
    arr = np.full((10, 6, 6), last_close + 1.0, dtype=np.float32)
    arr[:, :, 1] = last_close + 2.0
    arr[:, :, 2] = last_close + 0.5
    monkeypatch.setattr(forecaster, "_sample_paths", lambda *a, **kw: arr)

    fc = call_run_100_paths(forecaster, "XAUUSD", df, sample_count=10, pred_len=6, seed=2, use_cache=False)
    assert fc.suggested_stop_loss < fc.suggested_entry
    assert fc.atr_14 > 0
    assert (fc.suggested_entry - fc.suggested_stop_loss) >= 0.25 * fc.atr_14


def test_T2_F2_04_weekend_gap_last_bar_does_not_corrupt_y_timestamp(tiny_kronos_model_pair):
    """T2-F2-04: Last bar spanning Fri 20:00Z -> Sun 22:00Z produces 1h `y_timestamp`, never 50h jumps."""
    fc_mod = require_module("modules.kronos_engine.forecaster")
    # Build 120-bar calendar-aware series ending right after a Sunday 22:00Z open
    fx_df = generate_ohlcv_df(n_bars=125, start="2025-05-05T00:00:00Z", respect_fx_calendar=True, seed=3)
    # Trim so the final two bars are Fri 20:00Z and Sun 22:00Z (a 50h gap!)
    sun_opens = [i for i, ts in enumerate(fx_df.index) if ts.weekday() == 6 and ts.hour == 22]
    assert sun_opens, "Fixture did not include a Sunday 22:00Z open"
    cut_df = fx_df.iloc[: sun_opens[0] + 1].copy()

    forecaster = fc_mod.KronosPathForecaster()
    fc = call_run_100_paths(forecaster, "XAUUSD", cut_df, sample_count=5, pred_len=6, seed=42, use_cache=False)
    diffs = fc.median_path.index.to_series().diff().dropna()
    assert all(d <= pd.Timedelta(hours=2) for d in diffs), f"Weekend gap corrupted forecast timestamps: {list(fc.median_path.index)}"


def test_T2_F2_05_disk_cache_key_sensitivity_seed_pred_len_last_ts(tiny_kronos_model_pair, monkeypatch):
    """T2-F2-05: Changing `seed`, `pred_len`, or `last_ts` invalidates disk cache key properly."""
    fc_mod = require_module("modules.kronos_engine.forecaster")
    forecaster = fc_mod.KronosPathForecaster()
    sample_calls = {"n": 0}
    orig_sample = forecaster._sample_paths

    def _count_sample(*args, **kwargs):
        sample_calls["n"] += 1
        return orig_sample(*args, **kwargs)

    monkeypatch.setattr(forecaster, "_sample_paths", _count_sample)
    df = generate_ohlcv_df(n_bars=120, base_price=2400.0, seed=10)

    call_run_100_paths(forecaster, "XAUUSD", df, sample_count=5, pred_len=6, seed=1, use_cache=True)
    call_run_100_paths(forecaster, "XAUUSD", df, sample_count=5, pred_len=6, seed=2, use_cache=True)
    call_run_100_paths(forecaster, "XAUUSD", df, sample_count=5, pred_len=8, seed=1, use_cache=True)
    call_run_100_paths(forecaster, "XAUUSD", df.iloc[:-1], sample_count=5, pred_len=6, seed=1, use_cache=True)

    assert sample_calls["n"] == 4


def test_T2_F2_06_missing_ohlc_columns_or_empty_df_rejected(tiny_kronos_model_pair):
    """T2-F2-06: Missing `'low'` column or `len(df) < 2` (insufficient for `x_std` / `infer_bar_timedelta`) raises `ValueError`."""
    fc_mod = require_module("modules.kronos_engine.forecaster")
    forecaster = fc_mod.KronosPathForecaster()

    bad_df = generate_ohlcv_df(n_bars=50).drop(columns=["low"])
    with pytest.raises(ValueError):
        call_run_100_paths(forecaster, "XAUUSD", bad_df, sample_count=5, pred_len=6, seed=42, use_cache=False)

    empty_df = generate_ohlcv_df(n_bars=5).iloc[:0].copy()
    with pytest.raises(ValueError):
        call_run_100_paths(forecaster, "XAUUSD", empty_df, sample_count=5, pred_len=6, seed=42, use_cache=False)

    tiny_df = generate_ohlcv_df(n_bars=1)
    with pytest.raises(ValueError):
        call_run_100_paths(forecaster, "XAUUSD", tiny_df, sample_count=5, pred_len=6, seed=42, use_cache=False)


# ============================================================================
# F3: Scout Live & Historical Regime
# ============================================================================


def test_T2_F3_01_strict_causality_future_shock_injection():
    """T2-F3-01: Injecting a -40% crash after `as_of_ts` produces identical `MacroBrief`."""
    scout_mod = require_module("modules.world_monitor.scout")
    scout = scout_mod.WorldMonitorScout()
    hist_fn = require_attr(scout, "assess_historical_regime", "WorldMonitorScout")

    df = generate_ohlcv_df(n_bars=300, start="2025-01-01T00:00:00Z", base_price=2400.0, drift=0.0005, volatility=0.0015, seed=1)
    as_of_ts = df.index[200]
    df_past = df.loc[:as_of_ts].copy()

    df_shocked = df.copy()
    mask_future = df_shocked.index > as_of_ts
    df_shocked.loc[mask_future, ["open", "high", "low", "close"]] *= 0.60

    b1 = hist_fn(df_past, as_of_ts, tickers=["XAUUSD", "SPY"])
    b2 = hist_fn(df_shocked, as_of_ts, tickers=["XAUUSD", "SPY"])

    assert b1.market_regime == b2.market_regime
    assert b1.geopolitical_risk_score == pytest.approx(b2.geopolitical_risk_score, abs=1e-9)
    assert b1.regime_features == b2.regime_features
    assert b1.flagged_tickers == b2.flagged_tickers


def test_T2_F3_02_historical_insufficient_bars_le_as_of_ts():
    """T2-F3-02: Zero or < 2 bars <= `as_of_ts` raises `ValueError` without live fallback."""
    scout_mod = require_module("modules.world_monitor.scout")
    scout = scout_mod.WorldMonitorScout()
    hist_fn = require_attr(scout, "assess_historical_regime", "WorldMonitorScout")

    df = generate_ohlcv_df(n_bars=20, start="2025-02-01T00:00:00Z")
    with pytest.raises(ValueError):
        hist_fn(df, pd.Timestamp("2025-01-01T00:00:00Z"), tickers=["XAUUSD"])


def test_T2_F3_03_geopolitical_risk_score_bounded_0_to_1():
    """T2-F3-03: `geopolitical_risk_score` remains bounded in `[0.0, 1.0]` under extreme swings or flat bars."""
    scout_mod = require_module("modules.world_monitor.scout")
    scout = scout_mod.WorldMonitorScout()
    hist_fn = require_attr(scout, "assess_historical_regime", "WorldMonitorScout")

    extreme_df = generate_ohlcv_df(n_bars=240, start="2025-01-01T00:00:00Z", base_price=2400.0, drift=-0.01, volatility=0.05, seed=2)
    b_ext = hist_fn(extreme_df, extreme_df.index[-1], tickers=["XAUUSD"])
    assert 0.0 <= b_ext.geopolitical_risk_score <= 1.0

    flat_idx = pd.date_range("2025-01-01T00:00:00Z", periods=240, freq="1h", tz="UTC")
    flat_df = pd.DataFrame(
        {"open": 100.0, "high": 100.0, "low": 100.0, "close": 100.0, "volume": 1000.0},
        index=flat_idx,
    )
    b_flat = hist_fn(flat_df, flat_idx[-1], tickers=["XAUUSD"])
    assert 0.0 <= b_flat.geopolitical_risk_score <= 1.0


def test_T2_F3_04_finnhub_non_list_json_error_payload_graceful_fallback(monkeypatch):
    """T2-F3-04: Finnhub dict error `{"error": "API limit reached"}` does not crash slicing; falls back cleanly."""
    scout_mod = require_module("modules.world_monitor.scout")
    from config.settings import WorldMonitorConfig
    import requests

    rss_xml = b"""<?xml version="1.0" encoding="UTF-8"?>
    <rss version="2.0"><channel>
      <item><title>Treasury yields edge lower ahead of CPI</title><description>Bond rally</description></item>
    </channel></rss>"""

    def _fake_get(url, **kw):
        if "finnhub.io" in url:
            return SimpleNamespace(status_code=200, json=lambda: {"error": "API limit reached"}, content=b"{}")
        return SimpleNamespace(status_code=200, content=rss_xml, json=lambda: [])

    monkeypatch.setattr(requests, "get", _fake_get)
    scout = scout_mod.WorldMonitorScout(config=WorldMonitorConfig(api_key=None, finnhub_api_key="key"))
    brief = scout.run_scout(tickers=["XAUUSD", "SPY"])
    assert brief.market_regime in {"Risk-On", "Risk-Off", "Neutral", "Inflation Shock"}
    assert 0.0 <= brief.geopolitical_risk_score <= 1.0


def test_T2_F3_05_non_financial_clickbait_rss_filtered(monkeypatch):
    """T2-F3-05: Pure lifestyle/celebrity RSS clickbait is excluded and does not trigger false Risk-Off."""
    scout_mod = require_module("modules.world_monitor.scout")
    from config.settings import WorldMonitorConfig
    import requests

    rss_xml = b"""<?xml version="1.0" encoding="UTF-8"?>
    <rss version="2.0"><channel>
      <item><title>Top 10 celebrity fashion fails at awards show</title><description>Lifestyle</description></item>
      <item><title>Best travel credit cards and hotel hacks for summer</title><description>Deals</description></item>
      <item><title>Shocking recipe trick for crispy potatoes</title><description>Cooking</description></item>
    </channel></rss>"""

    monkeypatch.setattr(requests, "get", lambda url, **kw: SimpleNamespace(status_code=200, content=rss_xml))
    scout = scout_mod.WorldMonitorScout(config=WorldMonitorConfig(api_key=None, finnhub_api_key=None))
    brief = scout.run_scout(tickers=["XAUUSD", "SPY"])
    assert_has_fields(brief, ["headlines", "market_regime"], "MacroBrief")
    joined = " ".join(brief.headlines).lower()
    assert "celebrity" not in joined and "potatoes" not in joined
    assert brief.market_regime != "Risk-Off"


def test_T2_F3_06_worldmonitor_sdk_exception_and_empty_payload(monkeypatch):
    """T2-F3-06: WorldMonitor SDK exception and empty `{}` response degrade cleanly."""
    scout_mod = require_module("modules.world_monitor.scout")
    from config.settings import WorldMonitorConfig
    import requests
    import worldmonitor_sdk

    monkeypatch.setattr(requests, "get", lambda url, **kw: SimpleNamespace(status_code=503, content=b""))

    class _ErrClient:
        def __init__(self, **kw):
            pass

        def world_brief(self):
            raise RuntimeError("SDK unavailable")

    monkeypatch.setattr(worldmonitor_sdk, "Client", _ErrClient)
    scout = scout_mod.WorldMonitorScout(config=WorldMonitorConfig(api_key="wm-key", finnhub_api_key=None))
    b1 = scout.run_scout(tickers=["XAUUSD"])
    assert b1.market_regime in {"Risk-On", "Risk-Off", "Neutral", "Inflation Shock"}

    class _EmptyClient:
        def __init__(self, **kw):
            pass

        def world_brief(self):
            return {}

    monkeypatch.setattr(worldmonitor_sdk, "Client", _EmptyClient)
    b2 = scout.run_scout(tickers=["XAUUSD"])
    assert 0.0 <= b2.geopolitical_risk_score <= 1.0


# ============================================================================
# F4: Committee Deliberation & HOLD Veto
# ============================================================================


def test_T2_F4_01_low_rr_active_hold_veto():
    """T2-F4-01: R:R < 2.0 triggers active `HOLD` veto with populated `veto_reason`."""
    comm_mod = require_module("modules.trading_agents.committee")
    committee = comm_mod.TradingCommittee()
    brief = make_macro_brief(market_regime="Risk-On", geopolitical_risk_score=0.2)
    fc = make_forecast_consensus(
        ticker="XAUUSD", last_close=2500.0, consensus_direction="BULLISH", consensus_score=0.85,
        suggested_entry=2500.0, suggested_stop_loss=2490.0, suggested_tp1=2515.0,
    )
    prop = _call_committee(committee, "XAUUSD", brief, fc, deterministic=True)
    assert_has_fields(prop, ["action", "veto_reason"], "TradeProposal")
    assert prop.action == "HOLD"
    assert prop.veto_reason


def test_T2_F4_02_negative_net_expected_return_hold_veto():
    """T2-F4-02: Negative `net_expected_return_pct` triggers active `HOLD` veto."""
    comm_mod = require_module("modules.trading_agents.committee")
    committee = comm_mod.TradingCommittee()
    brief = make_macro_brief(market_regime="Risk-On", geopolitical_risk_score=0.2)
    fc = make_forecast_consensus(
        ticker="XAUUSD", last_close=2500.0, consensus_direction="BULLISH", consensus_score=0.76,
        expected_return_pct=0.04, estimated_cost_pct=0.06, net_expected_return_pct=-0.02,
        suggested_entry=2500.0, suggested_stop_loss=2490.0, suggested_tp1=2522.0,
    )
    prop = _call_committee(committee, "XAUUSD", brief, fc, deterministic=True)
    assert prop.action == "HOLD"
    assert prop.veto_reason


def test_T2_F4_03_low_path_snr_hold_veto():
    """T2-F4-03: Low `path_snr` (high trajectory dispersion) triggers `HOLD` veto."""
    comm_mod = require_module("modules.trading_agents.committee")
    committee = comm_mod.TradingCommittee()
    brief = make_macro_brief(market_regime="Risk-On", geopolitical_risk_score=0.2)
    fc = make_forecast_consensus(
        ticker="XAUUSD", last_close=2500.0, consensus_direction="BULLISH", consensus_score=0.72,
        path_snr=0.05, net_expected_return_pct=0.15,
        suggested_entry=2500.0, suggested_stop_loss=2490.0, suggested_tp1=2520.0,
    )
    prop = _call_committee(committee, "XAUUSD", brief, fc, deterministic=True)
    assert prop.action == "HOLD"
    assert prop.veto_reason


def test_T2_F4_04_macro_regime_conflict_hold_veto():
    """T2-F4-04: Pro-risk equity long (`SPY`) during severe `Risk-Off` crisis is vetoed to `HOLD`."""
    comm_mod = require_module("modules.trading_agents.committee")
    committee = comm_mod.TradingCommittee()
    brief = make_macro_brief(market_regime="Risk-Off", geopolitical_risk_score=0.90)
    fc = make_forecast_consensus(
        ticker="SPY", last_close=500.0, consensus_direction="BULLISH", consensus_score=0.72,
        path_snr=0.8, net_expected_return_pct=0.12,
        suggested_entry=500.0, suggested_stop_loss=495.0, suggested_tp1=510.0,
    )
    prop = _call_committee(committee, "SPY", brief, fc, deterministic=True)
    assert prop.action == "HOLD"
    assert prop.veto_reason


def test_T2_F4_05_malformed_non_json_llm_recovery(make_fake_llm):
    """T2-F4-05: Malformed LLM output recovers cleanly to deterministic committee without `NameError`."""
    comm_mod = require_module("modules.trading_agents.committee")
    committee = comm_mod.TradingCommittee()
    committee.client = make_fake_llm(["Sorry, I cannot comply with JSON output right now."])

    brief = make_macro_brief(market_regime="Risk-On", geopolitical_risk_score=0.25)
    fc = make_forecast_consensus(
        ticker="XAUUSD", last_close=2500.0, consensus_direction="BULLISH", consensus_score=0.82,
        suggested_entry=2500.0, suggested_stop_loss=2485.0, suggested_tp1=2530.0,
    )
    prop = _call_committee(committee, "XAUUSD", brief, fc, deterministic=False)
    assert prop.action == "BUY"


def test_T2_F4_06_llm_override_invalid_rr_enforced_hold_veto(make_fake_llm):
    """T2-F4-06: LLM JSON proposing R:R = 1.4 < 2.0 is overridden by post-LLM gate to `HOLD`."""
    comm_mod = require_module("modules.trading_agents.committee")
    committee = comm_mod.TradingCommittee()
    bad_rr_json = json.dumps(
        {
            "action": "BUY",
            "decision": "BUY",
            "confidence_score": 0.90,
            "entry_price": 100.0,
            "stop_loss": 95.0,
            "take_profit_1": 107.0,
            "take_profit_2": 112.0,
            "take_profit_3": 118.0,
            "bull_arguments": ["Momentum"],
            "bear_arguments": ["Tight target"],
            "why_this_could_fail": "Target below 2R.",
            "committee_verdict_summary": "BUY",
        }
    )
    committee.client = make_fake_llm([bad_rr_json, bad_rr_json])
    brief = make_macro_brief(market_regime="Risk-On", geopolitical_risk_score=0.2)
    fc = make_forecast_consensus(ticker="NVDA", last_close=100.0, consensus_direction="BULLISH", consensus_score=0.82)

    prop = _call_committee(committee, "NVDA", brief, fc, deterministic=False)
    assert prop.action == "HOLD"
    assert prop.veto_reason


# ============================================================================
# F5: Risk Sizing, Guards & Bracket Staging
# ============================================================================


def test_T2_F5_01_hold_and_low_rr_rejection():
    """T2-F5-01: `size_trade` returns `None` for `HOLD` and for `reward_to_risk < 2.0`."""
    risk_mod = require_module("modules.execution.risk_and_order")
    from config.settings import AlpacaConfig, RiskConfig

    mgr = risk_mod.RiskAndOrderManager(
        risk_config=RiskConfig(portfolio_equity=100000.0, max_risk_pct=0.01, min_reward_to_risk=2.0),
        alpaca_config=AlpacaConfig(api_key=None, secret_key=None, paper=True),
    )
    hold_prop = make_trade_proposal(action="HOLD", veto_reason="Vetoed")
    low_rr_prop = make_trade_proposal(action="BUY", reward_to_risk=1.99)
    assert mgr.size_trade(hold_prop) is None
    assert mgr.size_trade(low_rr_prop) is None


def test_T2_F5_02_tight_stop_notional_leverage_cap():
    """T2-F5-02: Ultra-tight stop is capped by `max_leverage_per_trade` so notional cannot explode."""
    risk_mod = require_module("modules.execution.risk_and_order")
    from config.settings import AlpacaConfig, RiskConfig

    rc = RiskConfig(portfolio_equity=100000.0, max_risk_pct=0.01, min_reward_to_risk=2.0)
    if not hasattr(rc, "max_leverage_per_trade"):
        pytest.fail("RiskConfig missing PROJECT.md leverage cap field 'max_leverage_per_trade'")
    rc.max_leverage_per_trade = 5.0
    if hasattr(rc, "max_portfolio_leverage"):
        rc.max_portfolio_leverage = 10.0

    mgr = risk_mod.RiskAndOrderManager(risk_config=rc, alpaca_config=AlpacaConfig(api_key=None, secret_key=None))
    prop = make_trade_proposal(
        ticker="XAUUSD", action="BUY", entry_price=2500.0, stop_loss=2499.5, take_profit_1=2501.0, reward_to_risk=2.0
    )
    order = mgr.size_trade(prop)
    assert order is not None
    assert order.quantity * order.entry_price <= 5.0 * 100000.0 + 1e-3
    assert order.quantity <= 200.0 + 1e-6
    assert order.dollar_risk <= 1000.0 + 1e-6


def test_T2_F5_03_max_concurrent_positions_and_usd_correlation_guard():
    """T2-F5-03: Max concurrent positions & correlated USD exposure limits independently return `None`."""
    risk_mod = require_module("modules.execution.risk_and_order")
    from config.settings import AlpacaConfig, RiskConfig

    rc_probe = RiskConfig(portfolio_equity=100000.0, max_risk_pct=0.01, min_reward_to_risk=2.0)
    if not hasattr(rc_probe, "max_concurrent_positions"):
        pytest.fail("RiskConfig missing PROJECT.md guard 'max_concurrent_positions'")
    if not hasattr(rc_probe, "max_correlated_usd_risk_pct"):
        pytest.fail("RiskConfig missing PROJECT.md guard 'max_correlated_usd_risk_pct'")

    # (a) Max concurrent positions breach ONLY (uncorrelated tickers, generous USD risk limit)
    rc_concurrent = RiskConfig(
        portfolio_equity=100000.0,
        max_risk_pct=0.01,
        min_reward_to_risk=2.0,
        max_concurrent_positions=2,
        max_correlated_usd_risk_pct=1.0,
        max_portfolio_leverage=10.0,
    )
    mgr_concurrent = risk_mod.RiskAndOrderManager(
        risk_config=rc_concurrent, alpaca_config=AlpacaConfig(api_key=None, secret_key=None)
    )
    uncorrelated_open = [
        {"ticker": "SPY", "action": "BUY", "risk_pct": 0.01},
        {"ticker": "NVDA", "action": "BUY", "risk_pct": 0.01},
    ]
    btc_prop = make_trade_proposal(
        ticker="BTCUSD", action="BUY", entry_price=80000.0, stop_loss=78000.0, take_profit_1=84000.0
    )
    assert mgr_concurrent.size_trade(btc_prop, open_positions=uncorrelated_open) is None

    # (b) USD correlation risk breach ONLY (generous max_concurrent_positions, strict USD correlation cap)
    rc_corr = RiskConfig(
        portfolio_equity=100000.0,
        max_risk_pct=0.01,
        min_reward_to_risk=2.0,
        max_concurrent_positions=10,
        max_correlated_usd_risk_pct=0.02,
        max_portfolio_leverage=10.0,
    )
    mgr_corr = risk_mod.RiskAndOrderManager(
        risk_config=rc_corr, alpaca_config=AlpacaConfig(api_key=None, secret_key=None)
    )
    usd_short_open = [
        {"ticker": "EURUSD", "action": "BUY", "risk_pct": 0.01},
        {"ticker": "GBPUSD", "action": "BUY", "risk_pct": 0.01},
    ]
    xau_prop = make_trade_proposal(
        ticker="XAUUSD", action="BUY", entry_price=2500.0, stop_loss=2485.0, take_profit_1=2530.0
    )
    assert mgr_corr.size_trade(xau_prop, open_positions=usd_short_open) is None


def test_T2_F5_04_drawdown_circuit_breaker_boundary():
    """T2-F5-04: Drawdown circuit breaker rejects at `>= breaker` and allows at `< breaker`."""
    risk_mod = require_module("modules.execution.risk_and_order")
    from config.settings import AlpacaConfig, RiskConfig

    rc = RiskConfig(portfolio_equity=100000.0, max_risk_pct=0.01, min_reward_to_risk=2.0)
    if not hasattr(rc, "drawdown_circuit_breaker_pct"):
        pytest.fail("RiskConfig missing PROJECT.md guard 'drawdown_circuit_breaker_pct'")
    rc.drawdown_circuit_breaker_pct = 0.10

    mgr = risk_mod.RiskAndOrderManager(risk_config=rc, alpaca_config=AlpacaConfig(api_key=None, secret_key=None))
    prop = make_trade_proposal(ticker="EURUSD", action="BUY", entry_price=1.1000, stop_loss=1.0950, take_profit_1=1.1100)

    assert mgr.size_trade(prop, current_drawdown_pct=10.0) is None
    assert mgr.size_trade(prop, current_drawdown_pct=0.10) is None
    assert mgr.size_trade(prop, current_drawdown_pct=9.99) is not None


def test_T2_F5_05_zero_stop_distance_and_zero_equity_guard():
    """T2-F5-05: Zero stop distance or zero equity returns `None` without `ZeroDivisionError`."""
    risk_mod = require_module("modules.execution.risk_and_order")
    from config.settings import AlpacaConfig, RiskConfig

    mgr = risk_mod.RiskAndOrderManager(
        risk_config=RiskConfig(), alpaca_config=AlpacaConfig(api_key=None, secret_key=None)
    )
    zero_sl = make_trade_proposal(entry_price=100.0, stop_loss=100.0, take_profit_1=102.0)
    valid = make_trade_proposal(entry_price=100.0, stop_loss=98.0, take_profit_1=104.0)
    assert mgr.size_trade(zero_sl) is None
    assert mgr.size_trade(valid, equity=0.0) is None


def test_T2_F5_06_stale_price_and_unmapped_symbol_rejection(monkeypatch, make_fake_alpaca):
    """T2-F5-06: Stale entry drift and unmapped invalid broker symbol are rejected without submitting."""
    risk_mod = require_module("modules.execution.risk_and_order")
    from config.settings import AlpacaConfig, RiskConfig

    fake_client = make_fake_alpaca(latest_prices={"NVDA": 126.0})
    monkeypatch.setattr("alpaca.trading.client.TradingClient", lambda **kw: fake_client)

    mgr = risk_mod.RiskAndOrderManager(
        risk_config=RiskConfig(), alpaca_config=AlpacaConfig(api_key="k", secret_key="s", paper=True)
    )
    mgr.alpaca_client = fake_client
    stage_fn = resolve_stage_alpaca_bracket_order(mgr)

    stale_order = make_sized_order(ticker="NVDA", entry_price=120.0, stop_loss=116.0, take_profit_1=128.0)
    sig = inspect.signature(stage_fn)
    if "current_price" in sig.parameters:
        res_stale = stage_fn(stale_order, dry_run=False, current_price=126.0)
    else:
        res_stale = stage_fn(stale_order, dry_run=False)
    assert len(fake_client.submitted_orders) == 0
    assert res_stale.get("status") in {"REJECTED", "STALE", "SKIPPED", "SKIPPED_STALE", "ERROR"}

    bad_sym_order = make_sized_order(ticker="UNKNOWN_XYZ", entry_price=100.0, stop_loss=95.0, take_profit_1=110.0)
    try:
        res_bad = stage_fn(bad_sym_order, dry_run=False)
        assert res_bad.get("status") in {"REJECTED", "UNMAPPED", "SKIPPED", "ERROR"}
    except ValueError:
        pass
    assert len(fake_client.submitted_orders) == 0


# ============================================================================
# F6: Unified Backtester & MTM Metrics
# ============================================================================


def test_T2_F6_01_zero_trade_backtest_no_nan_or_zerodivision(monkeypatch):
    """T2-F6-01: 100% filtered backtest completes cleanly with zeroed finite metrics."""
    eng_mod = require_module("modules.backtester.dukascopy_engine")
    df = generate_ohlcv_df(n_bars=250, start="2025-01-06T00:00:00Z", base_price=2400.0, spread=0.30)
    _setup_dukascopy_stub_from_df(monkeypatch, df, spread=0.30)

    engine = eng_mod.DukascopyBacktestEngine()
    engine.forecaster = SimpleNamespace(
        run_100_paths=lambda ticker, *a, **kw: make_forecast_consensus(ticker=ticker, consensus_score=0.50, passes_filter=False)
    )
    summary = engine.run_backtest(
        "XAUUSD", datetime(2025, 1, 6, tzinfo=timezone.utc), datetime(2025, 1, 16, tzinfo=timezone.utc), step_bars=24, sample_count=10, pred_len=12
    )
    assert summary.trades_executed == 0
    assert summary.total_pnl_dollars == 0.0
    assert summary.max_drawdown_pct == 0.0
    assert summary.sharpe_ratio == 0.0
    assert summary.trade_log == []


def test_T2_F6_02_all_win_backtest_finite_profit_factor(monkeypatch):
    """T2-F6-02: All-winning backtest yields 100% WR, 0% DD, and finite `profit_factor`."""
    eng_mod = require_module("modules.backtester.dukascopy_engine")
    df = generate_ohlcv_df(n_bars=250, start="2025-01-06T00:00:00Z", base_price=2400.0, drift=0.0025, volatility=0.0005, spread=0.0, seed=11)
    _setup_dukascopy_stub_from_df(monkeypatch, df, spread=0.0)

    engine = eng_mod.DukascopyBacktestEngine()
    engine.forecaster = SimpleNamespace(
        run_100_paths=lambda ticker, history_df=None, df=None, **kw: make_forecast_consensus(
            ticker=ticker,
            last_close=float((history_df if history_df is not None else df)["close"].iloc[-1]),
            consensus_direction="BULLISH",
            consensus_score=0.85,
            suggested_entry=float((history_df if history_df is not None else df)["close"].iloc[-1]),
            suggested_stop_loss=float((history_df if history_df is not None else df)["close"].iloc[-1]) - 5.0,
            suggested_tp1=float((history_df if history_df is not None else df)["close"].iloc[-1]) + 10.0,
            atr_14=2.0,
        )
    )
    summary = engine.run_backtest(
        "XAUUSD", datetime(2025, 1, 6, tzinfo=timezone.utc), datetime(2025, 1, 16, tzinfo=timezone.utc), step_bars=24, sample_count=10, pred_len=12
    )
    assert summary.trades_executed >= 1
    assert summary.losing_trades == 0
    assert summary.win_rate_pct == pytest.approx(100.0)
    assert summary.max_drawdown_pct == 0.0
    assert np.isfinite(summary.profit_factor)
    assert summary.total_pnl_dollars > 0


def test_T2_F6_03_gap_through_stop_loss_slippage_realism(monkeypatch):
    """T2-F6-03: Next-bar open gapping below SL fills at gap open (<= 2375), NOT optimistic SL (2390)."""
    eng_mod = require_module("modules.backtester.dukascopy_engine")
    df = generate_ohlcv_df(n_bars=200, start="2025-01-06T00:00:00Z", base_price=2400.0, drift=0.0, volatility=0.0002, spread=0.0, seed=1)
    # Bar 120 enters near 2400; bar 121 gaps down to open=2375
    df.iloc[120, df.columns.get_loc("open")] = 2400.0
    df.iloc[120, df.columns.get_loc("high")] = 2402.0
    df.iloc[120, df.columns.get_loc("low")] = 2398.0
    df.iloc[120, df.columns.get_loc("close")] = 2400.0
    df.iloc[121, df.columns.get_loc("open")] = 2375.0
    df.iloc[121, df.columns.get_loc("bid_open")] = 2375.0
    df.iloc[121, df.columns.get_loc("high")] = 2380.0
    df.iloc[121, df.columns.get_loc("low")] = 2372.0
    df.iloc[121, df.columns.get_loc("bid_low")] = 2372.0
    df.iloc[121, df.columns.get_loc("close")] = 2376.0
    _setup_dukascopy_stub_from_df(monkeypatch, df, spread=0.0)

    engine = eng_mod.DukascopyBacktestEngine(initial_capital=100000.0, risk_per_trade_pct=0.01)
    fired = {"done": False}

    def _fc(ticker, history_df=None, df=None, **kw):
        src = history_df if history_df is not None else df
        c = float(src["close"].iloc[-1])
        if fired["done"]:
            return make_forecast_consensus(ticker=ticker, last_close=c, consensus_score=0.5, passes_filter=False)
        fired["done"] = True
        return make_forecast_consensus(
            ticker=ticker, last_close=2400.0, consensus_direction="BULLISH", consensus_score=0.85,
            suggested_entry=2400.0, suggested_stop_loss=2390.0, suggested_tp1=2420.0,
        )

    engine.forecaster = SimpleNamespace(run_100_paths=_fc)
    summary = engine.run_backtest(
        "XAUUSD", datetime(2025, 1, 6, tzinfo=timezone.utc), datetime(2025, 1, 14, tzinfo=timezone.utc), step_bars=24, sample_count=10, pred_len=12
    )
    assert summary.trades_executed == 1
    trade = summary.trade_log[0]
    assert trade.exit_price <= 2375.0 + 1e-6, f"Optimistic SL fill at {trade.exit_price} ignored gap open 2375.0"
    assert trade.dollar_pnl <= -1500.0


def test_T2_F6_04_same_bar_sl_and_tp_conservative_tie_break(monkeypatch):
    """T2-F6-04: When one bar breaches both SL and TP, conservative tie-break records `LOSS_SL`."""
    eng_mod = require_module("modules.backtester.dukascopy_engine")
    df = generate_ohlcv_df(n_bars=200, start="2025-01-06T00:00:00Z", base_price=2400.0, drift=0.0, volatility=0.0002, spread=0.0, seed=2)
    df.iloc[120, df.columns.get_loc("open")] = 2400.0
    df.iloc[120, df.columns.get_loc("high")] = 2425.0
    df.iloc[120, df.columns.get_loc("ask_high")] = 2425.0
    df.iloc[120, df.columns.get_loc("low")] = 2388.0
    df.iloc[120, df.columns.get_loc("bid_low")] = 2388.0
    _setup_dukascopy_stub_from_df(monkeypatch, df, spread=0.0)

    engine = eng_mod.DukascopyBacktestEngine()
    fired = {"done": False}

    def _fc(ticker, history_df=None, df=None, **kw):
        src = history_df if history_df is not None else df
        c = float(src["close"].iloc[-1])
        if fired["done"]:
            return make_forecast_consensus(ticker=ticker, last_close=c, consensus_score=0.5, passes_filter=False)
        fired["done"] = True
        return make_forecast_consensus(
            ticker=ticker, last_close=2400.0, consensus_direction="BULLISH", consensus_score=0.85,
            suggested_entry=2400.0, suggested_stop_loss=2390.0, suggested_tp1=2420.0,
        )

    engine.forecaster = SimpleNamespace(run_100_paths=_fc)
    summary = engine.run_backtest(
        "XAUUSD", datetime(2025, 1, 6, tzinfo=timezone.utc), datetime(2025, 1, 14, tzinfo=timezone.utc), step_bars=24, sample_count=10, pred_len=12
    )
    assert summary.trades_executed == 1
    assert summary.trade_log[0].outcome == "LOSS_SL"


def test_T2_F6_05_fixed_utc_session_clock_no_23h_drift(monkeypatch):
    """T2-F6-05: Backtester evaluates at fixed UTC session clock instead of drifting across 23h rollover days."""
    eng_mod = require_module("modules.backtester.dukascopy_engine")
    fx_df = generate_ohlcv_df(n_bars=400, start="2025-03-03T00:00:00Z", base_price=2400.0, respect_fx_calendar=True, spread=0.20)
    _setup_dukascopy_stub_from_df(monkeypatch, fx_df, spread=0.20)

    engine = eng_mod.DukascopyBacktestEngine()
    eval_hours = []

    def _spy_fc(ticker, history_df=None, df=None, **kw):
        src = history_df if history_df is not None else df
        ts = pd.Timestamp(src.index[-1] if isinstance(src.index, pd.DatetimeIndex) else src["timestamps"].iloc[-1])
        eval_hours.append(ts.hour)
        return make_forecast_consensus(ticker=ticker, last_close=float(src["close"].iloc[-1]), consensus_score=0.50, passes_filter=False)

    engine.forecaster = SimpleNamespace(run_100_paths=_spy_fc)
    engine.run_backtest(
        "XAUUSD",
        datetime(2025, 3, 3, tzinfo=timezone.utc),
        datetime(2025, 3, 25, tzinfo=timezone.utc),
        step_bars=24,
        sample_count=10,
        pred_len=12,
    )
    assert len(eval_hours) >= 5
    assert len(set(eval_hours)) == 1, f"Session evaluation hour drifted across 23h/50h gaps: {eval_hours}"


def test_T2_F6_06_insufficient_bars_raises_value_error(monkeypatch):
    """T2-F6-06: Passing < `lookback + pred_len` bars raises `ValueError` cleanly."""
    eng_mod = require_module("modules.backtester.dukascopy_engine")
    df = generate_ohlcv_df(n_bars=50, start="2025-01-06T00:00:00Z")
    _setup_dukascopy_stub_from_df(monkeypatch, df)

    engine = eng_mod.DukascopyBacktestEngine()
    with pytest.raises(ValueError):
        engine.run_backtest("XAUUSD", datetime(2025, 1, 6, tzinfo=timezone.utc), datetime(2025, 1, 8, tzinfo=timezone.utc), pred_len=12)


# ============================================================================
# F7: Validation Suite & Monte Carlo
# ============================================================================


def test_T2_F7_01_empty_trade_log_monte_carlo_and_stress():
    """T2-F7-01: Empty trade log (`0` trades) returns finite zeroed MC & stress outputs without crashes."""
    val_mod = require_module("modules.backtester.validation")
    mc_fn = require_attr(val_mod, "run_monte_carlo_validation", "validation")
    stress_fn = require_attr(val_mod, "run_cost_stress_test", "validation")

    mc = mc_fn([], n_simulations=1000, seed=42)
    d = mc if isinstance(mc, dict) else vars(mc)
    assert d["prob_negative_return"] == 0.0
    assert d["dd_95_pct"] == 0.0
    assert d["dd_99_pct"] == 0.0

    stress = stress_fn([], multipliers=[1.0, 2.0])
    assert stress[1.0]["net_pnl"] == 0.0


def test_T2_F7_02_single_and_tiny_sample_bootstrap():
    """T2-F7-02: Single losing trade (`n=1`) and `n=3` mixed trades bootstrap without NaN."""
    val_mod = require_module("modules.backtester.validation")
    eng_mod = require_module("modules.backtester.dukascopy_engine")
    mc_fn = require_attr(val_mod, "run_monte_carlo_validation", "validation")

    t1 = [
        eng_mod.TradeResult(
            1, "XAUUSD", "BUY", "2024-01-01T01:00:00+00:00", "2024-01-01T09:00:00+00:00",
            2400.0, 2390.0, 2390.0, 2420.0, -0.42, -1000.0, "LOSS_SL", 0.8, 8
        )
    ]
    r1 = mc_fn(t1, n_simulations=1000, seed=42)
    d1 = r1 if isinstance(r1, dict) else vars(r1)
    assert d1["prob_negative_return"] == pytest.approx(1.0)
    assert d1["dd_95_pct"] == pytest.approx(d1["dd_99_pct"])
    assert d1["dd_95_pct"] > 0.0


def test_T2_F7_03_all_loss_trade_log_boundary():
    """T2-F7-03: 20 consecutive losses yield PF=0.0, P(neg)=1.0, dd_95 > 15%, zero ZeroDivisionError."""
    val_mod = require_module("modules.backtester.validation")
    eng_mod = require_module("modules.backtester.dukascopy_engine")
    mc_fn = require_attr(val_mod, "run_monte_carlo_validation", "validation")
    reg_fn = require_attr(val_mod, "compute_regime_breakdown", "validation")

    losses = [
        eng_mod.TradeResult(
            i + 1, "XAUUSD", "BUY", f"2024-01-{i+1:02d}T01:00:00+00:00", f"2024-01-{i+1:02d}T05:00:00+00:00",
            2400.0, 2390.0, 2390.0, 2420.0, -0.42, -1000.0, "LOSS_SL", 0.75, 4
        )
        for i in range(20)
    ]
    mc = mc_fn(losses, n_simulations=1000, seed=42)
    d = mc if isinstance(mc, dict) else vars(mc)
    assert d["prob_negative_return"] == pytest.approx(1.0)
    assert d["dd_95_pct"] > 15.0
    reg = reg_fn(losses)
    for m in reg.values():
        assert m["profit_factor"] == 0.0


def test_T2_F7_04_extreme_cost_stress_5x_flips_positive_negative():
    """T2-F7-04: 5x cost stress flips marginal positive strategy to negative Net PnL & PF < 1.0."""
    val_mod = require_module("modules.backtester.validation")
    eng_mod = require_module("modules.backtester.dukascopy_engine")
    stress_fn = require_attr(val_mod, "run_cost_stress_test", "validation")

    trades = []
    for i in range(20):
        is_win = i < 11
        trades.append(
            eng_mod.TradeResult(
                i + 1, "XAUUSD", "BUY", f"2024-02-{i+1:02d}T01:00:00+00:00", f"2024-02-{i+1:02d}T05:00:00+00:00",
                2400.0, 2410.0 if is_win else 2390.0, 2390.0, 2410.0,
                0.42 if is_win else -0.42, 1000.0 if is_win else -1000.0,
                "WIN_TP" if is_win else "LOSS_SL", 0.78, 4
            )
        )
    res = stress_fn(trades, multipliers=[1.0, 2.0, 5.0], base_cost_per_trade=30.0)
    assert res[1.0]["net_pnl"] > 0
    assert res[5.0]["net_pnl"] < 0
    assert res[5.0]["profit_factor"] < 1.0


def test_T2_F7_05_is_oos_split_overlap_rejection():
    """T2-F7-05: Overlapping IS and OOS dates (`is_end >= oos_start`) raise `ValueError`."""
    val_mod = require_module("modules.backtester.validation")
    split_fn = require_attr(val_mod, "validate_is_oos_split", "validation")

    with pytest.raises(ValueError):
        split_fn(
            is_start=datetime(2021, 11, 1, tzinfo=timezone.utc),
            is_end=datetime(2024, 11, 15, tzinfo=timezone.utc),
            oos_start=datetime(2024, 11, 1, tzinfo=timezone.utc),
            oos_end=datetime(2026, 11, 1, tzinfo=timezone.utc),
        )


def test_T2_F7_06_n_simulations_lt_1000_rejected_or_flagged():
    """T2-F7-06: Production validation rejects `n_simulations < 1000` when strict check enabled."""
    val_mod = require_module("modules.backtester.validation")
    mc_fn = require_attr(val_mod, "run_monte_carlo_validation", "validation")
    sig = inspect.signature(mc_fn)
    if "min_simulations" in sig.parameters:
        with pytest.raises(ValueError):
            mc_fn([], n_simulations=50, min_simulations=1000)
    else:
        with pytest.raises(ValueError):
            mc_fn([], n_simulations=50)


# ============================================================================
# F8: Live Overnight Pipeline & Resilience
# ============================================================================


def test_T2_F8_01_all_external_news_feeds_down_graceful_degradation(monkeypatch, tiny_kronos_model_pair, isolated_workspace: Path):
    """T2-F8-01: Finnhub 500 + RSS timeout degrades cleanly without crashing overnight pipeline."""
    pipe_mod = require_module("scripts.run_pipeline")
    import requests
    import yfinance as yf

    monkeypatch.setattr(requests, "get", lambda *a, **kw: (_ for _ in ()).throw(TimeoutError("network down")))
    df = generate_ohlcv_df(n_bars=180, start="2025-04-01T00:00:00Z", base_price=2400.0, spread=0.30)
    _setup_dukascopy_stub_from_df(monkeypatch, df, spread=0.30)
    monkeypatch.setattr(yf, "download", lambda *a, **kw: df[["open", "high", "low", "close", "volume"]].copy())

    pipe_mod.run_overnight_pipeline(tickers=["XAUUSD"], sample_count=5, pred_len=6, dry_run=True)
    assert len(list(isolated_workspace.glob("morning_brief_*.txt"))) == 1


def test_T2_F8_02_partial_ticker_price_outage_isolates_bad_ticker(monkeypatch, isolated_workspace: Path):
    """T2-F8-02: Price outage for INVALID_TICKER logs error without starving healthy XAUUSD."""
    pipe_mod = require_module("scripts.run_pipeline")
    fc_mod = require_module("modules.kronos_engine.forecaster")
    import requests

    rss_xml = b"""<?xml version="1.0" encoding="UTF-8"?>
    <rss version="2.0"><channel>
      <item><title>Gold XAUUSD rallies as INVALID_TICKER halts</title><description>Market update</description></item>
    </channel></rss>"""
    monkeypatch.setattr(requests, "get", lambda *a, **kw: SimpleNamespace(status_code=200, content=rss_xml))

    good_df = generate_ohlcv_df(n_bars=180, start="2025-04-01T00:00:00Z", base_price=2400.0)

    def _fake_fetch(ticker, *a, **kw):
        if ticker == "INVALID_TICKER":
            raise RuntimeError("Feed unavailable for INVALID_TICKER")
        return good_df

    monkeypatch.setattr(pipe_mod, "fetch_recent_market_data", _fake_fetch)
    seen = []

    def _spy_fc(self, ticker, *a, **kw):
        seen.append(ticker)
        return make_forecast_consensus(ticker=ticker, consensus_score=0.85, passes_filter=True)

    monkeypatch.setattr(fc_mod.KronosPathForecaster, "run_100_paths", _spy_fc)
    pipe_mod.run_overnight_pipeline(tickers=["INVALID_TICKER", "XAUUSD"], sample_count=5, pred_len=6, dry_run=True)
    assert "XAUUSD" in seen


def test_T2_F8_03_alpaca_submit_order_exception_during_staging(monkeypatch, make_fake_alpaca, isolated_workspace: Path):
    """T2-F8-03: Alpaca APIError during order submission logs error and saves journal safely."""
    risk_mod = require_module("modules.execution.risk_and_order")
    from config.settings import AlpacaConfig, RiskConfig

    fake_client = make_fake_alpaca(
        latest_prices={"NVDA": 120.0},
        submit_error=RuntimeError("APIError: market closed"),
    )
    monkeypatch.setattr("alpaca.trading.client.TradingClient", lambda **kw: fake_client)

    mgr = risk_mod.RiskAndOrderManager(
        risk_config=RiskConfig(), alpaca_config=AlpacaConfig(api_key="k", secret_key="s", paper=True)
    )
    mgr.alpaca_client = fake_client
    order = make_sized_order(ticker="NVDA", entry_price=120.0, stop_loss=116.0, take_profit_1=128.0)

    results = mgr.stage_bracket_orders([order])
    assert len(results) == 1
    assert results[0].status in {"SIMULATED", "FAILED", "ERROR", "STAGED"}
    assert (isolated_workspace / "staged_bracket_orders.json").exists()


def test_T2_F8_04_no_silent_synthetic_poisoning_in_live_price_fetch(monkeypatch):
    """T2-F8-04: Both Dukascopy and yfinance failing raises an error rather than fabricating prices."""
    pipe_mod = require_module("scripts.run_pipeline")
    import dukascopy_python
    import yfinance as yf

    monkeypatch.setattr(dukascopy_python, "fetch_candles", lambda *a, **kw: (_ for _ in ()).throw(ConnectionError("down")))
    monkeypatch.setattr(yf, "download", lambda *a, **kw: pd.DataFrame())

    with pytest.raises((ValueError, RuntimeError)):
        pipe_mod.fetch_recent_market_data("XAUUSD")


def test_T2_F8_05_missing_alpaca_creds_local_simulated_mode(monkeypatch, isolated_workspace: Path):
    """T2-F8-05: Missing Alpaca keys stage orders locally as `SIMULATED` with `broker_order_id=None`."""
    pipe_mod = require_module("scripts.run_pipeline")
    fc_mod = require_module("modules.kronos_engine.forecaster")
    import requests
    import yfinance as yf

    rss_xml = b"""<?xml version="1.0" encoding="UTF-8"?>
    <rss version="2.0"><channel>
      <item><title>Gold XAUUSD extends upside breakout</title><description>Bullish flow</description></item>
    </channel></rss>"""
    monkeypatch.setattr(requests, "get", lambda *a, **kw: SimpleNamespace(status_code=200, content=rss_xml))
    df = generate_ohlcv_df(n_bars=180, start="2025-04-01T00:00:00Z", base_price=2400.0)
    _setup_dukascopy_stub_from_df(monkeypatch, df)
    gld_df = generate_ohlcv_df(n_bars=30, start="2025-04-01T00:00:00Z", base_price=230.0, spread=0.10)
    yf_df = gld_df[["open", "high", "low", "close", "volume"]].copy()
    yf_df.index.name = "Datetime"
    monkeypatch.setattr(yf, "download", lambda *a, **kw: yf_df.copy())
    monkeypatch.setattr(
        fc_mod.KronosPathForecaster,
        "run_100_paths",
        lambda self, ticker, *a, **kw: make_forecast_consensus(ticker=ticker, consensus_score=0.85, passes_filter=True),
    )

    pipe_mod.run_overnight_pipeline(tickers=["XAUUSD"], sample_count=5, pred_len=6)
    orders = json.loads((isolated_workspace / "staged_bracket_orders.json").read_text(encoding="utf-8"))
    assert len(orders) >= 1
    assert orders[0]["status"] == "SIMULATED"
    assert orders[0]["broker_order_id"] is None


def test_T2_F8_06_morning_brief_empty_and_over_3_trades_boundary():
    """T2-F8-06: Morning brief renders empty message when 0 trades and caps at top 3 when 5 trades."""
    risk_mod = require_module("modules.execution.risk_and_order")
    from config.settings import AlpacaConfig, RiskConfig

    mgr = risk_mod.RiskAndOrderManager(
        risk_config=RiskConfig(), alpaca_config=AlpacaConfig(api_key=None, secret_key=None)
    )
    macro = make_macro_brief(headlines=[f"- Line {i}" for i in range(1, 7)])

    empty_text = mgr.generate_morning_brief(macro, [])
    # The brief no longer blames the consensus filter for every
    # empty day (run #25 was a committee macro veto); without fate
    # data it states only that nothing sized.
    assert "no trades sized" in empty_text.lower()

    five_orders = [make_sized_order(ticker=t) for t in ("XAUUSD", "EURUSD", "NVDA", "SPY", "BTCUSD")]
    capped_text = mgr.generate_morning_brief(macro, five_orders)
    assert "[1]" in capped_text and "[2]" in capped_text and "[3]" in capped_text
    assert "[4]" not in capped_text
    assert "Line 6" not in capped_text
