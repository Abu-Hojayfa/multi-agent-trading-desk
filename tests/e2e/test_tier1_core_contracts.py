"""
TIER 1: Feature Coverage — Isolated Core Contract Tests (48 Tests: T1-F1-01 .. T1-F8-06).
Covers F1..F8 (6 tests per feature) strictly from `PROJECT.md`, `ORIGINAL_REQUEST.md`, and `AGENTS.md`.
"""

from __future__ import annotations

import inspect
import json
import runpy
import sys
from datetime import datetime, timedelta, timezone
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from tests.e2e._contract_helpers import (
    CANONICAL_FORECAST_FIELDS,
    CANONICAL_MACRO_FIELDS,
    CANONICAL_PROPOSAL_FIELDS,
    assert_callable_accepts_params,
    assert_has_fields,
    assert_utc_ohlcv_df,
    call_run_100_paths,
    make_forecast_consensus,
    make_macro_brief,
    make_sized_order,
    make_trade_proposal,
    require_attr,
    require_module,
    resolve_stage_alpaca_bracket_order,
)
from tests.e2e.conftest import (
    ROOT,
    df_to_dukascopy_candles,
    generate_ohlcv_df,
    install_tiny_kronos,
)


def _call_committee(committee, ticker: str, macro_brief, forecast, deterministic: bool = True):
    fn = require_attr(committee, "evaluate_candidate", "TradingCommittee")
    sig = inspect.signature(fn)
    if "deterministic" in sig.parameters:
        return fn(ticker, macro_brief, forecast, deterministic=deterministic)
    if "force_deterministic" in sig.parameters:
        return fn(ticker, macro_brief, forecast, force_deterministic=deterministic)
    return fn(ticker, macro_brief, forecast)


def _setup_dukascopy_bid_ask_stub(monkeypatch, df: pd.DataFrame, spread: float = 0.30, counter: dict | None = None):
    import dukascopy_python
    from dukascopy_python import OfferSide

    bid_candles = df_to_dukascopy_candles(df, offer_side="BID", spread=spread)
    ask_candles = df_to_dukascopy_candles(df, offer_side="ASK", spread=spread)

    def _fake_fetch_candles(instrument, interval, time_unit, offer_side, start, end, **kwargs):
        if counter is not None:
            counter["calls"] = counter.get("calls", 0) + 1
        if offer_side == OfferSide.ASK:
            return ask_candles
        return bid_candles

    monkeypatch.setattr(dukascopy_python, "fetch_candles", _fake_fetch_candles)


# ============================================================================
# F1: Data Loading & UTC Calendar (`modules/backtester/data_loader.py`)
# ============================================================================


def test_T1_F1_01_load_historical_data_dual_bid_ask_and_utc_index(monkeypatch):
    """T1-F1-01: Dual BID+ASK schema, UTC ascending monotonic index, zero NaNs."""
    dl = require_module("modules.backtester.data_loader")
    load_fn = require_attr(dl, "load_historical_data", "data_loader")
    assert_callable_accepts_params(
        load_fn,
        ["symbol", "start_utc", "end_utc", "timeframe", "use_cache", "allow_synthetic"],
        "load_historical_data",
    )

    raw_df = generate_ohlcv_df(n_bars=48, start="2025-01-06T00:00:00Z", base_price=2500.0, spread=0.30)
    _setup_dukascopy_bid_ask_stub(monkeypatch, raw_df, spread=0.30)

    start_utc = datetime(2025, 1, 6, 0, 0, tzinfo=timezone.utc)
    end_utc = datetime(2025, 1, 7, 23, 0, tzinfo=timezone.utc)

    out = load_fn("XAUUSD", start_utc, end_utc, timeframe="1h", use_cache=False, allow_synthetic=False)
    assert_utc_ohlcv_df(out, require_bid_ask=True)
    assert len(out) == 48
    assert np.allclose(out["ask_close"] - out["bid_close"], 0.30, atol=1e-6)
    assert np.allclose(out["spread"], 0.30, atol=1e-6)


def test_T1_F1_02_load_historical_data_disk_cache_round_trip(monkeypatch):
    """T1-F1-02: Disk cache hit on second call makes zero network calls and preserves exact frame."""
    dl = require_module("modules.backtester.data_loader")
    load_fn = require_attr(dl, "load_historical_data", "data_loader")

    raw_df = generate_ohlcv_df(n_bars=48, start="2025-02-03T00:00:00Z", base_price=1.0850, spread=0.0002)
    counter = {"calls": 0}
    _setup_dukascopy_bid_ask_stub(monkeypatch, raw_df, spread=0.0002, counter=counter)

    start_utc = datetime(2025, 2, 3, 0, 0, tzinfo=timezone.utc)
    end_utc = datetime(2025, 2, 4, 23, 0, tzinfo=timezone.utc)

    first = load_fn("EURUSD", start_utc, end_utc, timeframe="1h", use_cache=True, allow_synthetic=False)
    assert_utc_ohlcv_df(first, require_bid_ask=True)
    assert counter["calls"] >= 1

    import dukascopy_python

    def _fail_if_called(*args, **kwargs):
        raise RuntimeError("Network fetch must not be invoked on warm disk cache hit")

    monkeypatch.setattr(dukascopy_python, "fetch_candles", _fail_if_called)
    second = load_fn("EURUSD", start_utc, end_utc, timeframe="1h", use_cache=True, allow_synthetic=False)
    pd.testing.assert_frame_equal(first, second)


def test_T1_F1_03_infer_bar_timedelta_1h():
    """T1-F1-03: `infer_bar_timedelta` returns 1h for nominal hourly UTC DatetimeIndex."""
    dl = require_module("modules.backtester.data_loader")
    infer_fn = require_attr(dl, "infer_bar_timedelta", "data_loader")
    idx = pd.date_range("2025-03-03T00:00:00Z", periods=100, freq="1h", tz="UTC")
    assert infer_fn(idx) == pd.Timedelta(hours=1)


def test_T1_F1_04_infer_bar_timedelta_subhourly_5m_15m():
    """T1-F1-04: `infer_bar_timedelta` handles 5m and 15m Series accurately."""
    dl = require_module("modules.backtester.data_loader")
    infer_fn = require_attr(dl, "infer_bar_timedelta", "data_loader")
    s5 = pd.Series(pd.date_range("2025-03-03T00:00:00Z", periods=50, freq="5min", tz="UTC"))
    s15 = pd.Series(pd.date_range("2025-03-03T00:00:00Z", periods=50, freq="15min", tz="UTC"))
    assert infer_fn(s5) == pd.Timedelta(minutes=5)
    assert infer_fn(s15) == pd.Timedelta(minutes=15)


def test_T1_F1_05_generate_future_market_timestamps_intraweek():
    """T1-F1-05: Intra-week future timestamps preserve exact length, UTC tz, and 1h spacing."""
    dl = require_module("modules.backtester.data_loader")
    gen_fn = require_attr(dl, "generate_future_market_timestamps", "data_loader")
    last_ts = pd.Timestamp("2025-03-04T10:00:00Z")
    out = gen_fn(last_ts=last_ts, pred_len=8, bar_delta=pd.Timedelta(hours=1), skip_maintenance_hours=(21,))
    assert len(out) == 8
    assert out.tz is not None
    assert out.is_monotonic_increasing
    expected = pd.date_range("2025-03-04T11:00:00Z", periods=8, freq="1h", tz="UTC")
    assert list(out) == list(expected)


def test_T1_F1_06_fetch_historical_data_cli_cache_creation(monkeypatch, isolated_workspace: Path):
    """T1-F1-06: `scripts/fetch_historical_data.py` CLI downloads and caches valid BID+ASK bars."""
    script_path = ROOT / "scripts" / "fetch_historical_data.py"
    if not script_path.exists():
        pytest.fail(f"Required PROJECT.md CLI script missing: {script_path}")

    raw_df = generate_ohlcv_df(n_bars=96, start="2025-01-06T00:00:00Z", base_price=2400.0, spread=0.30)
    _setup_dukascopy_bid_ask_stub(monkeypatch, raw_df, spread=0.30)

    script_text = script_path.read_text(encoding="utf-8")
    argv = [str(script_path), "--symbols", "XAUUSD", "--start", "2025-01-06", "--end", "2025-01-10"]
    if "--output-dir" in script_text:
        argv.extend(["--output-dir", str(isolated_workspace)])

    monkeypatch.setattr(sys, "argv", argv)
    try:
        runpy.run_path(str(script_path), run_name="__main__")
    except SystemExit as exc:
        assert exc.code in (0, None), f"CLI exited with non-zero status {exc.code}"

    written = [p for p in isolated_workspace.rglob("*") if p.is_file() and p.stat().st_size > 0]
    assert len(written) >= 1, "fetch_historical_data.py must write at least one non-empty cache file"


# ============================================================================
# F2: Kronos Forecaster & Consensus (`modules/kronos_engine/forecaster.py`)
# ============================================================================


def test_T1_F2_01_real_kronos_forecaster_contract_and_telemetry(tiny_kronos_model_pair):
    """T1-F2-01: Real KronosPathForecaster fulfills ForecastConsensus & telemetry contract."""
    fc_mod = require_module("modules.kronos_engine.forecaster")
    forecaster_cls = require_attr(fc_mod, "KronosPathForecaster", "forecaster")

    df = generate_ohlcv_df(n_bars=120, base_price=2400.0, drift=0.001, volatility=0.002, seed=11)
    forecaster = forecaster_cls()
    fc = call_run_100_paths(forecaster, "XAUUSD", df, sample_count=10, pred_len=6, seed=42, use_cache=False)

    assert_has_fields(fc, CANONICAL_FORECAST_FIELDS, "ForecastConsensus")
    assert fc.all_paths.shape[0] == 10
    assert fc.all_paths.shape[1] == 6
    assert fc.all_paths.shape[2] >= 4
    assert np.isfinite(fc.last_close)
    assert fc.consensus_direction in {"BULLISH", "BEARISH", "NEUTRAL"}
    assert 0.0 <= fc.consensus_score <= 1.0
    assert fc.bullish_count + fc.bearish_count <= 10
    assert fc.atr_14 > 0
    assert fc.volatility_pct > 0
    assert fc.path_snr >= 0
    assert fc.stop_distance_pct > 0
    assert fc.estimated_cost_pct >= 0
    assert fc.seed == 42


def test_T1_F2_02_deterministic_seeding_reproducibility(tiny_kronos_model_pair):
    """T1-F2-02: Identical `seed` produces bit-identical simulated paths and bracket levels."""
    fc_mod = require_module("modules.kronos_engine.forecaster")
    forecaster = fc_mod.KronosPathForecaster()
    df = generate_ohlcv_df(n_bars=120, base_price=1.09, drift=0.0005, volatility=0.0015, seed=5)

    fc1 = call_run_100_paths(forecaster, "EURUSD", df, sample_count=8, pred_len=6, seed=123, use_cache=False)
    fc2 = call_run_100_paths(forecaster, "EURUSD", df, sample_count=8, pred_len=6, seed=123, use_cache=False)

    assert np.array_equal(fc1.all_paths, fc2.all_paths)
    assert fc1.consensus_score == fc2.consensus_score
    assert fc1.suggested_entry == fc2.suggested_entry
    assert fc1.suggested_stop_loss == fc2.suggested_stop_loss
    assert fc1.suggested_tp1 == fc2.suggested_tp1


def test_T1_F2_03_prefix_shared_kv_cache_numerical_equivalence(tiny_kronos_model_pair):
    """T1-F2-03: Prefix-shared KV-cache sampling matches uncached sampling for identical seed."""
    fc_mod = require_module("modules.kronos_engine.forecaster")
    from config.settings import get_config

    cfg = get_config().kronos
    has_kv_cfg = hasattr(cfg, "use_kv_cache") or hasattr(cfg, "enable_kv_cache")
    forecaster_cls = fc_mod.KronosPathForecaster
    sig = inspect.signature(forecaster_cls.run_100_paths)
    has_kv_param = "use_kv_cache" in sig.parameters

    if not has_kv_cfg and not has_kv_param:
        pytest.fail("KronosPathForecaster/KronosConfig missing KV-cache enable/disable contract for parity verification")

    df = generate_ohlcv_df(n_bars=80, base_price=2450.0, drift=0.0004, volatility=0.002, seed=9)

    if has_kv_param:
        f1 = forecaster_cls()
        out_kv = f1.run_100_paths(ticker="XAUUSD", history_df=df, sample_count=5, pred_len=6, seed=77, use_cache=False, use_kv_cache=True)
        out_no_kv = f1.run_100_paths(ticker="XAUUSD", history_df=df, sample_count=5, pred_len=6, seed=77, use_cache=False, use_kv_cache=False)
    else:
        attr = "use_kv_cache" if hasattr(cfg, "use_kv_cache") else "enable_kv_cache"
        cfg_on = get_config().kronos
        setattr(cfg_on, attr, True)
        cfg_off = get_config().kronos
        setattr(cfg_off, attr, False)
        out_kv = call_run_100_paths(forecaster_cls(config=cfg_on), "XAUUSD", df, sample_count=5, pred_len=6, seed=77, use_cache=False)
        out_no_kv = call_run_100_paths(forecaster_cls(config=cfg_off), "XAUUSD", df, sample_count=5, pred_len=6, seed=77, use_cache=False)

    assert np.allclose(out_kv.all_paths, out_no_kv.all_paths, rtol=1e-4, atol=1e-4)
    assert out_kv.consensus_score == pytest.approx(out_no_kv.consensus_score, abs=1e-9)


def test_T1_F2_04_directional_sl_tp_ordering_and_rr_ge_2(tiny_kronos_model_pair):
    """T1-F2-04: Directional SL/TP1/TP2/TP3 ordering & R:R >= 2.0 on real Kronos output."""
    fc_mod = require_module("modules.kronos_engine.forecaster")
    forecaster = fc_mod.KronosPathForecaster()
    df = generate_ohlcv_df(n_bars=120, base_price=2400.0, drift=0.0008, volatility=0.002, seed=21)

    fc = call_run_100_paths(forecaster, "XAUUSD", df, sample_count=10, pred_len=6, seed=42, use_cache=False)
    risk = abs(fc.suggested_entry - fc.suggested_stop_loss)
    reward = abs(fc.suggested_tp1 - fc.suggested_entry)
    assert risk > 0
    assert reward / risk >= 2.0 - 1e-6

    if fc.consensus_direction == "BULLISH":
        assert fc.suggested_stop_loss < fc.suggested_entry < fc.suggested_tp1 < fc.suggested_tp2 <= fc.suggested_tp3
    elif fc.consensus_direction == "BEARISH":
        assert fc.suggested_stop_loss > fc.suggested_entry > fc.suggested_tp1 > fc.suggested_tp2 >= fc.suggested_tp3


def test_T1_F2_05_disk_forecast_cache_write_and_read(tiny_kronos_model_pair, monkeypatch):
    """T1-F2-05: Disk forecast cache stores raw paths and hits cache without re-sampling."""
    fc_mod = require_module("modules.kronos_engine.forecaster")
    forecaster = fc_mod.KronosPathForecaster()
    df = generate_ohlcv_df(n_bars=120, base_price=2420.0, drift=0.0005, volatility=0.0018, seed=31)

    fc1 = call_run_100_paths(forecaster, "XAUUSD", df, sample_count=8, pred_len=6, seed=99, use_cache=True)

    def _fail_resample(*args, **kwargs):
        raise AssertionError("_raw_autoregressive_sample must not be called on forecast disk cache hit")

    if hasattr(forecaster, "_raw_autoregressive_sample"):
        monkeypatch.setattr(forecaster, "_raw_autoregressive_sample", _fail_resample)
    if hasattr(forecaster, "_sample_paths"):
        monkeypatch.setattr(forecaster, "_sample_paths", _fail_resample)

    fc2 = call_run_100_paths(forecaster, "XAUUSD", df, sample_count=8, pred_len=6, seed=99, use_cache=True)
    assert np.array_equal(fc1.all_paths, fc2.all_paths)
    assert fc1.consensus_score == fc2.consensus_score
    assert fc1.suggested_tp1 == fc2.suggested_tp1


def test_T1_F2_06_net_expected_return_and_cost_telemetry(tiny_kronos_model_pair):
    """T1-F2-06: `net_expected_return_pct` deducts `estimated_cost_pct` cleanly."""
    fc_mod = require_module("modules.kronos_engine.forecaster")
    forecaster = fc_mod.KronosPathForecaster()
    df = generate_ohlcv_df(n_bars=120, base_price=1.0950, spread=0.0003, drift=0.0004, volatility=0.0015, seed=7)

    fc = call_run_100_paths(forecaster, "EURUSD", df, sample_count=8, pred_len=6, seed=42, use_cache=False)
    assert_has_fields(fc, ["estimated_cost_pct", "net_expected_return_pct"], "ForecastConsensus")
    assert fc.estimated_cost_pct > 0
    directional_gross = abs(fc.expected_return_pct) if fc.consensus_direction in {"BULLISH", "BEARISH"} else fc.expected_return_pct
    expected_net_candidates = (
        fc.expected_return_pct - fc.estimated_cost_pct,
        directional_gross - fc.estimated_cost_pct,
    )
    assert any(abs(fc.net_expected_return_pct - cand) < 1e-4 for cand in expected_net_candidates), (
        f"net_expected_return_pct={fc.net_expected_return_pct} inconsistent with expected_return_pct={fc.expected_return_pct} "
        f"and estimated_cost_pct={fc.estimated_cost_pct}"
    )


# ============================================================================
# F3: Scout Live & Historical Regime (`modules/world_monitor/scout.py`)
# ============================================================================


def test_T1_F3_01_live_finnhub_risk_off_and_macro_brief_contract(monkeypatch):
    """T1-F3-01: Live Finnhub Risk-Off/Inflation Shock classification & canonical MacroBrief fields."""
    scout_mod = require_module("modules.world_monitor.scout")
    from config.settings import WorldMonitorConfig

    import requests

    articles = [
        {"headline": "Middle East war escalation threatens shipping", "summary": "Oil surges on conflict."},
        {"headline": "Crude oil supply shock lifts inflation expectations", "summary": "Energy spike."},
        {"headline": "Global tariff crisis rattles equity futures", "summary": "Risk assets drop."},
        {"headline": "Central banks warn on geopolitical instability", "summary": "Safe havens bid."},
        {"headline": "Treasury yields swing on recession fears", "summary": "Volatility up."},
    ]
    monkeypatch.setattr(
        requests,
        "get",
        lambda url, **kw: SimpleNamespace(status_code=200, json=lambda: articles, content=b""),
    )

    scout = scout_mod.WorldMonitorScout(config=WorldMonitorConfig(api_key=None, finnhub_api_key="test-key"))
    run_fn = require_attr(scout, "run_scout", "WorldMonitorScout")
    assert_callable_accepts_params(run_fn, ["tickers"], "WorldMonitorScout.run_scout")

    brief = run_fn(tickers=["EURUSD", "XAUUSD", "SPY", "NVDA"])
    assert_has_fields(brief, CANONICAL_MACRO_FIELDS, "MacroBrief")
    assert brief.market_regime in {"Risk-Off", "Inflation Shock"}
    assert 0.5 <= brief.geopolitical_risk_score <= 1.0
    assert len(brief.flagged_tickers) >= 1
    assert len(brief.headlines) >= 1
    datetime.fromisoformat(brief.timestamp.replace("Z", "+00:00"))


def test_T1_F3_02_live_open_rss_filtering_and_non_usd_xau_parity(monkeypatch):
    """T1-F3-02: Live RSS filters clickbait and does not starve SPY/NVDA/BTCUSD."""
    scout_mod = require_module("modules.world_monitor.scout")
    from config.settings import WorldMonitorConfig
    import requests

    rss_xml = b"""<?xml version="1.0" encoding="UTF-8"?>
    <rss version="2.0"><channel>
      <item><title>Best 10 credit cards for travel rewards</title><description>Points guide</description></item>
      <item><title>Fed holds rates steady as tech rallies</title><description>SPY and QQQ advance</description></item>
      <item><title>NVIDIA earnings beat lifts SPY and semiconductor stocks</title><description>NVDA surges</description></item>
      <item><title>Bitcoin ETF inflows push BTCUSD higher</title><description>Crypto momentum</description></item>
    </channel></rss>"""

    monkeypatch.setattr(
        requests,
        "get",
        lambda url, **kw: SimpleNamespace(status_code=200, content=rss_xml, json=lambda: []),
    )

    scout = scout_mod.WorldMonitorScout(config=WorldMonitorConfig(api_key=None, finnhub_api_key=None))
    brief = scout.run_scout(tickers=["EURUSD", "GBPUSD", "USDJPY", "XAUUSD", "SPY", "QQQ", "NVDA", "BTCUSD"])
    assert_has_fields(brief, CANONICAL_MACRO_FIELDS, "MacroBrief")
    joined_headlines = " ".join(brief.headlines).lower()
    assert "credit cards" not in joined_headlines
    assert any(t in brief.flagged_tickers for t in ("SPY", "NVDA", "BTCUSD", "QQQ")), (
        f"Non-USD/XAU equity/crypto tickers starved: {brief.flagged_tickers}"
    )


def test_T1_F3_03_historical_regime_risk_on_bull():
    """T1-F3-03: `assess_historical_regime` detects steady bull trend as `Risk-On` with zero network calls."""
    scout_mod = require_module("modules.world_monitor.scout")
    scout = scout_mod.WorldMonitorScout()
    hist_fn = require_attr(scout, "assess_historical_regime", "WorldMonitorScout")

    df = generate_ohlcv_df(n_bars=240, start="2025-05-05T02:00:00Z", base_price=500.0, drift=0.0008, volatility=0.0015, seed=10)
    as_of_ts = df.index[-1]
    brief = hist_fn(df, as_of_ts, tickers=["SPY", "XAUUSD"])
    assert_has_fields(brief, CANONICAL_MACRO_FIELDS, "MacroBrief")
    assert brief.market_regime == "Risk-On"
    assert 0.0 <= brief.geopolitical_risk_score <= 1.0
    assert brief.regime_features is not None


def test_T1_F3_04_historical_regime_risk_off_crash():
    """T1-F3-04: `assess_historical_regime` detects sharp drawdown + vol spike as `Risk-Off`."""
    scout_mod = require_module("modules.world_monitor.scout")
    scout = scout_mod.WorldMonitorScout()
    hist_fn = require_attr(scout, "assess_historical_regime", "WorldMonitorScout")

    calm_df = generate_ohlcv_df(n_bars=192, start="2025-05-01T00:00:00Z", base_price=520.0, drift=0.0004, volatility=0.0012, seed=12)
    # Deterministic sharp drawdown (>= 4.5%) with >= 3x volatility expansion over the final 48 bars
    rng = np.random.default_rng(13)
    start_px = float(calm_df["close"].iloc[-1])
    crash_rets = -0.0025 + rng.normal(0.0, 0.0055, size=48)
    crash_closes = start_px * np.exp(np.cumsum(crash_rets))
    crash_idx = pd.date_range(calm_df.index[-1] + pd.Timedelta(hours=1), periods=48, freq="1h", tz="UTC")
    crash_df = pd.DataFrame(
        {
            "open": np.roll(crash_closes, 1),
            "high": crash_closes * 1.005,
            "low": crash_closes * 0.995,
            "close": crash_closes,
            "volume": np.full(48, 3000.0),
        },
        index=crash_idx,
    )
    crash_df.iloc[0, crash_df.columns.get_loc("open")] = start_px
    df = pd.concat([calm_df[["open", "high", "low", "close", "volume"]], crash_df])
    brief = hist_fn(df, df.index[-1], tickers=["SPY", "XAUUSD"])
    assert brief.market_regime == "Risk-Off"
    assert 0.5 < brief.geopolitical_risk_score <= 1.0


def test_T1_F3_05_historical_regime_inflation_shock():
    """T1-F3-05: `assess_historical_regime` classifies commodity surge + equity stress as `Inflation Shock`."""
    scout_mod = require_module("modules.world_monitor.scout")
    scout = scout_mod.WorldMonitorScout()
    hist_fn = require_attr(scout, "assess_historical_regime", "WorldMonitorScout")

    gold_df = generate_ohlcv_df(n_bars=240, start="2025-05-01T00:00:00Z", base_price=2300.0, drift=0.0008, volatility=0.0025, seed=14)
    oil_calm = generate_ohlcv_df(n_bars=180, start="2025-05-01T00:00:00Z", base_price=70.0, drift=0.0001, volatility=0.002, seed=15)
    oil_idx = pd.date_range(oil_calm.index[-1] + pd.Timedelta(hours=1), periods=60, freq="1h", tz="UTC")
    oil_closes = float(oil_calm["close"].iloc[-1]) * np.exp(np.cumsum(np.full(60, 0.0022) + np.random.default_rng(16).normal(0, 0.005, 60)))
    oil_surge = pd.DataFrame(
        {"open": oil_closes, "high": oil_closes * 1.005, "low": oil_closes * 0.995, "close": oil_closes, "volume": np.full(60, 2500.0)},
        index=oil_idx,
    )
    oil_df = pd.concat([oil_calm[["open", "high", "low", "close", "volume"]], oil_surge])

    spy_calm = generate_ohlcv_df(n_bars=180, start="2025-05-01T00:00:00Z", base_price=520.0, drift=0.0002, volatility=0.0015, seed=17)
    spy_dip_closes = float(spy_calm["close"].iloc[-1]) * np.exp(np.cumsum(np.full(60, -0.0008) + np.random.default_rng(18).normal(0, 0.003, 60)))
    spy_dip = pd.DataFrame(
        {"open": spy_dip_closes, "high": spy_dip_closes * 1.003, "low": spy_dip_closes * 0.997, "close": spy_dip_closes, "volume": np.full(60, 2000.0)},
        index=oil_idx,
    )
    spy_df = pd.concat([spy_calm[["open", "high", "low", "close", "volume"]], spy_dip])

    brief = hist_fn(
        gold_df,
        gold_df.index[-1],
        tickers=["XAUUSD", "SPY"],
        macro_proxy_bars={"USO": oil_df, "SPY": spy_df},
    )
    assert brief.market_regime == "Inflation Shock"
    assert 0.0 <= brief.geopolitical_risk_score <= 1.0


def test_T1_F3_06_historical_regime_neutral_range():
    """T1-F3-06: `assess_historical_regime` classifies range-bound low-drift series as `Neutral`."""
    scout_mod = require_module("modules.world_monitor.scout")
    scout = scout_mod.WorldMonitorScout()
    hist_fn = require_attr(scout, "assess_historical_regime", "WorldMonitorScout")

    idx = pd.date_range("2025-05-01T00:00:00Z", periods=240, freq="1h", tz="UTC")
    rng = np.random.default_rng(42)
    closes = 2400.0 + rng.normal(0.0, 1.5, size=240)
    df = pd.DataFrame(
        {
            "open": closes,
            "high": closes + 0.8,
            "low": closes - 0.8,
            "close": closes,
            "volume": np.full(240, 1000.0),
        },
        index=idx,
    )
    brief = hist_fn(df, idx[-1], tickers=["XAUUSD"])
    assert brief.market_regime == "Neutral"
    assert 0.0 <= brief.geopolitical_risk_score < 0.5


# ============================================================================
# F4: Committee Deliberation & HOLD Veto (`modules/trading_agents/committee.py`)
# ============================================================================


def test_T1_F4_01_deterministic_committee_buy_approval():
    """T1-F4-01: Deterministic committee approves valid BULLISH setup with canonical `TradeProposal`."""
    comm_mod = require_module("modules.trading_agents.committee")
    committee = comm_mod.TradingCommittee()
    brief = make_macro_brief(market_regime="Risk-On", geopolitical_risk_score=0.25)
    forecast = make_forecast_consensus(
        ticker="XAUUSD",
        last_close=2500.0,
        consensus_direction="BULLISH",
        consensus_score=0.82,
        path_snr=1.5,
        expected_return_pct=0.49,
        estimated_cost_pct=0.04,
        net_expected_return_pct=0.45,
        suggested_entry=2500.0,
        suggested_stop_loss=2485.0,
        suggested_tp1=2530.0,
        suggested_tp2=2545.0,
        suggested_tp3=2560.0,
    )

    prop = _call_committee(committee, "XAUUSD", brief, forecast, deterministic=True)
    assert_has_fields(prop, CANONICAL_PROPOSAL_FIELDS, "TradeProposal")
    assert prop.action == "BUY"
    assert prop.reward_to_risk >= 2.0
    assert len(prop.bull_thesis) >= 1
    assert len(prop.bear_thesis) >= 1
    assert prop.why_this_could_fail
    assert prop.veto_reason == ""


def test_T1_F4_02_deterministic_committee_sell_approval():
    """T1-F4-02: Deterministic committee approves valid BEARISH setup with `SELL` geometry."""
    comm_mod = require_module("modules.trading_agents.committee")
    committee = comm_mod.TradingCommittee()
    brief = make_macro_brief(market_regime="Risk-Off", geopolitical_risk_score=0.60)
    forecast = make_forecast_consensus(
        ticker="EURUSD",
        last_close=1.1000,
        consensus_direction="BEARISH",
        consensus_score=0.80,
        path_snr=1.4,
        expected_return_pct=-0.39,
        estimated_cost_pct=0.04,
        net_expected_return_pct=0.35,
        suggested_entry=1.1000,
        suggested_stop_loss=1.1050,
        suggested_tp1=1.0900,
        suggested_tp2=1.0850,
        suggested_tp3=1.0800,
        atr_14=0.0030,
    )

    prop = _call_committee(committee, "EURUSD", brief, forecast, deterministic=True)
    assert_has_fields(prop, CANONICAL_PROPOSAL_FIELDS, "TradeProposal")
    assert prop.action == "SELL"
    assert prop.reward_to_risk >= 2.0
    assert prop.stop_loss > prop.entry_price > prop.take_profit_1
    assert prop.why_this_could_fail


def test_T1_F4_03_llm_two_round_debate_happy_path(make_fake_llm):
    """T1-F4-03: LLM 2-round debate completes without `NameError` and produces valid BUY proposal."""
    comm_mod = require_module("modules.trading_agents.committee")
    committee = comm_mod.TradingCommittee()
    payload = json.dumps(
        {
            "action": "BUY",
            "decision": "BUY",
            "confidence_score": 0.85,
            "entry_price": 2500.0,
            "stop_loss": 2485.0,
            "take_profit_1": 2530.0,
            "take_profit_2": 2545.0,
            "take_profit_3": 2560.0,
            "bull_arguments": ["Strong momentum", "Macro tailwind"],
            "bear_arguments": ["Overhead resistance", "Event risk"],
            "why_this_could_fail": "Sudden USD spike breaks 2485 support.",
            "committee_verdict_summary": "Approved BUY with 1:2.0 R:R.",
        }
    )
    fake_llm = make_fake_llm([payload, payload, payload])
    committee.client = fake_llm

    brief = make_macro_brief(market_regime="Risk-On", geopolitical_risk_score=0.25)
    forecast = make_forecast_consensus(ticker="XAUUSD", last_close=2500.0, consensus_direction="BULLISH", consensus_score=0.85)

    prop = _call_committee(committee, "XAUUSD", brief, forecast, deterministic=False)
    assert_has_fields(prop, CANONICAL_PROPOSAL_FIELDS, "TradeProposal")
    assert len(fake_llm.calls) >= 3
    assert prop.action == "BUY"
    assert prop.reward_to_risk == pytest.approx(2.0, abs=0.01)


def test_T1_F4_04_deterministic_vs_llm_gate_parity(make_fake_llm):
    """T1-F4-04: Deterministic and mocked-LLM modes agree on BUY, R:R >= 2.0, and non-empty invalidation."""
    comm_mod = require_module("modules.trading_agents.committee")
    brief = make_macro_brief(market_regime="Risk-On", geopolitical_risk_score=0.25)
    forecast = make_forecast_consensus(
        ticker="XAUUSD",
        last_close=2500.0,
        consensus_direction="BULLISH",
        consensus_score=0.84,
        suggested_entry=2500.0,
        suggested_stop_loss=2485.0,
        suggested_tp1=2530.0,
        suggested_tp2=2545.0,
        suggested_tp3=2560.0,
    )

    det_comm = comm_mod.TradingCommittee()
    det_prop = _call_committee(det_comm, "XAUUSD", brief, forecast, deterministic=True)

    llm_payload = json.dumps(
        {
            "action": "BUY",
            "decision": "BUY",
            "confidence_score": 0.84,
            "entry_price": 2500.0,
            "stop_loss": 2485.0,
            "take_profit_1": 2530.0,
            "take_profit_2": 2545.0,
            "take_profit_3": 2560.0,
            "bull_arguments": ["84% bullish consensus"],
            "bear_arguments": ["Stop hunt risk"],
            "why_this_could_fail": "Break below 2485 invalidates bullish thesis.",
            "committee_verdict_summary": "Approved BUY.",
        }
    )
    llm_comm = comm_mod.TradingCommittee()
    llm_comm.client = make_fake_llm([llm_payload, llm_payload])
    llm_prop = _call_committee(llm_comm, "XAUUSD", brief, forecast, deterministic=False)

    assert det_prop.action == llm_prop.action == "BUY"
    assert det_prop.reward_to_risk >= 2.0 and llm_prop.reward_to_risk >= 2.0
    assert det_prop.why_this_could_fail and llm_prop.why_this_could_fail


def test_T1_F4_05_trade_proposal_geometry_and_completeness():
    """T1-F4-05: TradeProposal prices, R:R formula, and narrative length are complete and accurate."""
    comm_mod = require_module("modules.trading_agents.committee")
    committee = comm_mod.TradingCommittee()
    brief = make_macro_brief(market_regime="Risk-On", geopolitical_risk_score=0.25)
    forecast = make_forecast_consensus(
        ticker="XAUUSD",
        last_close=2500.0,
        suggested_entry=2500.0,
        suggested_stop_loss=2485.0,
        suggested_tp1=2530.0,
        suggested_tp2=2545.0,
        suggested_tp3=2560.0,
    )
    prop = _call_committee(committee, "XAUUSD", brief, forecast, deterministic=True)
    assert_has_fields(prop, CANONICAL_PROPOSAL_FIELDS, "TradeProposal")
    assert 0.0 <= prop.consensus_score <= 1.0
    assert prop.entry_price > 0 and prop.stop_loss > 0
    assert prop.take_profit_1 > 0 and prop.take_profit_2 > 0 and prop.take_profit_3 > 0
    expected_rr = round(abs(prop.take_profit_1 - prop.entry_price) / abs(prop.entry_price - prop.stop_loss), 2)
    assert prop.reward_to_risk == pytest.approx(expected_rr, abs=0.01)
    assert len(prop.why_this_could_fail) > 10


def test_T1_F4_06_inflation_shock_safe_haven_long_alignment():
    """T1-F4-06: Inflation Shock macro regime aligns with XAUUSD safe-haven BUY setup."""
    comm_mod = require_module("modules.trading_agents.committee")
    committee = comm_mod.TradingCommittee()
    brief = make_macro_brief(market_regime="Inflation Shock", geopolitical_risk_score=0.65)
    forecast = make_forecast_consensus(
        ticker="XAUUSD",
        last_close=2500.0,
        consensus_direction="BULLISH",
        consensus_score=0.78,
        path_snr=1.2,
        net_expected_return_pct=0.30,
        suggested_entry=2500.0,
        suggested_stop_loss=2485.0,
        suggested_tp1=2533.0,
    )
    prop = _call_committee(committee, "XAUUSD", brief, forecast, deterministic=True)
    assert_has_fields(prop, CANONICAL_PROPOSAL_FIELDS, "TradeProposal")
    assert prop.action == "BUY"
    assert prop.veto_reason == ""


# ============================================================================
# F5: Risk Sizing, Guards & Bracket Staging (`modules/execution/risk_and_order.py`)
# ============================================================================


def test_T1_F5_01_strict_1pct_equity_risk_sizing():
    """T1-F5-01: Strict 1.0% equity sizing (`dollar_risk = 1000`, `qty = 200000`)."""
    risk_mod = require_module("modules.execution.risk_and_order")
    from config.settings import AlpacaConfig, RiskConfig

    mgr = risk_mod.RiskAndOrderManager(
        risk_config=RiskConfig(portfolio_equity=100000.0, max_risk_pct=0.01, min_reward_to_risk=2.0),
        alpaca_config=AlpacaConfig(api_key=None, secret_key=None, paper=True),
    )
    if hasattr(mgr.risk_config, "max_leverage_per_trade"):
        mgr.risk_config.max_leverage_per_trade = 10.0
    if hasattr(mgr.risk_config, "max_portfolio_leverage"):
        mgr.risk_config.max_portfolio_leverage = 10.0

    proposal = make_trade_proposal(
        ticker="EURUSD", action="BUY", entry_price=1.1000, stop_loss=1.0950, take_profit_1=1.1100, reward_to_risk=2.0
    )
    order = mgr.size_trade(proposal)
    assert order is not None
    assert order.dollar_risk == pytest.approx(1000.0, abs=0.01)
    assert order.quantity == pytest.approx(200000.0, abs=1.0)
    assert order.status == "STAGED"


def test_T1_F5_02_equity_override_argument_in_size_trade():
    """T1-F5-02: `size_trade(proposal, equity=50000.0)` scales risk and quantity proportionally."""
    risk_mod = require_module("modules.execution.risk_and_order")
    from config.settings import AlpacaConfig, RiskConfig

    mgr = risk_mod.RiskAndOrderManager(
        risk_config=RiskConfig(portfolio_equity=100000.0, max_risk_pct=0.01, min_reward_to_risk=2.0),
        alpaca_config=AlpacaConfig(api_key=None, secret_key=None, paper=True),
    )
    assert_callable_accepts_params(
        mgr.size_trade,
        ["proposal", "equity", "open_positions", "current_drawdown_pct"],
        "RiskAndOrderManager.size_trade",
    )
    if hasattr(mgr.risk_config, "max_leverage_per_trade"):
        mgr.risk_config.max_leverage_per_trade = 10.0
    if hasattr(mgr.risk_config, "max_portfolio_leverage"):
        mgr.risk_config.max_portfolio_leverage = 10.0

    proposal = make_trade_proposal(
        ticker="EURUSD", action="BUY", entry_price=1.1000, stop_loss=1.0950, take_profit_1=1.1100, reward_to_risk=2.0
    )
    order = mgr.size_trade(proposal, equity=50000.0)
    assert order is not None
    assert order.dollar_risk == pytest.approx(500.0, abs=0.01)
    assert order.quantity == pytest.approx(100000.0, abs=1.0)


def test_T1_F5_03_alpaca_order_class_bracket_limit_staging(monkeypatch, make_fake_alpaca):
    """T1-F5-03: `stage_alpaca_bracket_order` builds `OrderClass.BRACKET` `LimitOrderRequest` with integer equity qty."""
    risk_mod = require_module("modules.execution.risk_and_order")
    from alpaca.trading.enums import OrderClass, TimeInForce
    from alpaca.trading.requests import LimitOrderRequest
    from config.settings import AlpacaConfig, RiskConfig

    fake_client = make_fake_alpaca(latest_prices={"NVDA": 120.05})
    monkeypatch.setattr("alpaca.trading.client.TradingClient", lambda **kw: fake_client)

    mgr = risk_mod.RiskAndOrderManager(
        risk_config=RiskConfig(),
        alpaca_config=AlpacaConfig(api_key="k", secret_key="s", paper=True),
    )
    mgr.alpaca_client = fake_client
    stage_fn = resolve_stage_alpaca_bracket_order(mgr)

    order = make_sized_order(ticker="NVDA", action="BUY", quantity=25.4, entry_price=120.0, stop_loss=116.0, take_profit_1=128.0)
    res = stage_fn(order, dry_run=False)
    assert isinstance(res, dict)
    assert len(fake_client.submitted_orders) == 1
    req = fake_client.submitted_orders[0]
    assert isinstance(req, LimitOrderRequest)
    assert req.order_class == OrderClass.BRACKET
    assert req.time_in_force == TimeInForce.DAY
    assert req.symbol == "NVDA"
    assert int(req.qty) == 25 and float(req.qty) == 25.0
    assert float(req.take_profit.limit_price) == pytest.approx(128.0)
    assert float(req.stop_loss.stop_price) == pytest.approx(116.0)
    assert res.get("status") == "SUBMITTED"
    assert res.get("broker_order_id")


def test_T1_F5_04_broker_symbol_mapping_xauusd_btcusd():
    """T1-F5-04: Broker symbol mapping translates `XAUUSD -> GLD` and `BTCUSD -> BTC/USD`."""
    risk_mod = require_module("modules.execution.risk_and_order")
    from config.settings import AlpacaConfig, RiskConfig

    mgr = risk_mod.RiskAndOrderManager(
        risk_config=RiskConfig(),
        alpaca_config=AlpacaConfig(api_key=None, secret_key=None, paper=True),
    )
    stage_fn = resolve_stage_alpaca_bracket_order(mgr)

    xau_order = make_sized_order(ticker="XAUUSD", action="BUY", quantity=5.0, entry_price=2500.0, stop_loss=2480.0, take_profit_1=2540.0)
    btc_order = make_sized_order(ticker="BTCUSD", action="BUY", quantity=0.25, entry_price=80000.0, stop_loss=78000.0, take_profit_1=84000.0)

    xau_res = stage_fn(xau_order, dry_run=True, proxy_price=230.0)
    btc_res = stage_fn(btc_order, dry_run=True)
    assert isinstance(xau_res, dict) and isinstance(btc_res, dict)
    assert xau_res.get("broker_symbol", xau_res.get("symbol")) == "GLD"
    assert xau_res.get("status") in {"SIMULATED", "DRY_RUN", "STAGED"}
    assert xau_res.get("payload") is not None
    assert xau_res["payload"]["symbol"] == "GLD"
    xau_qty = float(xau_res["payload"]["qty"])
    assert xau_qty >= 1 and xau_qty.is_integer()

    assert btc_res.get("broker_symbol", btc_res.get("symbol")) == "BTC/USD"
    assert btc_res.get("status") == "UNSUPPORTED"


def test_T1_F5_05_dry_run_local_staging_without_broker_call(monkeypatch, make_fake_alpaca):
    """T1-F5-05: `dry_run=True` stages locally without calling `TradingClient.submit_order`."""
    risk_mod = require_module("modules.execution.risk_and_order")
    from config.settings import AlpacaConfig, RiskConfig

    fake_client = make_fake_alpaca(submit_error=AssertionError("submit_order must not be called when dry_run=True"))
    monkeypatch.setattr("alpaca.trading.client.TradingClient", lambda **kw: fake_client)
    mgr = risk_mod.RiskAndOrderManager(
        risk_config=RiskConfig(),
        alpaca_config=AlpacaConfig(api_key="k", secret_key="s", paper=True),
    )
    mgr.alpaca_client = fake_client
    stage_fn = resolve_stage_alpaca_bracket_order(mgr)

    order = make_sized_order(ticker="SPY", action="BUY", quantity=10.0, entry_price=500.0, stop_loss=495.0, take_profit_1=510.0)
    res = stage_fn(order, dry_run=True)
    assert isinstance(res, dict)
    assert res.get("status") in {"SIMULATED", "DRY_RUN", "STAGED"}
    assert len(fake_client.submitted_orders) == 0


def test_T1_F5_06_generate_morning_brief_format_and_top3(isolated_workspace: Path):
    """T1-F5-06: `generate_morning_brief` includes 5 world lines, top 3 setups only, and writes to isolated dir."""
    risk_mod = require_module("modules.execution.risk_and_order")
    from config.settings import AlpacaConfig, RiskConfig

    mgr = risk_mod.RiskAndOrderManager(
        risk_config=RiskConfig(),
        alpaca_config=AlpacaConfig(api_key=None, secret_key=None, paper=True),
    )
    headlines = [f"- World line {i}" for i in range(1, 6)]
    macro = make_macro_brief(headlines=headlines)
    orders = [
        make_sized_order(ticker="XAUUSD", entry_price=2500.0, stop_loss=2480.0, take_profit_1=2540.0),
        make_sized_order(ticker="EURUSD", entry_price=1.10, stop_loss=1.095, take_profit_1=1.11),
        make_sized_order(ticker="NVDA", entry_price=120.0, stop_loss=116.0, take_profit_1=128.0),
        make_sized_order(ticker="SPY", entry_price=500.0, stop_loss=495.0, take_profit_1=510.0),
    ]

    brief_text = mgr.generate_morning_brief(macro, orders)
    assert "07:30" in brief_text
    assert "THE WORLD IN 5 LINES" in brief_text
    for h in headlines:
        assert h in brief_text
    assert "[1]" in brief_text and "[2]" in brief_text and "[3]" in brief_text
    assert "[4]" not in brief_text
    assert brief_text.count("WHY THIS COULD FAIL") == 3
    saved_briefs = list(isolated_workspace.glob("morning_brief_*.txt"))
    assert len(saved_briefs) == 1


# ============================================================================
# F6: Unified Backtester & MTM Metrics (`modules/backtester/dukascopy_engine.py`)
# ============================================================================


def _install_deterministic_forecaster_stub(engine, forecast_fn):
    engine.forecaster = SimpleNamespace(run_100_paths=forecast_fn)


def test_T1_F6_01_nominal_walk_forward_and_backtest_summary(monkeypatch):
    """T1-F6-01: Unified walk-forward backtest returns valid `BacktestSummary` and `trade_log`."""
    eng_mod = require_module("modules.backtester.dukascopy_engine")
    df = generate_ohlcv_df(n_bars=300, start="2025-01-06T00:00:00Z", base_price=2400.0, drift=0.0012, volatility=0.0015, spread=0.30, seed=42)
    _setup_dukascopy_bid_ask_stub(monkeypatch, df, spread=0.30)

    engine = eng_mod.DukascopyBacktestEngine(initial_capital=100000.0, risk_per_trade_pct=0.01)

    def _stub_fc(ticker, history_df=None, df=None, **kwargs):
        src = history_df if history_df is not None else df
        c = float(src["close"].iloc[-1])
        return make_forecast_consensus(
            ticker=ticker, last_close=c, consensus_direction="BULLISH", consensus_score=0.85,
            suggested_entry=c, suggested_stop_loss=c - 12.0, suggested_tp1=c + 24.0,
        )

    _install_deterministic_forecaster_stub(engine, _stub_fc)
    summary = engine.run_backtest(
        "XAUUSD",
        datetime(2025, 1, 6, 0, 0, tzinfo=timezone.utc),
        datetime(2025, 1, 18, 12, 0, tzinfo=timezone.utc),
        step_bars=24,
        sample_count=10,
        pred_len=12,
    )
    assert summary.total_bars == 300
    assert summary.signals_evaluated >= 1
    assert summary.trades_executed >= 1
    assert len(summary.trade_log) == summary.trades_executed
    assert np.isfinite(summary.win_rate_pct)
    assert np.isfinite(summary.profit_factor)
    assert np.isfinite(summary.total_pnl_dollars)
    assert np.isfinite(summary.max_drawdown_pct)
    assert np.isfinite(summary.sharpe_ratio)


def test_T1_F6_02_next_bar_open_or_limit_entry_no_lookahead(monkeypatch):
    """T1-F6-02: Entry uses next-bar open/fill mechanics rather than same-bar close with zero friction."""
    eng_mod = require_module("modules.backtester.dukascopy_engine")
    df = generate_ohlcv_df(n_bars=200, start="2025-01-06T00:00:00Z", base_price=2400.0, drift=0.0, volatility=0.0005, spread=0.30, seed=1)
    # Create an unmistakable open jump on bar index 120 (first forward bar after 120-bar lookback)
    for col in ("open", "high", "low", "close"):
        df.iloc[119, df.columns.get_loc(col)] = 2400.0
    for col in ("bid_open", "bid_high", "bid_low", "bid_close"):
        df.iloc[119, df.columns.get_loc(col)] = 2399.85
    for col in ("ask_open", "ask_high", "ask_low", "ask_close"):
        df.iloc[119, df.columns.get_loc(col)] = 2400.15
    df.iloc[120, df.columns.get_loc("open")] = 2403.5
    df.iloc[120, df.columns.get_loc("bid_open")] = 2403.35
    df.iloc[120, df.columns.get_loc("ask_open")] = 2403.65
    df.iloc[120, df.columns.get_loc("low")] = 2403.0
    df.iloc[120, df.columns.get_loc("bid_low")] = 2402.85
    df.iloc[120, df.columns.get_loc("ask_low")] = 2403.15
    df.iloc[120, df.columns.get_loc("high")] = 2408.0
    df.iloc[120, df.columns.get_loc("bid_high")] = 2407.85
    df.iloc[120, df.columns.get_loc("ask_high")] = 2408.15
    df.iloc[120, df.columns.get_loc("close")] = 2407.0
    df.iloc[120, df.columns.get_loc("bid_close")] = 2406.85
    df.iloc[120, df.columns.get_loc("ask_close")] = 2407.15
    _setup_dukascopy_bid_ask_stub(monkeypatch, df, spread=0.30)

    engine = eng_mod.DukascopyBacktestEngine(initial_capital=100000.0, risk_per_trade_pct=0.01)
    fired = {"done": False}

    def _stub_fc(ticker, history_df=None, df=None, **kwargs):
        if fired["done"]:
            src = history_df if history_df is not None else df
            c = float(src["close"].iloc[-1])
            return make_forecast_consensus(ticker=ticker, last_close=c, consensus_score=0.50, passes_filter=False)
        fired["done"] = True
        return make_forecast_consensus(
            ticker=ticker, last_close=2400.0, consensus_direction="BULLISH", consensus_score=0.85,
            suggested_entry=2400.0, suggested_stop_loss=2390.0, suggested_tp1=2435.0, atr_14=5.0,
        )

    _install_deterministic_forecaster_stub(engine, _stub_fc)
    summary = engine.run_backtest(
        "XAUUSD",
        datetime(2025, 1, 6, 0, 0, tzinfo=timezone.utc),
        datetime(2025, 1, 14, 7, 0, tzinfo=timezone.utc),
        step_bars=24,
        sample_count=10,
        pred_len=12,
    )
    assert summary.trades_executed == 1
    trade = summary.trade_log[0]
    assert trade.entry_price >= 2403.5, f"Lookahead violation: entry_price={trade.entry_price} did not use next-bar open/ask"


def test_T1_F6_03_unified_sizing_via_risk_manager_size_trade(monkeypatch):
    """T1-F6-03: Backtester delegates sizing directly to `engine.risk_manager.size_trade`."""
    eng_mod = require_module("modules.backtester.dukascopy_engine")
    df = generate_ohlcv_df(n_bars=250, start="2025-01-06T00:00:00Z", base_price=2400.0, drift=0.0005, volatility=0.002, spread=0.20, seed=3)
    _setup_dukascopy_bid_ask_stub(monkeypatch, df, spread=0.20)

    engine = eng_mod.DukascopyBacktestEngine(initial_capital=100000.0, risk_per_trade_pct=0.01)
    orig_size = engine.risk_manager.size_trade
    calls = {"count": 0}

    def _spy_size(*args, **kwargs):
        calls["count"] += 1
        return orig_size(*args, **kwargs)

    monkeypatch.setattr(engine.risk_manager, "size_trade", _spy_size)

    def _stub_fc(ticker, history_df=None, df=None, **kwargs):
        src = history_df if history_df is not None else df
        c = float(src["close"].iloc[-1])
        return make_forecast_consensus(
            ticker=ticker, last_close=c, consensus_direction="BULLISH", consensus_score=0.85,
            suggested_entry=c, suggested_stop_loss=c - 10.0, suggested_tp1=c + 20.0, atr_14=5.0,
        )

    _install_deterministic_forecaster_stub(engine, _stub_fc)
    summary = engine.run_backtest(
        "XAUUSD",
        datetime(2025, 1, 6, 0, 0, tzinfo=timezone.utc),
        datetime(2025, 1, 16, 10, 0, tzinfo=timezone.utc),
        step_bars=24,
        sample_count=10,
        pred_len=12,
    )
    assert calls["count"] >= 1, "Backtester bypassed RiskAndOrderManager.size_trade()"
    assert summary.trades_executed >= 1


def test_T1_F6_04_daily_mtm_sharpe_and_max_drawdown(monkeypatch):
    """T1-F6-04: Daily MTM Sharpe & MaxDrawdown are computed on daily equity series, not sparse per-trade returns."""
    eng_mod = require_module("modules.backtester.dukascopy_engine")
    # 30 days = 720 bars; 1 winning trade (+$2,000) then 1 losing trade (-$1,000) -> peak 102000 -> trough ~101000 (~0.98% DD)
    df = generate_ohlcv_df(n_bars=720, start="2025-01-06T00:00:00Z", base_price=2400.0, drift=0.0, volatility=0.0002, spread=0.0, seed=9)
    # Force deterministic price geometry around bars 119..156 so Trade 1 hits TP1 (+$2,000) and Trade 2 hits SL (-$1,000)
    for col in ("open", "high", "low", "close", "bid_open", "bid_high", "bid_low", "bid_close", "ask_open", "ask_high", "ask_low", "ask_close"):
        df.iloc[119:160, df.columns.get_loc(col)] = 2400.0
    # Trade 1 (idx=120..131): entry=2400.0, SL=2380.0, TP1=2440.0 (50 units -> 1.2x leverage < 2.0x cap)
    for col in ("open", "close", "bid_open", "bid_close", "ask_open", "ask_close"):
        df.iloc[120, df.columns.get_loc(col)] = 2400.0
    for col in ("high", "bid_high", "ask_high"):
        df.iloc[120, df.columns.get_loc(col)] = 2402.0
        df.iloc[121, df.columns.get_loc(col)] = 2445.0
    for col in ("low", "bid_low", "ask_low"):
        df.iloc[120, df.columns.get_loc(col)] = 2398.0
        df.iloc[121, df.columns.get_loc(col)] = 2399.0
    for col in ("close", "bid_close", "ask_close"):
        df.iloc[121, df.columns.get_loc(col)] = 2440.0

    # Trade 2 (idx=144..155): entry=2400.0, SL=2380.0, TP1=2440.0
    for col in ("high", "bid_high", "ask_high"):
        df.iloc[144, df.columns.get_loc(col)] = 2401.0
        df.iloc[145, df.columns.get_loc(col)] = 2400.0
    for col in ("low", "bid_low", "ask_low"):
        df.iloc[144, df.columns.get_loc(col)] = 2398.0
        df.iloc[145, df.columns.get_loc(col)] = 2375.0
    for col in ("close", "bid_close", "ask_close"):
        df.iloc[145, df.columns.get_loc(col)] = 2378.0

    _setup_dukascopy_bid_ask_stub(monkeypatch, df, spread=0.0)

    # Zero out transaction costs if BacktestCostConfig is present so exact +$2,000 / -$1,000 MTM geometry holds cleanly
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
    call_idx = {"n": 0}

    def _stub_fc(ticker, history_df=None, df=None, **kwargs):
        call_idx["n"] += 1
        src = history_df if history_df is not None else df
        c = float(src["close"].iloc[-1])
        if call_idx["n"] in (1, 2):
            return make_forecast_consensus(
                ticker=ticker, last_close=c, consensus_direction="BULLISH", consensus_score=0.85,
                suggested_entry=c, suggested_stop_loss=c - 20.0, suggested_tp1=c + 40.0,
            )
        return make_forecast_consensus(ticker=ticker, last_close=c, consensus_score=0.50, passes_filter=False)

    _install_deterministic_forecaster_stub(engine, _stub_fc)
    summary = engine.run_backtest(
        "XAUUSD",
        datetime(2025, 1, 6, 0, 0, tzinfo=timezone.utc),
        datetime(2025, 2, 5, 0, 0, tzinfo=timezone.utc),
        step_bars=24,
        sample_count=10,
        pred_len=12,
    )
    # With 1 trade win (+$2000) and 1 trade loss (~-$1000) over 30 daily bars:
    # Per-trade naive Sharpe is >> 4.0 because std([+0.02, -0.01]) * sqrt(252) inflates sparse trades.
    # Daily MTM Sharpe with ~28 zero-return days is substantially lower than naive sqrt(252) per-trade Sharpe.
    assert summary.trades_executed == 2
    assert summary.winning_trades == 1 and summary.losing_trades == 1
    assert summary.trade_log[0].dollar_pnl > 1500.0
    assert summary.trade_log[1].dollar_pnl < -800.0
    trade_rets = [t.dollar_pnl / 100000.0 for t in summary.trade_log]
    naive_per_trade_sharpe = (np.mean(trade_rets) / np.std(trade_rets)) * np.sqrt(252)
    assert naive_per_trade_sharpe > 0.0
    assert abs(summary.sharpe_ratio - naive_per_trade_sharpe) > 0.5, (
        f"Sharpe ({summary.sharpe_ratio}) is within 0.5 of naive per-trade Sharpe ({naive_per_trade_sharpe:.2f})"
    )
    assert summary.sharpe_ratio < naive_per_trade_sharpe * 0.5, (
        f"Sharpe ({summary.sharpe_ratio}) matches inflated per-trade Sharpe ({naive_per_trade_sharpe:.2f}) instead of daily MTM Sharpe"
    )
    assert 0.5 <= summary.max_drawdown_pct <= 1.5, (
        f"Expected peak-to-trough max_drawdown_pct in [0.5, 1.5] (~0.98%-1.00%), got {summary.max_drawdown_pct}"
    )


def test_T1_F6_05_dual_bid_ask_spread_slippage_comm_swap(monkeypatch):
    """T1-F6-05: Realistic spread, slippage, commission, and swap strictly reduce net PnL vs zero-cost."""
    eng_mod = require_module("modules.backtester.dukascopy_engine")
    df_zero = generate_ohlcv_df(n_bars=220, start="2025-01-06T00:00:00Z", base_price=2400.0, drift=0.0, volatility=0.0002, spread=0.0, seed=5)
    # Force guaranteed TP1 hit after 36h (across midnight rollover)
    for col in ("high", "bid_high", "ask_high"):
        df_zero.iloc[120:155, df_zero.columns.get_loc(col)] = 2405.0
        df_zero.iloc[155:170, df_zero.columns.get_loc(col)] = 2430.0

    df_cost = df_zero.copy()
    for side in ("ask_open", "ask_high", "ask_low", "ask_close"):
        df_cost[side] = df_cost[side] + 0.30
    df_cost["spread"] = 0.30

    def _run_with_df(frame, slippage_bps=0.0, comm=0.0, swap=0.0):
        _setup_dukascopy_bid_ask_stub(monkeypatch, frame, spread=float(frame["spread"].iloc[0]))
        import config.settings as settings_mod

        base_cfg_fn = settings_mod.get_config
        cfg = base_cfg_fn()
        # Check engine/config supports cost knobs
        has_cost_knobs = any(hasattr(cfg, a) for a in ("backtest", "execution_costs", "slippage_bps")) or any(
            k in inspect.signature(eng_mod.DukascopyBacktestEngine.__init__).parameters
            for k in ("slippage_bps", "commission_per_trade", "cost_config", "backtest_config")
        )
        if not has_cost_knobs:
            pytest.fail("DukascopyBacktestEngine/Config missing execution cost parameters (spread/slippage/commission/swap)")

        is_zero = slippage_bps == 0.0 and comm == 0.0 and swap == 0.0 and float(frame["spread"].iloc[0]) == 0.0
        cost_cfg = settings_mod.BacktestCostConfig(
            spread_bps=0.0 if is_zero else 3.5,
            slippage_bps=float(slippage_bps),
            commission_bps=float(comm),
            swap_bps_per_night=float(swap),
            use_bid_ask_spread=True,
            symbol_spread_bps={"XAUUSD": 0.0} if is_zero else {"XAUUSD": 3.5},
        )

        def _override_cfg():
            c = base_cfg_fn()
            c.backtest = cost_cfg
            return c

        monkeypatch.setattr(settings_mod, "get_config", _override_cfg)
        if hasattr(eng_mod, "get_config"):
            monkeypatch.setattr(eng_mod, "get_config", _override_cfg)

        init_params = inspect.signature(eng_mod.DukascopyBacktestEngine.__init__).parameters
        engine_kwargs = dict(initial_capital=100000.0, risk_per_trade_pct=0.01)
        if "cost_config" in init_params:
            engine_kwargs["cost_config"] = cost_cfg
        elif "backtest_config" in init_params:
            engine_kwargs["backtest_config"] = cost_cfg
        engine = eng_mod.DukascopyBacktestEngine(**engine_kwargs)
        if hasattr(engine, "cost_config"):
            engine.cost_config = cost_cfg
        if hasattr(engine, "backtest_config"):
            engine.backtest_config = cost_cfg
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

        _install_deterministic_forecaster_stub(engine, _fc)
        return engine.run_backtest("XAUUSD", datetime(2025, 1, 6, tzinfo=timezone.utc), datetime(2025, 1, 15, tzinfo=timezone.utc), step_bars=24, sample_count=10, pred_len=48)

    s_zero = _run_with_df(df_zero)
    s_cost = _run_with_df(df_cost, slippage_bps=5.0, comm=4.0, swap=2.0)
    assert s_cost.total_pnl_dollars < s_zero.total_pnl_dollars


def test_T1_F6_06_thin_cli_routing_backtest_gold_and_events(monkeypatch, tiny_kronos_model_pair, isolated_workspace: Path):
    """T1-F6-06: `scripts/backtest_gold.py` delegates directly to `DukascopyBacktestEngine` (no duplicate loop)."""
    eng_mod = require_module("modules.backtester.dukascopy_engine")
    gold_mod = require_module("scripts.backtest_gold")

    start_dt = (datetime.now(timezone.utc) - timedelta(hours=220)).replace(minute=0, second=0, microsecond=0)
    df = generate_ohlcv_df(n_bars=230, start=start_dt, base_price=2400.0, drift=0.0005, spread=0.30, seed=19)
    _setup_dukascopy_bid_ask_stub(monkeypatch, df, spread=0.30)

    called = {"run_backtest": 0}
    orig_run = eng_mod.DukascopyBacktestEngine.run_backtest

    def _spy_run_backtest(self, *args, **kwargs):
        called["run_backtest"] += 1
        _install_deterministic_forecaster_stub(
            self,
            lambda ticker, history_df=None, df=None, **kw: make_forecast_consensus(
                ticker=ticker, last_close=float((history_df if history_df is not None else df)["close"].iloc[-1]),
                consensus_score=0.85,
            ),
        )
        return orig_run(self, *args, **kwargs)

    monkeypatch.setattr(eng_mod.DukascopyBacktestEngine, "run_backtest", _spy_run_backtest)
    gold_mod.run_gold_backtest(days=10, step_bars=24, sample_count=10, pred_len=12, deterministic=True)
    assert called["run_backtest"] >= 1, "backtest_gold.py duplicated backtest loop instead of delegating to DukascopyBacktestEngine"


# ============================================================================
# F7: Validation Suite & Monte Carlo (`modules/backtester/validation.py`)
# ============================================================================


def _make_sample_trade_log(n_wins=22, n_losses=18, win_pnl=2000.0, loss_pnl=-1000.0):
    eng_mod = require_module("modules.backtester.dukascopy_engine")
    trades = []
    regimes = ["Risk-On", "Risk-Off", "Neutral", "Inflation Shock"]
    base_dt = datetime(2024, 1, 1, 1, 0, tzinfo=timezone.utc)
    for i in range(n_wins + n_losses):
        is_win = i < n_wins
        pnl = win_pnl if is_win else loss_pnl
        entry_dt = base_dt + timedelta(days=i)
        exit_dt = entry_dt + timedelta(hours=8)
        kwargs = dict(
            trade_id=i + 1,
            ticker="XAUUSD",
            action="BUY",
            entry_time=entry_dt.isoformat(),
            exit_time=exit_dt.isoformat(),
            entry_price=2400.0,
            exit_price=2420.0 if is_win else 2390.0,
            stop_loss=2390.0,
            take_profit=2420.0,
            pnl_pct=0.83 if is_win else -0.42,
            dollar_pnl=pnl,
            outcome="WIN_TP" if is_win else "LOSS_SL",
            consensus_score=0.82,
            holding_bars=8,
        )
        tr_fields = getattr(eng_mod.TradeResult, "__dataclass_fields__", {})
        if "regime" in tr_fields:
            kwargs["regime"] = regimes[i % len(regimes)]
        if "market_regime" in tr_fields:
            kwargs["market_regime"] = regimes[i % len(regimes)]
        trades.append(eng_mod.TradeResult(**kwargs))
    return trades


def test_T1_F7_01_monte_carlo_1000_sims_ci_and_tail_risk():
    """T1-F7-01: Monte Carlo executes >= 1,000 sims and reports CIs + tail drawdown + P(neg return)."""
    val_mod = require_module("modules.backtester.validation")
    mc_fn = require_attr(val_mod, "run_monte_carlo_validation", "validation")
    trades = _make_sample_trade_log()
    res = mc_fn(trades, n_simulations=1000, seed=42)
    assert res["n_simulations"] == 1000 or getattr(res, "n_simulations", 0) == 1000
    data = res if isinstance(res, dict) else vars(res)
    for key in ("dd_95_pct", "dd_99_pct", "prob_negative_return"):
        assert key in data, f"Missing MC metric '{key}'"
    assert 0.0 <= data["prob_negative_return"] <= 1.0


def test_T1_F7_02_monte_carlo_reproducibility_and_tail_ordering():
    """T1-F7-02: Identical MC seed reproduces identical quantiles and respects tail ordering."""
    val_mod = require_module("modules.backtester.validation")
    mc_fn = require_attr(val_mod, "run_monte_carlo_validation", "validation")
    trades = _make_sample_trade_log()
    r1 = mc_fn(trades, n_simulations=1000, seed=42)
    r2 = mc_fn(trades, n_simulations=1000, seed=42)
    d1 = r1 if isinstance(r1, dict) else vars(r1)
    d2 = r2 if isinstance(r2, dict) else vars(r2)
    assert d1["dd_95_pct"] == d2["dd_95_pct"]
    assert d1["dd_99_pct"] == d2["dd_99_pct"]
    assert d1["dd_50_pct"] <= d1["dd_95_pct"] <= d1["dd_99_pct"]
    assert d1["return_p05_pct"] <= d1["return_p50_pct"] <= d1["return_p95_pct"]


def test_T1_F7_03_transaction_cost_slippage_stress_monotonic():
    """T1-F7-03: 1.0x -> 1.5x -> 2.0x transaction cost stress degrades PnL & PF monotonically."""
    val_mod = require_module("modules.backtester.validation")
    stress_fn = require_attr(val_mod, "run_cost_stress_test", "validation")
    trades = _make_sample_trade_log()
    res = stress_fn(trades, multipliers=[1.0, 1.5, 2.0], base_cost_per_trade=50.0)
    assert res[2.0]["net_pnl"] <= res[1.5]["net_pnl"] <= res[1.0]["net_pnl"]
    assert res[2.0]["profit_factor"] <= res[1.0]["profit_factor"]


def test_T1_F7_04_parameter_sensitivity_sweep():
    """T1-F7-04: Parameter sensitivity matrix evaluates consensus & R:R grid cleanly."""
    val_mod = require_module("modules.backtester.validation")
    sens_fn = require_attr(val_mod, "run_parameter_sensitivity", "validation")
    df = generate_ohlcv_df(n_bars=240, start="2025-01-06T00:00:00Z", base_price=2400.0, drift=0.0005, spread=0.30)
    rows = sens_fn(df, consensus_grid=[0.65, 0.70, 0.75], rr_grid=[1.8, 2.0, 2.5])
    assert len(rows) == 9
    for row in rows:
        for k in ("trades", "profit_factor", "sharpe_ratio", "max_drawdown_pct", "net_pnl"):
            assert k in row


def test_T1_F7_05_market_regime_performance_breakdown():
    """T1-F7-05: Regime breakdown partitions trades across regimes and reconciles PnL sum."""
    val_mod = require_module("modules.backtester.validation")
    reg_fn = require_attr(val_mod, "compute_regime_breakdown", "validation")
    trades = _make_sample_trade_log(n_wins=12, n_losses=8)
    breakdown = reg_fn(trades)
    assert sum(v["trades"] for v in breakdown.values()) == len(trades)
    assert sum(v["net_pnl"] for v in breakdown.values()) == pytest.approx(sum(t.dollar_pnl for t in trades), abs=1e-2)


def test_T1_F7_06_run_validation_suite_cli_artifact_generation(monkeypatch, isolated_workspace: Path):
    """T1-F7-06: `scripts/run_validation_suite.py` produces full validation JSON artifact."""
    script_path = ROOT / "scripts" / "run_validation_suite.py"
    if not script_path.exists():
        pytest.fail(f"Required PROJECT.md CLI script missing: {script_path}")

    df = generate_ohlcv_df(n_bars=500, start="2021-11-01T00:00:00Z", base_price=1800.0, drift=0.0004, spread=0.30)
    _setup_dukascopy_bid_ask_stub(monkeypatch, df, spread=0.30)
    install_tiny_kronos(monkeypatch, seed=42)

    monkeypatch.setattr(sys, "argv", [str(script_path), "--fast", "--n-simulations", "1000"])
    try:
        runpy.run_path(str(script_path), run_name="__main__")
    except SystemExit as exc:
        assert exc.code in (0, None)

    json_files = list(isolated_workspace.glob("validation_*.json"))
    assert len(json_files) >= 1
    payload = json.loads(json_files[0].read_text(encoding="utf-8"))
    for key in ("in_sample", "out_of_sample", "monte_carlo", "cost_stress", "parameter_sensitivity", "regime_breakdown"):
        assert key in payload


# ============================================================================
# F8: Live Overnight Pipeline & Resilience (`scripts/run_pipeline.py`)
# ============================================================================


def _stub_live_feeds(monkeypatch, tickers=("XAUUSD", "SPY")):
    import requests
    import yfinance as yf

    rss_xml = b"""<?xml version="1.0" encoding="UTF-8"?>
    <rss version="2.0"><channel>
      <item><title>Fed signals steady rates as Gold XAUUSD and SPY rally</title><description>Risk-on tone</description></item>
      <item><title>NVDA AI chip demand lifts QQQ and tech</title><description>Equities strong</description></item>
      <item><title>EURUSD and BTCUSD hold breakout levels</title><description>Broad momentum</description></item>
    </channel></rss>"""

    monkeypatch.setattr(
        requests,
        "get",
        lambda url, **kw: SimpleNamespace(status_code=200, content=rss_xml, json=lambda: []),
    )

    df = generate_ohlcv_df(n_bars=180, start="2025-04-01T00:00:00Z", base_price=2400.0, drift=0.0008, spread=0.30, seed=7)
    _setup_dukascopy_bid_ask_stub(monkeypatch, df, spread=0.30)

    yf_df = df[["open", "high", "low", "close", "volume"]].copy()
    yf_df.index.name = "Datetime"
    monkeypatch.setattr(yf, "download", lambda *a, **kw: yf_df.copy())


def test_T1_F8_01_nominal_overnight_pipeline_dry_run(monkeypatch, tiny_kronos_model_pair, isolated_workspace: Path):
    """T1-F8-01: Nominal dry-run overnight pipeline completes and writes Morning Brief in isolated dir."""
    pipe_mod = require_module("scripts.run_pipeline")
    _stub_live_feeds(monkeypatch)
    run_fn = require_attr(pipe_mod, "run_overnight_pipeline", "run_pipeline")
    assert_callable_accepts_params(run_fn, ["tickers", "sample_count", "pred_len", "dry_run"], "run_overnight_pipeline")

    run_fn(tickers=["XAUUSD", "SPY"], sample_count=5, pred_len=6, dry_run=True)
    briefs = list(isolated_workspace.glob("morning_brief_*.txt"))
    assert len(briefs) == 1


def test_T1_F8_02_run_pipeline_cli_flag_parsing(monkeypatch, tiny_kronos_model_pair, isolated_workspace: Path):
    """T1-F8-02: `scripts/run_pipeline.py` CLI parses `--tickers`, `--sample-count`, `--pred-len`, `--dry-run`."""
    script_path = ROOT / "scripts" / "run_pipeline.py"
    _stub_live_feeds(monkeypatch)
    monkeypatch.setattr(
        sys,
        "argv",
        [str(script_path), "--tickers", "XAUUSD", "EURUSD", "--sample-count", "5", "--pred-len", "6", "--dry-run"],
    )
    try:
        runpy.run_path(str(script_path), run_name="__main__")
    except SystemExit as exc:
        assert exc.code in (0, None)
    assert len(list(isolated_workspace.glob("morning_brief_*.txt"))) == 1


def test_T1_F8_03_all_candidates_filtered_cash_day(monkeypatch, isolated_workspace: Path):
    """T1-F8-03: When all assets fail 70% Kronos gate, zero orders are staged (`Cash is a Position`)."""
    pipe_mod = require_module("scripts.run_pipeline")
    fc_mod = require_module("modules.kronos_engine.forecaster")
    _stub_live_feeds(monkeypatch)

    monkeypatch.setattr(
        fc_mod.KronosPathForecaster,
        "run_100_paths",
        lambda self, ticker, *a, **kw: make_forecast_consensus(ticker=ticker, consensus_score=0.55, passes_filter=False),
    )

    run_fn = require_attr(pipe_mod, "run_overnight_pipeline", "run_pipeline")
    run_fn(tickers=["XAUUSD", "EURUSD"], sample_count=5, pred_len=6, dry_run=True)

    staged = isolated_workspace / "staged_bracket_orders.json"
    if staged.exists():
        assert json.loads(staged.read_text(encoding="utf-8")) == []
    briefs = list(isolated_workspace.glob("morning_brief_*.txt"))
    assert len(briefs) == 1
    assert "no trades" in briefs[0].read_text(encoding="utf-8").lower()


def test_T1_F8_04_multi_asset_universe_coverage(monkeypatch, isolated_workspace: Path):
    """T1-F8-04: Multi-asset universe evaluates FX, commodity, equity, and crypto without starvation."""
    pipe_mod = require_module("scripts.run_pipeline")
    fc_mod = require_module("modules.kronos_engine.forecaster")
    _stub_live_feeds(monkeypatch)

    seen_tickers = []

    def _spy_fc(self, ticker, *a, **kw):
        seen_tickers.append(ticker)
        return make_forecast_consensus(ticker=ticker, consensus_score=0.82, passes_filter=True)

    monkeypatch.setattr(fc_mod.KronosPathForecaster, "run_100_paths", _spy_fc)
    run_fn = require_attr(pipe_mod, "run_overnight_pipeline", "run_pipeline")
    run_fn(tickers=["XAUUSD", "EURUSD", "SPY", "NVDA", "BTCUSD"], sample_count=5, pred_len=6, dry_run=True)

    assert any(t in seen_tickers for t in ("SPY", "NVDA", "BTCUSD")), f"Equities/crypto starved: {seen_tickers}"


def test_T1_F8_05_schedule_pipeline_run_now_single_cycle(monkeypatch):
    """T1-F8-05: `schedule_pipeline.py` `--run-now` triggers `run_overnight_pipeline` immediately."""
    sched_mod = require_module("scripts.schedule_pipeline")
    called = {"count": 0, "tickers": None, "sample_count": None}

    class _BreakLoop(Exception):
        pass

    def _fake_pipeline(tickers=None, sample_count=100, **kwargs):
        called["count"] += 1
        called["tickers"] = tickers
        called["sample_count"] = sample_count

    def _stop_sleep(_s):
        raise _BreakLoop("stop loop")

    monkeypatch.setattr(sched_mod, "run_overnight_pipeline", _fake_pipeline)
    monkeypatch.setattr(sched_mod.time, "sleep", _stop_sleep)

    with pytest.raises(_BreakLoop):
        sched_mod.schedule_daemon(tickers=["XAUUSD"], sample_count=10, run_immediately=True)

    assert called["count"] == 1
    assert called["tickers"] == ["XAUUSD"]
    assert called["sample_count"] == 10


def test_T1_F8_06_morning_brief_and_staged_bracket_json_schema(monkeypatch, isolated_workspace: Path):
    """T1-F8-06: Staged bracket JSON conforms to expected schema when >= 1 trade passes."""
    pipe_mod = require_module("scripts.run_pipeline")
    fc_mod = require_module("modules.kronos_engine.forecaster")
    _stub_live_feeds(monkeypatch)

    monkeypatch.setattr(
        fc_mod.KronosPathForecaster,
        "run_100_paths",
        lambda self, ticker, *a, **kw: make_forecast_consensus(ticker=ticker, consensus_score=0.85, passes_filter=True),
    )
    run_fn = require_attr(pipe_mod, "run_overnight_pipeline", "run_pipeline")
    run_fn(tickers=["XAUUSD", "SPY"], sample_count=5, pred_len=6, dry_run=True)

    staged = isolated_workspace / "staged_bracket_orders.json"
    assert staged.exists()
    orders = json.loads(staged.read_text(encoding="utf-8"))
    assert isinstance(orders, list) and len(orders) >= 1
    first = orders[0]
    for key in ("ticker", "action", "order_type", "quantity", "entry_price", "stop_loss", "take_profit_1", "dollar_risk", "reward_to_risk", "why_this_could_fail", "status"):
        assert key in first
    assert first["order_type"] == "BRACKET"
    assert first["quantity"] > 0
    assert first["reward_to_risk"] >= 2.0
    assert first["status"] in {"SIMULATED", "DRY_RUN", "STAGED"}
