"""
Deferred-import & canonical `PROJECT.md` contract verification helpers for E2E tests.

Why deferred imports?
Milestones M1-M4 are implemented concurrently with the E2E suite. Importing missing
modules/symbols at test collection time would crash `--collect-only`. Instead,
tests import targets lazily inside test functions via these helpers and fail
honestly via `pytest.fail(...)` (NEVER `pytest.skip`) whenever a `PROJECT.md`
contract is absent or violated.
"""

from __future__ import annotations

import dataclasses
import importlib
import inspect
from datetime import datetime, timezone
from typing import Any, Dict, Iterable, List, Optional, Sequence

import numpy as np
import pandas as pd
import pytest


def require_module(module_path: str) -> Any:
    """Import a contract module or fail honestly via `pytest.fail`."""
    try:
        return importlib.import_module(module_path)
    except Exception as exc:
        pytest.fail(f"Required PROJECT.md module '{module_path}' could not be imported: {exc}")


def require_attr(obj: Any, attr_name: str, context: str = "") -> Any:
    """Return `getattr(obj, attr_name)` or fail honestly via `pytest.fail`."""
    if not hasattr(obj, attr_name):
        label = context or getattr(obj, "__name__", repr(obj))
        pytest.fail(f"Required PROJECT.md contract attribute '{attr_name}' missing on {label}")
    return getattr(obj, attr_name)


def assert_has_fields(obj: Any, required_fields: Sequence[str], context: str = "") -> None:
    """Assert that every canonical `PROJECT.md` field exists on an instance or dataclass."""
    missing = [f for f in required_fields if not hasattr(obj, f)]
    if missing:
        label = context or type(obj).__name__
        pytest.fail(f"{label} missing canonical PROJECT.md fields: {missing}")


def assert_callable_accepts_params(fn: Any, required_params: Sequence[str], context: str = "") -> None:
    """Verify callable signature includes canonical `PROJECT.md` parameter names (or **kwargs)."""
    sig = inspect.signature(fn)
    params = sig.parameters
    has_var_kw = any(p.kind == inspect.Parameter.VAR_KEYWORD for p in params.values())
    if has_var_kw:
        return
    missing = [p for p in required_params if p not in params]
    if missing:
        label = context or getattr(fn, "__name__", repr(fn))
        pytest.fail(f"{label} signature {sig} missing canonical PROJECT.md parameters: {missing}")


def assert_utc_ohlcv_df(df: pd.DataFrame, require_bid_ask: bool = True) -> None:
    """Validate `PROJECT.md § Data Loader` DataFrame invariants."""
    assert isinstance(df, pd.DataFrame), f"Expected DataFrame, got {type(df)}"
    assert not df.empty, "OHLCV DataFrame must not be empty"
    assert isinstance(df.index, pd.DatetimeIndex), f"Expected DatetimeIndex, got {type(df.index)}"
    assert df.index.tz is not None, "DatetimeIndex must be timezone-aware UTC"
    assert str(df.index.tz) in ("UTC", "datetime.timezone.utc", "utc"), f"Expected UTC tz, got {df.index.tz}"
    assert df.index.is_monotonic_increasing, "DatetimeIndex must be ascending monotonic"
    assert not df.index.has_duplicates, "DatetimeIndex must not contain duplicate timestamps"

    base_cols = ["open", "high", "low", "close", "volume"]
    for col in base_cols:
        assert col in df.columns, f"Missing required OHLCV column '{col}'"
        assert df[col].dtype == np.float64, f"Column '{col}' must be float64, got {df[col].dtype}"
        assert not df[col].isna().any(), f"Column '{col}' contains NaNs"

    if require_bid_ask:
        bid_ask_cols = [
            "bid_open", "bid_high", "bid_low", "bid_close",
            "ask_open", "ask_high", "ask_low", "ask_close",
            "spread",
        ]
        for col in bid_ask_cols:
            assert col in df.columns, f"Missing required BID/ASK column '{col}'"
            assert df[col].dtype == np.float64, f"Column '{col}' must be float64, got {df[col].dtype}"
            assert not df[col].isna().any(), f"Column '{col}' contains NaNs"
        assert (df["spread"] >= 0).all(), "Spread must be non-negative"


CANONICAL_FORECAST_FIELDS = (
    "ticker",
    "timestamp",
    "last_close",
    "sample_count",
    "pred_len",
    "bullish_count",
    "bearish_count",
    "consensus_score",
    "consensus_direction",
    "mean_path",
    "p10_path",
    "p50_path",
    "p90_path",
    "expected_return_pct",
    "median_return_pct",
    "suggested_entry",
    "suggested_stop_loss",
    "suggested_tp1",
    "suggested_tp2",
    "suggested_tp3",
    "atr_14",
    "volatility_pct",
    "path_snr",
    "intra_min_low_p10",
    "intra_max_high_p90",
    "stop_distance_pct",
    "estimated_cost_pct",
    "net_expected_return_pct",
    "seed",
)

CANONICAL_MACRO_FIELDS = (
    "timestamp",
    "market_regime",
    "geopolitical_risk_score",
    "flagged_tickers",
    "headlines",
    "narrative_summary",
    "regime_features",
)

CANONICAL_PROPOSAL_FIELDS = (
    "ticker",
    "action",
    "entry_price",
    "stop_loss",
    "take_profit_1",
    "take_profit_2",
    "take_profit_3",
    "reward_to_risk",
    "consensus_score",
    "bull_thesis",
    "bear_thesis",
    "why_this_could_fail",
    "final_verdict",
    "confidence_label",
    "veto_reason",
)


def make_forecast_consensus(
    ticker: str = "XAUUSD",
    last_close: float = 2500.0,
    consensus_direction: str = "BULLISH",
    consensus_score: float = 0.82,
    sample_count: int = 20,
    pred_len: int = 12,
    passes_filter: Optional[bool] = None,
    expected_return_pct: float = 0.50,
    median_return_pct: float = 0.45,
    suggested_entry: Optional[float] = None,
    suggested_stop_loss: Optional[float] = None,
    suggested_tp1: Optional[float] = None,
    suggested_tp2: Optional[float] = None,
    suggested_tp3: Optional[float] = None,
    atr_14: Optional[float] = None,
    volatility_pct: float = 0.40,
    path_snr: float = 1.50,
    stop_distance_pct: float = 0.60,
    estimated_cost_pct: float = 0.04,
    net_expected_return_pct: Optional[float] = None,
    seed: Optional[int] = 42,
) -> Any:
    """
    Construct a `ForecastConsensus` instance while enforcing canonical `PROJECT.md` fields.
    """
    fc_mod = require_module("modules.kronos_engine.forecaster")
    fc_cls = require_attr(fc_mod, "ForecastConsensus", "forecaster")

    dc_fields = set(fc_cls.__dataclass_fields__.keys()) if dataclasses.is_dataclass(fc_cls) else set()
    # Downstream fixtures only require the core + M1 telemetry fields needed to construct ForecastConsensus;
    # F2 tests enforce full CANONICAL_FORECAST_FIELDS strictly on real KronosPathForecaster outputs.
    required_for_fixture = (
        "ticker", "last_close", "consensus_direction", "consensus_score",
        "suggested_entry", "suggested_stop_loss", "suggested_tp1", "suggested_tp2", "suggested_tp3",
        "atr_14", "volatility_pct", "path_snr", "stop_distance_pct", "estimated_cost_pct", "net_expected_return_pct", "seed",
    )
    missing = [f for f in required_for_fixture if f not in dc_fields and not hasattr(fc_cls, f)]
    if missing:
        pytest.fail(f"ForecastConsensus missing canonical PROJECT.md fields: {missing}")

    entry = float(suggested_entry if suggested_entry is not None else last_close)
    resolved_atr = float(atr_14) if atr_14 is not None else round(float(last_close) * 0.004, 6)
    default_sl_dist = max(resolved_atr * 1.5, entry * 0.005)
    if consensus_direction == "BULLISH":
        sl = float(suggested_stop_loss if suggested_stop_loss is not None else entry - default_sl_dist)
        dist = abs(entry - sl)
        tp1 = float(suggested_tp1 if suggested_tp1 is not None else entry + 2.0 * dist)
        tp2 = float(suggested_tp2 if suggested_tp2 is not None else entry + 3.0 * dist)
        tp3 = float(suggested_tp3 if suggested_tp3 is not None else entry + 4.0 * dist)
        bull_n = int(round(consensus_score * sample_count))
        bear_n = sample_count - bull_n
    else:
        sl = float(suggested_stop_loss if suggested_stop_loss is not None else entry + default_sl_dist)
        dist = abs(sl - entry)
        tp1 = float(suggested_tp1 if suggested_tp1 is not None else entry - 2.0 * dist)
        tp2 = float(suggested_tp2 if suggested_tp2 is not None else entry - 3.0 * dist)
        tp3 = float(suggested_tp3 if suggested_tp3 is not None else entry - 4.0 * dist)
        bear_n = int(round(consensus_score * sample_count))
        bull_n = sample_count - bear_n

    p10 = min(sl, entry * 0.995) if consensus_direction == "BULLISH" else min(tp1, entry * 0.99)
    p50 = tp1 if abs(tp1 - entry) < abs(tp2 - entry) else entry
    p90 = tp3 if consensus_direction == "BULLISH" else max(sl, entry * 1.005)
    net_ret = float(net_expected_return_pct if net_expected_return_pct is not None else (expected_return_pct - estimated_cost_pct))

    ts_idx = pd.date_range("2025-05-01T02:00:00Z", periods=pred_len, freq="1h", tz="UTC")
    path_arr = np.linspace(entry, tp1, pred_len)
    median_df = pd.DataFrame(
        {"open": path_arr, "high": path_arr * 1.001, "low": path_arr * 0.999, "close": path_arr},
        index=ts_idx,
    )
    all_paths = np.zeros((sample_count, pred_len, 6), dtype=np.float32)
    all_paths[:, :, :4] = median_df[["open", "high", "low", "close"]].values[None, :, :]
    all_paths[:bull_n, -1, 3] = entry * 1.01
    all_paths[bull_n:, -1, 3] = entry * 0.99

    values: Dict[str, Any] = {
        "ticker": ticker,
        "timestamp": "2025-05-01T01:00:00+00:00",
        "last_close": float(last_close),
        "sample_count": sample_count,
        "pred_len": pred_len,
        "bullish_count": bull_n,
        "bearish_count": bear_n,
        "bullish_paths": bull_n,
        "bearish_paths": bear_n,
        "total_paths": sample_count,
        "consensus_score": float(consensus_score),
        "consensus_direction": consensus_direction,
        "passes_filter": bool(passes_filter if passes_filter is not None else (consensus_score >= 0.70)),
        "mean_path": path_arr.tolist(),
        "p10_path": (path_arr * 0.995).tolist(),
        "p50_path": path_arr.tolist(),
        "p90_path": (path_arr * 1.005).tolist(),
        "p10_price": float(p10),
        "p50_price": float(p50),
        "p90_price": float(p90),
        "expected_return_pct": float(expected_return_pct),
        "median_return_pct": float(median_return_pct),
        "suggested_entry": entry,
        "suggested_stop_loss": sl,
        "suggested_tp1": tp1,
        "suggested_tp2": tp2,
        "suggested_tp3": tp3,
        "median_path": median_df,
        "all_paths": all_paths,
        "atr_14": resolved_atr,
        "volatility_pct": float(volatility_pct),
        "path_snr": float(path_snr),
        "intra_min_low_p10": float(min(sl, entry - resolved_atr)),
        "intra_max_high_p90": float(max(tp3, entry + resolved_atr)),
        "stop_distance_pct": float(stop_distance_pct),
        "estimated_cost_pct": float(estimated_cost_pct),
        "net_expected_return_pct": net_ret,
        "seed": seed,
    }
    filtered = {k: v for k, v in values.items() if k in dc_fields}
    return fc_cls(**filtered)


def make_macro_brief(
    market_regime: str = "Risk-On",
    geopolitical_risk_score: float = 0.25,
    flagged_tickers: Optional[List[str]] = None,
    headlines: Optional[List[str]] = None,
    narrative_summary: str = "Macro environment steady.",
    regime_features: Optional[Dict[str, float]] = None,
    timestamp: str = "2025-05-01T01:00:00+00:00",
) -> Any:
    """Construct `MacroBrief` while enforcing canonical `PROJECT.md` fields."""
    scout_mod = require_module("modules.world_monitor.scout")
    mb_cls = require_attr(scout_mod, "MacroBrief", "scout")

    dc_fields = set(mb_cls.__dataclass_fields__.keys()) if dataclasses.is_dataclass(mb_cls) else set()
    missing = [f for f in CANONICAL_MACRO_FIELDS if f not in dc_fields and not hasattr(mb_cls, f)]
    if missing:
        pytest.fail(f"MacroBrief missing canonical PROJECT.md fields: {missing}")

    hl = headlines or ["- Fed holds steady", "- Equities rally", "- Gold consolidates", "- Oil steady", "- USD mixed"]
    ft = flagged_tickers or ["XAUUSD", "EURUSD", "SPY", "NVDA"]
    rf = regime_features if regime_features is not None else {"trend_score": 0.5, "vol_z": 0.1}

    values: Dict[str, Any] = {
        "timestamp": timestamp,
        "market_regime": market_regime,
        "geopolitical_risk_score": float(geopolitical_risk_score),
        "flagged_tickers": ft,
        "headlines": hl,
        "headline_summary": hl,
        "narrative_summary": narrative_summary,
        "regime_features": rf,
        "raw_intelligence": [],
    }
    filtered = {k: v for k, v in values.items() if k in dc_fields}
    return mb_cls(**filtered)


def make_trade_proposal(
    ticker: str = "EURUSD",
    action: str = "BUY",
    entry_price: float = 1.1000,
    stop_loss: float = 1.0950,
    take_profit_1: float = 1.1100,
    take_profit_2: float = 1.1150,
    take_profit_3: float = 1.1200,
    reward_to_risk: float = 2.0,
    consensus_score: float = 0.80,
    veto_reason: str = "",
) -> Any:
    """Construct `TradeProposal` while enforcing canonical `PROJECT.md` fields."""
    comm_mod = require_module("modules.trading_agents.committee")
    tp_cls = require_attr(comm_mod, "TradeProposal", "committee")

    dc_fields = set(tp_cls.__dataclass_fields__.keys()) if dataclasses.is_dataclass(tp_cls) else set()
    missing = [f for f in CANONICAL_PROPOSAL_FIELDS if f not in dc_fields and not hasattr(tp_cls, f)]
    if missing:
        pytest.fail(f"TradeProposal missing canonical PROJECT.md fields: {missing}")

    values: Dict[str, Any] = {
        "ticker": ticker,
        "action": action,
        "decision": action,
        "entry_price": float(entry_price),
        "stop_loss": float(stop_loss),
        "take_profit_1": float(take_profit_1),
        "take_profit_2": float(take_profit_2),
        "take_profit_3": float(take_profit_3),
        "reward_to_risk": float(reward_to_risk),
        "consensus_score": float(consensus_score),
        "confidence_score": float(consensus_score),
        "bull_thesis": ["Strong directional consensus"],
        "bull_arguments": ["Strong directional consensus"],
        "bear_thesis": ["Macro headline risk"],
        "bear_arguments": ["Macro headline risk"],
        "why_this_could_fail": "Sudden macro shock invalidates stop level.",
        "final_verdict": f"{action} setup validated.",
        "committee_verdict_summary": f"{action} setup validated.",
        "confidence_label": "HIGH" if consensus_score >= 0.8 else "MEDIUM",
        "veto_reason": veto_reason,
    }
    filtered = {k: v for k, v in values.items() if k in dc_fields}
    return tp_cls(**filtered)


def make_sized_order(
    ticker: str = "NVDA",
    action: str = "BUY",
    quantity: float = 25.0,
    entry_price: float = 120.0,
    stop_loss: float = 116.0,
    take_profit_1: float = 128.0,
    take_profit_2: float = 132.0,
    take_profit_3: float = 136.0,
    dollar_risk: float = 100.0,
    reward_to_risk: float = 2.0,
    staged_at: Optional[str] = None,
) -> Any:
    """Construct `SizedTradeOrder` from `modules/execution/risk_and_order.py`."""
    risk_mod = require_module("modules.execution.risk_and_order")
    order_cls = require_attr(risk_mod, "SizedTradeOrder", "risk_and_order")
    return order_cls(
        ticker=ticker,
        action=action,
        order_type="BRACKET",
        quantity=float(quantity),
        entry_price=float(entry_price),
        stop_loss=float(stop_loss),
        take_profit_1=float(take_profit_1),
        take_profit_2=float(take_profit_2),
        take_profit_3=float(take_profit_3),
        dollar_risk=float(dollar_risk),
        reward_to_risk=float(reward_to_risk),
        why_this_could_fail="Unexpected earnings/macro gap breaks stop loss.",
        staged_at=staged_at or datetime.now(timezone.utc).isoformat(),
        status="STAGED",
    )


def resolve_stage_alpaca_bracket_order(manager: Any) -> Any:
    """Resolve `stage_alpaca_bracket_order` as a method or module function per `PROJECT.md`."""
    risk_mod = require_module("modules.execution.risk_and_order")
    if hasattr(manager, "stage_alpaca_bracket_order"):
        return getattr(manager, "stage_alpaca_bracket_order")
    if hasattr(risk_mod, "stage_alpaca_bracket_order"):
        return getattr(risk_mod, "stage_alpaca_bracket_order")
    pytest.fail("Required PROJECT.md contract 'stage_alpaca_bracket_order' missing on RiskAndOrderManager and risk_and_order module")


def call_run_100_paths(
    forecaster: Any,
    ticker: str,
    history_df: pd.DataFrame,
    sample_count: Optional[int] = 8,
    pred_len: Optional[int] = 6,
    seed: Optional[int] = 42,
    use_cache: bool = False,
) -> Any:
    """Invoke `KronosPathForecaster.run_100_paths` with canonical `PROJECT.md` keyword arguments."""
    fn = require_attr(forecaster, "run_100_paths", "KronosPathForecaster")
    assert_callable_accepts_params(
        fn,
        ["ticker", "history_df", "sample_count", "pred_len", "seed", "use_cache"],
        "KronosPathForecaster.run_100_paths",
    )
    return fn(
        ticker=ticker,
        history_df=history_df,
        sample_count=sample_count,
        pred_len=pred_len,
        seed=seed,
        use_cache=use_cache,
    )
