"""
Multi-Year In-Sample, Frozen Out-of-Sample, Monte Carlo & Stress Validation CLI.

Executes:
1. Non-overlapping IS (`2021-11-01`..`2024-10-31`) vs. Frozen OOS (`2024-11-01`..`2026-11-25`) checks.
2. Baseline vs. Upgraded comparative runs.
3. >= 1,000-simulation bootstrap Monte Carlo validation (confidence intervals & tail DD).
4. Transaction-cost / slippage stress testing (1.0x .. 5.0x).
5. Parameter sensitivity grid & market-regime breakdown.
6. Saves structured JSON artifact `validation_<timestamp>.json` into `get_config().data_dir`.
"""

from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(line_buffering=True)

from config.settings import get_config
from modules.backtester.dukascopy_engine import DukascopyBacktestEngine
from modules.backtester.validation import (
    compute_regime_breakdown,
    run_cost_stress_test,
    run_monte_carlo_validation,
    run_parameter_sensitivity,
    validate_is_oos_split,
)
from dataclasses import asdict


def run_validation_suite(
    symbol: str = "XAUUSD",
    sample_count: int = 20,
    pred_len: int = 12,
    step_bars: int = 24,
    n_simulations: int = 1000,
    seed: int = 42,
    fast: bool = False,
    run_baseline: bool = True,
) -> Dict[str, Any]:
    cfg = get_config()
    if int(n_simulations) < 1000:
        raise ValueError(f"n_simulations ({n_simulations}) must be >= 1000")

    if fast:
        # Condensed deterministic split for fast CI/smoke validation
        is_start = datetime(2021, 11, 1, 0, 0, tzinfo=timezone.utc)
        is_end = datetime(2021, 11, 11, 23, 0, tzinfo=timezone.utc)
        oos_start = datetime(2021, 11, 12, 0, 0, tzinfo=timezone.utc)
        oos_end = datetime(2021, 11, 21, 23, 0, tzinfo=timezone.utc)
        eff_samples = min(sample_count, 8)
        eff_lookback = 48
    else:
        is_start = datetime.fromisoformat(cfg.backtest_sim.is_start_utc.replace("Z", "+00:00"))
        is_end = datetime.fromisoformat(cfg.backtest_sim.is_end_utc.replace("Z", "+00:00"))
        oos_start = datetime.fromisoformat(cfg.backtest_sim.oos_start_utc.replace("Z", "+00:00"))
        oos_end = datetime.fromisoformat(cfg.backtest_sim.oos_end_utc.replace("Z", "+00:00"))
        eff_samples = int(sample_count)
        eff_lookback = 120

    validate_is_oos_split(is_start=is_start, is_end=is_end, oos_start=oos_start, oos_end=oos_end)

    warmup_days = 14 if fast else 70
    is_fetch_start = is_start
    is_eval_start = is_start if fast else (is_start + timedelta(days=7))
    oos_fetch_start = oos_start - timedelta(days=warmup_days)
    oos_eval_start = oos_start

    def _run_window(window_start_fetch, eval_start, window_end, is_baseline: bool):
        eng = DukascopyBacktestEngine(
            initial_capital=cfg.risk.portfolio_equity,
            risk_per_trade_pct=cfg.risk.max_risk_pct,
            deterministic=True,
            baseline_mode=is_baseline,
            seed=seed,
        )
        return eng.run_backtest(
            symbol=symbol,
            start_date=window_start_fetch,
            end_date=window_end,
            step_bars=step_bars,
            sample_count=eff_samples,
            pred_len=pred_len,
            timeframe="1h",
            deterministic=True,
            seed=seed,
            lookback_bars=eff_lookback,
            session_hour_utc=cfg.backtest_sim.eval_hour_utc,
            use_cache=True,
            allow_synthetic=False,
            eval_start_date=eval_start,
            max_holding_bars=(pred_len if (fast or is_baseline) else cfg.backtest_sim.max_holding_bars),
        )

    is_upgraded = _run_window(is_fetch_start, is_eval_start, is_end, is_baseline=False)
    oos_upgraded = _run_window(oos_fetch_start, oos_eval_start, oos_end, is_baseline=False)

    is_baseline_summary = _run_window(is_fetch_start, is_eval_start, is_end, is_baseline=True) if run_baseline else None
    oos_baseline_summary = _run_window(oos_fetch_start, oos_eval_start, oos_end, is_baseline=True) if run_baseline else None

    # Sensitivity on OOS slice (or IS slice in fast mode)
    sens_df = DukascopyBacktestEngine().fetch_dukascopy_data(
        symbol=symbol,
        start_date=is_fetch_start,
        end_date=is_end if fast else min(is_end, is_start + timedelta(days=120)),
        timeframe="1h",
        use_cache=True,
        allow_synthetic=False,
    )
    sensitivity = run_parameter_sensitivity(
        sens_df,
        consensus_grid=(0.65, 0.70, 0.75),
        rr_grid=(1.8, 2.0, 2.5),
        symbol=symbol,
        step_bars=step_bars,
        sample_count=eff_samples,
        pred_len=pred_len,
        lookback_bars=eff_lookback,
        seed=seed,
    )

    mc_is = run_monte_carlo_validation(is_upgraded.trade_log, n_simulations=n_simulations, seed=seed, min_simulations=1000)
    mc_oos = run_monte_carlo_validation(oos_upgraded.trade_log, n_simulations=n_simulations, seed=seed, min_simulations=1000)

    stress_is = {str(k): v for k, v in run_cost_stress_test(is_upgraded.trade_log).items()}
    stress_oos = {str(k): v for k, v in run_cost_stress_test(oos_upgraded.trade_log).items()}

    regime_is = compute_regime_breakdown(is_upgraded.trade_log)
    regime_oos = compute_regime_breakdown(oos_upgraded.trade_log)

    def _serialize_summary(s):
        if s is None:
            return None
        d = asdict(s)
        d["trade_log"] = [asdict(t) for t in s.trade_log]
        return d

    payload = {
        "symbol": symbol,
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "fast_mode": fast,
        "in_sample": _serialize_summary(is_upgraded),
        "out_of_sample": _serialize_summary(oos_upgraded),
        "in_sample_baseline": _serialize_summary(is_baseline_summary),
        "out_of_sample_baseline": _serialize_summary(oos_baseline_summary),
        "monte_carlo": {
            "in_sample": mc_is,
            "out_of_sample": mc_oos,
            **mc_oos,
        },
        "cost_stress": {
            "in_sample": stress_is,
            "out_of_sample": stress_oos,
        },
        "parameter_sensitivity": sensitivity,
        "regime_breakdown": {
            "in_sample": regime_is,
            "out_of_sample": regime_oos,
        },
    }

    out_path = cfg.data_dir / f"validation_{symbol}_{datetime.now(timezone.utc).strftime('%Y%m%d_%H%M%S')}.json"
    out_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"[Validation] Saved full validation suite report to {out_path}", flush=True)
    return payload


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Run Multi-Year IS/OOS, Monte Carlo & Stress Validation Suite")
    parser.add_argument("--symbol", type=str, default="XAUUSD")
    parser.add_argument("--sample-count", type=int, default=20)
    parser.add_argument("--pred-len", type=int, default=12)
    parser.add_argument("--step-bars", type=int, default=24)
    parser.add_argument("--n-simulations", type=int, default=1000)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--fast", action="store_true")
    parser.add_argument("--no-baseline", action="store_true")
    args = parser.parse_args()

    run_validation_suite(
        symbol=args.symbol,
        sample_count=args.sample_count,
        pred_len=args.pred_len,
        step_bars=args.step_bars,
        n_simulations=args.n_simulations,
        seed=args.seed,
        fast=args.fast,
        run_baseline=not args.no_baseline,
    )
