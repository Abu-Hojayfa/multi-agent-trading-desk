"""
Dukascopy Historical Backtesting CLI.
Evaluates the unified quantitative pipeline against real UTC-aware Dukascopy V1 data.
"""

import sys
import argparse
import json
from dataclasses import asdict
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Optional

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from config.settings import get_config
from modules.backtester.dukascopy_engine import BacktestSummary, DukascopyBacktestEngine


def run_backtest_cli(
    instrument: str = "EURUSD",
    days: int = 20,
    timeframe: str = "1h",
    sample_count: int = 50,
    pred_len: int = 24,
    lookback_bars: Optional[int] = None,
    deterministic: bool = True,
    seed: Optional[int] = 42,
    baseline_mode: bool = False,
    allow_synthetic: bool = False,
) -> BacktestSummary:
    cfg = get_config()
    eff_lookback = int(lookback_bars if lookback_bars is not None else cfg.kronos.lookback_bars)

    print("=" * 75)
    print("DUKASCOPY HISTORICAL STRATEGY BACKTEST")
    print(f"Instrument: {instrument} | Evaluation Window: {days} days | Timeframe: {timeframe}")
    print(f"Kronos Forecast Horizon: {pred_len} bars | Monte Carlo Paths: {sample_count} | Lookback: {eff_lookback}")
    print("=" * 75)

    end_date = datetime.now(timezone.utc)
    eval_start = end_date - timedelta(days=days)
    warmup_days = max(14, int(eff_lookback / 12) + 5)
    fetch_start = eval_start - timedelta(days=warmup_days)

    engine = DukascopyBacktestEngine(
        initial_capital=cfg.risk.portfolio_equity,
        risk_per_trade_pct=cfg.risk.max_risk_pct,
        deterministic=deterministic,
        baseline_mode=baseline_mode,
        seed=seed,
    )

    summary = engine.run_backtest(
        symbol=instrument,
        start_date=fetch_start,
        end_date=end_date,
        step_bars=24,
        sample_count=sample_count,
        pred_len=pred_len,
        timeframe=timeframe,
        deterministic=deterministic,
        seed=seed,
        lookback_bars=eff_lookback,
        session_hour_utc=cfg.backtest_sim.eval_hour_utc,
        allow_synthetic=allow_synthetic,
        eval_start_date=eval_start,
    )

    print("\n" + "=" * 75)
    print(f"BACKTEST RESULTS SUMMARY: {summary.ticker} ({eval_start.date()} to {end_date.date()})")
    print("=" * 75)
    print(f"Total Market Bars Analyzed:         {summary.total_bars}")
    print(f"Signals Evaluated:                  {summary.signals_evaluated}")
    print(f"Signals Filtered Out by Kronos:     {summary.signals_filtered_by_kronos}")
    print(f"Committee Vetoes (HOLD):            {summary.signals_vetoed_by_committee}")
    print(f"Risk Guard Rejections:              {summary.signals_rejected_by_risk}")
    print(f"Trades Executed (High Consensus):   {summary.trades_executed}")
    print(f"Winning / Losing Trades:            {summary.winning_trades} / {summary.losing_trades}")
    print(f"Win Rate:                           {summary.win_rate_pct:.2f}%")
    print(f"Profit Factor:                      {summary.profit_factor:.2f}")
    print(f"Total Net PnL ($):                  ${summary.total_pnl_dollars:+,.2f}")
    print(f"Total Return (%):                   {summary.total_return_pct:+.2f}%")
    print(f"Transaction Costs ($):              ${summary.total_transaction_costs:,.2f}")
    print(f"Max Drawdown (%):                   {summary.max_drawdown_pct:.2f}%")
    print(f"Daily MTM Sharpe / Sortino:         {summary.sharpe_ratio:.2f} / {summary.sortino_ratio:.2f}")
    print(f"Calmar Ratio:                       {summary.calmar_ratio:.2f}")

    if summary.trade_log:
        print("\n" + "-" * 75)
        print("DETAILED TRADE EXECUTION LOG:")
        print(f"{'#':<4} {'Action':<6} {'Entry':<10} {'Exit':<10} {'SL':<10} {'TP':<10} {'Outcome':<9} {'PnL ($)':<12} {'Holding'}")
        print("-" * 75)
        for t in summary.trade_log:
            print(
                f"{t.trade_id:<4} {t.action:<6} {t.entry_price:<10.5f} {t.exit_price:<10.5f} "
                f"{t.stop_loss:<10.5f} {t.take_profit:<10.5f} {t.outcome:<9} "
                f"${t.dollar_pnl:+<11,.2f} {t.holding_bars} bars"
            )
    else:
        print("\n[Notice] No trades executed: Market conditions did not clear Kronos/Committee/Risk filters.")

    out_file = cfg.data_dir / f"backtest_{instrument}_{datetime.now(timezone.utc).strftime('%Y%m%d_%H%M%S')}.json"
    with open(out_file, "w", encoding="utf-8") as f:
        json.dump(asdict(summary), f, indent=2)

    print("\n" + "=" * 75)
    print(f"Full backtest report saved to: {out_file.name}")
    print("=" * 75)
    return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Run Dukascopy Historical Backtest")
    parser.add_argument("--instrument", default="EURUSD", help="Instrument to test (e.g. EURUSD, GBPUSD, USDJPY, XAUUSD)")
    parser.add_argument("--days", type=int, default=15, help="Number of historical days to backtest (default: 15)")
    parser.add_argument("--timeframe", default="1h", help="Bar timeframe (default: 1h)")
    parser.add_argument("--sample-count", type=int, default=50, help="Number of Kronos paths per test bar (default: 50)")
    parser.add_argument("--pred-len", type=int, default=24, help="Forecast horizon bars (default: 24)")
    parser.add_argument("--lookback-bars", type=int, default=None, help="Historical lookback bars")
    parser.add_argument("--seed", type=int, default=42, help="Random seed")
    parser.add_argument("--live-llm", action="store_true", help="Use live LLM instead of deterministic committee")
    args = parser.parse_args()

    run_backtest_cli(
        instrument=args.instrument,
        days=args.days,
        timeframe=args.timeframe,
        sample_count=args.sample_count,
        pred_len=args.pred_len,
        lookback_bars=args.lookback_bars,
        deterministic=not args.live_llm,
        seed=args.seed,
    )
