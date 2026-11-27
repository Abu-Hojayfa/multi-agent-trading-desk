"""
Dukascopy Historical Backtesting Script.
Tests the quantitative pipeline against real historical Dukascopy data.
"""

import sys
import argparse
from pathlib import Path
from datetime import datetime, timedelta
import json
from dataclasses import asdict

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from config.settings import get_config
from modules.backtester.dukascopy_engine import DukascopyBacktestEngine


def run_backtest_cli(
    instrument: str = "EURUSD",
    days: int = 20,
    timeframe: str = "1h",
    sample_count: int = 50,
    pred_len: int = 24
):
    print("=" * 75)
    print("🔬 DUKASCOPY HISTORICAL STRATEGY BACKTEST")
    print(f"Instrument: {instrument} | Lookback Period: {days} days | Timeframe: {timeframe}")
    print(f"Kronos Forecast Horizon: {pred_len} bars | Monte Carlo Paths: {sample_count}")
    print("=" * 75)

    end_date = datetime.utcnow()
    start_date = end_date - timedelta(days=days)

    engine = DukascopyBacktestEngine(initial_capital=100000.0, risk_per_trade_pct=0.01)

    summary = engine.run_backtest(
        symbol=instrument,
        start_date=start_date,
        end_date=end_date,
        step_bars=24,
        sample_count=sample_count,
        pred_len=pred_len
    )

    print("\n" + "=" * 75)
    print(f"📊 BACKTEST RESULTS SUMMARY: {summary.ticker} ({summary.start_date} to {summary.end_date})")
    print("=" * 75)
    print(f"Total Market Bars Analyzed:         {summary.total_bars}")
    print(f"Signals Evaluated:                  {summary.signals_evaluated}")
    print(f"Signals Filtered Out by Kronos:     {summary.signals_filtered_by_kronos} (Chop/Uncertainty Filter)")
    print(f"Trades Executed (High Consensus):   {summary.trades_executed}")
    print(f"Winning Trades:                     {summary.winning_trades}")
    print(f"Losing Trades:                      {summary.losing_trades}")
    print(f"Win Rate:                           {summary.win_rate_pct:.2f}%")
    print(f"Profit Factor:                      {summary.profit_factor:.2f}")
    print(f"Total Net PnL ($):                  ${summary.total_pnl_dollars:+,.2f}")
    print(f"Total Return (%):                   {summary.total_return_pct:+.2f}%")
    print(f"Max Drawdown (%):                   {summary.max_drawdown_pct:.2f}%")
    print(f"Sharpe Ratio (Annualized):          {summary.sharpe_ratio:.2f}")
    print(f"Kronos Consensus Accuracy:          {summary.kronos_consensus_accuracy_pct:.2f}%")

    if summary.trade_log:
        print("\n" + "-" * 75)
        print("📜 DETAILED TRADE EXECUTION LOG:")
        print(f"{'#':<4} {'Action':<6} {'Entry':<10} {'Exit':<10} {'SL':<10} {'TP':<10} {'Outcome':<9} {'PnL ($)':<12} {'Holding'}")
        print("-" * 75)
        for t in summary.trade_log:
            print(f"{t.trade_id:<4} {t.action:<6} {t.entry_price:<10.5f} {t.exit_price:<10.5f} {t.stop_loss:<10.5f} {t.take_profit:<10.5f} {t.outcome:<9} ${t.dollar_pnl:+<11,.2f} {t.holding_bars} bars")
    else:
        print("\n[Notice] No trades executed: Market conditions were choppy, and Kronos 70% consensus filter protected capital.")

    # Save summary to data directory
    cfg = get_config()
    out_file = cfg.data_dir / f"backtest_{instrument}_{datetime.utcnow().strftime('%Y%m%d_%H%M%S')}.json"
    with open(out_file, "w", encoding="utf-8") as f:
        json.dump(asdict(summary), f, indent=2)

    print("\n" + "=" * 75)
    print(f"💾 Full backtest report saved to: {out_file.name}")
    print("=" * 75)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Run Dukascopy Historical Backtest")
    parser.add_argument("--instrument", default="EURUSD", help="Instrument to test (e.g. EURUSD, GBPUSD, USDJPY, XAUUSD)")
    parser.add_argument("--days", type=int, default=15, help="Number of historical days to backtest (default: 15)")
    parser.add_argument("--sample-count", type=int, default=50, help="Number of Kronos paths to sample per test bar (default: 50)")
    parser.add_argument("--pred-len", type=int, default=24, help="Forecast horizon bars (default: 24)")
    args = parser.parse_args()

    run_backtest_cli(
        instrument=args.instrument,
        days=args.days,
        sample_count=args.sample_count,
        pred_len=args.pred_len
    )

