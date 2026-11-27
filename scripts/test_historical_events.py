"""
Historical Past Events Backtesting Harness for Dukascopy Market Data.
Tests how the World Monitor + Kronos Base + TradingAgents pipeline performs
across major real-world historical market events and volatility shocks.
"""

import sys
import argparse
from pathlib import Path
from datetime import datetime
import json
from dataclasses import asdict

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(line_buffering=True)

from config.settings import get_config
from modules.backtester.dukascopy_engine import DukascopyBacktestEngine


HISTORICAL_EVENTS = {
    "1": {
        "name": "2024 Fed Pivot & Inflation Wave (EUR/USD)",
        "instrument": "EURUSD",
        "start": datetime(2024, 3, 1),
        "end": datetime(2024, 3, 22),
        "description": "US Inflation reports and FOMC rate decision creating trending volatility in EUR/USD."
    },
    "2": {
        "name": "2024 Gold All-Time High Geopolitical Surge (XAU/USD)",
        "instrument": "XAUUSD",
        "start": datetime(2024, 4, 1),
        "end": datetime(2024, 4, 20),
        "description": "Middle East escalation and safe-haven buying driving Gold through all-time highs."
    },
    "3": {
        "name": "2024 Summer Yen Carry Trade Shock (USD/JPY)",
        "instrument": "USDJPY",
        "start": datetime(2024, 7, 25),
        "end": datetime(2024, 8, 12),
        "description": "Bank of Japan rate hike triggering violent multi-thousand pip unwind across USD/JPY."
    },
    "4": {
        "name": "2024 Fall ECB Rate Cut & US Jobs Rally (EUR/USD)",
        "instrument": "EURUSD",
        "start": datetime(2024, 10, 1),
        "end": datetime(2024, 10, 22),
        "description": "ECB back-to-back rate cuts and explosive US Non-Farm Payrolls divergence."
    }
}


def run_historical_event_backtest(
    event_key: str = "1",
    sample_count: int = 30,
    pred_len: int = 12,
    step_bars: int = 24
):
    event = HISTORICAL_EVENTS.get(event_key, HISTORICAL_EVENTS["1"])

    print("=" * 75, flush=True)
    print("📜 HISTORICAL PAST EVENT STRATEGY BACKTEST", flush=True)
    print(f"Event:       {event['name']}", flush=True)
    print(f"Context:     {event['description']}", flush=True)
    print(f"Instrument:  {event['instrument']} | Date Range: {event['start'].date()} to {event['end'].date()}", flush=True)
    print(f"Kronos Base: {sample_count} Monte Carlo paths | Horizon: {pred_len} bars (1-Hour candles)", flush=True)
    print("=" * 75, flush=True)

    engine = DukascopyBacktestEngine(initial_capital=100000.0, risk_per_trade_pct=0.01)

    summary = engine.run_backtest(
        symbol=event["instrument"],
        start_date=event["start"],
        end_date=event["end"],
        step_bars=step_bars,
        sample_count=sample_count,
        pred_len=pred_len
    )

    print("\n" + "=" * 75, flush=True)
    print(f"📊 HISTORICAL EVENT RESULTS: {event['name']}", flush=True)
    print("=" * 75, flush=True)
    print(f"Total Market Hours Analyzed:        {summary.total_bars}", flush=True)
    print(f"Trading Sessions Evaluated:         {summary.signals_evaluated}", flush=True)
    print(f"Sessions Filtered by Kronos:        {summary.signals_filtered_by_kronos} (Protected from Noise/Chop)", flush=True)
    print(f"High-Consensus Trades Executed:     {summary.trades_executed}", flush=True)
    print(f"Winning Trades:                     {summary.winning_trades}", flush=True)
    print(f"Losing Trades:                      {summary.losing_trades}", flush=True)
    print(f"Win Rate:                           {summary.win_rate_pct:.2f}%", flush=True)
    print(f"Profit Factor:                      {summary.profit_factor:.2f}", flush=True)
    print(f"Total Return ($):                   ${summary.total_pnl_dollars:+,.2f}", flush=True)
    print(f"Total Return (%):                   {summary.total_return_pct:+.2f}%", flush=True)
    print(f"Max Drawdown:                       {summary.max_drawdown_pct:.2f}%", flush=True)
    print(f"Sharpe Ratio:                       {summary.sharpe_ratio:.2f}", flush=True)

    if summary.trade_log:
        print("\n" + "-" * 75, flush=True)
        print("📜 HISTORICAL EVENT TRADE EXECUTION LOG:", flush=True)
        print(f"{'#':<4} {'Action':<6} {'Entry':<10} {'Exit':<10} {'SL':<10} {'TP':<10} {'Outcome':<9} {'PnL ($)':<12} {'Holding'}", flush=True)
        print("-" * 75, flush=True)
        for t in summary.trade_log:
            print(f"{t.trade_id:<4} {t.action:<6} {t.entry_price:<10.5f} {t.exit_price:<10.5f} {t.stop_loss:<10.5f} {t.take_profit:<10.5f} {t.outcome:<9} ${t.dollar_pnl:+<11,.2f} {t.holding_bars} bars", flush=True)
    else:
        print("\n[Notice] No trades executed: Market was choppy and filtered by Kronos consensus.", flush=True)

    # Save results
    cfg = get_config()
    filename = f"historical_event_{event['instrument']}_{event['start'].strftime('%Y%m')}.json"
    out_file = cfg.data_dir / filename
    with open(out_file, "w", encoding="utf-8") as f:
        json.dump(asdict(summary), f, indent=2)

    print("\n" + "=" * 75, flush=True)
    print(f"💾 Event results saved to: {out_file.name}", flush=True)
    print("=" * 75, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Test Quantitative Pipeline on Historical Past Events")
    parser.add_argument("--event", default="1", choices=["1", "2", "3", "4"], help="1: 2024 Fed Pivot EURUSD, 2: 2024 Gold Surge, 3: 2024 Yen Shock, 4: 2024 Fall Rate Cuts")
    parser.add_argument("--sample-count", type=int, default=20, help="Kronos paths per session (default: 20)")
    parser.add_argument("--pred-len", type=int, default=12, help="Forecast horizon bars (default: 12)")
    parser.add_argument("--step-bars", type=int, default=24, help="Step bars between sessions (default: 24 = daily)")
    args = parser.parse_args()

    run_historical_event_backtest(
        event_key=args.event,
        sample_count=args.sample_count,
        pred_len=args.pred_len,
        step_bars=args.step_bars
    )

