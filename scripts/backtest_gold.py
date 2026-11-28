"""
Institutional Gold (XAU/USD) Multi-Month Historical Backtester.
Thin CLI delegating execution, risk sizing, costs, and metrics to DukascopyBacktestEngine.
"""

import sys
import argparse
import json
from dataclasses import asdict
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Optional

import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(line_buffering=True)

from config.settings import get_config
from modules.backtester.dukascopy_engine import BacktestSummary, DukascopyBacktestEngine


def run_gold_backtest(
    days: int = 180,
    step_bars: int = 24,
    sample_count: int = 20,
    pred_len: int = 12,
    lookback_bars: Optional[int] = None,
    deterministic: bool = True,
    seed: Optional[int] = 42,
    baseline_mode: bool = False,
    session_hour_utc: Optional[int] = None,
    use_cache: bool = True,
    allow_synthetic: bool = False,
) -> BacktestSummary:
    cfg = get_config()
    eff_lookback = int(lookback_bars if lookback_bars is not None else min(cfg.kronos.lookback_bars, 120 if days < 30 else cfg.kronos.lookback_bars))

    print("=" * 75, flush=True)
    print("INSTITUTIONAL GOLD (XAU/USD) EXTENDED MULTI-MONTH BACKTEST", flush=True)
    print(f"Evaluation Horizon: {days} Days ({days*24:,} market hours requested)", flush=True)
    print(f"Sampling Cadence:   Every {step_bars} hours (Fixed UTC Clock)", flush=True)
    print(f"Kronos Base Engine: {sample_count} Monte Carlo paths per session (Horizon: {pred_len} bars, Lookback: {eff_lookback})", flush=True)
    print(f"Risk Management:    Strict {cfg.risk.max_risk_pct*100:.1f}% equity risk, Minimum 1:{cfg.risk.min_reward_to_risk:.1f} R:R", flush=True)
    print("=" * 75, flush=True)

    end_date = datetime.now(timezone.utc) - timedelta(days=2)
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
        symbol="XAUUSD",
        start_date=fetch_start,
        end_date=end_date,
        step_bars=step_bars,
        sample_count=sample_count,
        pred_len=pred_len,
        timeframe="1h",
        deterministic=deterministic,
        seed=seed,
        lookback_bars=eff_lookback,
        session_hour_utc=session_hour_utc if session_hour_utc is not None else cfg.backtest_sim.eval_hour_utc,
        use_cache=use_cache,
        allow_synthetic=allow_synthetic,
        eval_start_date=eval_start,
    )

    print("\n" + "=" * 75, flush=True)
    print("GOLD (XAU/USD) EXTENDED BACKTEST PERFORMANCE SUMMARY", flush=True)
    print("=" * 75, flush=True)
    print(f"Evaluation Window:               {eval_start.date()} to {end_date.date()}", flush=True)
    print(f"Total Market Hours:              {summary.total_bars:,} bars", flush=True)
    print(f"Overnight Sessions Evaluated:    {summary.signals_evaluated}", flush=True)
    chop_rate = (summary.signals_filtered_by_kronos / summary.signals_evaluated * 100.0) if summary.signals_evaluated else 0.0
    print(f"Sessions Filtered by Kronos:     {summary.signals_filtered_by_kronos} ({chop_rate:.1f}% chop filter rate)", flush=True)
    print(f"Committee Vetoes (HOLD):         {summary.signals_vetoed_by_committee}", flush=True)
    print(f"Risk Guard Rejections:           {summary.signals_rejected_by_risk}", flush=True)
    print(f"High-Consensus Trades Executed:  {summary.trades_executed} trades ({summary.trades_executed / max(days / 30.0, 1e-6):.1f} trades/month)", flush=True)
    print(f"Winning / Losing Trades:         {summary.winning_trades}W / {summary.losing_trades}L", flush=True)
    print(f"Win Rate:                        {summary.win_rate_pct:.2f}%", flush=True)
    print(f"Profit Factor:                   {summary.profit_factor:.2f}", flush=True)
    print(f"Total Net PnL ($):               ${summary.total_pnl_dollars:+,.2f}", flush=True)
    print(f"Total Return (%):                {summary.total_return_pct:+.2f}%", flush=True)
    print(f"Transaction Costs ($):           ${summary.total_transaction_costs:,.2f}", flush=True)
    print(f"Max Drawdown (MTM):              {summary.max_drawdown_pct:.2f}%", flush=True)
    print(f"Daily MTM Sharpe / Sortino:      {summary.sharpe_ratio:.2f} / {summary.sortino_ratio:.2f}", flush=True)
    print(f"Calmar Ratio:                    {summary.calmar_ratio:.2f}", flush=True)
    print("=" * 75, flush=True)

    if summary.trade_log:
        trade_df = pd.DataFrame(
            [
                {
                    "date": pd.to_datetime(t.entry_time, utc=True),
                    "pnl": t.dollar_pnl,
                    "win": 1 if t.dollar_pnl > 0 else 0,
                }
                for t in summary.trade_log
            ]
        )
        trade_df["month"] = trade_df["date"].dt.tz_localize(None).dt.to_period("M")

        print("\nMONTH-BY-MONTH BREAKDOWN (GOLD):", flush=True)
        print(f"{'Month':<10} {'Trades':<8} {'Wins':<6} {'Win Rate':<10} {'Net PnL ($)':<14}", flush=True)
        print("-" * 52, flush=True)
        for m, group in trade_df.groupby("month"):
            m_trades = len(group)
            m_wins = int(group["win"].sum())
            m_wr = (m_wins / m_trades * 100.0) if m_trades else 0.0
            m_pnl = float(group["pnl"].sum())
            print(f"{str(m):<10} {m_trades:<8} {m_wins:<6} {m_wr:<10.1f}% ${m_pnl:+13,.2f}", flush=True)
        print("-" * 52, flush=True)

    out_file = cfg.data_dir / f"gold_backtest_{days}d_{datetime.now(timezone.utc).strftime('%Y%m%d_%H%M%S')}.json"
    with open(out_file, "w", encoding="utf-8") as f:
        json.dump(
            {
                "ticker": "XAUUSD",
                "days": days,
                "total_bars": summary.total_bars,
                "trades": summary.trades_executed,
                "win_rate": summary.win_rate_pct,
                "profit_factor": summary.profit_factor,
                "net_pnl": summary.total_pnl_dollars,
                "max_drawdown": summary.max_drawdown_pct,
                "sharpe": summary.sharpe_ratio,
                "sortino": summary.sortino_ratio,
                "calmar": summary.calmar_ratio,
                "transaction_costs": summary.total_transaction_costs,
                "log": [asdict(t) for t in summary.trade_log],
            },
            f,
            indent=2,
        )

    print(f"\nFull report and trade log saved to: {out_file.name}", flush=True)
    print("=" * 75, flush=True)
    return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Multi-Month Gold Historical Backtest")
    parser.add_argument("--days", type=int, default=90, help="Number of historical days to backtest (e.g. 90, 180)")
    parser.add_argument("--step-bars", type=int, default=24, help="Bars between evaluations (24 = daily overnight)")
    parser.add_argument("--sample-count", type=int, default=20, help="Monte Carlo paths per session (default: 20)")
    parser.add_argument("--pred-len", type=int, default=12, help="Forecast horizon bars (default: 12)")
    parser.add_argument("--lookback-bars", type=int, default=None, help="Historical lookback context bars")
    parser.add_argument("--seed", type=int, default=42, help="Deterministic sampling seed")
    parser.add_argument("--baseline", action="store_true", help="Run pre-audit baseline strategy gates under realistic execution")
    parser.add_argument("--live-llm", action="store_true", help="Use live LLM for committee debate")
    args = parser.parse_args()

    run_gold_backtest(
        days=args.days,
        step_bars=args.step_bars,
        sample_count=args.sample_count,
        pred_len=args.pred_len,
        lookback_bars=args.lookback_bars,
        deterministic=not args.live_llm,
        seed=args.seed,
        baseline_mode=args.baseline,
    )
