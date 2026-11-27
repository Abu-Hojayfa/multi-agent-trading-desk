"""
Institutional Gold (XAU/USD) Multi-Month Historical Backtester.
Evaluates the overnight quantitative pipeline on Dukascopy historical Gold market data
over extended multi-month periods (e.g. 90, 180, or 365 days).
"""

import sys
import argparse
from pathlib import Path
from datetime import datetime, timedelta
from dataclasses import asdict
import json
import pandas as pd
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(line_buffering=True)

from config.settings import get_config
from modules.backtester.dukascopy_engine import DukascopyBacktestEngine, TradeResult


def run_gold_backtest(
    days: int = 180,
    step_bars: int = 24,       # Daily session evaluation (every 24 hours)
    sample_count: int = 20,     # Monte Carlo paths per session
    pred_len: int = 12,        # Forecast horizon (12 hourly bars = 1 session)
    lookback_bars: int = 120,   # Rolling historical context bars
    deterministic: bool = True  # Fast algorithmic debate for backtests (avoids API rate limits)
):
    print("=" * 75, flush=True)
    print("🏆 INSTITUTIONAL GOLD (XAU/USD) EXTENDED MULTI-MONTH BACKTEST", flush=True)
    print(f"Evaluation Horizon: {days} Days ({days*24:,} market hours requested)", flush=True)
    print(f"Sampling Cadence:   Every {step_bars} hours (Daily overnight evaluation)", flush=True)
    print(f"Kronos Base Engine: {sample_count} Monte Carlo paths per session (Horizon: {pred_len} bars)", flush=True)
    print(f"Risk Management:    Strict 1.0% equity risk per trade, Minimum 2.0 R:R", flush=True)
    print("=" * 75, flush=True)

    cfg = get_config()
    cache_file = cfg.data_dir / f"dukascopy_XAUUSD_{days}d_1h.csv"

    end_date = datetime.utcnow() - timedelta(days=2)  # Avoid incomplete live candle
    start_date = end_date - timedelta(days=days)

    engine = DukascopyBacktestEngine(initial_capital=100000.0, risk_per_trade_pct=0.01)

    # 1. Fetch or Load Cached Dukascopy Gold Data
    if cache_file.exists():
        print(f"[Data Loader] Loading cached Gold candles from {cache_file.name}...", flush=True)
        df = pd.read_csv(cache_file)
        df['timestamps'] = pd.to_datetime(df['timestamps'])
    else:
        print(f"[Data Loader] Downloading {days} days of institutional Gold candles from Dukascopy...", flush=True)
        df = engine.fetch_dukascopy_data("XAUUSD", start_date, end_date, timeframe="1h")
        df.to_csv(cache_file, index=False)
        print(f"[Data Loader] Saved {len(df)} candles to {cache_file.name}", flush=True)

    total_bars = len(df)
    if total_bars < lookback_bars + pred_len:
        raise ValueError(f"Insufficient historical bars ({total_bars}) for backtest.")

    print(f"[Backtester] Replaying {total_bars} Gold hourly candles with Daily Overnight Evaluation...", flush=True)

    # 1. Scout Macro regime baseline
    macro_brief = engine.scout.run_scout(watchlist=["XAUUSD"])

    signals_evaluated = 0
    signals_filtered = 0
    trade_log = []
    equity = 100000.0
    equity_curve = [equity]

    trade_id = 1
    idx = lookback_bars

    while idx < total_bars - pred_len:
        signals_evaluated += 1
        history_slice = df.iloc[idx - lookback_bars:idx].copy()
        current_close = float(history_slice['close'].iloc[-1])
        current_time = history_slice['timestamps'].iloc[-1]

        # 2. Forecaster (Kronos Monte Carlo paths)
        forecast = engine.forecaster.run_100_paths(
            ticker="XAUUSD",
            df=history_slice,
            sample_count=sample_count,
            pred_len=pred_len
        )

        # 70% Consensus Filter
        if not forecast.passes_filter:
            signals_filtered += 1
            idx += step_bars
            continue

        # 3. Committee Debate
        proposal = engine.committee.evaluate_candidate(
            "XAUUSD", macro_brief, forecast, force_deterministic=deterministic
        )

        # 4. Risk Manager 1% Sizing
        dollar_risk = equity * 0.01  # Strictly 1% risk
        entry = proposal.entry_price
        stop = proposal.stop_loss
        tp = proposal.take_profit_1

        risk_per_unit = abs(entry - stop)
        if risk_per_unit <= 0:
            idx += step_bars
            continue

        position_size = dollar_risk / risk_per_unit
        action = proposal.decision

        # 5. Forward simulation
        forward_slice = df.iloc[idx:idx + pred_len]
        outcome = "TIMEOUT"
        exit_price = current_close
        exit_time = current_time
        holding_bars = len(forward_slice)

        for b_idx, (_, bar) in enumerate(forward_slice.iterrows(), 1):
            high = float(bar['high'])
            low = float(bar['low'])
            time_str = str(bar['timestamps'])

            if action == "BUY":
                if low <= stop:
                    outcome = "LOSS_SL"
                    exit_price = stop
                    exit_time = time_str
                    holding_bars = b_idx
                    break
                elif high >= tp:
                    outcome = "WIN_TP"
                    exit_price = tp
                    exit_time = time_str
                    holding_bars = b_idx
                    break
            elif action == "SELL":
                if high >= stop:
                    outcome = "LOSS_SL"
                    exit_price = stop
                    exit_time = time_str
                    holding_bars = b_idx
                    break
                elif low <= tp:
                    outcome = "WIN_TP"
                    exit_price = tp
                    exit_time = time_str
                    holding_bars = b_idx
                    break

        if outcome == "TIMEOUT":
            exit_price = float(forward_slice['close'].iloc[-1])
            exit_time = str(forward_slice['timestamps'].iloc[-1])

        unit_pnl = (exit_price - entry) if action == "BUY" else (entry - exit_price)
        pnl_pct = (unit_pnl / entry) * 100.0
        dollar_pnl = unit_pnl * position_size
        equity += dollar_pnl
        equity_curve.append(equity)

        trade = TradeResult(
            trade_id=trade_id,
            ticker="XAUUSD",
            action=action,
            entry_time=str(current_time),
            exit_time=str(exit_time),
            entry_price=round(entry, 2),
            exit_price=round(exit_price, 2),
            stop_loss=round(stop, 2),
            take_profit=round(tp, 2),
            pnl_pct=round(pnl_pct, 2),
            dollar_pnl=round(dollar_pnl, 2),
            outcome=outcome,
            consensus_score=round(forecast.consensus_score, 2),
            holding_bars=holding_bars
        )
        trade_log.append(trade)

        status_icon = "✅ WIN" if dollar_pnl > 0 else "❌ LOSS"
        print(f"  [{status_icon}] Trade #{trade_id}: {action} @ {entry:.2f} -> Exit: {exit_price:.2f} | PnL: ${dollar_pnl:+,.2f} ({outcome}) | Equity: ${equity:,.2f}", flush=True)

        trade_id += 1
        idx += step_bars

    # Calculate Institutional Metrics
    wins = [t for t in trade_log if t.dollar_pnl > 0]
    losses = [t for t in trade_log if t.dollar_pnl <= 0]
    win_count = len(wins)
    loss_count = len(losses)
    total_trades = len(trade_log)

    win_rate = (win_count / total_trades * 100.0) if total_trades > 0 else 0.0
    gross_profit = sum(t.dollar_pnl for t in wins)
    gross_loss = abs(sum(t.dollar_pnl for t in losses))
    profit_factor = (gross_profit / gross_loss) if gross_loss > 0 else (gross_profit if gross_profit > 0 else 1.0)
    net_pnl = equity - 100000.0
    net_return_pct = (net_pnl / 100000.0) * 100.0

    peak = 100000.0
    max_dd = 0.0
    for eq in equity_curve:
        if eq > peak:
            peak = eq
        dd = (peak - eq) / peak * 100.0
        if dd > max_dd:
            max_dd = dd

    returns = [t.dollar_pnl / 100000.0 for t in trade_log]
    sharpe = (np.mean(returns) / (np.std(returns) + 1e-6)) * np.sqrt(252) if returns else 0.0

    print("\n" + "=" * 75, flush=True)
    print("📊 GOLD (XAU/USD) EXTENDED BACKTEST PERFORMANCE SUMMARY", flush=True)
    print("=" * 75, flush=True)
    print(f"Historical Sample Range:         {df['timestamps'].iloc[0].date()} to {df['timestamps'].iloc[-1].date()}", flush=True)
    print(f"Total Market Hours:              {total_bars:,} bars", flush=True)
    print(f"Overnight Sessions Evaluated:    {signals_evaluated}", flush=True)
    print(f"Sessions Filtered by Kronos:     {signals_filtered} ({signals_filtered/signals_evaluated*100:.1f}% chop filter rate)", flush=True)
    print(f"High-Consensus Trades Executed:  {total_trades} trades ({total_trades / (days/30):.1f} trades/month)", flush=True)
    print(f"Winning Trades:                  {win_count}", flush=True)
    print(f"Losing Trades:                   {loss_count}", flush=True)
    print(f"Win Rate:                        {win_rate:.2f}%", flush=True)
    print(f"Profit Factor:                   {profit_factor:.2f}", flush=True)
    print(f"Total Net PnL ($):               ${net_pnl:+,.2f}", flush=True)
    print(f"Total Return (%):                {net_return_pct:+.2f}%", flush=True)
    print(f"Max Drawdown:                    {max_dd:.2f}% (Strict 1% equity risk capped)", flush=True)
    print(f"Sharpe Ratio:                    {sharpe:.2f}", flush=True)
    print("=" * 75, flush=True)

    # Monthly Breakdown
    if trade_log:
        trade_df = pd.DataFrame([{
            'date': pd.to_datetime(t.entry_time),
            'action': t.action,
            'pnl': t.dollar_pnl,
            'win': 1 if t.dollar_pnl > 0 else 0
        } for t in trade_log])
        trade_df['month'] = trade_df['date'].dt.to_period('M')

        print("\n📅 MONTH-BY-MONTH BREAKDOWN (GOLD):", flush=True)
        print(f"{'Month':<10} {'Trades':<8} {'Wins':<6} {'Win Rate':<10} {'Net PnL ($)':<14}", flush=True)
        print("-" * 52, flush=True)
        for m, group in trade_df.groupby('month'):
            m_trades = len(group)
            m_wins = group['win'].sum()
            m_wr = (m_wins / m_trades * 100) if m_trades else 0
            m_pnl = group['pnl'].sum()
            print(f"{str(m):<10} {m_trades:<8} {m_wins:<6} {m_wr:<10.1f}% ${m_pnl:+13,.2f}", flush=True)
        print("-" * 52, flush=True)

    # Save to json
    out_file = cfg.data_dir / f"gold_backtest_{days}d_{datetime.utcnow().strftime('%Y%m%d_%H%M%S')}.json"
    with open(out_file, "w", encoding="utf-8") as f:
        json.dump({
            "ticker": "XAUUSD",
            "days": days,
            "total_bars": total_bars,
            "trades": total_trades,
            "win_rate": win_rate,
            "profit_factor": profit_factor,
            "net_pnl": net_pnl,
            "max_drawdown": max_dd,
            "sharpe": sharpe,
            "log": [asdict(t) for t in trade_log]
        }, f, indent=2)

    print(f"\n💾 Full report and trade log saved to: {out_file.name}", flush=True)
    print("=" * 75, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Multi-Month Gold Historical Backtest")
    parser.add_argument("--days", type=int, default=90, help="Number of historical days to backtest (e.g. 90, 180)")
    parser.add_argument("--step-bars", type=int, default=24, help="Bars between evaluations (24 = daily overnight)")
    parser.add_argument("--sample-count", type=int, default=20, help="Monte Carlo paths per session (default: 20)")
    parser.add_argument("--pred-len", type=int, default=12, help="Forecast horizon bars (default: 12)")
    parser.add_argument("--live-llm", action="store_true", help="Use live LLM for committee debate (default: fast quantitative debate)")
    args = parser.parse_args()

    run_gold_backtest(
        days=args.days,
        step_bars=args.step_bars,
        sample_count=args.sample_count,
        pred_len=args.pred_len,
        deterministic=not args.live_llm
    )
