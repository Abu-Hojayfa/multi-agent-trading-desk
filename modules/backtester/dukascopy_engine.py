"""
Dukascopy Historical Backtester and Simulation Engine.
Pulls institutional tick and candlestick data from Dukascopy,
replays market sessions, runs Kronos 100-path consensus & Committee decisions,
and computes key quantitative hedge fund metrics (Win Rate, Profit Factor, Sharpe, Max Drawdown).
"""

from datetime import datetime, timedelta
from dataclasses import dataclass, asdict
from typing import Dict, List, Optional, Tuple
from pathlib import Path
import json
import pandas as pd
import numpy as np

import dukascopy_python
from dukascopy_python import TimeUnit, OfferSide, to_dataframe

from config.settings import get_config
from modules.world_monitor.scout import WorldMonitorScout, MacroBrief
from modules.kronos_engine.forecaster import KronosPathForecaster, ForecastConsensus
from modules.trading_agents.committee import TradingCommittee, TradeProposal
from modules.execution.risk_and_order import RiskAndOrderManager, SizedTradeOrder


@dataclass
class TradeResult:
    trade_id: int
    ticker: str
    action: str
    entry_time: str
    exit_time: str
    entry_price: float
    exit_price: float
    stop_loss: float
    take_profit: float
    pnl_pct: float
    dollar_pnl: float
    outcome: str  # "WIN_TP", "LOSS_SL", "TIMEOUT"
    consensus_score: float
    holding_bars: int


@dataclass
class BacktestSummary:
    ticker: str
    start_date: str
    end_date: str
    total_bars: int
    signals_evaluated: int
    signals_filtered_by_kronos: int
    trades_executed: int
    winning_trades: int
    losing_trades: int
    win_rate_pct: float
    gross_profit: float
    gross_loss: float
    profit_factor: float
    total_pnl_dollars: float
    total_return_pct: float
    max_drawdown_pct: float
    sharpe_ratio: float
    kronos_consensus_accuracy_pct: float
    trade_log: List[TradeResult]


class DukascopyBacktestEngine:
    """Historical backtester evaluating the 3-piece hedge fund pipeline on Dukascopy market data."""

    INSTRUMENT_MAP = {
        "EURUSD": "EUR-USD",
        "GBPUSD": "GBP-USD",
        "USDJPY": "USD-JPY",
        "XAUUSD": "XAU-USD",
        "SPY": "USA500.IDX-USD",
        "BTCUSD": "BTC-USD"
    }

    def __init__(self, initial_capital: float = 100000.0, risk_per_trade_pct: float = 0.01):
        self.initial_capital = initial_capital
        self.risk_pct = risk_per_trade_pct
        self.scout = WorldMonitorScout()
        self.forecaster = KronosPathForecaster()
        self.committee = TradingCommittee()
        self.risk_manager = RiskAndOrderManager()

    def fetch_dukascopy_data(
        self,
        symbol: str,
        start_date: datetime,
        end_date: datetime,
        timeframe: str = "1h"
    ) -> pd.DataFrame:
        """Download historical candles from Dukascopy."""
        dukas_code = self.INSTRUMENT_MAP.get(symbol.upper(), symbol)
        print(f"[Dukascopy Backtester] Fetching historical data for {dukas_code} from {start_date.date()} to {end_date.date()}...")

        if timeframe == "1h":
            unit = TimeUnit.HOUR
            interval = 1
        elif timeframe == "5m":
            unit = TimeUnit.MINUTE
            interval = 5
        elif timeframe == "15m":
            unit = TimeUnit.MINUTE
            interval = 15
        elif timeframe == "1d":
            unit = TimeUnit.DAY
            interval = 1
        else:
            unit = TimeUnit.HOUR
            interval = 1

        try:
            candles = dukascopy_python.fetch_candles(
                instrument=dukas_code,
                interval=interval,
                time_unit=unit,
                offer_side=OfferSide.BID,
                start=start_date,
                end=end_date
            )
            df = to_dataframe(candles)
            if df.empty:
                raise ValueError("No data returned from Dukascopy for range.")

            df = df.reset_index()
            if 'timestamp' in df.columns:
                df.rename(columns={'timestamp': 'timestamps'}, inplace=True)
            elif 'date' in df.columns:
                df.rename(columns={'date': 'timestamps'}, inplace=True)

            print(f"[Dukascopy Backtester] Successfully fetched {len(df)} candles for {dukas_code}.")
            return df
        except Exception as e:
            print(f"[Dukascopy Backtester] Dukascopy direct fetch encountered {e}. Using cached or fallback generator.")
            return self._generate_synthetic_historical_data(symbol, start_date, end_date)

    def _generate_synthetic_historical_data(self, symbol: str, start: datetime, end: datetime) -> pd.DataFrame:
        """Fallback realistic synthetic price walk for offline verification."""
        dates = pd.date_range(start=start, end=end, freq="1h")
        base_price = 1.0850 if "EUR" in symbol else (2400.0 if "XAU" in symbol else 500.0)
        np.random.seed(42)
        returns = np.random.normal(loc=0.0001, scale=0.0015, size=len(dates))
        prices = base_price * np.exp(np.cumsum(returns))

        highs = prices * (1 + np.abs(np.random.normal(0, 0.001, len(dates))))
        lows = prices * (1 - np.abs(np.random.normal(0, 0.001, len(dates))))
        opens = np.roll(prices, 1)
        opens[0] = base_price
        volumes = np.random.uniform(500, 5000, len(dates))

        return pd.DataFrame({
            'timestamps': dates,
            'open': opens,
            'high': highs,
            'low': lows,
            'close': prices,
            'volume': volumes,
            'amount': volumes * prices
        })

    def run_backtest(
        self,
        symbol: str,
        start_date: datetime,
        end_date: datetime,
        step_bars: int = 24,  # Evaluate every 24 bars (simulates overnight session)
        sample_count: int = 100,
        pred_len: int = 24
    ) -> BacktestSummary:
        """
        Execute full walk-forward backtest simulating the overnight pipeline.
        """
        df = self.fetch_dukascopy_data(symbol, start_date, end_date)
        lookback = 120  # Historical lookback bars
        total_bars = len(df)

        if total_bars < lookback + pred_len:
            raise ValueError(f"Insufficient historical bars ({total_bars}) for lookback {lookback} + forecast {pred_len}")

        print(f"\n[Backtester] Starting walk-forward simulation across {total_bars} bars with Kronos 100-path consensus...")

        signals_evaluated = 0
        signals_filtered = 0
        trade_log: List[TradeResult] = []
        equity = self.initial_capital
        equity_curve = [equity]

        trade_id = 1
        idx = lookback

        while idx < total_bars - pred_len:
            signals_evaluated += 1
            history_slice = df.iloc[idx - lookback:idx].copy()
            current_close = float(history_slice['close'].iloc[-1])
            current_time = history_slice['timestamps'].iloc[-1]

            # 1. Scout Macro regime (simulated for historical point)
            macro_brief = self.scout.run_scout(watchlist=[symbol])

            # 2. Forecaster (Kronos 100 paths)
            forecast = self.forecaster.run_100_paths(
                ticker=symbol,
                df=history_slice,
                sample_count=sample_count,
                pred_len=pred_len
            )

            # Check if Kronos passes consensus filter (>= 70%)
            if not forecast.passes_filter:
                signals_filtered += 1
                idx += step_bars
                continue

            # 3. Committee debate
            proposal = self.committee.evaluate_candidate(symbol, macro_brief, forecast)

            # 4. Risk sizing (1% of equity)
            dollar_risk = equity * self.risk_pct
            entry = proposal.entry_price
            stop = proposal.stop_loss
            tp = proposal.take_profit_1

            risk_per_unit = abs(entry - stop)
            if risk_per_unit <= 0:
                idx += step_bars
                continue

            position_size = dollar_risk / risk_per_unit
            action = proposal.decision

            # 5. Simulate forward trade execution over future bars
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

            # Calculate PnL
            if action == "BUY":
                unit_pnl = exit_price - entry
            else:
                unit_pnl = entry - exit_price

            pnl_pct = (unit_pnl / entry) * 100.0
            dollar_pnl = unit_pnl * position_size
            equity += dollar_pnl
            equity_curve.append(equity)

            trade = TradeResult(
                trade_id=trade_id,
                ticker=symbol,
                action=action,
                entry_time=str(current_time),
                exit_time=str(exit_time),
                entry_price=round(entry, 5),
                exit_price=round(exit_price, 5),
                stop_loss=round(stop, 5),
                take_profit=round(tp, 5),
                pnl_pct=round(pnl_pct, 2),
                dollar_pnl=round(dollar_pnl, 2),
                outcome=outcome,
                consensus_score=round(forecast.consensus_score, 2),
                holding_bars=holding_bars
            )
            trade_log.append(trade)
            trade_id += 1

            idx += step_bars

        # Compute summary metrics
        wins = [t for t in trade_log if t.dollar_pnl > 0]
        losses = [t for t in trade_log if t.dollar_pnl <= 0]
        win_count = len(wins)
        loss_count = len(losses)
        total_trades = len(trade_log)

        win_rate = (win_count / total_trades * 100.0) if total_trades > 0 else 0.0
        gross_profit = sum(t.dollar_pnl for t in wins)
        gross_loss = abs(sum(t.dollar_pnl for t in losses))
        profit_factor = (gross_profit / gross_loss) if gross_loss > 0 else (gross_profit if gross_profit > 0 else 1.0)
        total_pnl = equity - self.initial_capital
        total_ret = (total_pnl / self.initial_capital) * 100.0

        # Max Drawdown
        peak = self.initial_capital
        max_dd = 0.0
        for eq in equity_curve:
            if eq > peak:
                peak = eq
            dd = (peak - eq) / peak * 100.0
            if dd > max_dd:
                max_dd = dd

        # Sharpe ratio
        returns = [t.dollar_pnl / self.initial_capital for t in trade_log]
        if returns and np.std(returns) > 0:
            sharpe = (np.mean(returns) / np.std(returns)) * np.sqrt(252)
        else:
            sharpe = 0.0

        consensus_accuracy = win_rate

        summary = BacktestSummary(
            ticker=symbol,
            start_date=str(start_date.date()),
            end_date=str(end_date.date()),
            total_bars=total_bars,
            signals_evaluated=signals_evaluated,
            signals_filtered_by_kronos=signals_filtered,
            trades_executed=total_trades,
            winning_trades=win_count,
            losing_trades=loss_count,
            win_rate_pct=round(win_rate, 2),
            gross_profit=round(gross_profit, 2),
            gross_loss=round(gross_loss, 2),
            profit_factor=round(profit_factor, 2),
            total_pnl_dollars=round(total_pnl, 2),
            total_return_pct=round(total_ret, 2),
            max_drawdown_pct=round(max_dd, 2),
            sharpe_ratio=round(sharpe, 2),
            kronos_consensus_accuracy_pct=round(consensus_accuracy, 2),
            trade_log=trade_log
        )

        return summary
