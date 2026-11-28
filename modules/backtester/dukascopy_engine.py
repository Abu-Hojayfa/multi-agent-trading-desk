"""
Unified Dukascopy Historical Backtester and Portfolio Simulation Engine.

Enforces strict parity with the live overnight pipeline:
- UTC-aware Dukascopy V1 BID+ASK market data via modules.backtester.data_loader
  (no silent synthetic fallback when allow_synthetic=False).
- Fixed UTC clock session scheduling (eliminates 23h rollover & weekend drift).
- Strictly causal point-in-time Scout regime assessment (<= as_of_ts).
- Kronos KV-cached Monte Carlo trajectory modeling with disk caching & seeding.
- Committee deliberation enforcing macro/vol/SNR/cost gates (HOLD never shorted).
- Shared RiskAndOrderManager.size_trade() portfolio/leverage/correlation/DD guards.
- Realistic next-bar open execution, BID/ASK spread, slippage, commission,
  overnight swap, gap-through stop-loss fills, and conservative SL-before-TP tie-break.
- Daily mark-to-market (MTM) equity curve, Sharpe, Sortino, Calmar, and Max Drawdown.
"""

from __future__ import annotations

import copy
import math
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

from config.settings import BacktestCostConfig, KronosConfig, RiskConfig, get_config
import modules.backtester.data_loader as _data_loader
from modules.backtester.data_loader import (
    SYMBOL_TO_DUKASCOPY,
    ensure_utc_datetime,
    load_historical_data,
)
from modules.execution.risk_and_order import RiskAndOrderManager
from modules.kronos_engine.forecaster import KronosPathForecaster
from modules.trading_agents.committee import TradingCommittee
from modules.world_monitor.scout import MacroBrief, WorldMonitorScout

_ORIG_LOAD_HISTORICAL_DATA = load_historical_data
_DUAL_SIDE_COLS = (
    "bid_open",
    "bid_high",
    "bid_low",
    "bid_close",
    "ask_open",
    "ask_high",
    "ask_low",
    "ask_close",
)


@dataclass
class TradeResult:
    # First 14 positional fields MUST stay in exact order for backwards compatibility (T2-F7-02/03)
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
    # Appended parity & cost/attribution fields with safe defaults
    regime: str = "Neutral"
    quantity: float = 0.0
    gross_pnl_dollars: float = 0.0
    transaction_cost_dollars: float = 0.0
    slippage_dollars: float = 0.0
    commission_dollars: float = 0.0
    swap_dollars: float = 0.0
    veto_reason: str = ""

    @property
    def market_regime(self) -> str:
        return self.regime


@dataclass
class BacktestSummary:
    # Existing 19 fields in exact order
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
    # Appended institutional metrics & telemetry with safe defaults
    sortino_ratio: float = 0.0
    calmar_ratio: float = 0.0
    signals_vetoed_by_committee: int = 0
    signals_rejected_by_risk: int = 0
    total_transaction_costs: float = 0.0
    daily_equity_curve: Dict[str, float] = field(default_factory=dict)
    daily_returns: List[float] = field(default_factory=list)
    baseline_mode: bool = False


class DukascopyBacktestEngine:
    """Unified realistic historical backtester with strict live-pipeline parity."""

    INSTRUMENT_MAP: Dict[str, str] = dict(SYMBOL_TO_DUKASCOPY)

    def __init__(
        self,
        initial_capital: float = 100000.0,
        risk_per_trade_pct: float = 0.01,
        cost_config: Optional[BacktestCostConfig] = None,
        deterministic: bool = True,
        baseline_mode: bool = False,
        seed: Optional[int] = 42,
        kronos_config: Optional[KronosConfig] = None,
        risk_config: Optional[RiskConfig] = None,
    ):
        self.initial_capital = float(initial_capital)
        self.risk_pct = float(risk_per_trade_pct)
        self._init_risk_pct = float(risk_per_trade_pct)
        self.cost_config = cost_config  # None => resolve dynamically from get_config().backtest
        self.deterministic = bool(deterministic)
        self.baseline_mode = bool(baseline_mode)
        self.seed = seed

        cfg = get_config()
        k_cfg = copy.deepcopy(kronos_config if kronos_config is not None else cfg.kronos)
        r_cfg = copy.deepcopy(risk_config if risk_config is not None else cfg.risk)
        r_cfg.max_risk_pct = float(risk_per_trade_pct)
        r_cfg.portfolio_equity = float(initial_capital)

        if self.baseline_mode:
            # Pre-audit baseline strategy gates evaluated under identical realistic execution/costs
            k_cfg.min_consensus_pct = 0.70
            k_cfg.use_atr_stop_bounds = False
            k_cfg.min_path_snr = 0.0
            k_cfg.min_net_expected_return_pct = -1e9
            r_cfg.min_atr_stop_mult = 0.0
            r_cfg.min_path_snr = 0.0
            r_cfg.min_net_expected_return_pct = -1e9
            r_cfg.min_reward_to_risk = 2.0

        self.scout = WorldMonitorScout()
        self.forecaster = KronosPathForecaster(config=k_cfg)
        self.committee = TradingCommittee(
            config=copy.deepcopy(cfg.llm),
            risk_config=r_cfg,
            kronos_config=k_cfg,
        )
        self.risk_manager = RiskAndOrderManager(
            risk_config=r_cfg,
            alpaca_config=copy.deepcopy(cfg.alpaca),
            use_alpaca_client=False,
        )

    def _resolve_cost_config(self) -> BacktestCostConfig:
        if self.cost_config is not None:
            return self.cost_config
        cfg = get_config()
        return getattr(cfg, "backtest", BacktestCostConfig())

    def fetch_dukascopy_data(
        self,
        symbol: str,
        start_date: datetime,
        end_date: datetime,
        timeframe: str = "1h",
        use_cache: bool = True,
        allow_synthetic: bool = False,
        dual_side: bool = True,
    ) -> pd.DataFrame:
        """Load UTC-aware Dukascopy V1 historical bars via data_loader (no silent synthetic fallback)."""
        start_utc = ensure_utc_datetime(start_date, strict_tz=True)
        end_utc = ensure_utc_datetime(end_date, strict_tz=True)

        loader_fn = (
            load_historical_data
            if load_historical_data is not _ORIG_LOAD_HISTORICAL_DATA
            else _data_loader.load_historical_data
        )
        return loader_fn(
            symbol=symbol,
            start_utc=start_utc,
            end_utc=end_utc,
            timeframe=timeframe,
            use_cache=use_cache,
            allow_synthetic=allow_synthetic,
            dual_side=dual_side,
        )

    @staticmethod
    def _normalize_market_df(df: pd.DataFrame) -> pd.DataFrame:
        """Normalize an OHLCV DataFrame to an ascending UTC DatetimeIndex."""
        if df is None or df.empty:
            return pd.DataFrame()
        out = df.copy()
        if isinstance(out.index, pd.DatetimeIndex):
            idx = out.index
            if idx.tzinfo is None:
                idx = idx.tz_localize("UTC")
            else:
                idx = idx.tz_convert("UTC")
            out.index = idx
        elif "timestamps" in out.columns:
            idx = pd.DatetimeIndex(pd.to_datetime(out["timestamps"], utc=True))
            out.index = idx
        elif "timestamp" in out.columns:
            idx = pd.DatetimeIndex(pd.to_datetime(out["timestamp"], utc=True))
            out.index = idx
        else:
            raise ValueError("Market DataFrame must have a DatetimeIndex or 'timestamps'/'timestamp' column.")

        out = out.sort_index()
        out = out[~out.index.duplicated(keep="last")]
        for col in ("open", "high", "low", "close"):
            if col in out.columns:
                out[col] = pd.to_numeric(out[col], errors="coerce").astype(np.float64)
        return out

    @staticmethod
    def _build_eval_indices(
        df: pd.DataFrame,
        lookback: int,
        pred_len: int,
        step_bars: int,
        timeframe: str = "1h",
        session_hour_utc: Optional[int] = None,
        eval_start_date: Optional[datetime] = None,
    ) -> List[int]:
        """Build deterministic UTC-clock-aligned evaluation indices (bar i is next-bar entry; i-1 is signal)."""
        total_bars = len(df)
        if total_bars < lookback + pred_len:
            raise ValueError(
                f"Insufficient historical bars ({total_bars}) for lookback {lookback} + forecast {pred_len}"
            )

        min_idx = lookback
        if eval_start_date is not None:
            start_ts = pd.Timestamp(ensure_utc_datetime(eval_start_date, strict_tz=True))
            pos = int(df.index.searchsorted(start_ts, side="left"))
            min_idx = max(lookback, pos)

        max_idx = total_bars - pred_len
        if min_idx >= max_idx:
            return []

        step_bars = max(1, int(step_bars))
        tf_lower = str(timeframe or "1h").lower().strip()

        if step_bars >= 24 and tf_lower != "1d":
            target_hour = (
                int(session_hour_utc) % 24
                if session_hour_utc is not None
                else int(df.index[min_idx - 1].hour)
            )
            min_spacing = pd.Timedelta(hours=max(12, step_bars - 4))
            indices: List[int] = []
            last_signal_ts: Optional[pd.Timestamp] = None
            for i in range(min_idx, max_idx):
                sig_ts = pd.Timestamp(df.index[i - 1])
                if sig_ts.hour != target_hour:
                    continue
                if last_signal_ts is not None and (sig_ts - last_signal_ts) < min_spacing:
                    continue
                indices.append(i)
                last_signal_ts = sig_ts
            if indices:
                return indices

        return list(range(min_idx, max_idx, step_bars))

    @staticmethod
    def _simulate_trade_execution(
        symbol: str,
        action: str,
        qty: float,
        stop: float,
        tp: float,
        df: pd.DataFrame,
        entry_bar_idx: int,
        pred_len: int,
        cost_cfg: BacktestCostConfig,
        use_bid_ask: bool,
        half_spread_rate: float,
        slip_rate: float,
        comm_rate: float,
        swap_rate_per_night: float,
    ) -> Dict[str, Any]:
        """Simulate realistic next-bar execution with spread, slippage, commission, swap, and gap-through SL."""
        total_bars = len(df)
        end_bar_excl = min(entry_bar_idx + max(1, int(pred_len)), total_bars)
        forward_slice = df.iloc[entry_bar_idx:end_bar_excl]
        entry_bar = forward_slice.iloc[0]
        entry_ts = pd.Timestamp(forward_slice.index[0])

        # 1. Next-bar open fill + spread + slippage
        if action == "BUY":
            raw_entry = (
                float(entry_bar["ask_open"])
                if use_bid_ask
                else float(entry_bar["open"]) * (1.0 + half_spread_rate)
            )
            exec_entry = raw_entry * (1.0 + slip_rate)
            entry_slippage = (exec_entry - raw_entry) * qty
        else:
            raw_entry = (
                float(entry_bar["bid_open"])
                if use_bid_ask
                else float(entry_bar["open"]) * (1.0 - half_spread_rate)
            )
            exec_entry = raw_entry * (1.0 - slip_rate)
            entry_slippage = (raw_entry - exec_entry) * qty

        # 2. Forward bar-by-bar SL/TP/Timeout simulation
        outcome = "TIMEOUT"
        exec_exit = exec_entry
        exit_ts = entry_ts
        exit_bar_idx = entry_bar_idx
        holding_bars = len(forward_slice)
        exit_slippage = 0.0

        for offset, (bar_ts, bar) in enumerate(forward_slice.iterrows()):
            b_num = offset + 1
            cur_bar_idx = entry_bar_idx + offset

            if action == "BUY":
                bar_open = (
                    float(bar["bid_open"])
                    if use_bid_ask
                    else float(bar["open"]) * (1.0 - half_spread_rate)
                )
                bar_high = (
                    float(bar["bid_high"])
                    if use_bid_ask
                    else float(bar["high"]) * (1.0 - half_spread_rate)
                )
                bar_low = (
                    float(bar["bid_low"])
                    if use_bid_ask
                    else float(bar["low"]) * (1.0 - half_spread_rate)
                )

                # Gap-through stop loss at bar open + adverse slippage
                if bar_open <= stop:
                    outcome = "LOSS_SL"
                    exec_exit = bar_open * (1.0 - slip_rate)
                    exit_slippage = (bar_open - exec_exit) * qty
                    exit_ts = pd.Timestamp(bar_ts)
                    exit_bar_idx = cur_bar_idx
                    holding_bars = b_num
                    break
                # Gap-through take profit on subsequent bars
                if offset >= 1 and bar_open >= tp:
                    outcome = "WIN_TP"
                    exec_exit = bar_open
                    exit_ts = pd.Timestamp(bar_ts)
                    exit_bar_idx = cur_bar_idx
                    holding_bars = b_num
                    break
                # Conservative intra-bar tie-break: SL checked BEFORE TP
                if bar_low <= stop:
                    outcome = "LOSS_SL"
                    exec_exit = stop * (1.0 - slip_rate)
                    exit_slippage = (stop - exec_exit) * qty
                    exit_ts = pd.Timestamp(bar_ts)
                    exit_bar_idx = cur_bar_idx
                    holding_bars = b_num
                    break
                if bar_high >= tp:
                    outcome = "WIN_TP"
                    exec_exit = tp
                    exit_ts = pd.Timestamp(bar_ts)
                    exit_bar_idx = cur_bar_idx
                    holding_bars = b_num
                    break
            else:  # SELL exits on ASK side
                bar_open = (
                    float(bar["ask_open"])
                    if use_bid_ask
                    else float(bar["open"]) * (1.0 + half_spread_rate)
                )
                bar_high = (
                    float(bar["ask_high"])
                    if use_bid_ask
                    else float(bar["high"]) * (1.0 + half_spread_rate)
                )
                bar_low = (
                    float(bar["ask_low"])
                    if use_bid_ask
                    else float(bar["low"]) * (1.0 + half_spread_rate)
                )

                if bar_open >= stop:
                    outcome = "LOSS_SL"
                    exec_exit = bar_open * (1.0 + slip_rate)
                    exit_slippage = (exec_exit - bar_open) * qty
                    exit_ts = pd.Timestamp(bar_ts)
                    exit_bar_idx = cur_bar_idx
                    holding_bars = b_num
                    break
                if offset >= 1 and bar_open <= tp:
                    outcome = "WIN_TP"
                    exec_exit = bar_open
                    exit_ts = pd.Timestamp(bar_ts)
                    exit_bar_idx = cur_bar_idx
                    holding_bars = b_num
                    break
                if bar_high >= stop:
                    outcome = "LOSS_SL"
                    exec_exit = stop * (1.0 + slip_rate)
                    exit_slippage = (exec_exit - stop) * qty
                    exit_ts = pd.Timestamp(bar_ts)
                    exit_bar_idx = cur_bar_idx
                    holding_bars = b_num
                    break
                if bar_low <= tp:
                    outcome = "WIN_TP"
                    exec_exit = tp
                    exit_ts = pd.Timestamp(bar_ts)
                    exit_bar_idx = cur_bar_idx
                    holding_bars = b_num
                    break

        if outcome == "TIMEOUT":
            last_bar = forward_slice.iloc[-1]
            exit_ts = pd.Timestamp(forward_slice.index[-1])
            exit_bar_idx = entry_bar_idx + len(forward_slice) - 1
            if action == "BUY":
                raw_exit = (
                    float(last_bar["bid_close"])
                    if use_bid_ask
                    else float(last_bar["close"]) * (1.0 - half_spread_rate)
                )
                exec_exit = raw_exit * (1.0 - slip_rate)
                exit_slippage = (raw_exit - exec_exit) * qty
            else:
                raw_exit = (
                    float(last_bar["ask_close"])
                    if use_bid_ask
                    else float(last_bar["close"]) * (1.0 + half_spread_rate)
                )
                exec_exit = raw_exit * (1.0 + slip_rate)
                exit_slippage = (exec_exit - raw_exit) * qty

        unit_pnl = (exec_exit - exec_entry) if action == "BUY" else (exec_entry - exec_exit)
        gross_pnl_dollars = unit_pnl * qty

        entry_comm = (exec_entry * qty) * comm_rate
        exit_comm = (exec_exit * qty) * comm_rate
        commission_dollars = entry_comm + exit_comm

        nights = max(0, (exit_ts.normalize() - entry_ts.normalize()).days)
        swap_dollars = (exec_entry * qty) * swap_rate_per_night * nights

        slippage_dollars = max(0.0, entry_slippage + exit_slippage)
        explicit_costs = commission_dollars + swap_dollars
        net_dollar_pnl = gross_pnl_dollars - explicit_costs

        # Estimate implicit spread + slippage cost vs mid for attribution reporting
        mid_open = float(entry_bar["open"])
        entry_spread_cost = abs(raw_entry - mid_open) * qty
        total_tx_cost = entry_spread_cost + slippage_dollars + explicit_costs

        pnl_pct = (net_dollar_pnl / max(exec_entry * qty, 1e-12)) * 100.0

        return {
            "ticker": symbol,
            "action": action,
            "qty": float(qty),
            "entry_bar_idx": int(entry_bar_idx),
            "exit_bar_idx": int(exit_bar_idx),
            "entry_ts": entry_ts,
            "exit_ts": exit_ts,
            "exec_entry": float(exec_entry),
            "exec_exit": float(exec_exit),
            "stop": float(stop),
            "tp": float(tp),
            "outcome": outcome,
            "holding_bars": int(holding_bars),
            "gross_pnl_dollars": float(gross_pnl_dollars),
            "dollar_pnl": float(net_dollar_pnl),
            "pnl_pct": float(pnl_pct),
            "transaction_cost_dollars": float(total_tx_cost),
            "slippage_dollars": float(slippage_dollars),
            "commission_dollars": float(commission_dollars),
            "swap_dollars": float(swap_dollars),
        }

    def _compute_daily_mtm_and_metrics(
        self,
        dfs_by_symbol: Dict[str, pd.DataFrame],
        eval_start_ts: pd.Timestamp,
        trade_records: List[Dict[str, Any]],
        trade_log: List[TradeResult],
        cost_cfg: BacktestCostConfig,
    ) -> Dict[str, Any]:
        """Compute daily MTM equity curve across all UTC trading days and institutional ratios."""
        all_days_set = set()
        eod_bars_by_sym: Dict[str, Dict[pd.Timestamp, Tuple[pd.Timestamp, pd.Series]]] = {}

        for sym, sym_df in dfs_by_symbol.items():
            sub = sym_df.loc[sym_df.index >= eval_start_ts]
            if sub.empty:
                continue
            has_dual = all(col in sym_df.columns for col in _DUAL_SIDE_COLS)
            use_bid_ask = bool(getattr(cost_cfg, "use_bid_ask_spread", True) and has_dual)
            sym_spreads = getattr(cost_cfg, "symbol_spread_bps", {}) or {}
            spread_bps = float(sym_spreads.get(sym.upper(), getattr(cost_cfg, "spread_bps", 2.5)))
            half_spread_rate = max(0.0, spread_bps) / 20000.0

            day_map: Dict[pd.Timestamp, Tuple[pd.Timestamp, pd.Series, bool, float]] = {}
            grouped = sub.groupby(sub.index.normalize())
            for day_ts, grp in grouped:
                all_days_set.add(day_ts)
                day_map[day_ts] = (pd.Timestamp(grp.index[-1]), grp.iloc[-1], use_bid_ask, half_spread_rate)
            eod_bars_by_sym[sym] = day_map

        trading_days = sorted(all_days_set)
        daily_equity_curve: Dict[str, float] = {}

        for day_ts in trading_days:
            # Find latest EOD timestamp across symbols on this day
            day_entries = [
                (sym, m[day_ts])
                for sym, m in eod_bars_by_sym.items()
                if day_ts in m
            ]
            if not day_entries:
                continue
            ref_eod_ts = max(item[1][0] for item in day_entries)

            realized_cash = self.initial_capital + sum(
                rec["dollar_pnl"] for rec in trade_records if rec["exit_ts"] <= ref_eod_ts
            )
            unrealized = 0.0
            for rec in trade_records:
                if rec["entry_ts"] <= ref_eod_ts < rec["exit_ts"]:
                    sym = rec["ticker"]
                    day_info = eod_bars_by_sym.get(sym, {}).get(day_ts)
                    if day_info is None:
                        continue
                    _, eod_bar, use_ba, h_spread = day_info
                    if rec["action"] == "BUY":
                        mark_px = (
                            float(eod_bar["bid_close"])
                            if use_ba
                            else float(eod_bar["close"]) * (1.0 - h_spread)
                        )
                        unrealized += (mark_px - rec["exec_entry"]) * rec["qty"]
                    else:
                        mark_px = (
                            float(eod_bar["ask_close"])
                            if use_ba
                            else float(eod_bar["close"]) * (1.0 + h_spread)
                        )
                        unrealized += (rec["exec_entry"] - mark_px) * rec["qty"]

            daily_equity_curve[day_ts.strftime("%Y-%m-%d")] = round(realized_cash + unrealized, 2)

        mtm_values = list(daily_equity_curve.values())
        eq_series = [self.initial_capital] + mtm_values
        daily_returns: List[float] = []
        for idx in range(1, len(eq_series)):
            prev_eq = eq_series[idx - 1]
            cur_eq = eq_series[idx]
            if prev_eq > 0.0:
                daily_returns.append((cur_eq - prev_eq) / prev_eq)
            else:
                daily_returns.append(0.0)

        # Max Drawdown from MTM curve (and realized closed-trade curve for intra-day loss capture)
        peak_mtm = self.initial_capital
        max_dd_mtm = 0.0
        for eq_val in eq_series:
            if eq_val > peak_mtm:
                peak_mtm = eq_val
            if peak_mtm > 0.0:
                dd = (peak_mtm - eq_val) / peak_mtm * 100.0
                if dd > max_dd_mtm:
                    max_dd_mtm = dd

        peak_realized = self.initial_capital
        cur_realized = self.initial_capital
        max_dd_realized = 0.0
        for rec in sorted(trade_records, key=lambda r: (r["exit_ts"], r["entry_ts"])):
            cur_realized += rec["dollar_pnl"]
            if cur_realized > peak_realized:
                peak_realized = cur_realized
            if peak_realized > 0.0:
                dd = (peak_realized - cur_realized) / peak_realized * 100.0
                if dd > max_dd_realized:
                    max_dd_realized = dd

        max_dd = max(max_dd_mtm, max_dd_realized)

        total_trades = len(trade_log)
        wins = [t for t in trade_log if t.dollar_pnl > 0]
        losses = [t for t in trade_log if t.dollar_pnl <= 0]
        win_count = len(wins)
        loss_count = len(losses)
        win_rate = (win_count / total_trades * 100.0) if total_trades > 0 else 0.0
        gross_profit = sum(t.dollar_pnl for t in wins)
        gross_loss = abs(sum(t.dollar_pnl for t in losses))

        if total_trades == 0:
            profit_factor = 0.0
        elif gross_loss > 0.0:
            profit_factor = gross_profit / gross_loss
        elif gross_profit > 0.0:
            profit_factor = 99.99
        else:
            profit_factor = 0.0

        final_equity = self.initial_capital + sum(t.dollar_pnl for t in trade_log)
        total_pnl = final_equity - self.initial_capital
        total_ret = (total_pnl / self.initial_capital) * 100.0 if self.initial_capital > 0 else 0.0

        if total_trades == 0 or len(daily_returns) < 2:
            sharpe = 0.0
            sortino = 0.0
            calmar = 0.0
        else:
            mean_ret = float(np.mean(daily_returns))
            std_ret = float(np.std(daily_returns, ddof=1))
            sharpe = (mean_ret / std_ret) * math.sqrt(252.0) if std_ret > 1e-12 else 0.0

            downside = np.minimum(0.0, np.asarray(daily_returns, dtype=np.float64))
            downside_dev = float(np.sqrt(np.mean(np.square(downside))))
            if downside_dev > 1e-12:
                sortino = (mean_ret / downside_dev) * math.sqrt(252.0)
            elif mean_ret > 0.0:
                sortino = 99.99
            else:
                sortino = 0.0

            n_days = max(1, len(daily_returns))
            if final_equity > 0.0 and self.initial_capital > 0.0:
                ann_ret_pct = ((final_equity / self.initial_capital) ** (252.0 / n_days) - 1.0) * 100.0
            else:
                ann_ret_pct = -100.0
            if max_dd > 1e-9:
                calmar = ann_ret_pct / max_dd
            elif ann_ret_pct > 0.0:
                calmar = 99.99
            else:
                calmar = 0.0

        return {
            "win_count": win_count,
            "loss_count": loss_count,
            "win_rate": win_rate,
            "gross_profit": gross_profit,
            "gross_loss": gross_loss,
            "profit_factor": profit_factor,
            "total_pnl": total_pnl,
            "total_ret": total_ret,
            "max_dd": max_dd,
            "sharpe": sharpe,
            "sortino": sortino,
            "calmar": calmar,
            "daily_equity_curve": daily_equity_curve,
            "daily_returns": [round(r, 8) for r in daily_returns],
            "total_tx_costs": sum(t.transaction_cost_dollars for t in trade_log),
        }

    def run_backtest(
        self,
        symbol: str,
        start_date: datetime,
        end_date: datetime,
        step_bars: int = 24,
        sample_count: int = 100,
        pred_len: int = 24,
        timeframe: str = "1h",
        deterministic: Optional[bool] = None,
        seed: Optional[int] = None,
        lookback_bars: Optional[int] = None,
        session_hour_utc: Optional[int] = None,
        use_cache: bool = True,
        allow_synthetic: bool = False,
        macro_proxy_bars: Optional[Dict[str, pd.DataFrame]] = None,
        eval_start_date: Optional[datetime] = None,
        df_override: Optional[pd.DataFrame] = None,
        max_holding_bars: Optional[int] = None,
    ) -> BacktestSummary:
        """Execute full walk-forward backtest simulating the overnight pipeline with strict live parity."""
        start_utc = ensure_utc_datetime(start_date, strict_tz=True)
        end_utc = ensure_utc_datetime(end_date, strict_tz=True)

        if df_override is not None:
            df = self._normalize_market_df(df_override)
        else:
            hist_dir = get_config().data_dir / "historical"
            has_disk_cache = _data_loader._find_cached_dataset(hist_dir, symbol, timeframe) is not None
            df = self._normalize_market_df(
                self.fetch_dukascopy_data(
                    symbol=symbol,
                    start_date=start_utc,
                    end_date=end_utc,
                    timeframe=timeframe,
                    use_cache=has_disk_cache,
                    allow_synthetic=allow_synthetic,
                    dual_side=True,
                )
            )

        cfg_lookback = getattr(getattr(self.forecaster, "config", None), "lookback_bars", 120)
        lookback = int(lookback_bars if lookback_bars is not None else cfg_lookback)
        total_bars = len(df)
        eval_indices = self._build_eval_indices(
            df=df,
            lookback=lookback,
            pred_len=pred_len,
            step_bars=step_bars,
            timeframe=timeframe,
            session_hour_utc=session_hour_utc,
            eval_start_date=eval_start_date,
        )

        cost_cfg = self._resolve_cost_config()
        has_dual = all(col in df.columns for col in _DUAL_SIDE_COLS)
        use_bid_ask = bool(getattr(cost_cfg, "use_bid_ask_spread", True) and has_dual)
        sym_spreads = getattr(cost_cfg, "symbol_spread_bps", {}) or {}
        spread_bps = float(sym_spreads.get(symbol.upper(), getattr(cost_cfg, "spread_bps", 2.5)))
        half_spread_rate = max(0.0, spread_bps) / 20000.0
        slip_rate = max(0.0, float(getattr(cost_cfg, "slippage_bps", 1.0))) / 10000.0
        comm_rate = max(0.0, float(getattr(cost_cfg, "commission_bps", 0.35))) / 10000.0
        swap_rate_per_night = max(0.0, float(getattr(cost_cfg, "swap_bps_per_night", 1.0))) / 10000.0

        eff_deterministic = self.deterministic if deterministic is None else bool(deterministic)
        eff_seed = self.seed if seed is None else seed

        # Only sync risk_pct if caller explicitly changed engine.risk_pct post-init
        if (
            self.risk_pct != self._init_risk_pct
            and hasattr(self.risk_manager, "risk_config")
            and self.risk_manager.risk_config is not None
        ):
            self.risk_manager.risk_config.max_risk_pct = float(self.risk_pct)

        signals_evaluated = 0
        signals_filtered = 0
        signals_vetoed_committee = 0
        signals_rejected_risk = 0
        trade_log: List[TradeResult] = []
        trade_records: List[Dict[str, Any]] = []
        active_trades: List[Dict[str, Any]] = []

        realized_equity = self.initial_capital
        peak_mtm_equity = self.initial_capital
        trade_id = 1

        cfg_all = get_config()
        bt_sim_cfg = getattr(cfg_all, "backtest_sim", None)
        strat_cfg = getattr(cfg_all, "strategy", None)
        eff_hold_bars = int(max_holding_bars) if max_holding_bars is not None else int(pred_len)
        allow_overlap = bool(getattr(bt_sim_cfg, "allow_overlapping_positions", False))
        cb_cooldown_bars = int(getattr(bt_sim_cfg, "circuit_breaker_cooldown_bars", 168))
        recovery_risk_mult = float(getattr(bt_sim_cfg, "recovery_risk_mult", 0.5))
        use_momentum = (
            (not self.baseline_mode)
            and bool(getattr(strat_cfg, "use_momentum_override", False))
            and hasattr(self.committee, "compute_momentum_signal")
        )
        cb_pct = float(getattr(self.risk_manager.risk_config, "drawdown_circuit_breaker_pct", 0.10))
        cooldown_until_idx = -1
        in_recovery = False

        for idx in eval_indices:
            # Settle trades closed strictly before bar idx
            still_open: List[Dict[str, Any]] = []
            for rec in active_trades:
                if rec["exit_bar_idx"] < idx:
                    realized_equity += rec["dollar_pnl"]
                else:
                    still_open.append(rec)
            active_trades = still_open

            # Mark open positions at signal bar (idx - 1) close
            sig_bar = df.iloc[idx - 1]
            unrealized = 0.0
            open_positions: List[Dict[str, Any]] = []
            for rec in active_trades:
                if rec["action"] == "BUY":
                    mark_px = (
                        float(sig_bar["bid_close"])
                        if use_bid_ask
                        else float(sig_bar["close"]) * (1.0 - half_spread_rate)
                    )
                    unrealized += (mark_px - rec["exec_entry"]) * rec["qty"]
                else:
                    mark_px = (
                        float(sig_bar["ask_close"])
                        if use_bid_ask
                        else float(sig_bar["close"]) * (1.0 + half_spread_rate)
                    )
                    unrealized += (rec["exec_entry"] - mark_px) * rec["qty"]

                open_positions.append(
                    {
                        "ticker": rec["ticker"],
                        "symbol": rec["ticker"],
                        "action": rec["action"],
                        "qty": rec["qty"],
                        "entry_price": rec["exec_entry"],
                        "stop_loss": rec["stop"],
                        "dollar_risk": rec["dollar_risk"],
                        "notional": rec["qty"] * rec["exec_entry"],
                    }
                )

            current_mtm_equity = realized_equity + unrealized
            if current_mtm_equity > peak_mtm_equity:
                peak_mtm_equity = current_mtm_equity
            current_drawdown_pct = (
                max(0.0, (peak_mtm_equity - current_mtm_equity) / peak_mtm_equity)
                if peak_mtm_equity > 0.0
                else 0.0
            )

            if not self.baseline_mode:
                if in_recovery and current_mtm_equity >= 0.95 * peak_mtm_equity:
                    in_recovery = False
                if current_drawdown_pct >= cb_pct:
                    if idx >= cooldown_until_idx:
                        cooldown_until_idx = idx + cb_cooldown_bars
                        in_recovery = True
                    signals_rejected_risk += 1
                    continue
                if idx < cooldown_until_idx:
                    signals_rejected_risk += 1
                    continue

            signals_evaluated += 1
            history_slice = df.iloc[idx - lookback : idx].copy()
            current_time = pd.Timestamp(history_slice.index[-1])

            momentum_active = use_momentum and idx >= 1440
            if momentum_active:
                if not allow_overlap and active_trades:
                    continue
                momentum_hist = df.iloc[max(0, idx - 1600) : idx]
                mom_sig = self.committee.compute_momentum_signal(momentum_hist, ticker=symbol)
                if mom_sig is None or mom_sig["direction"] == 0.0:
                    signals_filtered += 1
                    continue

            # 1. Causal Point-in-Time Scout Regime Assessment (zero live news leakage)
            if self.baseline_mode:
                macro_brief = MacroBrief(
                    timestamp=current_time.isoformat(),
                    headline_summary=["Baseline neutral macro context"],
                    geopolitical_risk_score=0.25,
                    market_regime="Neutral",
                    flagged_tickers=[symbol],
                    raw_intelligence=[],
                    narrative_summary="Baseline neutral macro brief",
                    regime_features={},
                )
            else:
                macro_brief = self.scout.assess_historical_regime(
                    market_bars=df,
                    as_of_ts=current_time,
                    tickers=[symbol],
                    macro_proxy_bars=macro_proxy_bars,
                )

            # 2. Kronos Forecaster
            forecast = self.forecaster.run_100_paths(
                ticker=symbol,
                history_df=history_slice,
                sample_count=sample_count,
                pred_len=pred_len,
                seed=eff_seed,
                use_cache=use_cache,
            )

            if not momentum_active and not forecast.passes_filter:
                signals_filtered += 1
                continue

            # 3. Committee Deliberation
            if momentum_active:
                proposal = self.committee.evaluate_candidate(
                    symbol,
                    macro_brief,
                    forecast,
                    force_deterministic=eff_deterministic,
                    history_df=momentum_hist,
                )
            else:
                proposal = self.committee.evaluate_candidate(
                    symbol,
                    macro_brief,
                    forecast,
                    force_deterministic=eff_deterministic,
                )

            action = str(getattr(proposal, "decision", "HOLD") or "HOLD").upper().strip()
            if action not in ("BUY", "SELL"):
                signals_vetoed_committee += 1
                continue

            # 4. Risk Manager Sizing & Portfolio Guards
            eff_dd_for_sizing = min(current_drawdown_pct, cb_pct * 0.5) if (not self.baseline_mode and in_recovery) else current_drawdown_pct
            orig_max_risk = self.risk_manager.risk_config.max_risk_pct
            if not self.baseline_mode and in_recovery:
                self.risk_manager.risk_config.max_risk_pct = float(orig_max_risk) * recovery_risk_mult
            try:
                sized_order = self.risk_manager.size_trade(
                    proposal,
                    equity=current_mtm_equity,
                    open_positions=open_positions,
                    current_drawdown_pct=eff_dd_for_sizing,
                )
            finally:
                self.risk_manager.risk_config.max_risk_pct = orig_max_risk
            if sized_order is None or float(getattr(sized_order, "quantity", 0.0)) <= 0.0:
                signals_rejected_risk += 1
                continue

            qty = float(sized_order.quantity)
            stop = float(sized_order.stop_loss)
            tp = float(sized_order.take_profit_1)

            # 5. Realistic Next-Bar Execution & Costs
            sim = self._simulate_trade_execution(
                symbol=symbol,
                action=action,
                qty=qty,
                stop=stop,
                tp=tp,
                df=df,
                entry_bar_idx=idx,
                pred_len=eff_hold_bars,
                cost_cfg=cost_cfg,
                use_bid_ask=use_bid_ask,
                half_spread_rate=half_spread_rate,
                slip_rate=slip_rate,
                comm_rate=comm_rate,
                swap_rate_per_night=swap_rate_per_night,
            )
            sim["dollar_risk"] = float(getattr(sized_order, "dollar_risk", abs(sim["exec_entry"] - stop) * qty))

            active_trades.append(sim)
            trade_records.append(sim)

            trade_log.append(
                TradeResult(
                    trade_id=trade_id,
                    ticker=symbol,
                    action=action,
                    entry_time=sim["entry_ts"].isoformat(),
                    exit_time=sim["exit_ts"].isoformat(),
                    entry_price=round(sim["exec_entry"], 5),
                    exit_price=round(sim["exec_exit"], 5),
                    stop_loss=round(stop, 5),
                    take_profit=round(tp, 5),
                    pnl_pct=round(sim["pnl_pct"], 2),
                    dollar_pnl=round(sim["dollar_pnl"], 2),
                    outcome=sim["outcome"],
                    consensus_score=round(float(forecast.consensus_score), 2),
                    holding_bars=sim["holding_bars"],
                    regime=str(getattr(macro_brief, "market_regime", "Neutral") or "Neutral"),
                    quantity=round(qty, 4),
                    gross_pnl_dollars=round(sim["gross_pnl_dollars"], 2),
                    transaction_cost_dollars=round(sim["transaction_cost_dollars"], 2),
                    slippage_dollars=round(sim["slippage_dollars"], 2),
                    commission_dollars=round(sim["commission_dollars"], 2),
                    swap_dollars=round(sim["swap_dollars"], 2),
                    veto_reason=str(getattr(proposal, "veto_reason", "") or ""),
                )
            )
            trade_id += 1

        eval_start_ts = (
            pd.Timestamp(df.index[eval_indices[0]])
            if eval_indices
            else pd.Timestamp(df.index[min(lookback, total_bars - 1)])
        )
        metrics = self._compute_daily_mtm_and_metrics(
            dfs_by_symbol={symbol: df},
            eval_start_ts=eval_start_ts,
            trade_records=trade_records,
            trade_log=trade_log,
            cost_cfg=cost_cfg,
        )

        return BacktestSummary(
            ticker=symbol,
            start_date=str(start_utc.date()),
            end_date=str(end_utc.date()),
            total_bars=total_bars,
            signals_evaluated=signals_evaluated,
            signals_filtered_by_kronos=signals_filtered,
            trades_executed=len(trade_log),
            winning_trades=metrics["win_count"],
            losing_trades=metrics["loss_count"],
            win_rate_pct=round(metrics["win_rate"], 2),
            gross_profit=round(metrics["gross_profit"], 2),
            gross_loss=round(metrics["gross_loss"], 2),
            profit_factor=round(metrics["profit_factor"], 2),
            total_pnl_dollars=round(metrics["total_pnl"], 2),
            total_return_pct=round(metrics["total_ret"], 2),
            max_drawdown_pct=round(metrics["max_dd"], 2),
            sharpe_ratio=round(metrics["sharpe"], 2),
            kronos_consensus_accuracy_pct=round(metrics["win_rate"], 2),
            trade_log=trade_log,
            sortino_ratio=round(metrics["sortino"], 2),
            calmar_ratio=round(metrics["calmar"], 2),
            signals_vetoed_by_committee=signals_vetoed_committee,
            signals_rejected_by_risk=signals_rejected_risk,
            total_transaction_costs=round(metrics["total_tx_costs"], 2),
            daily_equity_curve=metrics["daily_equity_curve"],
            daily_returns=metrics["daily_returns"],
            baseline_mode=self.baseline_mode,
        )

    def run_portfolio_backtest(
        self,
        symbols: Sequence[str],
        start_date: datetime,
        end_date: datetime,
        step_bars: int = 24,
        sample_count: int = 20,
        pred_len: int = 12,
        timeframe: str = "1h",
        deterministic: Optional[bool] = None,
        seed: Optional[int] = None,
        lookback_bars: Optional[int] = None,
        session_hour_utc: Optional[int] = None,
        use_cache: bool = True,
        allow_synthetic: bool = False,
        dfs_override: Optional[Dict[str, pd.DataFrame]] = None,
    ) -> BacktestSummary:
        """
        Replay a multi-asset portfolio sharing unified equity, open_positions,
        correlation/leverage guards, drawdown circuit breaker, and cross-asset macro proxies.
        """
        start_utc = ensure_utc_datetime(start_date, strict_tz=True)
        end_utc = ensure_utc_datetime(end_date, strict_tz=True)
        sym_list = [str(s).upper().strip() for s in symbols]
        if not sym_list:
            raise ValueError("symbols must be non-empty")

        dfs_by_symbol: Dict[str, pd.DataFrame] = {}
        hist_dir = get_config().data_dir / "historical"
        for sym in sym_list:
            if dfs_override and sym in dfs_override:
                raw_df = dfs_override[sym]
            else:
                has_disk_cache = _data_loader._find_cached_dataset(hist_dir, sym, timeframe) is not None
                raw_df = self.fetch_dukascopy_data(
                    symbol=sym,
                    start_date=start_utc,
                    end_date=end_utc,
                    timeframe=timeframe,
                    use_cache=has_disk_cache,
                    allow_synthetic=allow_synthetic,
                    dual_side=True,
                )
            dfs_by_symbol[sym] = self._normalize_market_df(raw_df)

        cfg_lookback = getattr(getattr(self.forecaster, "config", None), "lookback_bars", 120)
        lookback = int(lookback_bars if lookback_bars is not None else cfg_lookback)
        cost_cfg = self._resolve_cost_config()
        slip_rate = max(0.0, float(getattr(cost_cfg, "slippage_bps", 1.0))) / 10000.0
        comm_rate = max(0.0, float(getattr(cost_cfg, "commission_bps", 0.35))) / 10000.0
        swap_rate_per_night = max(0.0, float(getattr(cost_cfg, "swap_bps_per_night", 1.0))) / 10000.0
        sym_spreads = getattr(cost_cfg, "symbol_spread_bps", {}) or {}

        eff_deterministic = self.deterministic if deterministic is None else bool(deterministic)
        eff_seed = self.seed if seed is None else seed

        # Build chronological session events across all symbols
        events: List[Tuple[pd.Timestamp, str, int]] = []
        min_eval_ts: Optional[pd.Timestamp] = None
        for sym, sym_df in dfs_by_symbol.items():
            eval_idxs = self._build_eval_indices(
                df=sym_df,
                lookback=lookback,
                pred_len=pred_len,
                step_bars=step_bars,
                timeframe=timeframe,
                session_hour_utc=session_hour_utc,
            )
            for idx in eval_idxs:
                ev_ts = pd.Timestamp(sym_df.index[idx])
                events.append((ev_ts, sym, idx))
                if min_eval_ts is None or ev_ts < min_eval_ts:
                    min_eval_ts = ev_ts

        events.sort(key=lambda x: (x[0], sym_list.index(x[1])))

        signals_evaluated = 0
        signals_filtered = 0
        signals_vetoed_committee = 0
        signals_rejected_risk = 0
        trade_log: List[TradeResult] = []
        trade_records: List[Dict[str, Any]] = []
        active_trades: List[Dict[str, Any]] = []

        realized_equity = self.initial_capital
        peak_mtm_equity = self.initial_capital
        trade_id = 1

        for ev_ts, sym, idx in events:
            sym_df = dfs_by_symbol[sym]
            sig_ts = pd.Timestamp(sym_df.index[idx - 1])

            # Settle trades closed on or before sig_ts
            still_open: List[Dict[str, Any]] = []
            for rec in active_trades:
                if rec["exit_ts"] <= sig_ts:
                    realized_equity += rec["dollar_pnl"]
                else:
                    still_open.append(rec)
            active_trades = still_open

            # Mark open positions using each symbol's latest bar <= sig_ts
            unrealized = 0.0
            open_positions: List[Dict[str, Any]] = []
            for rec in active_trades:
                r_sym = rec["ticker"]
                r_df = dfs_by_symbol[r_sym]
                r_pos = int(r_df.index.searchsorted(sig_ts, side="right")) - 1
                if r_pos >= 0:
                    r_bar = r_df.iloc[r_pos]
                    r_dual = all(col in r_df.columns for col in _DUAL_SIDE_COLS)
                    r_use_ba = bool(getattr(cost_cfg, "use_bid_ask_spread", True) and r_dual)
                    r_hs = max(0.0, float(sym_spreads.get(r_sym, getattr(cost_cfg, "spread_bps", 2.5)))) / 20000.0
                    if rec["action"] == "BUY":
                        mark_px = float(r_bar["bid_close"]) if r_use_ba else float(r_bar["close"]) * (1.0 - r_hs)
                        unrealized += (mark_px - rec["exec_entry"]) * rec["qty"]
                    else:
                        mark_px = float(r_bar["ask_close"]) if r_use_ba else float(r_bar["close"]) * (1.0 + r_hs)
                        unrealized += (rec["exec_entry"] - mark_px) * rec["qty"]

                open_positions.append(
                    {
                        "ticker": r_sym,
                        "symbol": r_sym,
                        "action": rec["action"],
                        "qty": rec["qty"],
                        "entry_price": rec["exec_entry"],
                        "stop_loss": rec["stop"],
                        "dollar_risk": rec["dollar_risk"],
                        "notional": rec["qty"] * rec["exec_entry"],
                    }
                )

            current_mtm_equity = realized_equity + unrealized
            if current_mtm_equity > peak_mtm_equity:
                peak_mtm_equity = current_mtm_equity
            current_drawdown_pct = (
                max(0.0, (peak_mtm_equity - current_mtm_equity) / peak_mtm_equity)
                if peak_mtm_equity > 0.0
                else 0.0
            )

            signals_evaluated += 1
            history_slice = sym_df.iloc[idx - lookback : idx].copy()
            current_time = pd.Timestamp(history_slice.index[-1])

            if self.baseline_mode:
                macro_brief = MacroBrief(
                    timestamp=current_time.isoformat(),
                    headline_summary=["Baseline neutral macro context"],
                    geopolitical_risk_score=0.25,
                    market_regime="Neutral",
                    flagged_tickers=sym_list,
                    raw_intelligence=[],
                    narrative_summary="Baseline neutral macro brief",
                    regime_features={},
                )
            else:
                proxy_bars = {k: v for k, v in dfs_by_symbol.items() if k != sym}
                macro_brief = self.scout.assess_historical_regime(
                    market_bars=sym_df,
                    as_of_ts=current_time,
                    tickers=sym_list,
                    macro_proxy_bars=proxy_bars,
                )

            forecast = self.forecaster.run_100_paths(
                ticker=sym,
                history_df=history_slice,
                sample_count=sample_count,
                pred_len=pred_len,
                seed=eff_seed,
                use_cache=use_cache,
            )
            if not forecast.passes_filter:
                signals_filtered += 1
                continue

            proposal = self.committee.evaluate_candidate(
                sym,
                macro_brief,
                forecast,
                force_deterministic=eff_deterministic,
            )
            action = str(getattr(proposal, "decision", "HOLD") or "HOLD").upper().strip()
            if action not in ("BUY", "SELL"):
                signals_vetoed_committee += 1
                continue

            sized_order = self.risk_manager.size_trade(
                proposal,
                equity=current_mtm_equity,
                open_positions=open_positions,
                current_drawdown_pct=current_drawdown_pct,
            )
            if sized_order is None or float(getattr(sized_order, "quantity", 0.0)) <= 0.0:
                signals_rejected_risk += 1
                continue

            has_dual = all(col in sym_df.columns for col in _DUAL_SIDE_COLS)
            use_bid_ask = bool(getattr(cost_cfg, "use_bid_ask_spread", True) and has_dual)
            spread_bps = float(sym_spreads.get(sym, getattr(cost_cfg, "spread_bps", 2.5)))
            half_spread_rate = max(0.0, spread_bps) / 20000.0

            qty = float(sized_order.quantity)
            stop = float(sized_order.stop_loss)
            tp = float(sized_order.take_profit_1)

            sim = self._simulate_trade_execution(
                symbol=sym,
                action=action,
                qty=qty,
                stop=stop,
                tp=tp,
                df=sym_df,
                entry_bar_idx=idx,
                pred_len=pred_len,
                cost_cfg=cost_cfg,
                use_bid_ask=use_bid_ask,
                half_spread_rate=half_spread_rate,
                slip_rate=slip_rate,
                comm_rate=comm_rate,
                swap_rate_per_night=swap_rate_per_night,
            )
            sim["dollar_risk"] = float(getattr(sized_order, "dollar_risk", abs(sim["exec_entry"] - stop) * qty))

            active_trades.append(sim)
            trade_records.append(sim)

            trade_log.append(
                TradeResult(
                    trade_id=trade_id,
                    ticker=sym,
                    action=action,
                    entry_time=sim["entry_ts"].isoformat(),
                    exit_time=sim["exit_ts"].isoformat(),
                    entry_price=round(sim["exec_entry"], 5),
                    exit_price=round(sim["exec_exit"], 5),
                    stop_loss=round(stop, 5),
                    take_profit=round(tp, 5),
                    pnl_pct=round(sim["pnl_pct"], 2),
                    dollar_pnl=round(sim["dollar_pnl"], 2),
                    outcome=sim["outcome"],
                    consensus_score=round(float(forecast.consensus_score), 2),
                    holding_bars=sim["holding_bars"],
                    regime=str(getattr(macro_brief, "market_regime", "Neutral") or "Neutral"),
                    quantity=round(qty, 4),
                    gross_pnl_dollars=round(sim["gross_pnl_dollars"], 2),
                    transaction_cost_dollars=round(sim["transaction_cost_dollars"], 2),
                    slippage_dollars=round(sim["slippage_dollars"], 2),
                    commission_dollars=round(sim["commission_dollars"], 2),
                    swap_dollars=round(sim["swap_dollars"], 2),
                    veto_reason=str(getattr(proposal, "veto_reason", "") or ""),
                )
            )
            trade_id += 1

        eval_start_ts = min_eval_ts or pd.Timestamp(start_utc)
        metrics = self._compute_daily_mtm_and_metrics(
            dfs_by_symbol=dfs_by_symbol,
            eval_start_ts=eval_start_ts,
            trade_records=trade_records,
            trade_log=trade_log,
            cost_cfg=cost_cfg,
        )

        return BacktestSummary(
            ticker="+".join(sym_list),
            start_date=str(start_utc.date()),
            end_date=str(end_utc.date()),
            total_bars=sum(len(d) for d in dfs_by_symbol.values()),
            signals_evaluated=signals_evaluated,
            signals_filtered_by_kronos=signals_filtered,
            trades_executed=len(trade_log),
            winning_trades=metrics["win_count"],
            losing_trades=metrics["loss_count"],
            win_rate_pct=round(metrics["win_rate"], 2),
            gross_profit=round(metrics["gross_profit"], 2),
            gross_loss=round(metrics["gross_loss"], 2),
            profit_factor=round(metrics["profit_factor"], 2),
            total_pnl_dollars=round(metrics["total_pnl"], 2),
            total_return_pct=round(metrics["total_ret"], 2),
            max_drawdown_pct=round(metrics["max_dd"], 2),
            sharpe_ratio=round(metrics["sharpe"], 2),
            kronos_consensus_accuracy_pct=round(metrics["win_rate"], 2),
            trade_log=trade_log,
            sortino_ratio=round(metrics["sortino"], 2),
            calmar_ratio=round(metrics["calmar"], 2),
            signals_vetoed_by_committee=signals_vetoed_committee,
            signals_rejected_by_risk=signals_rejected_risk,
            total_transaction_costs=round(metrics["total_tx_costs"], 2),
            daily_equity_curve=metrics["daily_equity_curve"],
            daily_returns=metrics["daily_returns"],
            baseline_mode=self.baseline_mode,
        )
