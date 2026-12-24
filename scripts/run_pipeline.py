"""
End-to-End Runner for the Quantitative Overnight Trading Pipeline.
Shares exact signal, committee, and risk logic with DukascopyBacktestEngine:
  01:00 UTC - Scout (World Monitor macro regime & ticker selection)
  02:00 UTC - Forecaster (Kronos Foundation Model Monte Carlo paths)
  03:00 UTC - Committee (Bull vs Bear debate + quantitative/macro HOLD vetoes)
  05:00 UTC - Risk Manager (1% equity sizing, R:R >= 2.0, leverage/correlation/DD guards)
  07:30 UTC - Morning Brief delivery
  09:25 EST/EDT (13:25/14:25 UTC) - Bracket order staging on Alpaca Paper / local dry-run
"""

from __future__ import annotations

import argparse
import inspect
import math
import sys
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np
import pandas as pd
import yfinance as yf

# Add project root to python path
ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(line_buffering=True)

from config.settings import get_config
import modules.backtester.data_loader as data_loader
from modules.execution.risk_and_order import RiskAndOrderManager
from modules.kronos_engine.forecaster import KronosPathForecaster
from modules.trading_agents.committee import TradingCommittee
from modules.world_monitor.scout import WorldMonitorScout

_DUKASCOPY_LIVE_TICKERS = {"EURUSD", "GBPUSD", "USDJPY", "XAUUSD"}

# Universe ticker -> Yahoo Finance symbol for the live forecast fetch.
# USTEC/US30 are the cTrader index-CFD names; Yahoo carries the same
# indices as ^NDX (Nasdaq-100) / ^DJI (Dow Jones Industrial Average),
# matching the Dukascopy validation instruments USATECH.IDX-USD /
# USA30.IDX-USD. QQQ/DIA were rejected as forecast sources: they are
# already separate universe members (and the Alpaca proxies), so
# forecasting USTEC from QQQ would duplicate a signal, not add one.
# Before this mapping existed, USTEC/US30 fell through to a literal
# yfinance lookup of "USTEC"/"US30", returned empty, and failed to
# forecast on every run (run #13 defect, 2026-12-04).
_YFINANCE_SYMBOL_MAP = {
    "EURUSD": "EURUSD=X",
    "GBPUSD": "GBPUSD=X",
    "USDJPY": "JPY=X",
    "XAUUSD": "GC=F",
    "BTCUSD": "BTC-USD",
    "USTEC": "^NDX",
    "US30": "^DJI",
}


def _validate_live_ohlcv(df: pd.DataFrame, ticker: str) -> pd.DataFrame:
    """Validate and normalize live OHLCV bars to ascending UTC DatetimeIndex with finite positive OHLC."""
    if df is None or df.empty:
        raise ValueError(f"Empty OHLCV dataframe for {ticker}")

    out = df.copy()
    if isinstance(out.columns, pd.MultiIndex):
        out.columns = [str(col[0] or col[1]).lower().strip() for col in out.columns]
    else:
        out.columns = [str(col).lower().strip() for col in out.columns]

    if isinstance(out.index, pd.DatetimeIndex):
        idx = out.index
        idx = idx.tz_localize("UTC") if idx.tzinfo is None else idx.tz_convert("UTC")
        out.index = idx
    else:
        ts_col = "timestamps" if "timestamps" in out.columns else ("timestamp" if "timestamp" in out.columns else ("datetime" if "datetime" in out.columns else ("date" if "date" in out.columns else None)))
        if ts_col is None:
            raise ValueError(f"Missing timestamp column/index for {ticker}")
        out.index = pd.DatetimeIndex(pd.to_datetime(out[ts_col], utc=True))

    out = out.sort_index()
    out = out[~out.index.duplicated(keep="last")]

    for col in ("open", "high", "low", "close"):
        if col not in out.columns:
            raise ValueError(f"Missing required OHLC column '{col}' for {ticker}")
        out[col] = pd.to_numeric(out[col], errors="coerce").astype(np.float64)

    out = out.dropna(subset=["open", "high", "low", "close"])
    if out.empty:
        raise ValueError(f"All OHLC rows contained NaN for {ticker}")

    ohlc = out[["open", "high", "low", "close"]].to_numpy(dtype=np.float64)
    if not np.isfinite(ohlc).all() or (ohlc <= 0.0).any():
        raise ValueError(f"Non-finite or non-positive OHLC prices detected for {ticker}")

    if "volume" not in out.columns:
        out["volume"] = 1000.0
    else:
        out["volume"] = pd.to_numeric(out["volume"], errors="coerce").fillna(0.0).astype(np.float64)

    out["timestamps"] = out.index
    return out


def fetch_recent_market_data(ticker: str, lookback_bars: Optional[int] = None) -> pd.DataFrame:
    """
    Fetch recent historical candlestick data using Dukascopy V1 (dual-side BID+ASK)
    for FX/Gold or yfinance for equities/crypto. Raises RuntimeError/ValueError on failure
    (zero synthetic fallback).
    """
    cfg = get_config()
    eff_lookback = int(lookback_bars if lookback_bars is not None else cfg.kronos.lookback_bars)
    sym_upper = str(ticker).upper().strip()

    dukas_err: Optional[Exception] = None
    if sym_upper in _DUKASCOPY_LIVE_TICKERS:
        end_utc = datetime.now(timezone.utc)
        lookback_days = max(35, int(math.ceil(eff_lookback / 12.0)) + 10)
        start_utc = end_utc - timedelta(days=lookback_days)
        chunk_days = max(45, lookback_days)

        for dual_side in (True, False):
            try:
                df = data_loader.fetch_dukascopy_v1_chunked(
                    symbol=sym_upper,
                    start_utc=start_utc,
                    end_utc=end_utc,
                    timeframe="1h",
                    dual_side=dual_side,
                    chunk_days=chunk_days,
                    sleep_sec=0.0,
                    max_attempts=1,
                )
                return _validate_live_ohlcv(df, sym_upper)
            except Exception as exc:
                dukas_err = exc
        print(f"[Pipeline] Dukascopy V1 live fetch notice for {sym_upper} ({dukas_err}). Falling back to yfinance.")

    yf_symbol = _YFINANCE_SYMBOL_MAP.get(sym_upper, sym_upper)

    period = "3mo" if eff_lookback > 250 else "1mo"
    try:
        yf_df = yf.download(yf_symbol, period=period, interval="1h", progress=False)
    except Exception as exc:
        raise RuntimeError(f"Could not retrieve candlestick data for {ticker}: {exc}") from exc

    if yf_df is None or yf_df.empty:
        raise RuntimeError(f"Could not retrieve candlestick data for {ticker} (empty yfinance response)")

    return _validate_live_ohlcv(yf_df, sym_upper)


def _fetch_yf_latest_price(symbol: str) -> Optional[float]:
    """Fetch latest finite positive close price for a ticker/ETF proxy via yfinance."""
    for interval in ("1h", "1d"):
        try:
            df = yf.download(symbol, period="5d", interval=interval, progress=False)
        except Exception:
            df = None
        if df is None or df.empty:
            continue
        work = df.copy()
        if isinstance(work.columns, pd.MultiIndex):
            work.columns = [str(c[0] or c[1]).lower().strip() for c in work.columns]
        else:
            work.columns = [str(c).lower().strip() for c in work.columns]
        if "close" not in work.columns:
            continue
        closes = pd.to_numeric(work["close"], errors="coerce").dropna()
        closes = closes[np.isfinite(closes) & (closes > 0.0)]
        if not closes.empty:
            return float(closes.iloc[-1])
    return None


def _fetch_alpaca_latest_price(alpaca_client: Any, symbol: str) -> Optional[float]:
    """Best-effort live quote/trade price from Alpaca client when connected."""
    if alpaca_client is None:
        return None
    for method_name in ("get_latest_trade", "get_latest_quote"):
        fn = getattr(alpaca_client, method_name, None)
        if callable(fn):
            try:
                res = fn(symbol)
                for attr in ("price", "ask_price", "bid_price", "close"):
                    val = getattr(res, attr, None)
                    if val is not None and math.isfinite(float(val)) and float(val) > 0.0:
                        return float(val)
            except Exception:
                pass
    return None


def _resolve_live_account_state(risk_manager: RiskAndOrderManager, default_equity: float) -> tuple[float, List[Dict[str, Any]], float]:
    """Query live equity, open positions, and drawdown from Alpaca when connected."""
    equity = float(default_equity)
    open_positions: List[Dict[str, Any]] = []
    drawdown_pct = 0.0

    client = getattr(risk_manager, "alpaca_client", None)
    if client is None:
        return equity, open_positions, drawdown_pct

    try:
        acct = client.get_account()
        acct_eq = getattr(acct, "equity", None)
        if acct_eq is not None and math.isfinite(float(acct_eq)) and float(acct_eq) > 0.0:
            equity = float(acct_eq)
        last_eq = getattr(acct, "last_equity", None)
        if last_eq is not None and math.isfinite(float(last_eq)) and float(last_eq) > equity:
            drawdown_pct = max(0.0, (float(last_eq) - equity) / float(last_eq))
    except Exception as exc:
        print(f"[05:00 Risk Manager] Live account equity lookup notice ({exc}); using configured equity.")

    try:
        positions = client.get_all_positions() or []
        for pos in positions:
            sym = str(getattr(pos, "symbol", "") or "").upper().strip()
            qty_raw = getattr(pos, "qty", 0.0)
            entry_raw = getattr(pos, "avg_entry_price", getattr(pos, "current_price", 0.0))
            side_raw = str(getattr(pos, "side", "long") or "long").lower().strip()
            if not sym:
                continue
            open_positions.append(
                {
                    "ticker": sym,
                    "symbol": sym,
                    "qty": abs(float(qty_raw)),
                    "entry_price": float(entry_raw),
                    "action": "BUY" if side_raw in ("long", "buy") else "SELL",
                }
            )
    except Exception as exc:
        print(f"[05:00 Risk Manager] Live positions lookup notice ({exc}).")

    return equity, open_positions, drawdown_pct


def _ctrader_failure_records(
    sized_trades: List[Any], status: str, reason: Optional[str]
) -> List[Dict[str, Any]]:
    """Per-blueprint cTrader non-dispatch records for the blotter.

    Used when cTrader staging never produced dispatch records
    (not configured, or stage_orders raised): without these rows
    the blotter silently shows Alpaca rows only and the cTrader
    non-dispatch is invisible. Same shape as a stage_orders record.
    """
    return [
        {
            "ticker": order.ticker,
            "side": str(order.action).upper(),
            "qty": order.quantity,
            "entry_price": order.entry_price,
            "stop_loss": order.stop_loss,
            "take_profit": order.take_profit_1,
            "status": status,
            "reason": reason,
            "broker_order_id": None,
        }
        for order in sized_trades
    ]


def _finite_metric(value: Any) -> Optional[float]:
    """Coerce a strength metric to a finite float, else None.

    None / NaN / inf / non-numeric (incl. bool) all read as missing,
    so a proposal with broken telemetry sorts last instead of
    crashing the sort or silently ranking first.
    """
    if value is None or isinstance(value, bool):
        return None
    try:
        out = float(value)
    except (TypeError, ValueError):
        return None
    return out if math.isfinite(out) else None


def sort_proposals_strongest_first(
    proposals: List[Any], fates: Dict[str, Dict[str, Any]]
) -> List[Any]:
    """Order committee proposals strongest-first for Risk Manager sizing.

    Abu's decision 2026-12-23: SNR descending, then NetE descending.
    Before this, proposals were sized in scout order (headline
    relevance + regime bonus) and size_trade's max-concurrent-
    positions cap rejected whoever arrived after the slots filled —
    runs #29-#31 discarded the strongest signals that way (run #29:
    US30, SNR 2.44 / NetE +4.69%, cut at the cap).

    SNR/NetE are read from the per-ticker fate recorded at forecast
    time (forecast.path_snr / forecast.net_expected_return_pct,
    verbatim) — not recomputed. Deterministic tie-breakers:
    consensus/confidence descending, then ticker ascending.
    Missing/None/NaN metrics sort last at their level, never first.
    Cap logic, sizing math, gates and fate reasons are untouched;
    only the order proposals reach size_trade changes. Live-only:
    the backtester evaluates and sizes one symbol at a time and
    never builds a multi-proposal list, so it does not share this
    ordering (live selection now differs from backtest selection;
    live != validated already).
    """

    def _key(prop: Any) -> tuple:
        ticker = str(getattr(prop, "ticker", "") or "").upper().strip()
        fate = fates.get(ticker) or {}
        snr = _finite_metric(fate.get("path_snr"))
        net = _finite_metric(fate.get("net_expected_return_pct"))
        conf = _finite_metric(getattr(prop, "confidence_score", None))
        if conf is None:
            conf = _finite_metric(fate.get("consensus_score"))
        return (
            snr is None,
            -(snr or 0.0),
            net is None,
            -(net or 0.0),
            conf is None,
            -(conf or 0.0),
            ticker,
        )

    return sorted(proposals, key=_key)


def _selection_order_note(
    proposals: List[Any], fates: Dict[str, Dict[str, Any]]
) -> str:
    """One-line audit of the sizing order for log + morning brief."""
    parts = []
    for prop in proposals:
        ticker = str(getattr(prop, "ticker", "") or "?").upper().strip()
        fate = fates.get(ticker) or {}
        snr = _finite_metric(fate.get("path_snr"))
        net = _finite_metric(fate.get("net_expected_return_pct"))
        snr_txt = f"SNR {snr:.2f}" if snr is not None else "SNR n/a"
        net_txt = f"NetE {net:+.2f}%" if net is not None else "NetE n/a"
        parts.append(f"{ticker} ({snr_txt}, {net_txt})")
    return "Selection order (strongest first, SNR then NetE): " + " > ".join(parts)


def run_overnight_pipeline(
    tickers: Optional[List[str]] = None,
    sample_count: Optional[int] = None,
    pred_len: Optional[int] = None,
    dry_run: bool = False,
    deterministic: Optional[bool] = None,
    seed: Optional[int] = 42,
) -> Dict[str, Any]:
    cfg = get_config()
    eff_sample_count = int(sample_count if sample_count is not None else cfg.kronos.sample_count)
    eff_pred_len = int(pred_len if pred_len is not None else cfg.kronos.pred_len)
    eff_lookback = int(cfg.kronos.lookback_bars)
    eff_deterministic = bool(deterministic) if deterministic is not None else False
    eff_seed = seed if seed is not None else getattr(cfg.kronos, "seed", None)

    now_utc = datetime.now(timezone.utc)
    print("\n" + "=" * 70, flush=True)
    print("STARTING OVERNIGHT QUANTITATIVE PIPELINE", flush=True)
    print(f"Timestamp: {now_utc.strftime('%Y-%m-%d %H:%M:%S UTC')} | Mode: {'DRY-RUN' if dry_run else 'LIVE/PAPER'}", flush=True)
    print("=" * 70, flush=True)

    watchlist = list(tickers) if tickers is not None else list(cfg.default_tickers)

    # 1. 01:00 UTC Scout: World Monitor
    scout = WorldMonitorScout()
    scout_params = inspect.signature(scout.run_scout).parameters
    if "tickers" in scout_params:
        macro_brief = scout.run_scout(tickers=watchlist)
    else:
        macro_brief = scout.run_scout(watchlist=watchlist)

    print("\n[01:00 Scout Results]", flush=True)
    print(f"Market Regime:        {macro_brief.market_regime}", flush=True)
    print(f"Geopolitical Risk:    {macro_brief.geopolitical_risk_score:.2f}", flush=True)
    print(f"Flagged Tickers:      {', '.join(macro_brief.flagged_tickers)}", flush=True)

    # Per-ticker fates, recorded at the stage that decides them and
    # threaded into the morning brief + persisted snapshot. A
    # zero-trade morning must state what actually stopped each
    # ticker (run #25: consensus passed, committee macro veto
    # fired, but the brief blamed the consensus filter).
    fates: Dict[str, Dict[str, Any]] = {}
    for _t in watchlist:
        if _t not in macro_brief.flagged_tickers:
            fates[_t] = {
                "ticker": _t,
                "outcome": "NOT_FLAGGED",
                "reason": "not flagged by scout",
            }

    def _filter_reason(forecast: Any) -> str:
        """Name the forecaster filter component(s) that failed."""
        parts = []
        if forecast.consensus_score < cfg.kronos.min_consensus_pct:
            parts.append(
                f"consensus {forecast.consensus_score*100:.0f}% "
                f"< {cfg.kronos.min_consensus_pct*100:.0f}%"
            )
        if forecast.path_snr < cfg.kronos.min_path_snr:
            parts.append(f"SNR {forecast.path_snr:.2f} < {cfg.kronos.min_path_snr:.2f}")
        if forecast.net_expected_return_pct < cfg.kronos.min_net_expected_return_pct:
            parts.append(
                f"NetE {forecast.net_expected_return_pct:+.2f}% "
                f"< {cfg.kronos.min_net_expected_return_pct:.2f}%"
            )
        return "; ".join(parts) or "forecaster filter"

    # 2. 02:00 UTC Forecaster: Kronos Base Multi-Path Sampling
    forecaster = KronosPathForecaster()
    all_forecasts = []
    surviving_candidates = []
    processed_tickers: List[str] = []

    print(
        f"\n[02:00 Forecaster: Running Kronos {eff_sample_count} Monte Carlo Paths per Ticker "
        f"(Horizon: {eff_pred_len} bars, Lookback: {eff_lookback})]",
        flush=True,
    )
    for ticker in macro_brief.flagged_tickers:
        try:
            df = fetch_recent_market_data(ticker, lookback_bars=eff_lookback)
            processed_tickers.append(ticker)
            print(
                f"  --> Sampling {eff_sample_count} paths for {ticker} "
                f"(Bars: {len(df)}, Last close: {df['close'].iloc[-1]:.4f})...",
                flush=True,
            )
            forecast = forecaster.run_100_paths(
                ticker=ticker,
                history_df=df,
                sample_count=eff_sample_count,
                pred_len=eff_pred_len,
                seed=eff_seed,
                use_cache=False,
            )

            bull_n = getattr(forecast, "bullish_count", getattr(forecast, "bullish_paths", 0))
            bear_n = getattr(forecast, "bearish_count", getattr(forecast, "bearish_paths", 0))
            status = (
                f"PASSED (Consensus >= {cfg.kronos.min_consensus_pct*100:.0f}%)"
                if forecast.passes_filter
                else "FILTERED (Chop/SNR/Cost)"
            )
            print(
                f"      {ticker}: {forecast.consensus_score*100:.1f}% {forecast.consensus_direction} "
                f"({bull_n} bull / {bear_n} bear, SNR={forecast.path_snr:.2f}, "
                f"NetE={forecast.net_expected_return_pct:+.2f}%) -> {status}",
                flush=True,
            )

            fate = {
                "ticker": ticker,
                "consensus_direction": forecast.consensus_direction,
                # Native floats: fates are JSON-persisted in the snapshot.
                "consensus_score": float(forecast.consensus_score),
                "path_snr": float(forecast.path_snr),
                "net_expected_return_pct": float(forecast.net_expected_return_pct),
            }
            if forecast.passes_filter:
                surviving_candidates.append((ticker, forecast))
                fate["outcome"] = "PASSED_FILTER"
            else:
                fate["outcome"] = "FILTERED"
                fate["reason"] = _filter_reason(forecast)
            fates[ticker] = fate
            all_forecasts.append(
                {
                    "ticker": ticker,
                    "consensus_direction": forecast.consensus_direction,
                    "consensus_score": forecast.consensus_score,
                    "passes_filter": forecast.passes_filter,
                    "expected_return_pct": forecast.expected_return_pct,
                    "p10_price": forecast.p10_price,
                    "p50_price": forecast.p50_price,
                    "p90_price": forecast.p90_price,
                    "last_close": forecast.last_close,
                }
            )
        except Exception as exc:
            print(f"      [!] Failed to forecast {ticker}: {exc}", flush=True)
            fates[ticker] = {
                "ticker": ticker,
                "outcome": "FORECAST_FAILED",
                "reason": str(exc),
            }

    # 3. 03:00 UTC Committee: TradingAgents Debate + Quantitative/Macro HOLD Vetoes
    committee = TradingCommittee()
    trade_proposals = []

    print(f"\n[03:00 Committee: Debating {len(surviving_candidates)} Surviving Candidates]", flush=True)
    for ticker, forecast in surviving_candidates:
        proposal = committee.evaluate_candidate(
            ticker,
            macro_brief,
            forecast,
            force_deterministic=eff_deterministic,
        )
        decision = str(getattr(proposal, "decision", "HOLD") or "HOLD").upper().strip()
        if decision not in ("BUY", "SELL"):
            veto_msg = getattr(proposal, "veto_reason", "") or "Committee recommended HOLD"
            print(f"  --> VETOED {ticker} -> HOLD ({veto_msg})", flush=True)
            fate = fates.setdefault(ticker, {"ticker": ticker})
            fate["outcome"] = "VETOED"
            fate["reason"] = veto_msg
            continue
        trade_proposals.append(proposal)

    # 4. 05:00 UTC Risk Manager: Equity Sizing, Portfolio & Correlation Guards
    risk_manager = RiskAndOrderManager(use_alpaca_client=not dry_run)
    if dry_run or getattr(risk_manager, "alpaca_client", None) is None:
        equity = float(cfg.risk.portfolio_equity)
        open_positions: List[Dict[str, Any]] = []
        current_drawdown_pct = 0.0
    else:
        equity, open_positions, current_drawdown_pct = _resolve_live_account_state(
            risk_manager, cfg.risk.portfolio_equity
        )

    # Strongest-first (SNR, then NetE) so the max-concurrent-
    # positions cap keeps the strongest signals instead of whoever
    # the scout happened to list first (runs #29-#31 defect).
    trade_proposals = sort_proposals_strongest_first(trade_proposals, fates)
    selection_note: Optional[str] = None
    if len(trade_proposals) > 1:
        selection_note = _selection_order_note(trade_proposals, fates)

    sized_trades = []
    print(
        f"\n[05:00 Risk Manager: Sizing {len(trade_proposals)} Proposals "
        f"(Equity=${equity:,.2f}, Open={len(open_positions)}, DD={current_drawdown_pct*100:.2f}%)]",
        flush=True,
    )
    if selection_note:
        print(f"  {selection_note}", flush=True)
    for prop in trade_proposals:
        discard: Dict[str, Any] = {}
        order = risk_manager.size_trade(
            prop,
            equity=equity,
            open_positions=open_positions,
            current_drawdown_pct=current_drawdown_pct,
            discard=discard,
        )
        fate = fates.setdefault(prop.ticker, {"ticker": prop.ticker})
        if not order:
            fate["outcome"] = "DISCARDED"
            fate["reason"] = discard.get("reason") or "discarded by Risk Manager"
        if order:
            fate["outcome"] = "SIZED"
            fate.pop("reason", None)
            fate["side"] = order.action
            fate["entry_price"] = order.entry_price
            fate["stop_loss"] = order.stop_loss
            fate["take_profit_1"] = order.take_profit_1
            sized_trades.append(order)
            open_positions.append(
                {
                    "ticker": order.ticker,
                    "symbol": order.broker_symbol or order.ticker,
                    "action": order.action,
                    "qty": order.quantity,
                    "entry_price": order.entry_price,
                    "stop_loss": order.stop_loss,
                    "dollar_risk": order.dollar_risk,
                    "notional": order.notional_value or (order.quantity * order.entry_price),
                }
            )
            print(
                f"  --> Approved {order.ticker} {order.action}: Entry={order.entry_price}, "
                f"Stop={order.stop_loss}, Qty={order.quantity}, Risk=${order.dollar_risk:,.2f}, "
                f"R:R=1:{order.reward_to_risk}",
                flush=True,
            )

    # 4b. Expiry sweep: cancel the desk's own unfilled entries from
    # previous days (GTC entries no longer self-expire). Only matd--
    # tagged, never-filled bracket parents are eligible — manual orders
    # and filled positions are untouchable by construction.
    sweep_notes: List[str] = []
    try:
        for c in risk_manager.cancel_stale_entries():
            sweep_notes.append(
                f"Expired stale entry: {c['symbol']} bracket staged "
                f"{str(c['submitted_at'])[:10]} never filled — {c['result']}."
            )
    except Exception as exc:
        print(f"[Expiry Sweep] skipped: {exc}", flush=True)

    # Same sweep for the cTrader demo (Open API): only desk-tagged,
    # never-filled entries from previous days. No-op when the Open
    # API app is not configured/authorized.
    try:
        from modules.execution.ctrader_execution import CTraderExecutionDesk

        for c in CTraderExecutionDesk().cancel_stale_entries(dry_run=dry_run):
            sweep_notes.append(
                f"cTrader: expired stale entry (order {c['order_id']}) staged "
                f"{str(c['submitted_at'])[:10]} never filled — {c['result']}."
            )
    except Exception as exc:
        print(f"[cTrader Expiry Sweep] skipped: {exc}", flush=True)

    # 5. 07:30 UTC Morning Brief Delivery
    ordered_fates = [fates[t] for t in watchlist if t in fates]
    ordered_fates += [f for t, f in fates.items() if t not in watchlist]
    print("\n[07:30 Morning Brief]", flush=True)
    brief_notes = list(sweep_notes)
    if selection_note:
        brief_notes.append(selection_note)
    brief_text = risk_manager.generate_morning_brief(
        macro_brief, sized_trades, notes=brief_notes, fates=ordered_fates
    )
    print(brief_text, flush=True)

    # 6. 09:25 EST/EDT Order Staging (always update staged_bracket_orders.json, even when [])
    proxy_prices: Dict[str, float] = {}
    current_prices: Dict[str, float] = {}
    is_live_broker = (not dry_run) and (getattr(risk_manager, "alpaca_client", None) is not None)

    for order in sized_trades:
        t_up = str(order.ticker).upper().strip()
        b_sym = str(order.broker_symbol or cfg.alpaca.broker_symbol_map.get(t_up, t_up)).upper().strip()

        if b_sym != t_up and "/" not in b_sym and t_up != "BTCUSD" and b_sym not in proxy_prices:
            px: Optional[float] = None
            if is_live_broker:
                px = _fetch_alpaca_latest_price(risk_manager.alpaca_client, b_sym)
            if px is None:
                px = _fetch_yf_latest_price(b_sym)
            if px is not None:
                proxy_prices[b_sym] = px
                proxy_prices[t_up] = px

        # CRITICAL (T3-03): Only supply current_prices from live broker quotes when NOT dry_run.
        if is_live_broker and "/" not in b_sym and t_up not in current_prices:
            live_px = _fetch_alpaca_latest_price(risk_manager.alpaca_client, b_sym)
            if live_px is not None:
                if b_sym == t_up:
                    current_prices[t_up] = live_px

    print("\n[09:25 Order Staging]", flush=True)
    staged = risk_manager.stage_bracket_orders(
        sized_trades,
        dry_run=dry_run,
        current_prices=current_prices or None,
        proxy_prices=proxy_prices or None,
    )
    print(
        f"Alpaca bracket staging: {risk_manager.staging_summary(staged, dry_run=dry_run)} "
        f"({'dry-run' if dry_run else 'live/paper'}).",
        flush=True,
    )

    # Mirror the same blueprints onto the cTrader demo via the
    # Open API (real spot instruments instead of ETF proxies).
    # When the Open API app is not configured/authorized the desk is
    # off — and says so, with the reason, instead of skipping in
    # silence (a silent skip hid a dead cTrader path for days).
    c_results: List[Dict[str, Any]] = []
    try:
        from modules.execution.ctrader_execution import CTraderExecutionDesk

        cdesk = CTraderExecutionDesk()
        c_ok, c_why = cdesk.configuration_status()
        if c_ok:
            print(f"[cTrader Staging] configured: {c_why}", flush=True)
            c_results = cdesk.stage_orders(sized_trades, dry_run=dry_run)
            submitted = sum(1 for r in c_results if r["status"] == "SUBMITTED")
            print(f"[cTrader Staging] {submitted}/{len(c_results)} blueprints submitted to the cTrader demo.", flush=True)
        else:
            print(f"[cTrader Staging] NOT CONFIGURED: {c_why}", flush=True)
            # Record the non-dispatch per blueprint so the blotter
            # shows why cTrader has nothing, instead of silence.
            c_results = _ctrader_failure_records(sized_trades, "NOT_CONFIGURED", c_why)
    except Exception as exc:
        print(f"[cTrader Staging] skipped: {exc}", flush=True)
        # Same honesty rule on the exception path: record the
        # failure per blueprint (exception type only — messages can
        # carry endpoints/credentials) instead of leaving the
        # blotter with Alpaca rows only.
        c_results = _ctrader_failure_records(sized_trades, "ERROR", type(exc).__name__)

    try:
        from web.ledger import normalize_staging_records, record_pipeline_snapshot

        record_pipeline_snapshot(
            market_regime=str(macro_brief.market_regime),
            geopolitical_risk_score=float(macro_brief.geopolitical_risk_score),
            headlines=list(macro_brief.headline_summary or []),
            brief_text=brief_text,
            forecasts=all_forecasts,
            orders=staged,
            horizon_hours=eff_pred_len,
            fates=ordered_fates,
            staging_records=normalize_staging_records(
                alpaca_records=staged,
                ctrader_records=c_results,
            ),
        )
    except Exception as exc:
        print(f"[Dashboard] Snapshot persistence skipped: {exc}", flush=True)

    print("\n" + "=" * 70, flush=True)
    print("OVERNIGHT PIPELINE COMPLETE", flush=True)
    print("=" * 70, flush=True)

    return {
        "macro_brief": macro_brief,
        "processed_tickers": processed_tickers,
        "sized_trades": sized_trades,
        "staged_orders": staged,
        "ctrader_staged_orders": c_results,
        "fates": ordered_fates,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Run Overnight Quantitative Trading Pipeline")
    parser.add_argument("--tickers", nargs="+", default=None, help="List of candidate tickers (e.g. EURUSD GBPUSD XAUUSD SPY)")
    parser.add_argument("--sample-count", type=int, default=None, help="Number of Kronos paths to sample per ticker (default: cfg.kronos.sample_count)")
    parser.add_argument("--pred-len", type=int, default=None, help="Prediction horizon bars (default: cfg.kronos.pred_len)")
    parser.add_argument("--dry-run", action="store_true", help="Simulate order staging without submitting live/paper Alpaca orders")
    parser.add_argument("--deterministic", action="store_true", help="Force deterministic committee evaluation")
    parser.add_argument("--seed", type=int, default=42, help="Sampling seed (default: 42)")
    args = parser.parse_args()

    run_overnight_pipeline(
        tickers=args.tickers,
        sample_count=args.sample_count,
        pred_len=args.pred_len,
        dry_run=args.dry_run,
        deterministic=True if args.deterministic else None,
        seed=args.seed,
    )
