"""
Alpaca Paper Trading snapshot service for the web dashboard.

Read-only. Pulls everything a trader needs from the paper account —
account equity/cash/buying power, open positions, recent orders and
fills, the 1-month daily equity history, and the market clock — and
returns it as plain JSON-able dicts for /api/alpaca.

Design rules:
- Credentials come only from the typed config (ALPACA_API_KEY /
  ALPACA_SECRET_KEY / ALPACA_PAPER env vars). Nothing is logged and no
  secret ever leaves this module.
- If keys are not configured, the snapshot reports
  {"available": False, "reason": "not_configured"} instead of raising,
  so the dashboard can show an honest "not connected" state.
- Broker errors are classified (auth_failed / unreachable / error)
  without echoing raw exception text that might contain request data.
- Results are cached for CACHE_TTL_SECONDS because the dashboard
  auto-refreshes; Alpaca rate limits are not generous.
"""

from __future__ import annotations

import time
from datetime import datetime, timezone
from typing import Any, Callable, Dict, List, Optional

from config.settings import get_config

CACHE_TTL_SECONDS = 20.0

_cache: Dict[str, Any] = {"at": 0.0, "data": None}


def _f(v: Any) -> Optional[float]:
    """Best-effort float conversion for Alpaca's string-typed money fields."""
    if v is None:
        return None
    try:
        return float(v)
    except (TypeError, ValueError):
        return None


def _iso(v: Any) -> Optional[str]:
    if v is None:
        return None
    if isinstance(v, datetime):
        return v.isoformat()
    return str(v)


def _enum_str(v: Any) -> Optional[str]:
    if v is None:
        return None
    return str(getattr(v, "value", v)).upper()


def _build_client():
    """Create a TradingClient from config, or None when unconfigured."""
    cfg = get_config()
    if not cfg.alpaca.api_key or not cfg.alpaca.secret_key:
        return None
    from alpaca.trading.client import TradingClient

    return TradingClient(
        api_key=cfg.alpaca.api_key,
        secret_key=cfg.alpaca.secret_key,
        paper=cfg.alpaca.paper,
    )


def _classify_error(exc: Exception) -> str:
    msg = str(exc).lower()
    if any(s in msg for s in ("401", "403", "unauthorized", "forbidden", "invalid api key", "authentication")):
        return "auth_failed"
    if any(s in msg for s in ("connection", "timeout", "timed out", "name resolution", "network", "503", "502")):
        return "unreachable"
    return "error"


def fetch_snapshot(client: Any = None, client_factory: Optional[Callable[[], Any]] = None) -> Dict[str, Any]:
    """
    Fetch a full paper-account snapshot.

    `client` / `client_factory` exist for tests; production passes neither
    and the client is built from config.
    """
    cfg = get_config()
    paper = bool(cfg.alpaca.paper)
    base: Dict[str, Any] = {
        "available": False,
        "reason": None,
        "paper": paper,
        "fetched_at": datetime.now(timezone.utc).isoformat(),
        "account": None,
        "positions": [],
        "orders": [],
        "activities": [],
        "history": None,
        "clock": None,
    }

    if client is None:
        factory = client_factory or _build_client
        try:
            client = factory()
        except Exception as exc:  # client construction itself failed
            base["reason"] = _classify_error(exc)
            return base
    if client is None:
        base["reason"] = "not_configured"
        return base

    try:
        acct = client.get_account()
    except Exception as exc:
        base["reason"] = _classify_error(exc)
        return base

    equity = _f(acct.equity)
    last_equity = _f(acct.last_equity)
    day_pnl = (equity - last_equity) if (equity is not None and last_equity is not None) else None
    day_pnl_pct = (day_pnl / last_equity * 100.0) if (day_pnl is not None and last_equity) else None

    acct_number = str(getattr(acct, "account_number", "") or "")
    base["account"] = {
        "status": _enum_str(getattr(acct, "status", None)),
        "account_number_masked": ("••••" + acct_number[-4:]) if len(acct_number) >= 4 else "••••",
        "currency": getattr(acct, "currency", "USD"),
        "equity": equity,
        "last_equity": last_equity,
        "day_pnl": day_pnl,
        "day_pnl_pct": day_pnl_pct,
        "cash": _f(acct.cash),
        "portfolio_value": _f(getattr(acct, "portfolio_value", None)),
        "buying_power": _f(acct.buying_power),
        "regt_buying_power": _f(getattr(acct, "regt_buying_power", None)),
        "daytrading_buying_power": _f(getattr(acct, "daytrading_buying_power", None)),
        "non_marginable_buying_power": _f(getattr(acct, "non_marginable_buying_power", None)),
        "options_buying_power": _f(getattr(acct, "options_buying_power", None)),
        "long_market_value": _f(getattr(acct, "long_market_value", None)),
        "short_market_value": _f(getattr(acct, "short_market_value", None)),
        "position_market_value": _f(getattr(acct, "position_market_value", None)),
        "initial_margin": _f(getattr(acct, "initial_margin", None)),
        "maintenance_margin": _f(getattr(acct, "maintenance_margin", None)),
        "multiplier": getattr(acct, "multiplier", None),
        "pattern_day_trader": bool(getattr(acct, "pattern_day_trader", False)),
        "daytrade_count": getattr(acct, "daytrade_count", None),
        "trading_blocked": bool(getattr(acct, "trading_blocked", False)),
        "transfers_blocked": bool(getattr(acct, "transfers_blocked", False)),
        "account_blocked": bool(getattr(acct, "account_blocked", False)),
        "shorting_enabled": bool(getattr(acct, "shorting_enabled", False)),
        "accrued_fees": _f(getattr(acct, "accrued_fees", None)),
        "pending_transfer_out": _f(getattr(acct, "pending_transfer_out", None)),
        "pending_transfer_in": _f(getattr(acct, "pending_transfer_in", None)),
    }

    # --- positions (optional section: a failure here must not blank the page) ---
    try:
        positions = []
        for p in client.get_all_positions():
            positions.append(
                {
                    "symbol": p.symbol,
                    "asset_class": getattr(p, "asset_class", None),
                    "exchange": getattr(p, "exchange", None),
                    "side": _enum_str(getattr(p, "side", None)),
                    "qty": _f(p.qty),
                    "qty_available": _f(getattr(p, "qty_available", None)),
                    "avg_entry_price": _f(p.avg_entry_price),
                    "current_price": _f(getattr(p, "current_price", None)),
                    "lastday_price": _f(getattr(p, "lastday_price", None)),
                    "change_today_pct": (_f(getattr(p, "change_today", None)) or 0.0) * 100.0
                    if getattr(p, "change_today", None) is not None
                    else None,
                    "market_value": _f(p.market_value),
                    "cost_basis": _f(p.cost_basis),
                    "unrealized_pl": _f(p.unrealized_pl),
                    "unrealized_pl_pct": (_f(getattr(p, "unrealized_plpc", None)) or 0.0) * 100.0
                    if getattr(p, "unrealized_plpc", None) is not None
                    else None,
                    "unrealized_intraday_pl": _f(getattr(p, "unrealized_intraday_pl", None)),
                    "unrealized_intraday_pl_pct": (_f(getattr(p, "unrealized_intraday_plpc", None)) or 0.0) * 100.0
                    if getattr(p, "unrealized_intraday_plpc", None) is not None
                    else None,
                }
            )
        base["positions"] = positions
    except Exception:
        base["positions"] = []

    # --- orders ---
    try:
        from alpaca.trading.enums import QueryOrderStatus
        from alpaca.trading.requests import GetOrdersRequest

        orders = []
        for o in client.get_orders(GetOrdersRequest(status=QueryOrderStatus.ALL, limit=50, nested=True)):
            orders.append(
                {
                    "id": str(getattr(o, "id", "")),
                    "symbol": o.symbol,
                    "asset_class": getattr(o, "asset_class", None),
                    "side": _enum_str(getattr(o, "side", None)),
                    "type": _enum_str(getattr(o, "type", None)),
                    "order_class": _enum_str(getattr(o, "order_class", None)),
                    "time_in_force": _enum_str(getattr(o, "time_in_force", None)),
                    "qty": _f(getattr(o, "qty", None)),
                    "filled_qty": _f(getattr(o, "filled_qty", None)),
                    "filled_avg_price": _f(getattr(o, "filled_avg_price", None)),
                    "limit_price": _f(getattr(o, "limit_price", None)),
                    "stop_price": _f(getattr(o, "stop_price", None)),
                    "trail_price": _f(getattr(o, "trail_price", None)),
                    "trail_percent": _f(getattr(o, "trail_percent", None)),
                    "status": _enum_str(getattr(o, "status", None)),
                    "extended_hours": bool(getattr(o, "extended_hours", False)),
                    "submitted_at": _iso(getattr(o, "submitted_at", None)),
                    "filled_at": _iso(getattr(o, "filled_at", None)),
                    "canceled_at": _iso(getattr(o, "canceled_at", None)),
                    "expired_at": _iso(getattr(o, "expired_at", None)),
                    "legs": len(getattr(o, "legs", None) or []),
                }
            )
        base["orders"] = orders
    except Exception:
        base["orders"] = []

    # --- recent fills, derived from filled orders ---
    # NOTE: alpaca-py's TradingClient exposes no account-activities call,
    # so fills are derived from the orders fetched above (filled /
    # partially filled, newest first) rather than a second API surface.
    filled = [
        o
        for o in base["orders"]
        if o["status"] in ("FILLED", "PARTIALLY_FILLED") and (o["filled_qty"] or 0) > 0
    ]
    filled.sort(key=lambda o: o["filled_at"] or o["submitted_at"] or "", reverse=True)
    base["activities"] = [
        {
            "id": o["id"],
            "symbol": o["symbol"],
            "side": o["side"],
            "qty": o["filled_qty"],
            "price": o["filled_avg_price"],
            "type": o["status"],
            "transaction_time": o["filled_at"] or o["submitted_at"],
        }
        for o in filled[:25]
    ]

    # --- portfolio history: 1 month, daily ---
    try:
        from alpaca.trading.requests import GetPortfolioHistoryRequest

        hist = client.get_portfolio_history(
            GetPortfolioHistoryRequest(period="1M", timeframe="1D", extended_hours=False)
        )
        timestamps: List[Any] = list(getattr(hist, "timestamp", None) or [])
        equities: List[Any] = list(getattr(hist, "equity", None) or [])
        points = []
        for ts, eq in zip(timestamps, equities):
            if eq is None:
                continue
            t = datetime.fromtimestamp(int(ts), tz=timezone.utc) if isinstance(ts, (int, float)) else ts
            points.append({"t": _iso(t), "equity": _f(eq)})
        pls = list(getattr(hist, "profit_loss", None) or [])
        plps = list(getattr(hist, "profit_loss_pct", None) or [])
        base["history"] = {
            "period": "1M",
            "timeframe": "1D",
            "base_value": _f(getattr(hist, "base_value", None)),
            "profit_loss": _f(pls[-1]) if pls else None,
            "profit_loss_pct": (_f(plps[-1]) or 0.0) * 100.0 if plps and _f(plps[-1]) is not None else None,
            "points": points,
        }
    except Exception:
        base["history"] = None

    # --- market clock ---
    try:
        clock = client.get_clock()
        base["clock"] = {
            "timestamp": _iso(getattr(clock, "timestamp", None)),
            "is_open": bool(getattr(clock, "is_open", False)),
            "next_open": _iso(getattr(clock, "next_open", None)),
            "next_close": _iso(getattr(clock, "next_close", None)),
        }
    except Exception:
        base["clock"] = None

    base["available"] = True
    return base


def get_snapshot(force: bool = False) -> Dict[str, Any]:
    """Cached snapshot used by the web route."""
    now = time.monotonic()
    if not force and _cache["data"] is not None and (now - _cache["at"]) < CACHE_TTL_SECONDS:
        return _cache["data"]
    data = fetch_snapshot()
    _cache["data"] = data
    _cache["at"] = now
    return data
