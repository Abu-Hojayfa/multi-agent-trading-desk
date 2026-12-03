"""
Alpaca Paper Trading snapshot service for the web dashboard.

Read-only. Pulls everything a trader needs from the paper account —
account equity/cash/buying power, open positions (with the risk each
one carries at its bracket stop), recent orders with their bracket
legs unpacked (stop-loss / take-profit prices and the dollar risk of
every order), the 1-month daily equity history, and the market clock —
and returns it as plain JSON-able dicts for /api/alpaca.

Design rules:
- Credentials come only from the typed config (ALPACA_API_KEY /
  ALPACA_SECRET_KEY / ALPACA_PAPER env vars). Nothing is logged and no
  secret ever leaves this module.
- If keys are not configured, the snapshot reports
  {"available": False, "reason": "not_configured"} instead of raising,
  so the dashboard can show an honest "not connected" state.
- Broker errors are classified (auth_failed / unreachable / error)
  without echoing raw exception text that might contain request data.
- Fills are derived from filled orders: alpaca-py's TradingClient
  exposes no account-activities call.
- Caching is split for near-real-time display on a small hosting plan:
  the core snapshot (account/positions/orders/clock) is cached for
  CORE_TTL_SECONDS, the heavier portfolio-history call for
  HISTORY_TTL_SECONDS. Nothing polls Alpaca server-side; refreshes are
  driven by open dashboard pages only.
"""

from __future__ import annotations

import time
from datetime import datetime, timezone
from typing import Any, Callable, Dict, List, Optional

from config.settings import get_config

CORE_TTL_SECONDS = 8.0
HISTORY_TTL_SECONDS = 60.0

_core_cache: Dict[str, Any] = {"at": 0.0, "data": None}
_hist_cache: Dict[str, Any] = {"at": 0.0, "data": None}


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


def _resolve_client(client: Any, client_factory: Optional[Callable[[], Any]]):
    """Return (client, error_reason). Exactly one of the two is set."""
    if client is not None:
        return client, None
    factory = client_factory or _build_client
    try:
        built = factory()
    except Exception as exc:
        return None, _classify_error(exc)
    if built is None:
        return None, "not_configured"
    return built, None


def _classify_error(exc: Exception) -> str:
    msg = str(exc).lower()
    if any(s in msg for s in ("401", "403", "unauthorized", "forbidden", "invalid api key", "authentication")):
        return "auth_failed"
    if any(s in msg for s in ("connection", "timeout", "timed out", "name resolution", "network", "503", "502")):
        return "unreachable"
    return "error"


def _parse_leg(leg: Any) -> Dict[str, Any]:
    return {
        "symbol": getattr(leg, "symbol", None),
        "side": _enum_str(getattr(leg, "side", None)),
        "type": _enum_str(getattr(leg, "type", None)),
        "qty": _f(getattr(leg, "qty", None)),
        "filled_qty": _f(getattr(leg, "filled_qty", None)),
        "filled_avg_price": _f(getattr(leg, "filled_avg_price", None)),
        "limit_price": _f(getattr(leg, "limit_price", None)),
        "stop_price": _f(getattr(leg, "stop_price", None)),
        "status": _enum_str(getattr(leg, "status", None)),
    }


def _bracket_prices(legs: List[Dict[str, Any]]):
    """(stop_loss_price, take_profit_price) from an order's legs."""
    stop = next((l["stop_price"] for l in legs if l.get("stop_price") is not None), None)
    tp = next(
        (l["limit_price"] for l in legs if l.get("stop_price") is None and l.get("limit_price") is not None),
        None,
    )
    return stop, tp


def _order_risk(order: Dict[str, Any], stop: Optional[float], equity: Optional[float]):
    """Dollar risk of an order if its bracket stop is hit."""
    if stop is None:
        return None, None
    entry = order.get("filled_avg_price") or order.get("limit_price")
    qty = order.get("filled_qty") or order.get("qty")
    if entry is None or not qty:
        return None, None
    risk = abs(entry - stop) * qty
    pct = (risk / equity * 100.0) if equity else None
    return risk, pct


def _leg_exit_reason(leg: Dict[str, Any]) -> str:
    """Why a filled bracket leg closed its trade."""
    if leg.get("stop_price") is not None or str(leg.get("type") or "").upper() in (
        "STOP",
        "STOP_LIMIT",
        "TRAILING_STOP",
    ):
        return "Stop"
    return "Take profit"


def _extract_fills(orders: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """Every fill in the serialized orders, oldest first.

    A fill is a filled parent order or a filled bracket leg (legs carry
    their own filled_qty / filled_avg_price). Legs have no timestamp of
    their own in the serializer, so a leg inherits its parent's fill
    time and sorts after the parent itself. Unfilled orders and dead
    legs (EXPIRED / CANCELED with zero filled qty) contribute nothing.
    """
    fills: List[Dict[str, Any]] = []
    for order in orders or []:
        filled_qty = order.get("filled_qty") or 0
        filled_price = order.get("filled_avg_price")
        when = order.get("filled_at") or order.get("submitted_at")
        if filled_qty > 0 and filled_price is not None:
            fills.append(
                {
                    "symbol": order.get("symbol"),
                    "side": order.get("side"),
                    "qty": float(filled_qty),
                    "price": float(filled_price),
                    "time": when,
                    "is_leg": False,
                    "exit_reason": None,
                }
            )
        for leg in order.get("legs") or []:
            leg_qty = leg.get("filled_qty") or 0
            leg_price = leg.get("filled_avg_price")
            if leg_qty > 0 and leg_price is not None:
                fills.append(
                    {
                        "symbol": leg.get("symbol") or order.get("symbol"),
                        "side": leg.get("side"),
                        "qty": float(leg_qty),
                        "price": float(leg_price),
                        "time": when,
                        "is_leg": True,
                        "exit_reason": _leg_exit_reason(leg),
                    }
                )
    fills.sort(key=lambda f: (f["time"] or "", 1 if f["is_leg"] else 0))
    return fills


def build_trade_history(
    orders: List[Dict[str, Any]], positions: List[Dict[str, Any]]
) -> Dict[str, Any]:
    """Group fills into clean round-trip trades via FIFO lot matching.

    Per symbol, a fill that opens or adds in its own direction starts a
    lot; an opposite-direction fill closes lots oldest-first (partial
    closes split lots). All lots closed by the same exit fill merge
    into one trade with a quantity-weighted entry price — one row per
    round trip, the way a trader reads a blotter. Remaining lots merge
    per symbol/side into open trades whose unrealized P&L is marked to
    the live position's current price (null when no live position
    agrees — never an invented price).
    """
    lots: Dict[str, List[Dict[str, Any]]] = {}
    closed: List[Dict[str, Any]] = []

    for fill in _extract_fills(orders):
        symbol, side = fill["symbol"], fill["side"]
        if not symbol or side not in ("BUY", "SELL") or fill["qty"] <= 0:
            continue
        queue = lots.setdefault(symbol, [])
        remaining = fill["qty"]
        closing_side = "SHORT" if side == "BUY" else "LONG"
        closed_lots: List[Any] = []
        while remaining > 1e-9 and queue and queue[0]["side"] == closing_side:
            lot = queue[0]
            take = min(lot["qty"], remaining)
            lot["qty"] -= take
            remaining -= take
            closed_lots.append((lot, take))
            if lot["qty"] <= 1e-9:
                queue.pop(0)
        if closed_lots:
            total_closed = sum(take for _, take in closed_lots)
            weighted_entry = (
                sum(lot["entry_price"] * take for lot, take in closed_lots) / total_closed
            )
            if closing_side == "LONG":
                realized = sum(
                    (fill["price"] - lot["entry_price"]) * take for lot, take in closed_lots
                )
            else:
                realized = sum(
                    (lot["entry_price"] - fill["price"]) * take for lot, take in closed_lots
                )
            closed.append(
                {
                    "symbol": symbol,
                    "side": closing_side,
                    "qty": round(total_closed, 6),
                    "entry_price": round(weighted_entry, 6),
                    "entry_time": min(
                        (lot["entry_time"] for lot, _ in closed_lots if lot["entry_time"]),
                        default=None,
                    ),
                    "exit_price": fill["price"],
                    "exit_time": fill["time"],
                    "status": "closed",
                    "realized_pl": round(realized, 2),
                    "unrealized_pl": None,
                    "exit_reason": fill["exit_reason"] or "Manual",
                }
            )
        if remaining > 1e-9:
            queue.append(
                {
                    "side": "LONG" if side == "BUY" else "SHORT",
                    "qty": remaining,
                    "entry_price": fill["price"],
                    "entry_time": fill["time"],
                }
            )

    pos_by_symbol = {p.get("symbol"): p for p in (positions or [])}
    open_groups: Dict[Any, Dict[str, Any]] = {}
    for symbol, queue in lots.items():
        for lot in queue:
            if lot["qty"] <= 1e-9:
                continue
            group = open_groups.setdefault(
                (symbol, lot["side"]),
                {"symbol": symbol, "side": lot["side"], "qty": 0.0, "_wsum": 0.0, "entry_time": None},
            )
            group["qty"] += lot["qty"]
            group["_wsum"] += lot["entry_price"] * lot["qty"]
            if lot["entry_time"] and (
                group["entry_time"] is None or lot["entry_time"] < group["entry_time"]
            ):
                group["entry_time"] = lot["entry_time"]

    open_trades: List[Dict[str, Any]] = []
    for group in open_groups.values():
        entry_price = group["_wsum"] / group["qty"]
        unrealized = None
        pos = pos_by_symbol.get(group["symbol"])
        if pos is not None and pos.get("current_price") is not None:
            pos_qty = pos.get("qty") or 0
            pos_side = "LONG" if pos_qty > 0 else ("SHORT" if pos_qty < 0 else None)
            if pos_side == group["side"]:
                current = float(pos["current_price"])
                if group["side"] == "LONG":
                    unrealized = round((current - entry_price) * group["qty"], 2)
                else:
                    unrealized = round((entry_price - current) * group["qty"], 2)
        open_trades.append(
            {
                "symbol": group["symbol"],
                "side": group["side"],
                "qty": round(group["qty"], 6),
                "entry_price": round(entry_price, 6),
                "entry_time": group["entry_time"],
                "exit_price": None,
                "exit_time": None,
                "status": "open",
                "realized_pl": None,
                "unrealized_pl": unrealized,
                "exit_reason": "—",
            }
        )

    trades = closed + open_trades
    trades.sort(key=lambda t: (t["exit_time"] or t["entry_time"] or ""), reverse=True)
    unrealized_values = [t["unrealized_pl"] for t in open_trades if t["unrealized_pl"] is not None]
    return {
        "trades": trades,
        "total_realized_pl": round(sum(t["realized_pl"] for t in closed), 2),
        "total_unrealized_pl": (
            round(sum(unrealized_values), 2)
            if unrealized_values
            else (None if open_trades else 0.0)
        ),
        "closed_count": len(closed),
        "win_count": sum(1 for t in closed if t["realized_pl"] > 0),
    }


_EMPTY_TRADE_HISTORY: Dict[str, Any] = {
    "trades": [],
    "total_realized_pl": 0.0,
    "total_unrealized_pl": None,
    "closed_count": 0,
    "win_count": 0,
}


def _fetch_core(client: Any) -> Dict[str, Any]:
    """Account + positions + orders + fills + clock (the fast-moving parts)."""
    cfg = get_config()
    base: Dict[str, Any] = {
        "available": False,
        "reason": None,
        "paper": bool(cfg.alpaca.paper),
        "fetched_at": datetime.now(timezone.utc).isoformat(),
        "account": None,
        "positions": [],
        "orders": [],
        "activities": [],
        "trades": dict(_EMPTY_TRADE_HISTORY),
        "clock": None,
    }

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
        "open_risk_dollars": None,
        "open_risk_pct": None,
    }

    # --- orders first: position risk is matched from filled bracket parents ---
    orders: List[Dict[str, Any]] = []
    try:
        from alpaca.trading.enums import QueryOrderStatus
        from alpaca.trading.requests import GetOrdersRequest

        for o in client.get_orders(GetOrdersRequest(status=QueryOrderStatus.ALL, limit=50, nested=True)):
            legs = [_parse_leg(l) for l in (getattr(o, "legs", None) or [])]
            stop_price, tp_price = _bracket_prices(legs)
            order = {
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
                "legs": legs,
                "stop_loss_price": stop_price,
                "take_profit_price": tp_price,
                "risk_dollars": None,
                "risk_pct": None,
            }
            order["risk_dollars"], order["risk_pct"] = _order_risk(order, stop_price, equity)
            orders.append(order)
    except Exception:
        orders = []
    base["orders"] = orders

    # --- positions, with open risk matched from their bracket parents ---
    try:
        positions = []
        for p in client.get_all_positions():
            pos = {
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
                "stop_price": None,
                "stop_active": None,
                "take_profit_price": None,
                "tp_active": None,
                "risk_dollars": None,
                "risk_pct": None,
                "risk_coverage": None,
            }
            parents = [
                o
                for o in orders
                if o["symbol"] == pos["symbol"]
                and o["stop_loss_price"] is not None
                and (o["filled_qty"] or 0) > 0
            ]
            # A bracket only protects the position while its stop leg is
            # still working. DAY brackets expire at the first close, so a
            # held-over position can be left with dead legs — surface that
            # instead of implying live protection.
            active_parents = []
            for o in parents:
                stop_leg = next((l for l in o["legs"] if l.get("stop_price") is not None), None)
                o_active = stop_leg is None or stop_leg.get("status") in (
                    "NEW", "HELD", "ACCEPTED", "PENDING_NEW", "ACCEPTED_FOR_BIDDING", "CALCULATED",
                )
                if o_active:
                    active_parents.append(o)
            # A standalone protective stop (e.g. placed manually after a
            # bracket died) protects the position just as well — count it.
            pos_qty = pos["qty"] or 0
            standalone = [
                {
                    "stop_loss_price": o["stop_price"],
                    "filled_qty": o["qty"],
                    "filled_avg_price": None,
                    "limit_price": None,
                }
                for o in orders
                if o["symbol"] == pos["symbol"]
                and o["type"] in ("STOP", "STOP_LIMIT")
                and o["stop_price"] is not None
                and o["status"] in ("NEW", "ACCEPTED", "PENDING_NEW", "HELD", "ACCEPTED_FOR_BIDDING")
                and ((pos_qty > 0 and o["side"] == "SELL") or (pos_qty < 0 and o["side"] == "BUY"))
            ]
            if standalone:
                active_parents = active_parents + standalone
            pos["stop_active"] = bool(active_parents) if (parents or standalone) else None
            if parents and not active_parents:
                # Show the (dead) bracket stop for reference, weighted by qty.
                tot_q = sum(o["filled_qty"] or 0 for o in parents)
                if tot_q:
                    pos["stop_price"] = sum(o["stop_loss_price"] * (o["filled_qty"] or 0) for o in parents) / tot_q
            parents = active_parents
            if parents and pos["qty"]:
                remaining = abs(pos["qty"])
                risk = 0.0
                stop_weighted = 0.0
                covered = 0.0
                for o in parents:
                    q = min(o["filled_qty"], remaining)
                    if q <= 0:
                        break
                    entry = o["filled_avg_price"] or o["limit_price"] or pos["avg_entry_price"]
                    risk += abs(entry - o["stop_loss_price"]) * q
                    stop_weighted += o["stop_loss_price"] * q
                    covered += q
                    remaining -= q
                if covered > 0:
                    pos["stop_price"] = stop_weighted / covered
                    pos["risk_dollars"] = risk
                    pos["risk_pct"] = (risk / equity * 100.0) if equity else None
                    pos["risk_coverage"] = covered / abs(pos["qty"])
            # Take-profit gets the same treatment as the stop: live bracket
            # TP legs and standalone limit exits count; a dead bracket TP
            # (e.g. DAY expiry) is shown for reference, flagged not-live.
            tp_parents = [
                o
                for o in orders
                if o["symbol"] == pos["symbol"]
                and o["take_profit_price"] is not None
                and (o["filled_qty"] or 0) > 0
            ]
            live_tp = []
            for o in tp_parents:
                tp_leg = next(
                    (l for l in o["legs"] if l.get("stop_price") is None and l.get("limit_price") is not None),
                    None,
                )
                if tp_leg is None or tp_leg.get("status") in (
                    "NEW", "HELD", "ACCEPTED", "PENDING_NEW", "ACCEPTED_FOR_BIDDING", "CALCULATED",
                ):
                    live_tp.append(o)
            standalone_tp = [
                {"take_profit_price": o["limit_price"], "filled_qty": o["qty"]}
                for o in orders
                if o["symbol"] == pos["symbol"]
                and o["type"] == "LIMIT"
                and o["limit_price"] is not None
                and o["status"] in ("NEW", "ACCEPTED", "PENDING_NEW", "HELD", "ACCEPTED_FOR_BIDDING")
                and ((pos_qty > 0 and o["side"] == "SELL") or (pos_qty < 0 and o["side"] == "BUY"))
            ]
            tp_sources = live_tp + standalone_tp
            pos["tp_active"] = bool(tp_sources) if (tp_parents or standalone_tp) else None
            ref_tp = tp_sources or tp_parents
            if ref_tp and pos["qty"]:
                remaining = abs(pos["qty"])
                tp_weighted = 0.0
                tp_covered = 0.0
                for o in ref_tp:
                    q = min(o["filled_qty"] or 0, remaining)
                    if q <= 0:
                        break
                    tp_weighted += o["take_profit_price"] * q
                    tp_covered += q
                    remaining -= q
                if tp_covered > 0:
                    pos["take_profit_price"] = tp_weighted / tp_covered
            positions.append(pos)
        base["positions"] = positions
    except Exception:
        base["positions"] = []

    risks = [p["risk_dollars"] for p in base["positions"] if p.get("risk_dollars") is not None]
    if risks:
        total = sum(risks)
        base["account"]["open_risk_dollars"] = total
        base["account"]["open_risk_pct"] = (total / equity * 100.0) if equity else None

    # --- trade history: fills grouped into round trips (FIFO lots) ---
    base["trades"] = build_trade_history(orders, base["positions"])

    # --- recent fills, derived from filled orders ---
    filled = [
        o
        for o in orders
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


def _fetch_history(client: Any) -> Optional[Dict[str, Any]]:
    """1-month daily portfolio history (heavier call, cached longer)."""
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
        return {
            "period": "1M",
            "timeframe": "1D",
            "base_value": _f(getattr(hist, "base_value", None)),
            "profit_loss": _f(pls[-1]) if pls else None,
            "profit_loss_pct": (_f(plps[-1]) or 0.0) * 100.0 if plps and _f(plps[-1]) is not None else None,
            "points": points,
        }
    except Exception:
        return None


def fetch_snapshot(
    client: Any = None,
    client_factory: Optional[Callable[[], Any]] = None,
    include_history: bool = True,
) -> Dict[str, Any]:
    """Full snapshot in one pass (used by tests and as a simple API)."""
    resolved, reason = _resolve_client(client, client_factory)
    cfg = get_config()
    if resolved is None:
        return {
            "available": False,
            "reason": reason,
            "paper": bool(cfg.alpaca.paper),
            "fetched_at": datetime.now(timezone.utc).isoformat(),
            "account": None,
            "positions": [],
            "orders": [],
            "activities": [],
            "trades": dict(_EMPTY_TRADE_HISTORY),
            "history": None,
            "clock": None,
        }
    core = _fetch_core(resolved)
    core["history"] = _fetch_history(resolved) if (include_history and core["available"]) else None
    return core


def get_snapshot(force: bool = False) -> Dict[str, Any]:
    """Cached snapshot used by the web route (split TTLs, see module docstring)."""
    now = time.monotonic()
    core = _core_cache["data"]
    if force or core is None or (now - _core_cache["at"]) >= CORE_TTL_SECONDS:
        # Core refresh deliberately skips the history call; the history
        # cache below has its own, longer TTL.
        core = fetch_snapshot(include_history=False)
        core.pop("history", None)
        _core_cache["data"] = core
        _core_cache["at"] = now
    hist = _hist_cache["data"]
    if core.get("available") and (hist is None or (now - _hist_cache["at"]) >= HISTORY_TTL_SECONDS):
        client, _reason = _resolve_client(None, None)
        if client is not None:
            fresh = _fetch_history(client)
            if fresh is not None:
                hist = fresh
                _hist_cache["data"] = hist
                _hist_cache["at"] = now
    return {**core, "history": hist}
