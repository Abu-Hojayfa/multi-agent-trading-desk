"""
OANDA practice-account snapshot service for the web dashboard (F4).

Read-only companion to the Alpaca view: shows the desk's OANDA
*practice* (demo) account — the account that trades the real spot
instruments the strategy was backtested on (XAU_USD, EUR_USD,
GBP_USD, USD_JPY) instead of ETF proxies. Practice accounts and API
access are free from OANDA.

Design rules (same as the Alpaca service):
- Credentials come only from env (OANDA_API_TOKEN / OANDA_ACCOUNT_ID /
  OANDA_ENVIRONMENT). Nothing is logged; no secret leaves this module.
- Unconfigured -> {"available": False, "reason": "not_configured"} so
  the dashboard renders an honest "not connected" state. No fake data.
- Errors are classified (auth_failed / unreachable / error) without
  echoing raw provider text.
- Nothing polls OANDA server-side; refreshes are driven by open
  dashboard pages only, with a short cache (small hosting plan).
"""

from __future__ import annotations

import os
import time
from datetime import datetime, timezone
from typing import Any, Callable, Dict, List, Optional

import requests

CORE_TTL_SECONDS = 10.0

_cache: Dict[str, Any] = {"at": 0.0, "data": None}

_HOSTS = {
    "practice": "https://api-fxpractice.oanda.com",
    "live": "https://api-fxtrade.oanda.com",
}


class _OandaError(Exception):
    def __init__(self, status: Optional[int] = None):
        super().__init__(f"oanda request failed (status={status})")
        self.status = status


def _f(v: Any) -> Optional[float]:
    if v is None:
        return None
    try:
        return float(v)
    except (TypeError, ValueError):
        return None


def _config() -> Dict[str, Optional[str]]:
    return {
        "token": os.environ.get("OANDA_API_TOKEN") or None,
        "account_id": os.environ.get("OANDA_ACCOUNT_ID") or None,
        "environment": (os.environ.get("OANDA_ENVIRONMENT") or "practice").strip().lower(),
    }


def _request(path: str, token: str, host: str, timeout: float = 10.0) -> Dict[str, Any]:
    """One authenticated GET against the v20 REST API."""
    try:
        resp = requests.get(
            f"{host}{path}",
            headers={"Authorization": f"Bearer {token}", "Accept": "application/json"},
            timeout=timeout,
        )
    except requests.RequestException as exc:
        raise _OandaError(None) from exc
    if resp.status_code in (401, 403):
        raise _OandaError(resp.status_code)
    if resp.status_code != 200:
        raise _OandaError(resp.status_code)
    return resp.json()


def _display(instrument: str) -> str:
    """XAU_USD -> XAUUSD (the desk's symbol style)."""
    return str(instrument or "").replace("_", "")


def _risk_home(
    instrument: str,
    account_currency: str,
    units: float,
    entry: Optional[float],
    stop: Optional[float],
    current: Optional[float],
) -> Optional[float]:
    """Dollar risk at the stop, converted to the account currency.

    Exact for the desk's instruments on a USD account: XXX_USD pairs
    pay P&L in USD directly; USD_JPY pays in JPY, converted at the
    current price. Anything else returns None rather than a guess.
    """
    if entry is None or stop is None:
        return None
    dist = abs(entry - stop)
    base, _, quote = str(instrument or "").partition("_")
    if quote == account_currency:
        return abs(units) * dist
    if base == account_currency and current:
        return abs(units) * dist / current
    return None


def fetch_snapshot(transport: Optional[Callable[[str], Dict[str, Any]]] = None) -> Dict[str, Any]:
    cfg = _config()
    practice = cfg["environment"] != "live"
    base: Dict[str, Any] = {
        "available": False,
        "reason": None,
        "practice": practice,
        "fetched_at": datetime.now(timezone.utc).isoformat(),
        "account": None,
        "positions": [],
        "orders": [],
    }
    if not cfg["token"] or not cfg["account_id"]:
        base["reason"] = "not_configured"
        return base

    host = _HOSTS["practice" if practice else "live"]
    acct_id = cfg["account_id"]
    if transport is None:
        def transport(path: str) -> Dict[str, Any]:
            return _request(path, cfg["token"] or "", host)

    try:
        acct = (transport(f"/v3/accounts/{acct_id}") or {}).get("account") or {}
        currency = acct.get("currency") or "USD"
        base["account"] = {
            "id_masked": ("••••" + acct_id[-4:]) if len(acct_id) >= 4 else "••••",
            "alias": acct.get("alias"),
            "currency": currency,
            "balance": _f(acct.get("balance")),
            "nav": _f(acct.get("NAV")),
            "margin_used": _f(acct.get("marginUsed")),
            "margin_available": _f(acct.get("marginAvailable")),
            "margin_rate": _f(acct.get("marginRate")),
            "unrealized_pl": _f(acct.get("unrealizedPL")),
            "realized_pl": _f(acct.get("pl")),
            "open_position_count": acct.get("openPositionCount"),
            "open_trade_count": acct.get("openTradeCount"),
            "pending_order_count": acct.get("pendingOrderCount"),
        }

        # Open trades carry the live stop / take-profit orders.
        trades = (transport(f"/v3/accounts/{acct_id}/trades?state=OPEN") or {}).get("trades") or []
        exits: Dict[str, Dict[str, Any]] = {}
        for t in trades:
            units = _f(t.get("currentUnits")) or 0.0
            if units == 0:
                continue
            key = f"{t.get('instrument')}:{'LONG' if units > 0 else 'SHORT'}"
            sl = (t.get("stopLossOrder") or {}).get("price")
            tp = (t.get("takeProfitOrder") or {}).get("price")
            exits[key] = {"stop_price": _f(sl), "take_profit_price": _f(tp)}

        positions_raw = (transport(f"/v3/accounts/{acct_id}/openPositions") or {}).get("positions") or []
        instruments = sorted({p.get("instrument") for p in positions_raw if p.get("instrument")})

        orders = (transport(f"/v3/accounts/{acct_id}/orders?state=PENDING") or {}).get("orders") or []
        for o in orders:
            if o.get("instrument"):
                instruments = sorted(set(instruments) | {o["instrument"]})

        prices: Dict[str, Dict[str, Optional[float]]] = {}
        if instruments:
            q = ",".join(instruments)
            for p in (transport(f"/v3/accounts/{acct_id}/pricing?instruments={q}") or {}).get("prices") or []:
                prices[p.get("instrument")] = {
                    "bid": _f(p.get("closeoutBid")),
                    "ask": _f(p.get("closeoutAsk")),
                    "tradeable": bool(p.get("tradeable")),
                }

        positions: List[Dict[str, Any]] = []
        total_risk = 0.0
        any_risk = False
        for p in positions_raw:
            inst = p.get("instrument")
            for side_name in ("long", "short"):
                side = p.get(side_name) or {}
                units_signed = _f(side.get("units")) or 0.0
                if units_signed == 0:
                    continue
                label = "LONG" if side_name == "long" else "SHORT"
                avg = _f(side.get("averagePrice"))
                px = prices.get(inst) or {}
                current = px.get("bid") if label == "LONG" else px.get("ask")
                ex = exits.get(f"{inst}:{label}") or {}
                risk = _risk_home(inst, currency, abs(units_signed), avg, ex.get("stop_price"), current)
                if risk is not None:
                    total_risk += risk
                    any_risk = True
                positions.append(
                    {
                        "instrument": inst,
                        "symbol": _display(inst),
                        "side": label,
                        "units": abs(units_signed),
                        "avg_price": avg,
                        "current_price": current,
                        "unrealized_pl": _f(side.get("unrealizedPL")),
                        "stop_price": ex.get("stop_price"),
                        "take_profit_price": ex.get("take_profit_price"),
                        "risk_dollars": risk,
                    }
                )
        base["positions"] = positions
        if base["account"] is not None:
            base["account"]["open_risk_dollars"] = total_risk if any_risk else None

        base["orders"] = [
            {
                "id": str(o.get("id") or ""),
                "created_at": o.get("createTime"),
                "instrument": o.get("instrument"),
                "symbol": _display(o.get("instrument") or ""),
                "type": o.get("type"),
                "side": "BUY" if (_f(o.get("units")) or 0) > 0 else "SELL",
                "units": abs(_f(o.get("units")) or 0.0),
                "price": _f(o.get("price")),
                "stop_loss_price": _f((o.get("stopLossOnFill") or {}).get("price")),
                "take_profit_price": _f((o.get("takeProfitOnFill") or {}).get("price")),
                "time_in_force": o.get("timeInForce"),
                "state": o.get("state"),
            }
            for o in orders
        ]
        base["available"] = True
        return base
    except _OandaError as exc:
        base["reason"] = "auth_failed" if exc.status in (401, 403) else ("unreachable" if exc.status is None else "error")
        return base
    except Exception:
        base["reason"] = "error"
        return base


def get_snapshot(force: bool = False) -> Dict[str, Any]:
    now = time.monotonic()
    if not force and _cache["data"] is not None and (now - float(_cache["at"])) < CORE_TTL_SECONDS:
        return _cache["data"]
    data = fetch_snapshot()
    _cache["at"] = now
    _cache["data"] = data
    return data
