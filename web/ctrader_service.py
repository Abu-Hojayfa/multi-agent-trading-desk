"""
cTrader demo-account snapshot service for the web dashboard (F4),
built on the cTrader FIX API.

Read-only companion to the Alpaca view: shows the desk's cTrader
*demo* account (e.g. IC Markets) — an account that trades the real
spot instruments the strategy was backtested on (XAUUSD, EURUSD,
GBPUSD, USDJPY) instead of ETF proxies. Demo accounts and FIX API
access are free. (IC Markets does not enable Spotware's Open API
for its accounts; FIX is the API it offers, so FIX is what we use.)

Protocol notes (cTrader FIX engine, FIX 4.4, Rules of Engagement):
- Two short-lived TLS sessions per snapshot: TRADE (positions via
  RequestForPositions, pending orders via OrderMassStatusRequest)
  and QUOTE (security list for symbol names/digits, spot quotes via
  MarketDataRequest). Credentials come from the account's own
  Settings -> FIX API page in cTrader: host, SSL ports 5211/5212,
  SenderCompID "<env>.<broker>.<login>", a dedicated FIX password.
- Position Reports carry the essentials directly: average entry
  (730), LongQty/ShortQty in units (704/705), and the position's
  absolute stop-loss (1002) / take-profit (1000).
- KNOWN LIMITATION, by Spotware's own documentation: the FIX API
  cannot return account balance, equity, leverage or margin. Those
  fields are reported as None and the dashboard says so — nothing
  is estimated or faked. Unrealized P&L is computed from live
  quotes, which FIX does provide.

Design rules (same as the other broker services):
- Credentials come only from env (CTRADER_FIX_*). Nothing is
  logged; the FIX password never leaves this module.
- Unconfigured / rejected states are reported honestly as
  {"available": False, "reason": ...}; no fake data, ever.
- Nothing polls cTrader server-side; refreshes are driven by open
  dashboard pages only, with a short cache (small hosting plan).
- The snapshot path in this module only ever READS. The session
  class also exposes order verbs (NewOrderSingle / cancel), used
  exclusively by modules/execution/ctrader_execution.py — the
  desk's cTrader execution desk, which stages the same blueprints
  as Alpaca when the pipeline runs.
"""

from __future__ import annotations

import os
import re
import socket
import ssl
import threading
import time
import uuid
from datetime import datetime, timezone
from typing import Any, Callable, Dict, List, Optional, Tuple

CORE_TTL_SECONDS = 30.0

_cache: Dict[str, Any] = {"at": 0.0, "data": None}
_last_good: Optional[Dict[str, Any]] = None
_fetch_lock = threading.Lock()
_session_lock = threading.Lock()
_last_session_at = 0.0

SOH = "\x01"


class _FixError(Exception):
    def __init__(self, reason: str, detail: Optional[str] = None):
        super().__init__(reason)
        self.reason = reason  # auth_failed / unreachable / error
        self.detail = detail  # e.g. the broker's logon-reject text (tag 58)


def _env(name: str) -> Optional[str]:
    v = os.environ.get(name)
    return v.strip() if v and v.strip() else None


def _config() -> Dict[str, Any]:
    sender = _env("CTRADER_FIX_SENDER_COMP_ID")
    username = _env("CTRADER_FIX_USERNAME")
    if not username and sender and "." in sender:
        username = sender.rsplit(".", 1)[-1]
    return {
        "host": _env("CTRADER_FIX_HOST"),
        "quote_port": int(_env("CTRADER_FIX_QUOTE_PORT") or 5211),
        "trade_port": int(_env("CTRADER_FIX_TRADE_PORT") or 5212),
        "sender": sender,
        "target": _env("CTRADER_FIX_TARGET_COMP_ID") or "cServer",
        "username": username,
        "password": _env("CTRADER_FIX_PASSWORD"),
        "currency": _env("CTRADER_FIX_ACCOUNT_CURRENCY") or "USD",
    }


def _configured(cfg: Dict[str, Any]) -> bool:
    return bool(cfg["host"] and cfg["sender"] and cfg["password"])


# ---------------------------------------------------------------------------
# FIX wire codec
# ---------------------------------------------------------------------------

def _sending_time() -> str:
    return datetime.now(timezone.utc).strftime("%Y%m%d-%H:%M:%S")


def build_message(msg_type: str, fields: List[Tuple[int, str]], seq: int, sender: str, target: str, sub_id: str) -> bytes:
    body_parts = [
        f"35={msg_type}",
        f"49={sender}",
        f"56={target}",
        f"34={seq}",
        f"52={_sending_time()}",
        f"57={sub_id}",
        f"50={sub_id}",
    ] + [f"{tag}={value}" for tag, value in fields]
    body = SOH.join(body_parts) + SOH
    body_bytes = body.encode("ascii")
    head = f"8=FIX.4.4{SOH}9={len(body_bytes)}{SOH}".encode("ascii")
    raw = head + body_bytes
    checksum = sum(raw) % 256
    return raw + f"10={checksum:03d}{SOH}".encode("ascii")


def parse_fields(raw: bytes) -> List[Tuple[str, str]]:
    text = raw.decode("ascii", errors="replace")
    out: List[Tuple[str, str]] = []
    for part in text.split(SOH):
        if "=" in part:
            tag, _, value = part.partition("=")
            out.append((tag, value))
    return out


def first(fields: List[Tuple[str, str]], tag: str) -> Optional[str]:
    for t, v in fields:
        if t == tag:
            return v
    return None


def extract_messages(buf: bytes) -> Tuple[List[List[Tuple[str, str]]], bytes]:
    """Split a receive buffer into complete FIX messages."""
    messages: List[List[Tuple[str, str]]] = []
    while True:
        start = buf.find(b"8=FIX.4.4\x01")
        if start < 0:
            return messages, buf[-16:] if len(buf) > 16 else buf
        if start > 0:
            buf = buf[start:]
        m = re.search(rb"\x019=(\d+)\x01", buf[:40])
        if not m:
            if len(buf) < 40:
                return messages, buf
            buf = buf[1:]
            continue
        total = m.end() + int(m.group(1)) + 7  # body + "10=xxx<SOH>"
        if len(buf) < total:
            return messages, buf
        messages.append(parse_fields(buf[:total]))
        buf = buf[total:]


# ---------------------------------------------------------------------------
# FIX session
# ---------------------------------------------------------------------------

class _FixSession:
    """One short-lived FIX session (QUOTE or TRADE) with sequence
    numbers reset at logon, per the Rules of Engagement."""

    def __init__(self, cfg: Dict[str, Any], sub_id: str):
        self._cfg = cfg
        self._sub = sub_id
        port = cfg["quote_port"] if sub_id == "QUOTE" else cfg["trade_port"]
        ctx = ssl.create_default_context()
        try:
            raw = socket.create_connection((cfg["host"], port), timeout=10.0)
            self._sock = ctx.wrap_socket(raw, server_hostname=cfg["host"])
        except (OSError, ssl.SSLError) as exc:
            raise _FixError("unreachable") from exc
        self._buf = b""
        self._seq = 0
        self._closed = False

    def close(self) -> None:
        """Graceful session end: send a FIX Logout and briefly wait
        for the server's Logout before closing the socket. Just
        dropping the TCP connection leaves the session registered
        server-side until it times out, and cServer then rejects
        the next logon as a duplicate — the main cause of F4's
        alternating available / unreachable."""
        if self._closed:
            return
        self._closed = True
        try:
            self._send("5", [])
            self._sock.settimeout(0.8)
            try:
                self._sock.recv(4096)
            except (socket.timeout, TimeoutError, OSError):
                pass
        except Exception:
            pass
        try:
            self._sock.close()
        except Exception:
            pass

    def _send(self, msg_type: str, fields: List[Tuple[int, str]]) -> None:
        self._seq += 1
        data = build_message(msg_type, fields, self._seq, self._cfg["sender"], self._cfg["target"], self._sub)
        try:
            self._sock.sendall(data)
        except OSError as exc:
            raise _FixError("unreachable") from exc

    def _pump(self, timeout: float) -> List[List[Tuple[str, str]]]:
        self._sock.settimeout(timeout)
        try:
            chunk = self._sock.recv(65536)
        except (socket.timeout, TimeoutError):
            return []
        except OSError as exc:
            raise _FixError("unreachable") from exc
        if not chunk:
            raise _FixError("unreachable")
        self._buf += chunk
        msgs, self._buf = extract_messages(self._buf)
        return msgs

    def _collect(self, deadline_s: float, on_msg: Callable[[List[Tuple[str, str]]], bool], idle_s: Optional[float] = None) -> None:
        """Read until on_msg returns True (done) or the deadline hits.
        Answers Test Requests with heartbeats along the way. When
        idle_s is set, also stop after that many seconds of silence
        once at least one application message has arrived — cServer
        does not reliably send totals on every response, and waiting
        out the full deadline on every poll makes snapshots slow
        enough to collide with the next one."""
        deadline = time.time() + deadline_s
        seen_any = False
        last_msg_at = time.time()
        while time.time() < deadline:
            if idle_s is not None and seen_any and (time.time() - last_msg_at) > idle_s:
                return
            wait = deadline - time.time()
            if idle_s is not None:
                wait = min(wait, 0.25)
            for msg in self._pump(max(0.05, wait)):
                msg_type = first(msg, "35")
                if msg_type == "1":  # Test Request -> Heartbeat
                    test_id = first(msg, "112")
                    self._send("0", [(112, test_id)] if test_id else [])
                    continue
                if msg_type in ("0", "2", "4"):  # heartbeat / resend / seq reset
                    continue
                seen_any = True
                last_msg_at = time.time()
                if on_msg(msg):
                    return

    def logon(self) -> None:
        self._send(
            "A",
            [
                (98, "0"),
                (108, "30"),
                (141, "Y"),
                (553, self._cfg["username"] or ""),
                (554, self._cfg["password"] or ""),
            ],
        )
        outcome: Dict[str, Any] = {}

        def on_msg(msg: List[Tuple[str, str]]) -> bool:
            t = first(msg, "35")
            if t == "A":
                outcome["ok"] = True
                return True
            if t == "5":  # Logout = logon rejected; tag 58 says why
                outcome["ok"] = False
                outcome["detail"] = first(msg, "58")
                return True
            return False

        self._collect(10.0, on_msg)
        if not outcome.get("ok"):
            raise _FixError("auth_failed", detail=outcome.get("detail"))

    # -- QUOTE session -------------------------------------------------

    def security_list(self) -> Dict[int, Tuple[str, int]]:
        req_id = uuid.uuid4().hex[:12]
        self._send("x", [(320, req_id), (559, "0")])
        symbols: Dict[int, Tuple[str, int]] = {}
        state = {"done": False}

        def on_msg(msg: List[Tuple[str, str]]) -> bool:
            if first(msg, "35") != "y" or first(msg, "320") != req_id:
                return False
            current: Optional[Dict[str, str]] = None
            for tag, value in msg:
                if tag == "55":
                    current = {"id": value}
                    symbols[int(value)] = ("", 2)
                elif tag == "1007" and current is not None:
                    name, digits = symbols[int(current["id"])]
                    symbols[int(current["id"])] = (value, digits)
                elif tag == "1008" and current is not None:
                    name, _ = symbols[int(current["id"])]
                    symbols[int(current["id"])] = (name, int(value))
            if first(msg, "893") == "Y":
                state["done"] = True
            return state["done"]

        self._collect(4.0, on_msg, idle_s=1.0)
        return symbols

    def quotes(self, symbol_ids: List[int]) -> Dict[int, Tuple[Optional[float], Optional[float]]]:
        if not symbol_ids:
            return {}
        req_id = uuid.uuid4().hex[:12]
        fields: List[Tuple[int, str]] = [
            (262, req_id),
            (263, "1"),
            (264, "1"),
            (265, "1"),
            (146, str(len(symbol_ids))),
        ]
        fields += [(55, str(sid)) for sid in symbol_ids]
        fields += [(267, "2"), (269, "0"), (269, "1")]
        self._send("V", fields)
        found: Dict[int, Dict[str, Optional[float]]] = {}

        def on_msg(msg: List[Tuple[str, str]]) -> bool:
            if first(msg, "35") not in ("W", "X"):
                return False
            sid_raw = first(msg, "55")
            if sid_raw is None:
                return False
            entry = found.setdefault(int(sid_raw), {"bid": None, "ask": None})
            current_type: Optional[str] = None
            for tag, value in msg:
                if tag == "269":
                    current_type = value
                elif tag == "270" and current_type in ("0", "1"):
                    entry["bid" if current_type == "0" else "ask"] = float(value)
            return all(found.get(sid, {}).get("bid") is not None and found.get(sid, {}).get("ask") is not None for sid in symbol_ids)

        self._collect(3.5, on_msg)
        return {sid: (v["bid"], v["ask"]) for sid, v in found.items()}

    # -- TRADE session -------------------------------------------------

    def positions(self) -> List[List[Tuple[str, str]]]:
        req_id = uuid.uuid4().hex[:12]
        self._send("AN", [(710, req_id)])
        reports: List[List[Tuple[str, str]]] = []
        total: Dict[str, Optional[int]] = {"n": None}

        def on_msg(msg: List[Tuple[str, str]]) -> bool:
            if first(msg, "35") != "AP" or first(msg, "710") != req_id:
                return False
            reports.append(msg)
            if first(msg, "728") == "2":  # no positions
                return True
            tot = first(msg, "727")
            if tot is not None:
                total["n"] = int(tot)
            return total["n"] is not None and len(reports) >= total["n"]

        self._collect(5.0, on_msg, idle_s=1.0)
        return reports

    def orders(self) -> List[List[Tuple[str, str]]]:
        req_id = uuid.uuid4().hex[:12]
        self._send("AF", [(584, req_id), (585, "7")])
        reports: List[List[Tuple[str, str]]] = []
        total: Dict[str, Optional[int]] = {"n": None}

        def on_msg(msg: List[Tuple[str, str]]) -> bool:
            if first(msg, "35") == "j" and first(msg, "379") == req_id:
                return True  # business reject = no orders
            if first(msg, "35") != "8" or first(msg, "584") != req_id:
                return False
            reports.append(msg)
            tot = first(msg, "911")
            if tot is not None:
                total["n"] = int(tot)
            if total["n"] is not None and len(reports) >= total["n"]:
                return True
            return len(reports) >= 1000  # hard cap; pending filter applies later

        self._collect(5.0, on_msg, idle_s=1.0)
        return reports

    def new_order_single(self, fields: List[Tuple[int, str]], cl_ord_id: str) -> Optional[List[Tuple[str, str]]]:
        """Send a NewOrderSingle and return its Execution Report
        (or the Business Message Reject), or None on timeout."""
        self._send("D", fields)
        outcome: Dict[str, Any] = {}

        def on_msg(msg: List[Tuple[str, str]]) -> bool:
            t = first(msg, "35")
            if t == "8" and first(msg, "11") == cl_ord_id:
                outcome["report"] = msg
                return True
            if t == "j" and first(msg, "379") == cl_ord_id:
                outcome["report"] = msg
                return True
            return False

        self._collect(8.0, on_msg)
        return outcome.get("report")

    def cancel_order(self, orig_cl_ord_id: str, order_id: str, new_cl_ord_id: str) -> Optional[List[Tuple[str, str]]]:
        """Send an Order Cancel Request and return the resulting
        Execution Report or Order Cancel Reject, or None on timeout."""
        fields: List[Tuple[int, str]] = [(41, orig_cl_ord_id), (11, new_cl_ord_id)]
        if order_id:
            fields.append((37, order_id))
        self._send("F", fields)
        outcome: Dict[str, Any] = {}

        def on_msg(msg: List[Tuple[str, str]]) -> bool:
            t = first(msg, "35")
            if t == "8" and (first(msg, "11") == new_cl_ord_id or first(msg, "41") == orig_cl_ord_id):
                outcome["report"] = msg
                return True
            if t == "9" and first(msg, "11") == new_cl_ord_id:
                outcome["report"] = msg
                return True
            return False

        self._collect(8.0, on_msg)
        return outcome.get("report")


def _open_session(cfg: Dict[str, Any], sub_id: str) -> _FixSession:
    # cServer throttles rapid logons from the same SenderCompID:
    # back-to-back session establishments intermittently get
    # dropped, which surfaced on F4 as alternating
    # available / "unreachable". Pace establishments globally.
    global _last_session_at
    with _session_lock:
        wait = 1.5 - (time.monotonic() - _last_session_at)
        if wait > 0:
            time.sleep(wait)
        _last_session_at = time.monotonic()
    session = _FixSession(cfg, sub_id)
    try:
        session.logon()
        return session
    except Exception:
        session.close()
        raise


# ---------------------------------------------------------------------------
# Snapshot
# ---------------------------------------------------------------------------

def _split_symbol(symbol: str) -> Tuple[str, str]:
    s = str(symbol or "")
    return (s[:3], s[3:6]) if len(s) >= 6 else (s, "")


def _pnl_home(symbol: str, currency: str, units: float, entry: Optional[float], current: Optional[float], is_long: bool) -> Optional[float]:
    """Unrealized P&L in the account currency, computed from the live
    quote: exact when the quote currency is the account currency,
    price-converted for USDJPY-style symbols, else None."""
    if entry is None or current is None:
        return None
    diff = (current - entry) if is_long else (entry - current)
    base, quote = _split_symbol(symbol)
    if quote == currency:
        return diff * units
    if base == currency and current:
        return diff * units / current
    return None


def _risk_home(symbol: str, currency: str, units: float, entry: Optional[float], stop: Optional[float], current: Optional[float]) -> Optional[float]:
    if entry is None or stop is None:
        return None
    dist = abs(entry - stop)
    base, quote = _split_symbol(symbol)
    if quote == currency:
        return abs(units) * dist
    if base == currency and current:
        return abs(units) * dist / current
    return None


def _fix_time_to_iso(value: Optional[str]) -> Optional[str]:
    if not value:
        return None
    try:
        dt = datetime.strptime(value.split(".")[0], "%Y%m%d-%H:%M:%S").replace(tzinfo=timezone.utc)
        return dt.isoformat()
    except ValueError:
        return None


_ORD_TYPES = {"1": "MARKET", "2": "LIMIT", "3": "STOP", "4": "STOP_LIMIT"}
_TIF = {"1": "GTC", "3": "IOC", "6": "GTD"}
_ORD_STATUS = {"0": "NEW", "1": "PARTIALLY_FILLED"}


def fetch_snapshot(
    trade_factory: Optional[Callable[[], Any]] = None,
    quote_factory: Optional[Callable[[], Any]] = None,
) -> Dict[str, Any]:
    cfg = _config()
    sender = cfg["sender"] or ""
    parts = sender.split(".")
    environment = parts[0] if parts else "demo"
    broker = parts[1] if len(parts) > 1 else None
    login = parts[2] if len(parts) > 2 else cfg["username"]
    base: Dict[str, Any] = {
        "available": False,
        "reason": None,
        "practice": environment != "live",
        "fetched_at": datetime.now(timezone.utc).isoformat(),
        "account": None,
        "positions": [],
        "orders": [],
    }
    if not _configured(cfg):
        base["reason"] = "not_configured"
        return base

    trade = None
    quote = None
    try:
        trade = trade_factory() if trade_factory else _open_session(cfg, "TRADE")
        raw_positions = trade.positions()
        raw_orders = trade.orders()

        needed_ids = set()
        for msg in raw_positions:
            sid = first(msg, "55")
            if sid:
                needed_ids.add(int(sid))
        for msg in raw_orders:
            sid = first(msg, "55")
            if sid:
                needed_ids.add(int(sid))

        quote = quote_factory() if quote_factory else _open_session(cfg, "QUOTE")
        symbols = quote.security_list()
        raw_quotes = quote.quotes(sorted(needed_ids)) if needed_ids else {}

        currency = cfg["currency"]
        positions: List[Dict[str, Any]] = []
        total_risk = 0.0
        any_risk = False
        total_unreal = 0.0
        all_priced = True
        for msg in raw_positions:
            if first(msg, "728") != "0":
                continue
            sid = int(first(msg, "55") or 0)
            name = symbols.get(sid, (str(sid), 2))[0]
            long_qty = float(first(msg, "704") or 0)
            short_qty = float(first(msg, "705") or 0)
            is_long = long_qty > 0
            units = long_qty if is_long else short_qty
            if units == 0:
                continue
            entry = float(first(msg, "730")) if first(msg, "730") else None
            stop = float(first(msg, "1002")) if first(msg, "1002") else None
            tp = float(first(msg, "1000")) if first(msg, "1000") else None
            bid, ask = raw_quotes.get(sid, (None, None))
            current = bid if is_long else ask
            unreal = _pnl_home(name, currency, units, entry, current, is_long)
            if unreal is None:
                all_priced = False
            else:
                total_unreal += unreal
            risk = _risk_home(name, currency, units, entry, stop, current)
            if risk is not None:
                total_risk += risk
                any_risk = True
            positions.append(
                {
                    "instrument": name,
                    "symbol": name,
                    "side": "LONG" if is_long else "SHORT",
                    "units": units,
                    "avg_price": entry,
                    "current_price": current,
                    "unrealized_pl": unreal,
                    "stop_price": stop,
                    "take_profit_price": tp,
                    "risk_dollars": risk,
                }
            )

        orders: List[Dict[str, Any]] = []
        for msg in raw_orders:
            status = _ORD_STATUS.get(first(msg, "39") or "")
            if status is None:
                continue  # filled / cancelled / expired / rejected
            sid = int(first(msg, "55") or 0)
            name = symbols.get(sid, (str(sid), 2))[0]
            price_raw = first(msg, "44") or first(msg, "99")
            qty_raw = first(msg, "151") or first(msg, "38")
            orders.append(
                {
                    "id": first(msg, "37") or "",
                    "created_at": _fix_time_to_iso(first(msg, "60")),
                    "instrument": name,
                    "symbol": name,
                    "type": _ORD_TYPES.get(first(msg, "40") or "", first(msg, "40") or ""),
                    "side": "BUY" if first(msg, "54") == "1" else "SELL",
                    "units": float(qty_raw) if qty_raw else 0.0,
                    "price": float(price_raw) if price_raw else None,
                    "stop_loss_price": float(first(msg, "1002")) if first(msg, "1002") else None,
                    "take_profit_price": float(first(msg, "1000")) if first(msg, "1000") else None,
                    "time_in_force": _TIF.get(first(msg, "59") or "", first(msg, "59")),
                    "state": status,
                }
            )

        login_str = str(login or "")
        base["account"] = {
            "id_masked": ("••••" + login_str[-4:]) if len(login_str) >= 4 else "••••",
            "alias": broker,
            "login": login,
            "is_live": environment == "live",
            "currency": currency,
            # FIX cannot report balance / equity / margin (Spotware
            # limitation) — None, rendered as "not exposed by FIX".
            "balance": None,
            "nav": None,
            "margin_used": None,
            "margin_available": None,
            "unrealized_pl": total_unreal if (positions and all_priced) else (0.0 if not positions else None),
            "realized_pl": None,
            "open_position_count": len(positions),
            "open_trade_count": len(positions),
            "pending_order_count": len(orders),
            "open_risk_dollars": total_risk if any_risk else None,
            "max_leverage": None,
            "swap_free": None,
        }
        base["positions"] = positions
        base["orders"] = orders
        base["available"] = True
        return base
    except _FixError as exc:
        base["reason"] = exc.reason
        if exc.detail:
            base["detail"] = exc.detail
        return base
    except Exception:
        base["reason"] = "error"
        return base
    finally:
        for s in (trade, quote):
            if s is not None:
                try:
                    s.close()
                except Exception:
                    pass


def get_snapshot(force: bool = False) -> Dict[str, Any]:
    """Cached, serialized snapshot access for the dashboard.

    Fetches are serialized with a lock: two overlapping polls must
    never open competing FIX sessions under the same SenderCompID,
    because cServer drops the duplicate logon — the original cause
    of F4 alternating between live data and "unreachable". A failed
    fetch is retried once after a pause; if it still fails and a
    previous good snapshot exists, that snapshot is served with
    "stale": True (its fetched_at shows its real age) instead of
    blanking the page."""
    global _last_good
    now = time.monotonic()
    if not force and _cache["data"] is not None and (now - float(_cache["at"])) < CORE_TTL_SECONDS:
        return _cache["data"]
    with _fetch_lock:
        now = time.monotonic()
        if not force and _cache["data"] is not None and (now - float(_cache["at"])) < CORE_TTL_SECONDS:
            return _cache["data"]
        data = fetch_snapshot()
        if not data.get("available"):
            time.sleep(1.5)
            data = fetch_snapshot()
        if data.get("available"):
            _cache["at"] = time.monotonic()
            _cache["data"] = data
            _last_good = data
            return data
        if _last_good is not None:
            stale = dict(_last_good)
            stale["stale"] = True
            stale["reason"] = data.get("reason")
            if data.get("detail"):
                stale["detail"] = data["detail"]
            return stale
        return data
