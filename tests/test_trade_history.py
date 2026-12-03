"""
Tests for the FIFO trade-history grouping in web.alpaca_service.

The main fixture mirrors the REAL Alpaca paper account as serialized by
alpaca_service on 2026-12-03 (orders in the exact dict shape the
serializer produces, legs included). The expected trades were verified
by hand from the live account:

- GLD long 410 (205 @ 331.33 + 205 @ 331.394975) closed by a standalone
  SELL MARKET @ 343.49 -> +$4,972.28, exit reason Manual.
- FXE long 1983 @ 100.62 stopped out @ 100.52 -> -$198.30, Stop.
- FXE long 1852 @ 99.866517 stopped out @ 99.72 -> -$271.35, Stop.
- QQQ long 77 @ 666.77 still open, marked 671.49 -> +$363.44.
- GLD short 129 @ 344.446744 still open, marked 343.66 -> +$101.49.
- The unfilled FXE working bracket (2995 @ 99.81, NEW) makes no trade.
"""

from __future__ import annotations

import sys
from datetime import datetime, timezone
from pathlib import Path
from types import SimpleNamespace

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from web import alpaca_service
from web.alpaca_service import build_trade_history


def _leg(side, type_, qty, filled_qty=0.0, filled_avg_price=None, limit_price=None,
         stop_price=None, status="HELD", symbol=None):
    return {
        "symbol": symbol,
        "side": side,
        "type": type_,
        "qty": qty,
        "filled_qty": filled_qty,
        "filled_avg_price": filled_avg_price,
        "limit_price": limit_price,
        "stop_price": stop_price,
        "status": status,
    }


def _order(symbol, side, type_, qty, status, submitted_at, filled_qty=0.0,
           filled_avg_price=None, filled_at=None, limit_price=None, legs=None):
    return {
        "id": f"{symbol}-{submitted_at}",
        "symbol": symbol,
        "asset_class": "us_equity",
        "side": side,
        "type": type_,
        "order_class": "BRACKET" if legs else "SIMPLE",
        "time_in_force": "GTC",
        "qty": qty,
        "filled_qty": filled_qty,
        "filled_avg_price": filled_avg_price,
        "limit_price": limit_price,
        "stop_price": None,
        "trail_price": None,
        "trail_percent": None,
        "status": status,
        "extended_hours": False,
        "submitted_at": submitted_at,
        "filled_at": filled_at,
        "canceled_at": None,
        "expired_at": None,
        "legs": legs or [],
        "stop_loss_price": None,
        "take_profit_price": None,
        "risk_dollars": None,
        "risk_pct": None,
    }


def _real_account_orders():
    """The account's serialized orders, newest first as the API returns them."""
    return [
        # Unfilled working bracket — must produce NO trade.
        _order("FXE", "BUY", "LIMIT", 2995.0, "NEW", "2026-12-03T15:42:10.166793+00:00",
               limit_price=99.81,
               legs=[_leg("SELL", "LIMIT", 2995.0, limit_price=100.28, status="HELD", symbol="FXE"),
                     _leg("SELL", "STOP", 2995.0, stop_price=99.58, status="HELD", symbol="FXE")]),
        # GLD short entry (bracket, legs still working).
        _order("GLD", "SELL", "LIMIT", 129.0, "FILLED", "2026-12-03T15:42:10.080550+00:00",
               filled_qty=129.0, filled_avg_price=344.446744,
               filled_at="2026-12-03T15:42:53.444896+00:00", limit_price=344.27,
               legs=[_leg("BUY", "LIMIT", 129.0, limit_price=328.12, status="NEW", symbol="GLD"),
                     _leg("BUY", "STOP", 129.0, stop_price=352.34, status="HELD", symbol="GLD")]),
        # FXE long (run #11) stopped out the same day.
        _order("FXE", "BUY", "LIMIT", 1852.0, "FILLED", "2026-12-03T13:03:39.323304+00:00",
               filled_qty=1852.0, filled_avg_price=99.866517,
               filled_at="2026-12-03T14:31:24.906550+00:00", limit_price=100.04,
               legs=[_leg("SELL", "LIMIT", 1852.0, limit_price=100.65, status="CANCELED", symbol="FXE"),
                     _leg("SELL", "STOP", 1852.0, filled_qty=1852.0, filled_avg_price=99.72,
                          stop_price=99.74, status="FILLED", symbol="FXE")]),
        # Abu's manual market close of the GLD long.
        _order("GLD", "SELL", "MARKET", 410.0, "FILLED", "2026-12-03T12:42:31.359781+00:00",
               filled_qty=410.0, filled_avg_price=343.49,
               filled_at="2026-12-03T14:30:42.120843+00:00"),
        # QQQ long (run #10), still open.
        _order("QQQ", "BUY", "LIMIT", 77.0, "FILLED", "2026-12-02T14:23:01.736320+00:00",
               filled_qty=77.0, filled_avg_price=666.77,
               filled_at="2026-12-02T14:31:01.234554+00:00", limit_price=670.0,
               legs=[_leg("SELL", "LIMIT", 77.0, limit_price=695.92, status="NEW", symbol="QQQ"),
                     _leg("SELL", "STOP", 77.0, stop_price=657.05, status="HELD", symbol="QQQ")]),
        # The manual protective stop Abu later canceled — never filled.
        _order("GLD", "SELL", "STOP", 410.0, "CANCELED", "2026-12-01T09:01:41.731653+00:00"),
        # Swept stale brackets from run #8 — never filled, dead legs.
        _order("NVDA", "BUY", "LIMIT", 126.0, "CANCELED", "2026-12-01T09:01:41.728011+00:00",
               limit_price=152.37,
               legs=[_leg("SELL", "LIMIT", 126.0, status="CANCELED", symbol="NVDA"),
                     _leg("SELL", "STOP", 126.0, status="CANCELED", symbol="NVDA")]),
        _order("SPY", "BUY", "LIMIT", 73.0, "CANCELED", "2026-12-01T09:01:41.447887+00:00",
               limit_price=732.08,
               legs=[_leg("SELL", "LIMIT", 73.0, status="CANCELED", symbol="SPY"),
                     _leg("SELL", "STOP", 73.0, status="CANCELED", symbol="SPY")]),
        # GLD long entries (the duplicate Nov 30 brackets; legs died DAY-expired).
        _order("GLD", "BUY", "LIMIT", 205.0, "FILLED", "2026-11-30T09:02:26.162523+00:00",
               filled_qty=205.0, filled_avg_price=331.33,
               filled_at="2026-11-30T14:32:28.932969+00:00", limit_price=333.49,
               legs=[_leg("SELL", "LIMIT", 205.0, limit_price=343.23, status="EXPIRED", symbol="GLD"),
                     _leg("SELL", "STOP", 205.0, stop_price=328.62, status="CANCELED", symbol="GLD")]),
        # FXE long stopped out the same day (inverted bracket).
        _order("FXE", "BUY", "LIMIT", 1983.0, "FILLED", "2026-11-30T09:02:26.121070+00:00",
               filled_qty=1983.0, filled_avg_price=100.62,
               filled_at="2026-11-30T14:33:05.162357+00:00", limit_price=100.62,
               legs=[_leg("SELL", "LIMIT", 1983.0, status="CANCELED", symbol="FXE"),
                     _leg("SELL", "STOP", 1983.0, filled_qty=1983.0, filled_avg_price=100.52,
                          stop_price=100.71, status="FILLED", symbol="FXE")]),
        _order("GLD", "BUY", "LIMIT", 205.0, "FILLED", "2026-11-30T09:02:26.105484+00:00",
               filled_qty=205.0, filled_avg_price=331.394975,
               filled_at="2026-11-30T14:37:07.950138+00:00", limit_price=333.49,
               legs=[_leg("SELL", "LIMIT", 205.0, limit_price=343.23, status="EXPIRED", symbol="GLD"),
                     _leg("SELL", "STOP", 205.0, stop_price=328.62, status="CANCELED", symbol="GLD")]),
    ]


def _real_account_positions():
    return [
        {"symbol": "GLD", "qty": -129.0, "current_price": 343.66},
        {"symbol": "QQQ", "qty": 77.0, "current_price": 671.49},
    ]


def _find(history, symbol, side, status):
    matches = [
        t for t in history["trades"]
        if t["symbol"] == symbol and t["side"] == side and t["status"] == status
    ]
    assert len(matches) == 1, f"expected exactly one {symbol} {side} {status}, got {matches}"
    return matches[0]


def test_real_account_ground_truth():
    history = build_trade_history(_real_account_orders(), _real_account_positions())

    # Exactly five trades: the working FXE order and every dead/canceled
    # order contribute nothing.
    assert len(history["trades"]) == 5

    gld = _find(history, "GLD", "LONG", "closed")
    assert gld["qty"] == 410.0
    assert abs(gld["entry_price"] - 331.3624875) < 0.01
    assert gld["entry_time"] == "2026-11-30T14:32:28.932969+00:00"
    assert gld["exit_price"] == 343.49
    assert abs(gld["realized_pl"] - 4972.28) < 0.5
    assert gld["exit_reason"] == "Manual"

    fxe_trades = [t for t in history["trades"] if t["symbol"] == "FXE" and t["status"] == "closed"]
    assert len(fxe_trades) == 2
    fxe_old = next(t for t in fxe_trades if t["entry_price"] == 100.62)
    assert abs(fxe_old["realized_pl"] - (-198.30)) < 0.5
    assert fxe_old["exit_price"] == 100.52
    assert fxe_old["exit_reason"] == "Stop"
    fxe_new = next(t for t in fxe_trades if abs(t["entry_price"] - 99.866517) < 1e-6)
    assert abs(fxe_new["realized_pl"] - (-271.35)) < 0.5
    assert fxe_new["exit_price"] == 99.72
    assert fxe_new["exit_reason"] == "Stop"

    qqq = _find(history, "QQQ", "LONG", "open")
    assert qqq["qty"] == 77.0
    assert qqq["realized_pl"] is None
    assert abs(qqq["unrealized_pl"] - 363.44) < 1.0
    assert qqq["exit_reason"] == "—"

    short = _find(history, "GLD", "SHORT", "open")
    assert short["qty"] == 129.0
    assert abs(short["entry_price"] - 344.446744) < 1e-6
    assert abs(short["unrealized_pl"] - 101.49) < 1.0

    assert abs(history["total_realized_pl"] - 4502.63) < 1.0
    assert abs(history["total_unrealized_pl"] - 464.93) < 2.0
    assert history["closed_count"] == 3
    assert history["win_count"] == 1


def test_unfilled_and_dead_orders_produce_no_trades():
    orders = [o for o in _real_account_orders() if (o["filled_qty"] or 0) == 0]
    assert orders  # the fixture really contains unfilled orders
    history = build_trade_history(orders, [])
    assert history["trades"] == []
    assert history["closed_count"] == 0
    assert history["total_realized_pl"] == 0.0


def test_partial_closes_split_lots_fifo():
    orders = [
        _order("AAA", "BUY", "LIMIT", 100.0, "FILLED", "2026-01-01T14:30:00+00:00",
               filled_qty=100.0, filled_avg_price=10.0, filled_at="2026-01-01T14:30:00+00:00"),
        _order("AAA", "SELL", "MARKET", 40.0, "FILLED", "2026-01-02T14:30:00+00:00",
               filled_qty=40.0, filled_avg_price=12.0, filled_at="2026-01-02T14:30:00+00:00"),
        _order("AAA", "SELL", "MARKET", 60.0, "FILLED", "2026-01-03T14:30:00+00:00",
               filled_qty=60.0, filled_avg_price=9.0, filled_at="2026-01-03T14:30:00+00:00"),
    ]
    history = build_trade_history(orders, [])
    assert history["closed_count"] == 2
    pls = sorted(t["realized_pl"] for t in history["trades"])
    assert pls == [-60.0, 80.0]
    assert history["total_realized_pl"] == 20.0
    assert history["win_count"] == 1


def test_short_covered_by_take_profit_leg():
    orders = [
        _order("BBB", "SELL", "LIMIT", 50.0, "FILLED", "2026-01-01T14:30:00+00:00",
               filled_qty=50.0, filled_avg_price=20.0, filled_at="2026-01-01T14:30:00+00:00",
               legs=[_leg("BUY", "LIMIT", 50.0, filled_qty=50.0, filled_avg_price=15.0,
                          limit_price=15.0, status="FILLED", symbol="BBB"),
                     _leg("BUY", "STOP", 50.0, stop_price=22.0, status="CANCELED", symbol="BBB")]),
    ]
    history = build_trade_history(orders, [])
    trade = _find(history, "BBB", "SHORT", "closed")
    assert trade["realized_pl"] == 250.0
    assert trade["exit_reason"] == "Take profit"


def test_open_lot_without_matching_position_has_no_invented_price():
    orders = [
        _order("CCC", "BUY", "LIMIT", 10.0, "FILLED", "2026-01-01T14:30:00+00:00",
               filled_qty=10.0, filled_avg_price=50.0, filled_at="2026-01-01T14:30:00+00:00"),
    ]
    # No live position at all (data-window mismatch) -> unrealized stays null.
    history = build_trade_history(orders, [])
    trade = _find(history, "CCC", "LONG", "open")
    assert trade["unrealized_pl"] is None
    assert history["total_unrealized_pl"] is None
    # A position on the wrong side must not be used either.
    history = build_trade_history(orders, [{"symbol": "CCC", "qty": -10.0, "current_price": 55.0}])
    assert _find(history, "CCC", "LONG", "open")["unrealized_pl"] is None


class _GldRoundTripClient:
    """Alpaca-shaped fake covering just the GLD long round trip."""

    def get_account(self):
        return SimpleNamespace(
            status="ACTIVE", account_number="PA123456789", currency="USD",
            equity="104972.28", last_equity="100000.00", cash="104972.28",
            buying_power="104972.28",
        )

    def get_all_positions(self):
        return []

    def get_orders(self, req):
        def raw(symbol, side, qty, price, filled_at, legs=()):
            return SimpleNamespace(
                id=f"{symbol}-{filled_at}", symbol=symbol, asset_class="us_equity",
                side=side, type="limit" if legs else "market", order_class="bracket" if legs else "simple",
                time_in_force="gtc", qty=str(qty), filled_qty=str(qty),
                filled_avg_price=str(price), limit_price=None, stop_price=None,
                trail_price=None, trail_percent=None, status="filled", extended_hours=False,
                submitted_at=filled_at, filled_at=filled_at, canceled_at=None, expired_at=None,
                legs=list(legs),
            )

        t1 = datetime(2026, 11, 30, 14, 32, 28, tzinfo=timezone.utc)
        t2 = datetime(2026, 11, 30, 14, 37, 7, tzinfo=timezone.utc)
        t3 = datetime(2026, 12, 3, 14, 30, 42, tzinfo=timezone.utc)
        return [
            raw("GLD", "sell", 410, 343.49, t3),
            raw("GLD", "buy", 205, 331.394975, t2),
            raw("GLD", "buy", 205, 331.33, t1),
        ]

    def get_clock(self):
        raise RuntimeError("no clock in this fixture")


def test_snapshot_includes_grouped_trades():
    snap = alpaca_service.fetch_snapshot(client=_GldRoundTripClient(), include_history=False)
    assert snap["available"] is True
    history = snap["trades"]
    trade = _find(history, "GLD", "LONG", "closed")
    assert abs(trade["realized_pl"] - 4972.28) < 0.5
    assert trade["exit_reason"] == "Manual"
    assert history["closed_count"] == 1
    assert history["win_count"] == 1


def test_snapshot_unavailable_has_empty_trade_history():
    snap = alpaca_service.fetch_snapshot(client_factory=lambda: None)
    assert snap["available"] is False
    assert snap["trades"]["trades"] == []
    assert snap["trades"]["closed_count"] == 0
