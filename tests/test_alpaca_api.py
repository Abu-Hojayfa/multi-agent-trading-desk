"""
Tests for the Alpaca paper snapshot service + /api/alpaca endpoint.

No network and no real keys: a fake TradingClient supplies canned
alpaca-py-shaped objects, and the not-configured path is exercised by
pointing the service at a factory that returns None.
"""

from __future__ import annotations

import sys
from datetime import datetime, timezone
from pathlib import Path
from types import SimpleNamespace

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from web import alpaca_service


class _FakeClient:
    def get_account(self):
        return SimpleNamespace(
            status="ACTIVE",
            account_number="PA123456789",
            currency="USD",
            equity="101250.50",
            last_equity="100900.00",
            cash="50250.25",
            portfolio_value="101250.50",
            buying_power="201000.00",
            regt_buying_power="150000.00",
            daytrading_buying_power="201000.00",
            non_marginable_buying_power="50250.25",
            options_buying_power="0",
            long_market_value="51000.25",
            short_market_value="0",
            position_market_value="51000.25",
            initial_margin="25500.00",
            maintenance_margin="17850.00",
            multiplier="2",
            pattern_day_trader=False,
            daytrade_count=1,
            trading_blocked=False,
            transfers_blocked=False,
            account_blocked=False,
            shorting_enabled=True,
            accrued_fees="0",
            pending_transfer_out="0",
            pending_transfer_in="0",
        )

    def get_all_positions(self):
        return [
            SimpleNamespace(
                symbol="SPY",
                asset_class="us_equity",
                exchange="ARCA",
                side="long",
                qty="100",
                qty_available="100",
                avg_entry_price="500.00",
                current_price="510.00",
                lastday_price="505.00",
                change_today="0.0099",
                market_value="51000.00",
                cost_basis="50000.00",
                unrealized_pl="1000.00",
                unrealized_plpc="0.02",
                unrealized_intraday_pl="500.00",
                unrealized_intraday_plpc="0.0099",
            )
        ]

    def get_orders(self, req):
        return [
            SimpleNamespace(
                id="order-1",
                symbol="SPY",
                asset_class="us_equity",
                side="buy",
                type="limit",
                order_class="bracket",
                time_in_force="day",
                qty="100",
                filled_qty="100",
                filled_avg_price="500.00",
                limit_price="500.00",
                stop_price=None,
                trail_price=None,
                trail_percent=None,
                status="filled",
                extended_hours=False,
                submitted_at=datetime(2026, 11, 28, 14, 25, tzinfo=timezone.utc),
                filled_at=datetime(2026, 11, 28, 14, 30, tzinfo=timezone.utc),
                canceled_at=None,
                expired_at=None,
                legs=[
                    SimpleNamespace(
                        symbol="SPY", side="sell", type="limit", qty="100", filled_qty="0",
                        filled_avg_price=None, limit_price="510.00", stop_price=None, status="held",
                    ),
                    SimpleNamespace(
                        symbol="SPY", side="sell", type="stop", qty="100", filled_qty="0",
                        filled_avg_price=None, limit_price=None, stop_price="495.00", status="held",
                    ),
                ],
            )
        ]

    def get_activities(self, req):
        return [
            SimpleNamespace(
                id="act-1",
                symbol="SPY",
                side="buy",
                qty="100",
                price="500.00",
                type="fill",
                transaction_time=datetime(2026, 11, 28, 14, 30, tzinfo=timezone.utc),
            )
        ]

    def get_portfolio_history(self, req):
        return SimpleNamespace(
            timestamp=[1764000000, 1764086400, 1764172800],
            equity=[100000.0, 100900.0, 101250.5],
            profit_loss=[0.0, 900.0, 1250.5],
            profit_loss_pct=[0.0, 0.009, 0.012505],
            base_value=100000.0,
        )

    def get_clock(self):
        return SimpleNamespace(
            timestamp=datetime(2026, 11, 28, 15, 0, tzinfo=timezone.utc),
            is_open=True,
            next_open=datetime(2026, 12, 1, 14, 30, tzinfo=timezone.utc),
            next_close=datetime(2026, 11, 28, 21, 0, tzinfo=timezone.utc),
        )


class _DeadBracketClient(_FakeClient):
    """Bracket legs are dead (DAY expiry); a standalone GTC stop protects instead."""

    def get_orders(self, req):
        orders = super().get_orders(req)
        for leg in orders[0].legs:
            leg.status = "canceled" if leg.type == "stop" else "expired"
        base = dict(
            symbol="SPY",
            asset_class="us_equity",
            side="sell",
            order_class="simple",
            time_in_force="gtc",
            qty="100",
            filled_qty="0",
            filled_avg_price=None,
            trail_price=None,
            trail_percent=None,
            status="accepted",
            extended_hours=False,
            submitted_at=datetime(2026, 11, 30, 23, 14, tzinfo=timezone.utc),
            filled_at=None,
            canceled_at=None,
            expired_at=None,
            legs=[],
        )
        orders.append(
            SimpleNamespace(id="stop-1", type="stop", limit_price=None, stop_price="494.00", **base)
        )
        orders.append(
            SimpleNamespace(id="tp-1", type="limit", limit_price="512.00", stop_price=None, **base)
        )
        return orders


def test_standalone_stop_protects_when_bracket_dead():
    snap = alpaca_service.fetch_snapshot(client=_DeadBracketClient())
    pos = snap["positions"][0]
    # Risk comes from the standalone stop: 100 x |500 - 494| = $600.
    assert pos["stop_active"] is True
    assert pos["stop_price"] == 494.0
    assert pos["risk_dollars"] == 600.0
    assert snap["account"]["open_risk_dollars"] == 600.0
    # The standalone GTC limit order is the live take-profit (the dead
    # bracket's 510 TP must not be the one reported as active).
    assert pos["tp_active"] is True
    assert pos["take_profit_price"] == 512.0


def test_snapshot_serializes_full_account():
    snap = alpaca_service.fetch_snapshot(client=_FakeClient())
    assert snap["available"] is True
    assert snap["reason"] is None

    acct = snap["account"]
    assert acct["equity"] == 101250.50
    assert acct["day_pnl"] == 350.50
    assert round(acct["day_pnl_pct"], 2) == 0.35
    assert acct["account_number_masked"] == "••••6789"
    assert acct["pattern_day_trader"] is False

    pos = snap["positions"][0]
    assert pos["symbol"] == "SPY"
    assert pos["unrealized_pl_pct"] == 2.0
    assert round(pos["change_today_pct"], 2) == 0.99

    order = snap["orders"][0]
    assert order["status"] == "FILLED"
    assert len(order["legs"]) == 2
    # Bracket legs unpacked: TP leg limit 510, stop leg 495.
    assert order["take_profit_price"] == 510.0
    assert order["stop_loss_price"] == 495.0
    # Risk: 100 shares x |500 - 495| = $500, ~0.49% of equity.
    assert order["risk_dollars"] == 500.0
    assert round(order["risk_pct"], 2) == 0.49

    # Position risk matched from its filled bracket parent (legs HELD = live).
    assert pos["stop_price"] == 495.0
    assert pos["stop_active"] is True
    assert pos["risk_dollars"] == 500.0
    assert pos["risk_coverage"] == 1.0
    assert pos["take_profit_price"] == 510.0
    assert pos["tp_active"] is True
    assert acct["open_risk_dollars"] == 500.0
    assert round(acct["open_risk_pct"], 2) == 0.49

    assert snap["activities"][0]["price"] == 500.0
    assert snap["history"]["profit_loss"] == 1250.5
    assert len(snap["history"]["points"]) == 3
    assert snap["clock"]["is_open"] is True


def test_snapshot_not_configured():
    snap = alpaca_service.fetch_snapshot(client_factory=lambda: None)
    assert snap["available"] is False
    assert snap["reason"] == "not_configured"
    assert snap["account"] is None


def test_snapshot_auth_failure_is_classified():
    class _BadAuthClient:
        def get_account(self):
            raise RuntimeError("401 Unauthorized: invalid api key")

    snap = alpaca_service.fetch_snapshot(client=_BadAuthClient())
    assert snap["available"] is False
    assert snap["reason"] == "auth_failed"


def test_api_alpaca_endpoint(monkeypatch):
    from fastapi.testclient import TestClient

    from web.app import app

    monkeypatch.setattr(
        "web.app.get_alpaca_snapshot",
        lambda force=False: {"available": False, "reason": "not_configured", "paper": True},
    )
    client = TestClient(app)
    res = client.get("/api/alpaca")
    assert res.status_code == 200
    body = res.json()
    assert body["available"] is False
    assert body["reason"] == "not_configured"

    # The /alpaca page route serves the dashboard shell too.
    page = client.get("/alpaca")
    assert page.status_code == 200
    assert "ALPACA PAPER" in page.text
