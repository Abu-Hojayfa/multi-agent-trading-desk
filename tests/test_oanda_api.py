"""Tests for the OANDA practice snapshot service (F4) and its endpoint.

The transport is stubbed with canned v20 JSON — no network, no token.
"""

from __future__ import annotations

import pytest
from fastapi.testclient import TestClient

from web import oanda_service


ACCOUNT = {
    "account": {
        "id": "101-001-1234567-001",
        "alias": "Practice",
        "currency": "USD",
        "balance": "100000.00",
        "NAV": "100250.00",
        "marginUsed": "500.00",
        "marginAvailable": "99750.00",
        "marginRate": "0.05",
        "unrealizedPL": "250.00",
        "pl": "-120.50",
        "openPositionCount": 1,
        "openTradeCount": 1,
        "pendingOrderCount": 1,
    }
}

TRADES = {
    "trades": [
        {
            "instrument": "XAU_USD",
            "currentUnits": "100",
            "price": "2600.00",
            "unrealizedPL": "250.00",
            "stopLossOrder": {"price": "2590.00"},
            "takeProfitOrder": {"price": "2620.00"},
        }
    ]
}

POSITIONS = {
    "positions": [
        {
            "instrument": "XAU_USD",
            "long": {"units": "100", "averagePrice": "2600.00", "unrealizedPL": "250.00"},
            "short": {"units": "0"},
        }
    ]
}

ORDERS = {
    "orders": [
        {
            "id": "123",
            "createTime": "2026-12-01T00:00:00.000000000Z",
            "type": "LIMIT_ORDER",
            "instrument": "EUR_USD",
            "units": "-5000",
            "price": "1.08500",
            "stopLossOnFill": {"price": "1.09000"},
            "takeProfitOnFill": {"price": "1.07500"},
            "timeInForce": "GTC",
            "state": "PENDING",
        }
    ]
}

PRICING = {
    "prices": [
        {"instrument": "XAU_USD", "closeoutBid": "2650.00", "closeoutAsk": "2650.35", "tradeable": True},
        {"instrument": "EUR_USD", "closeoutBid": "1.08490", "closeoutAsk": "1.08510", "tradeable": True},
    ]
}


def _transport(path: str):
    if "/trades?" in path:
        return TRADES
    if "/openPositions" in path:
        return POSITIONS
    if "/orders?" in path:
        return ORDERS
    if "/pricing?" in path:
        return PRICING
    return ACCOUNT


@pytest.fixture(autouse=True)
def _env(monkeypatch):
    monkeypatch.setenv("OANDA_API_TOKEN", "test-token")
    monkeypatch.setenv("OANDA_ACCOUNT_ID", "101-001-1234567-001")
    monkeypatch.delenv("OANDA_ENVIRONMENT", raising=False)


def test_snapshot_builds_positions_orders_and_risk():
    snap = oanda_service.fetch_snapshot(transport=_transport)
    assert snap["available"] is True
    assert snap["practice"] is True

    acct = snap["account"]
    assert acct["nav"] == 100250.0
    assert acct["id_masked"] == "••••-001"
    # 100 units x $10 distance to the stop = $1,000 open risk.
    assert acct["open_risk_dollars"] == 1000.0

    (pos,) = snap["positions"]
    assert pos["symbol"] == "XAUUSD"
    assert pos["side"] == "LONG"
    assert pos["units"] == 100.0
    assert pos["avg_price"] == 2600.0
    assert pos["current_price"] == 2650.0  # closeout bid for a long
    assert pos["stop_price"] == 2590.0
    assert pos["take_profit_price"] == 2620.0
    assert pos["risk_dollars"] == 1000.0

    (order,) = snap["orders"]
    assert order["symbol"] == "EURUSD"
    assert order["side"] == "SELL"  # negative units
    assert order["price"] == 1.085
    assert order["stop_loss_price"] == 1.09
    assert order["take_profit_price"] == 1.075
    assert order["time_in_force"] == "GTC"


def test_usdjpy_risk_converts_through_price():
    def transport(path: str):
        if "/trades?" in path:
            return {
                "trades": [
                    {
                        "instrument": "USD_JPY",
                        "currentUnits": "100000",
                        "price": "150.000",
                        "unrealizedPL": "0",
                        "stopLossOrder": {"price": "149.500"},
                    }
                ]
            }
        if "/openPositions" in path:
            return {
                "positions": [
                    {
                        "instrument": "USD_JPY",
                        "long": {"units": "100000", "averagePrice": "150.000", "unrealizedPL": "0"},
                        "short": {"units": "0"},
                    }
                ]
            }
        if "/orders?" in path:
            return {"orders": []}
        if "/pricing?" in path:
            return {"prices": [{"instrument": "USD_JPY", "closeoutBid": "151.000", "closeoutAsk": "151.020", "tradeable": True}]}
        return ACCOUNT

    snap = oanda_service.fetch_snapshot(transport=transport)
    (pos,) = snap["positions"]
    # 100,000 units x 0.500 JPY = 50,000 JPY, / 151.000 = $331.13.
    assert pos["risk_dollars"] == pytest.approx(331.13, abs=0.01)


def test_not_configured(monkeypatch):
    monkeypatch.delenv("OANDA_API_TOKEN")
    monkeypatch.delenv("OANDA_ACCOUNT_ID")
    snap = oanda_service.fetch_snapshot(transport=_transport)
    assert snap["available"] is False
    assert snap["reason"] == "not_configured"


def test_auth_failed_classification():
    def bad_transport(path: str):
        raise oanda_service._OandaError(401)

    snap = oanda_service.fetch_snapshot(transport=bad_transport)
    assert snap["available"] is False
    assert snap["reason"] == "auth_failed"


def test_unreachable_classification():
    def dead_transport(path: str):
        raise oanda_service._OandaError(None)

    snap = oanda_service.fetch_snapshot(transport=dead_transport)
    assert snap["available"] is False
    assert snap["reason"] == "unreachable"


def test_oanda_endpoint_and_page(monkeypatch):
    import web.app as app_module

    monkeypatch.setattr(
        app_module,
        "get_oanda_snapshot",
        lambda force=False: {"available": True, "practice": True, "account": {}, "positions": [], "orders": []},
    )
    client = TestClient(app_module.app)
    resp = client.get("/api/oanda")
    assert resp.status_code == 200
    assert resp.json()["available"] is True

    page = client.get("/oanda")
    assert page.status_code == 200
    assert 'id="view-oanda"' in page.text
    assert "OANDA PRACTICE" in page.text
