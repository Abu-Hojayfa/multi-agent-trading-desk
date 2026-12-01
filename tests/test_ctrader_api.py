"""Tests for the cTrader FIX snapshot service (F4) and its endpoint.

Sessions are stubbed at the message level with parsed FIX field
lists — no network, no credentials. The wire codec is round-trip
tested separately.
"""

from __future__ import annotations

import pytest
from fastapi.testclient import TestClient

from web import ctrader_service
from web.ctrader_service import SOH, build_message, extract_messages, first


# ---------------------------------------------------------------------------
# Wire codec
# ---------------------------------------------------------------------------

def test_build_message_has_valid_length_and_checksum():
    raw = build_message("A", [(98, "0"), (108, "30"), (141, "Y")], 1, "demo.icmarkets.1104926", "cServer", "TRADE")
    text = raw.decode("ascii")
    assert text.startswith(f"8=FIX.4.4{SOH}9=")
    body_len = int(text.split(SOH)[1].split("=")[1])
    # 9= counts everything after the 9= field's SOH up to (excluding) 10=.
    after_len = text.split(SOH, 2)[2]
    assert body_len == len(after_len.encode("ascii")) - 7  # minus "10=xxx<SOH>"
    checksum = int(text.rstrip(SOH).rsplit("10=", 1)[1])
    assert checksum == sum(raw[: raw.rfind(b"10=")]) % 256


def test_extract_messages_round_trip_and_partial_buffer():
    m1 = build_message("AN", [(710, "req1")], 2, "demo.icmarkets.1104926", "cServer", "TRADE")
    m2 = build_message("AF", [(584, "req2"), (585, "7")], 3, "demo.icmarkets.1104926", "cServer", "TRADE")
    msgs, rest = extract_messages(m1 + m2[:10])
    assert len(msgs) == 1
    assert first(msgs[0], "35") == "AN"
    assert first(msgs[0], "710") == "req1"
    msgs2, _ = extract_messages(rest + m2[10:])
    assert len(msgs2) == 1
    assert first(msgs2[0], "584") == "req2"


# ---------------------------------------------------------------------------
# Snapshot assembly
# ---------------------------------------------------------------------------

POSITION_AP = [
    ("35", "AP"), ("55", "41"), ("710", "r1"), ("721", "101"), ("727", "1"),
    ("728", "0"), ("730", "2600.0"), ("702", "1"), ("704", "100"), ("705", "0"),
    ("1002", "2590.0"), ("1000", "2620.0"),
]

ORDER_PENDING = [
    ("35", "8"), ("37", "635"), ("39", "0"), ("40", "2"), ("44", "1.085"),
    ("54", "2"), ("55", "1"), ("38", "5000"), ("151", "5000"), ("59", "1"),
    ("60", "20261201-07:20:44.582"), ("1002", "1.09"), ("1000", "1.075"), ("584", "m1"),
]

ORDER_FILLED = [
    ("35", "8"), ("37", "636"), ("39", "2"), ("40", "1"), ("54", "1"),
    ("55", "1"), ("38", "1000"), ("584", "m1"),
]


class FakeTradeSession:
    def positions(self):
        return [POSITION_AP]

    def orders(self):
        return [ORDER_PENDING, ORDER_FILLED]

    def close(self):
        pass


class FakeQuoteSession:
    def security_list(self):
        return {41: ("XAUUSD", 2), 1: ("EURUSD", 5)}

    def quotes(self, symbol_ids):
        return {41: (2650.0, 2650.35), 1: (1.0849, 1.0851)}

    def close(self):
        pass


@pytest.fixture(autouse=True)
def _env(monkeypatch):
    monkeypatch.setenv("CTRADER_FIX_HOST", "fix.example.com")
    monkeypatch.setenv("CTRADER_FIX_SENDER_COMP_ID", "demo.icmarkets.1104926")
    monkeypatch.setenv("CTRADER_FIX_PASSWORD", "12345678")
    monkeypatch.delenv("CTRADER_FIX_USERNAME", raising=False)


def test_snapshot_builds_positions_orders_and_risk():
    snap = ctrader_service.fetch_snapshot(
        trade_factory=FakeTradeSession, quote_factory=FakeQuoteSession
    )
    assert snap["available"] is True
    assert snap["practice"] is True

    acct = snap["account"]
    assert acct["alias"] == "icmarkets"
    assert acct["login"] == "1104926"
    assert acct["is_live"] is False
    # FIX cannot report balance/equity/margin — must stay None.
    assert acct["balance"] is None
    assert acct["nav"] is None
    assert acct["margin_used"] is None
    # (2650 - 2600) x 100 units, computed from the live quote.
    assert acct["unrealized_pl"] == 5000.0
    # 100 units x $10 to the stop.
    assert acct["open_risk_dollars"] == 1000.0

    (pos,) = snap["positions"]
    assert pos["symbol"] == "XAUUSD"
    assert pos["side"] == "LONG"
    assert pos["units"] == 100.0  # FIX quantities are raw units
    assert pos["avg_price"] == 2600.0
    assert pos["current_price"] == 2650.0
    assert pos["stop_price"] == 2590.0
    assert pos["take_profit_price"] == 2620.0
    assert pos["risk_dollars"] == 1000.0
    assert pos["unrealized_pl"] == 5000.0

    (order,) = snap["orders"]  # the filled order is filtered out
    assert order["symbol"] == "EURUSD"
    assert order["side"] == "SELL"
    assert order["type"] == "LIMIT"
    assert order["units"] == 5000.0
    assert order["price"] == 1.085
    assert order["stop_loss_price"] == 1.09
    assert order["take_profit_price"] == 1.075
    assert order["time_in_force"] == "GTC"
    assert order["state"] == "NEW"


def test_not_configured(monkeypatch):
    monkeypatch.delenv("CTRADER_FIX_HOST")
    monkeypatch.delenv("CTRADER_FIX_SENDER_COMP_ID")
    monkeypatch.delenv("CTRADER_FIX_PASSWORD")
    snap = ctrader_service.fetch_snapshot()
    assert snap["available"] is False
    assert snap["reason"] == "not_configured"


def test_logon_rejection_maps_to_auth_failed():
    def bad_factory():
        raise ctrader_service._FixError("auth_failed")

    snap = ctrader_service.fetch_snapshot(trade_factory=bad_factory)
    assert snap["available"] is False
    assert snap["reason"] == "auth_failed"


def test_get_snapshot_serves_last_good_on_failure(monkeypatch):
    good = {"available": True, "practice": True, "fetched_at": "t0", "account": {}, "positions": [], "orders": []}
    bad = {"available": False, "reason": "unreachable", "practice": True, "fetched_at": "t1", "account": None, "positions": [], "orders": []}
    calls = {"n": 0}

    def fake_fetch():
        calls["n"] += 1
        return good if calls["n"] == 1 else bad

    monkeypatch.setattr(ctrader_service, "fetch_snapshot", fake_fetch)
    monkeypatch.setattr(ctrader_service, "_last_good", None)
    ctrader_service._cache.update({"at": 0.0, "data": None})
    monkeypatch.setattr(ctrader_service.time, "sleep", lambda s: None)

    first_hit = ctrader_service.get_snapshot(force=True)
    assert first_hit["available"] is True

    # Cache expired -> refetch fails twice (initial + one retry) ->
    # the last good snapshot is served, marked stale, never blanked.
    ctrader_service._cache.update({"at": 0.0, "data": None})
    second = ctrader_service.get_snapshot(force=True)
    assert second["available"] is True
    assert second["stale"] is True
    assert second["reason"] == "unreachable"
    assert second["fetched_at"] == "t0"
    assert calls["n"] == 3  # 1 success + 2 failed attempts


def test_endpoint_and_page(monkeypatch):
    import web.app as app_module

    monkeypatch.setattr(
        app_module,
        "get_ctrader_snapshot",
        lambda force=False: {"available": True, "practice": True, "account": {}, "positions": [], "orders": []},
    )
    client = TestClient(app_module.app)
    resp = client.get("/api/ctrader")
    assert resp.status_code == 200
    assert resp.json()["available"] is True

    page = client.get("/ctrader")
    assert page.status_code == 200
    assert 'id="view-ctrader"' in page.text
    assert "CTRADER DEMO" in page.text

    # The old OAuth routes are gone with the Open API build.
    assert client.get("/ctrader/connect").status_code == 404
    assert client.get("/api/oanda").status_code == 404
