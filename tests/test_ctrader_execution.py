"""Tests for the cTrader FIX execution desk: staging blueprints on
the demo account with the same guards as the Alpaca path (dedupe,
signal age, drift, deterministic matd- ClOrdIDs), quantity
quantization to cTrader steps, and the stale-entry sweep.

FIX sessions are stubbed — no network, no credentials.
"""

from __future__ import annotations

import sys
from datetime import datetime, timedelta, timezone
from unittest.mock import MagicMock

import pytest

# The committee module imports the vendored Kronos package as
# `model`, which is not part of the repo checkout; stub it (same
# pattern as test_execution_guards.py) so the sizing dataclass can
# be imported. The stub is never exercised by these tests.
if "model" not in sys.modules:
    _stub = MagicMock()
    sys.modules["model"] = _stub
    sys.modules["model.kronos"] = _stub.kronos

from modules.execution.ctrader_execution import CTraderExecutionDesk
from modules.execution.risk_and_order import SizedTradeOrder
from web.ctrader_service import first

NOW = datetime(2026, 12, 1, 13, 25, tzinfo=timezone.utc)


def make_order(ticker="XAUUSD", action="BUY", qty=136.9, entry=2600.0, sl=2592.67, tp=2614.66, staged_at=None):
    return SizedTradeOrder(
        ticker=ticker,
        action=action,
        order_type="BRACKET",
        quantity=qty,
        entry_price=entry,
        stop_loss=sl,
        take_profit_1=tp,
        take_profit_2=tp,
        take_profit_3=tp,
        dollar_risk=1000.0,
        reward_to_risk=2.0,
        why_this_could_fail="test",
        staged_at=(staged_at or NOW).isoformat(),
        status="STAGED",
    )


class FakeQuoteSession:
    def __init__(self, quotes=None):
        self._quotes = quotes or {41: (2600.0, 2600.30), 1: (1.08500, 1.08520), 21: (91000.0, 91060.0), 45: (18000.0, 18002.0)}

    def security_list(self):
        return {41: ("XAUUSD", 2), 1: ("EURUSD", 5), 21: ("BTCUSD", 2), 45: ("USTEC", 2)}

    def quotes(self, symbol_ids):
        return {sid: self._quotes[sid] for sid in symbol_ids if sid in self._quotes}

    def close(self):
        pass


class FakeTradeSession:
    def __init__(self, pending=None):
        self._pending = pending or []
        self.sent = []
        self.cancelled = []

    def orders(self):
        return self._pending

    def new_order_single(self, fields, cl_ord_id):
        self.sent.append((fields, cl_ord_id))
        return [("35", "8"), ("11", cl_ord_id), ("37", "9001"), ("39", "0"), ("150", "0")]

    def cancel_order(self, orig_cl_ord_id, order_id, new_cl_ord_id):
        self.cancelled.append((orig_cl_ord_id, order_id, new_cl_ord_id))
        return [("35", "8"), ("11", new_cl_ord_id), ("41", orig_cl_ord_id), ("150", "4"), ("39", "4")]

    def close(self):
        pass


@pytest.fixture(autouse=True)
def _env(monkeypatch):
    monkeypatch.setenv("CTRADER_FIX_HOST", "demo.cfixapi.com")
    monkeypatch.setenv("CTRADER_FIX_SENDER_COMP_ID", "demo.icmarkets.10144082")
    monkeypatch.setenv("CTRADER_FIX_PASSWORD", "test-password")


def make_desk(trade, quote=None):
    quote = quote or FakeQuoteSession()
    return CTraderExecutionDesk(session_factory=lambda sub: quote if sub == "QUOTE" else trade)


def pending_report(**over):
    base = {
        "35": "8", "37": "7001", "39": "0", "40": "2", "54": "1", "55": "41",
        "38": "100", "14": "0", "60": "20261201-09:00:00.000",
        "11": "matd-XAUUSD-BUY-100-2600.00-2592.67-2614.66-20261201",
        "494": "matd-XAUUSD-BUY-100-2600.00-2592.67-2614.66-20261201",
        "584": "m1",
    }
    base.update(over)
    return [(k, v) for k, v in base.items()]


def test_stage_xauusd_bracket(tmp_path):
    trade = FakeTradeSession()
    desk = make_desk(trade)
    (rec,) = desk.stage_orders([make_order()], now_utc=NOW, output_path=tmp_path / "out.json")
    assert rec["status"] == "SUBMITTED"
    assert rec["broker_order_id"] == "9001"
    (fields, cl_ord_id), = trade.sent
    d = {tag: value for tag, value in fields}
    assert cl_ord_id.startswith("matd-XAUUSD-BUY-136-")
    assert d[11] == cl_ord_id and d[494] == cl_ord_id
    assert d[55] == "41" and d[54] == "1" and d[40] == "2" and d[59] == "1"
    assert d[38] == "136"  # 136.9 floored to the 1-unit step, never rounded up
    assert d[44] == "2600.00" and d[1002] == "2592.67" and d[1000] == "2614.66"


def test_stage_eurusd_quantizes_to_1000_units(tmp_path):
    trade = FakeTradeSession()
    desk = make_desk(trade)
    order = make_order(ticker="EURUSD", qty=333333.3, entry=1.08510, sl=1.08210, tp=1.09110)
    (rec,) = desk.stage_orders([order], now_utc=NOW, output_path=tmp_path / "out.json")
    assert rec["status"] == "SUBMITTED"
    (fields, _), = trade.sent
    d = {tag: value for tag, value in fields}
    assert d[38] == "333000"
    assert d[44] == "1.08510" and d[1002] == "1.08210"


def test_stage_btcusd_fractional_quantity(tmp_path):
    trade = FakeTradeSession()
    desk = make_desk(trade)
    order = make_order(ticker="BTCUSD", qty=0.349, entry=91000.0, sl=88000.0, tp=97000.0)
    (rec,) = desk.stage_orders([order], now_utc=NOW, output_path=tmp_path / "out.json")
    assert rec["status"] == "SUBMITTED"
    (fields, cl_ord_id), = trade.sent
    d = {tag: value for tag, value in fields}
    assert d[55] == "21"
    assert d[38] == "0.34"  # floored to the 0.01 BTC step, printed trimmed
    assert cl_ord_id.startswith("matd-BTCUSD-BUY-0.34-91000.00-")


def test_stage_ustec_index(tmp_path):
    trade = FakeTradeSession()
    desk = make_desk(trade)
    order = make_order(ticker="USTEC", qty=12.34, entry=18000.0, sl=17850.0, tp=18300.0)
    (rec,) = desk.stage_orders([order], now_utc=NOW, output_path=tmp_path / "out.json")
    assert rec["status"] == "SUBMITTED"
    (fields, cl_ord_id), = trade.sent
    d = {tag: value for tag, value in fields}
    assert d[55] == "45"
    assert d[38] == "12.3"  # floored to the 0.1-unit step


def test_stage_dropped_pair_now_unsupported(tmp_path):
    trade = FakeTradeSession()
    desk = make_desk(trade)
    order = make_order(ticker="GBPUSD", qty=5000.0, entry=1.2700, sl=1.2670, tp=1.2760)
    (rec,) = desk.stage_orders([order], now_utc=NOW, output_path=tmp_path / "out.json")
    assert rec["status"] == "UNSUPPORTED"
    assert trade.sent == []


def test_duplicate_in_run_skipped(tmp_path):
    trade = FakeTradeSession()
    desk = make_desk(trade)
    recs = desk.stage_orders([make_order(), make_order()], now_utc=NOW, output_path=tmp_path / "out.json")
    assert [r["status"] for r in recs] == ["SUBMITTED", "SKIPPED_DUPLICATE"]
    assert len(trade.sent) == 1


def test_existing_working_desk_entry_blocks_new_one(tmp_path):
    trade = FakeTradeSession(pending=[pending_report()])
    desk = make_desk(trade)
    (rec,) = desk.stage_orders([make_order()], now_utc=NOW, output_path=tmp_path / "out.json")
    assert rec["status"] == "SKIPPED_DUPLICATE"
    assert trade.sent == []


def test_drift_guard_skips_stale(tmp_path):
    trade = FakeTradeSession()
    quote = FakeQuoteSession(quotes={41: (2700.0, 2700.30)})  # ~3.8% above entry
    desk = make_desk(trade, quote)
    (rec,) = desk.stage_orders([make_order()], now_utc=NOW, output_path=tmp_path / "out.json")
    assert rec["status"] == "SKIPPED_STALE"
    assert trade.sent == []


def test_below_minimum_quantity_rejected(tmp_path):
    trade = FakeTradeSession()
    desk = make_desk(trade)
    order = make_order(ticker="EURUSD", qty=500.0, entry=1.08510, sl=1.08210, tp=1.09110)
    (rec,) = desk.stage_orders([order], now_utc=NOW, output_path=tmp_path / "out.json")
    assert rec["status"] == "REJECTED"
    assert trade.sent == []


def test_dry_run_simulates_without_sessions(tmp_path):
    def boom(sub):
        raise AssertionError("no session in dry run")

    desk = CTraderExecutionDesk(session_factory=boom)
    (rec,) = desk.stage_orders([make_order()], dry_run=True, now_utc=NOW, output_path=tmp_path / "out.json")
    assert rec["status"] == "SIMULATED"


def test_not_configured_is_off(monkeypatch, tmp_path):
    monkeypatch.delenv("CTRADER_FIX_HOST")
    monkeypatch.delenv("CTRADER_FIX_SENDER_COMP_ID")
    monkeypatch.delenv("CTRADER_FIX_PASSWORD")
    desk = CTraderExecutionDesk()
    assert desk.configured() is False
    assert desk.stage_orders([make_order()], now_utc=NOW, output_path=tmp_path / "out.json") == []
    assert desk.cancel_stale_entries(now_utc=NOW) == []


def test_sweep_cancels_only_stale_desk_entries():
    yesterday = (NOW - timedelta(days=1)).strftime("%Y%m%d-%H:%M:%S.000")
    stale = pending_report(**{"60": yesterday})
    fresh = pending_report(**{"37": "7002"})  # today — untouched
    manual = pending_report(**{"37": "7003", "60": yesterday, "11": "app-order-1", "494": ""})
    trade = FakeTradeSession(pending=[stale, fresh, manual])
    desk = make_desk(trade)
    results = desk.cancel_stale_entries(now_utc=NOW, session=trade)
    assert len(results) == 1
    assert results[0]["order_id"] == "7001"
    assert results[0]["result"] == "CANCELLED"
    assert len(trade.cancelled) == 1
    orig, order_id, _new_id = trade.cancelled[0]
    assert orig.startswith("matd-") and order_id == "7001"


# ------------------------------------------------------------------
# Per-order log lines (added after run #10, 2026-12-02): the run
# submitted 0/3 blueprints but the log showed no reason for any of
# them — the records existed only in the CI workspace's JSON file.
# stage_orders now prints one line per order with its status/reason.
# ------------------------------------------------------------------


def test_stage_orders_prints_per_order_outcomes(tmp_path, capsys):
    trade = FakeTradeSession()
    desk = make_desk(trade)
    orders = [
        make_order(),
        make_order(ticker="QQQ", qty=10.0, entry=670.0, sl=657.0, tp=696.0),
    ]
    recs = desk.stage_orders(orders, now_utc=NOW, output_path=tmp_path / "out.json")
    assert [r["status"] for r in recs] == ["SUBMITTED", "UNSUPPORTED"]
    out = capsys.readouterr().out
    assert "[cTrader Staging] XAUUSD BUY: SUBMITTED" in out
    assert "[cTrader Staging] QQQ BUY: UNSUPPORTED" in out


def test_stage_orders_prints_rejection_reason(tmp_path, capsys):
    class RejectingTrade(FakeTradeSession):
        def new_order_single(self, fields, cl_ord_id):
            self.sent.append((fields, cl_ord_id))
            return [("35", "8"), ("11", cl_ord_id), ("37", "9002"), ("39", "8"), ("58", "Invalid quantity")]

    desk = make_desk(RejectingTrade())
    (rec,) = desk.stage_orders([make_order()], now_utc=NOW, output_path=tmp_path / "out.json")
    assert rec["status"] == "REJECTED" and rec["reason"] == "Invalid quantity"
    out = capsys.readouterr().out
    assert "[cTrader Staging] XAUUSD BUY: REJECTED — Invalid quantity" in out
