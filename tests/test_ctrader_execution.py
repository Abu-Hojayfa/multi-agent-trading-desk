"""Tests for the cTrader Open API execution desk: staging
blueprints on the demo account with the same guards as the Alpaca
path (dedupe, signal age, drift, deterministic matd-
clientOrderIds), quantity quantization to the broker's symbol
steps, and the stale-entry sweep.

Trading sessions are stubbed at the TradingSession protocol level
— no network, no credentials.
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

from modules.execution import ctrader_execution
from modules.execution.ctrader_execution import CTraderExecutionDesk
from modules.execution.risk_and_order import SizedTradeOrder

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


class FakeTradingSession:
    """TradingSession protocol fake."""

    def __init__(self, pending=None, spots=None):
        self._pending = pending or []
        self._spots = spots or {41: (2600.0, 2600.30), 1: (1.08500, 1.08520)}
        self.placed = []
        self.cancelled = []
        self.closed = False

    def symbols(self):
        return {
            "XAUUSD": {"id": 41, "digits": 2, "min_units": 1.0, "step_units": 1.0, "max_units": 100000.0},
            "EURUSD": {"id": 1, "digits": 5, "min_units": 1000.0, "step_units": 1000.0, "max_units": 10000000.0},
        }

    def spots(self, symbol_ids):
        return {sid: self._spots[sid] for sid in symbol_ids if sid in self._spots}

    def pending_orders(self):
        return list(self._pending)

    def place_limit_order(self, **kw):
        self.placed.append(kw)
        return {"status": "accepted", "order_id": "9001", "error": None}

    def cancel_order(self, order_id):
        self.cancelled.append(order_id)
        return True

    def close(self):
        self.closed = True


def desk(session):
    return CTraderExecutionDesk(session_factory=lambda: session)


def test_stage_happy_path(tmp_path):
    session = FakeTradingSession()
    out = tmp_path / "staged.json"
    (rec,) = desk(session).stage_orders([make_order()], now_utc=NOW, output_path=out)
    assert rec["status"] == "SUBMITTED"
    assert rec["broker_order_id"] == "9001"
    assert rec["symbol_id"] == 41
    assert rec["cl_ord_id"].startswith("matd-XAUUSD-BUY-136-2600.00-2592.67-2614.66-")
    (placed,) = session.placed
    assert placed["volume_units"] == 136.0  # floored to the 1-unit step, never rounded up
    assert placed["limit_price"] == 2600.0
    assert placed["stop_loss"] == 2592.67
    assert placed["take_profit"] == 2614.66
    assert placed["client_order_id"] == rec["cl_ord_id"]
    assert out.exists()


def test_stage_fx_quantity_floors_to_1000_step(tmp_path):
    session = FakeTradingSession()
    order = make_order(ticker="EURUSD", qty=5432.1, entry=1.0850, sl=1.0820, tp=1.0910)
    (rec,) = desk(session).stage_orders([order], now_utc=NOW, output_path=tmp_path / "s.json")
    assert rec["status"] == "SUBMITTED"
    assert session.placed[0]["volume_units"] == 5000.0


def test_stage_below_minimum_rejected(tmp_path):
    session = FakeTradingSession()
    order = make_order(ticker="EURUSD", qty=500.0, entry=1.0850, sl=1.0820, tp=1.0910)
    (rec,) = desk(session).stage_orders([order], now_utc=NOW, output_path=tmp_path / "s.json")
    assert rec["status"] == "REJECTED"
    assert "minimum" in rec["reason"]
    assert session.placed == []


def test_stage_duplicate_in_run_skipped(tmp_path):
    session = FakeTradingSession()
    recs = desk(session).stage_orders([make_order(), make_order()], now_utc=NOW, output_path=tmp_path / "s.json")
    assert [r["status"] for r in recs] == ["SUBMITTED", "SKIPPED_DUPLICATE"]
    assert len(session.placed) == 1


def test_stage_already_working_duplicate_skipped(tmp_path):
    pending = [
        {
            "order_id": "777",
            "client_order_id": "matd-XAUUSD-BUY-100-2590.00-2580.00-2610.00-20261130",
            "symbol_id": 41,
            "side": "BUY",
            "filled_units": 0.0,
            "created_at": NOW - timedelta(days=1),
        }
    ]
    session = FakeTradingSession(pending=pending)
    (rec,) = desk(session).stage_orders([make_order()], now_utc=NOW, output_path=tmp_path / "s.json")
    assert rec["status"] == "SKIPPED_DUPLICATE"
    assert session.placed == []


def test_stage_stop_breached_skipped(tmp_path):
    session = FakeTradingSession(spots={41: (2590.0, 2590.30)})  # market already below the stop
    (rec,) = desk(session).stage_orders([make_order()], now_utc=NOW, output_path=tmp_path / "s.json")
    assert rec["status"] == "SKIPPED_STALE"
    assert "breached" in rec["reason"]


def test_stage_stale_signal_skipped(tmp_path):
    session = FakeTradingSession()
    old = make_order(staged_at=NOW - timedelta(hours=30))
    (rec,) = desk(session).stage_orders([old], now_utc=NOW, output_path=tmp_path / "s.json")
    assert rec["status"] == "SKIPPED_STALE"
    assert "signal age" in rec["reason"]


def test_stage_dry_run_simulated(tmp_path):
    session = FakeTradingSession()
    (rec,) = desk(session).stage_orders([make_order()], dry_run=True, now_utc=NOW, output_path=tmp_path / "s.json")
    assert rec["status"] == "SIMULATED"
    assert session.placed == []


def test_unconfigured_desk_is_noop(monkeypatch):
    monkeypatch.setattr(ctrader_execution, "execution_configured", lambda: False)
    plain = CTraderExecutionDesk()
    assert plain.configured() is False
    assert plain.stage_orders([make_order()], now_utc=NOW) == []
    assert plain.cancel_stale_entries(now_utc=NOW) == []


def _pending(order_id, client_id, days_ago, filled=0.0, symbol_id=41, side="BUY"):
    return {
        "order_id": order_id,
        "client_order_id": client_id,
        "symbol_id": symbol_id,
        "side": side,
        "filled_units": filled,
        "created_at": NOW - timedelta(days=days_ago),
    }


def test_sweep_cancels_only_stale_desk_entries():
    pending = [
        _pending("1", "matd-XAUUSD-BUY-100-2590.00-2580.00-2610.00-20261129", days_ago=2),  # stale desk -> cancel
        _pending("2", "matd-EURUSD-SELL-5000-1.09000-1.09300-1.08400-20261201", days_ago=0),  # today's -> keep
        _pending("3", "manual-123", days_ago=3),  # not desk-tagged -> keep
        _pending("4", "matd-XAUUSD-SELL-50-2600.00-2610.00-2580.00-20261128", days_ago=3, filled=10.0),  # filled -> keep
    ]
    session = FakeTradingSession(pending=pending)
    results = desk(session).cancel_stale_entries(now_utc=NOW, session=session)
    assert [r["order_id"] for r in results] == ["1"]
    assert results[0]["result"] == "CANCELLED"
    assert session.cancelled == ["1"]


def test_sweep_dry_run_would_cancel():
    pending = [_pending("9", "matd-XAUUSD-BUY-100-2590.00-2580.00-2610.00-20261129", days_ago=2)]
    session = FakeTradingSession(pending=pending)
    results = desk(session).cancel_stale_entries(now_utc=NOW, dry_run=True, session=session)
    assert results[0]["result"] == "WOULD_CANCEL"
    assert session.cancelled == []


# ------------------------------------------------------------------
# Per-order log lines (added after run #10, 2026-12-02, on the FIX
# desk; ported to the Open API desk in the switch-back): the run
# submitted 0/3 blueprints but the log showed no reason for any of
# them — the records existed only in the CI workspace's JSON file.
# stage_orders now prints one line per order with its status/reason
# on every path (dry run, normal, session-failure fallback).
# ------------------------------------------------------------------


def test_stage_orders_prints_per_order_outcomes(tmp_path, capsys):
    session = FakeTradingSession()
    orders = [
        make_order(),
        make_order(ticker="QQQ", qty=10.0, entry=670.0, sl=657.0, tp=696.0),
    ]
    recs = desk(session).stage_orders(orders, now_utc=NOW, output_path=tmp_path / "out.json")
    assert [r["status"] for r in recs] == ["SUBMITTED", "UNSUPPORTED"]
    out = capsys.readouterr().out
    assert "[cTrader Staging] XAUUSD BUY: SUBMITTED" in out
    assert "[cTrader Staging] QQQ BUY: UNSUPPORTED" in out


def test_stage_orders_prints_rejection_reason(tmp_path, capsys):
    class RejectingSession(FakeTradingSession):
        def place_limit_order(self, **kw):
            self.placed.append(kw)
            return {"status": "rejected", "order_id": None, "error": "Invalid quantity"}

    session = RejectingSession()
    (rec,) = desk(session).stage_orders([make_order()], now_utc=NOW, output_path=tmp_path / "out.json")
    assert rec["status"] == "REJECTED" and rec["reason"] == "Invalid quantity"
    out = capsys.readouterr().out
    assert "[cTrader Staging] XAUUSD BUY: REJECTED — Invalid quantity" in out


def test_stage_orders_prints_on_session_failure(tmp_path, capsys):
    def failing_factory():
        raise ctrader_execution._CTraderError("auth_failed")

    failing = CTraderExecutionDesk(session_factory=failing_factory)
    (rec,) = failing.stage_orders([make_order()], now_utc=NOW, output_path=tmp_path / "out.json")
    assert rec["status"] == "REJECTED"
    out = capsys.readouterr().out
    assert "[cTrader Staging] XAUUSD BUY: REJECTED — Open API session: auth_failed" in out


# ------------------------------------------------------------------
# BTCUSD drift regression (run #16, 2026-12-07): BTCUSD was recorded
# SKIPPED_STALE with "entry drift 99589.99%" because the live quote
# had been rescaled ~1000x by a guessed digit count in
# TradingSession (fixed there — see test_ctrader_api.py). At the desk
# level the contract is: no quote (None) means the guards have
# nothing to evaluate and the order stages; a genuinely absurd quote
# still trips the drift guard — the guard itself is unchanged.
# ------------------------------------------------------------------


class BtcSession(FakeTradingSession):
    def symbols(self):
        out = super().symbols()
        out["BTCUSD"] = {"id": 223, "digits": 5, "min_units": 0.01, "step_units": 0.01, "max_units": 100.0}
        return out


def _btc_order():
    # Run #16's approved blueprint: entry 47,547.41, stop 45,398.65.
    return make_order(ticker="BTCUSD", qty=0.4897, entry=47547.41, sl=45398.65, tp=51844.93)


def test_stage_btcusd_submits_when_quote_unavailable(tmp_path):
    session = BtcSession(spots={223: (None, None)})
    (rec,) = desk(session).stage_orders([_btc_order()], now_utc=NOW, output_path=tmp_path / "s.json")
    assert rec["status"] == "SUBMITTED"
    assert session.placed[0]["volume_units"] == pytest.approx(0.48)  # floored to the 0.01 step


def test_stage_btcusd_guard_still_fires_on_misscaled_quote(tmp_path):
    # The mid the old rescale produced in run #16 (~1000x the real
    # ~47,399.66): a ~99,590% drift. The guard must still reject a
    # quote this far from the entry — it was never the guard that
    # was wrong, it was the price fed to it.
    session = BtcSession(spots={223: (47399660.0, 47400340.0)})
    (rec,) = desk(session).stage_orders([_btc_order()], now_utc=NOW, output_path=tmp_path / "s.json")
    assert rec["status"] == "SKIPPED_STALE"
    assert "entry drift 99589.9" in rec["reason"]


# ------------------------------------------------------------------
# Configuration diagnosis: the desk reports WHICH check failed so
# the pipeline can print "[cTrader Staging] NOT CONFIGURED: <reason>"
# instead of skipping in silence. configured()'s contract (a plain
# bool for existing callers) is unchanged.
# ------------------------------------------------------------------


def test_configuration_status_with_injected_factory():
    ok, why = desk(FakeTradingSession()).configuration_status()
    assert ok is True
    assert why


def test_configuration_status_delegates_to_service_diagnosis(monkeypatch):
    monkeypatch.setattr(
        ctrader_execution,
        "configuration_diagnosis",
        lambda: (False, "CTRADER_CLIENT_ID is not set (Open API app credentials missing)"),
    )
    ok, why = CTraderExecutionDesk().configuration_status()
    assert ok is False
    assert "CTRADER_CLIENT_ID" in why


def test_sweep_prints_reason_on_session_failure(capsys):
    def failing_factory():
        raise ctrader_execution._CTraderError("auth_failed")

    failing = CTraderExecutionDesk(session_factory=failing_factory)
    assert failing.cancel_stale_entries(now_utc=NOW) == []
    out = capsys.readouterr().out
    assert "[cTrader Expiry Sweep] session failed (auth_failed)" in out
