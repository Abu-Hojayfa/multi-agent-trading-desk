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

    def __init__(self, pending=None, spots=None, positions=None):
        self._pending = pending or []
        self._positions = positions or []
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

    def open_positions(self):
        return list(self._positions)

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


def test_stage_opposite_side_working_entry_skipped(tmp_path):
    # Pending dedupe is any-side: a working SELL entry plus a new
    # BUY could both fill into a hedged stack.
    pending = [
        {
            "order_id": "778",
            "client_order_id": "matd-XAUUSD-SELL-100-2610.00-2620.00-2590.00-20261130",
            "symbol_id": 41,
            "side": "SELL",
            "filled_units": 0.0,
            "created_at": NOW - timedelta(days=1),
        }
    ]
    session = FakeTradingSession(pending=pending)
    (rec,) = desk(session).stage_orders([make_order()], now_utc=NOW, output_path=tmp_path / "s.json")
    assert rec["status"] == "SKIPPED_DUPLICATE"
    assert "SELL entry for XAUUSD" in rec["reason"]
    assert session.placed == []


def test_stage_manual_working_entry_skipped(tmp_path):
    # A manual pending entry is the same exposure one step earlier;
    # it blocks staging exactly like a desk entry.
    pending = [
        {
            "order_id": "779",
            "client_order_id": "manual-123",
            "symbol_id": 41,
            "side": "BUY",
            "filled_units": 0.0,
            "created_at": NOW - timedelta(hours=2),
        }
    ]
    session = FakeTradingSession(pending=pending)
    (rec,) = desk(session).stage_orders([make_order()], now_utc=NOW, output_path=tmp_path / "s.json")
    assert rec["status"] == "SKIPPED_DUPLICATE"
    assert session.placed == []


# ------------------------------------------------------------------
# Open-position stacking guard (Dec 10 cascade, 2026-12-11): the
# desk deduped same-run and pending desk entries but never checked
# OPEN cTrader positions, so a second BTCUSD (0.51) and second
# XAUUSD (20 oz) staged while the previous day's positions were
# still open; everything stopped out, ~6.1% in a day. Now any open
# position in the symbol — either side, desk or manual — blocks
# staging with SKIPPED_DUPLICATE naming the position.
# ------------------------------------------------------------------


def _position(symbol_id=41, side="BUY", units=19.0, avg_price=3779.17, label=""):
    return {
        "position_id": "555",
        "symbol_id": symbol_id,
        "side": side,
        "units": units,
        "avg_price": avg_price,
        "label": label,
    }


def test_stage_open_position_same_side_skipped(tmp_path, capsys):
    # Dec 10 replay: XAUUSD long already open, desk stages another BUY.
    session = FakeTradingSession(positions=[_position()])
    order = make_order(entry=3785.19, sl=3700.0, tp=3955.0)
    (rec,) = desk(session).stage_orders([order], now_utc=NOW, output_path=tmp_path / "s.json")
    assert rec["status"] == "SKIPPED_DUPLICATE"
    assert "cTrader position already open for XAUUSD (LONG 19 @ 3779.17) — not stacking" in rec["reason"]
    assert session.placed == []
    out = capsys.readouterr().out
    assert "[cTrader Staging] XAUUSD BUY: SKIPPED_DUPLICATE — cTrader position already open" in out


def test_stage_open_position_opposite_side_skipped(tmp_path):
    # A reverse signal must not hedge-stack either.
    session = FakeTradingSession(positions=[_position(side="SELL", units=19.0, avg_price=3779.17)])
    order = make_order(entry=3785.19, sl=3700.0, tp=3955.0)
    (rec,) = desk(session).stage_orders([order], now_utc=NOW, output_path=tmp_path / "s.json")
    assert rec["status"] == "SKIPPED_DUPLICATE"
    assert "(SHORT 19 @ 3779.17)" in rec["reason"]
    assert session.placed == []


def test_stage_open_position_other_symbol_stages(tmp_path):
    # EURUSD position open must not block an XAUUSD entry.
    session = FakeTradingSession(
        positions=[_position(symbol_id=1, side="BUY", units=272000.0, avg_price=1.08655)]
    )
    (rec,) = desk(session).stage_orders([make_order()], now_utc=NOW, output_path=tmp_path / "s.json")
    assert rec["status"] == "SUBMITTED"
    assert len(session.placed) == 1


def test_stage_manual_open_position_skipped(tmp_path):
    # Manual (non-desk) position: total exposure per symbol is
    # what matters, so it blocks staging exactly like a desk one.
    # Positions carry no clientOrderId on the wire; the label is
    # the only origin hint and must not matter.
    session = FakeTradingSession(positions=[_position(label="manual-123")])
    order = make_order(entry=3785.19, sl=3700.0, tp=3955.0)
    (rec,) = desk(session).stage_orders([order], now_utc=NOW, output_path=tmp_path / "s.json")
    assert rec["status"] == "SKIPPED_DUPLICATE"
    assert "not stacking" in rec["reason"]
    assert session.placed == []


def test_stage_no_open_positions_submits(tmp_path):
    session = FakeTradingSession(positions=[])
    (rec,) = desk(session).stage_orders([make_order()], now_utc=NOW, output_path=tmp_path / "s.json")
    assert rec["status"] == "SUBMITTED"
    assert len(session.placed) == 1


def test_stage_open_positions_fetch_failure_stages_nothing(tmp_path, capsys):
    # If the open-positions fetch fails, the desk must not stage
    # blind: same session-failed path as a pending-orders failure.
    class BrokenPositionsSession(FakeTradingSession):
        def open_positions(self):
            raise ctrader_execution._CTraderError("unreachable")

    session = BrokenPositionsSession()
    (rec,) = desk(session).stage_orders([make_order()], now_utc=NOW, output_path=tmp_path / "s.json")
    assert rec["status"] == "REJECTED"
    assert rec["reason"] == "Open API session: unreachable"
    assert session.placed == []
    out = capsys.readouterr().out
    assert "[cTrader Staging] session failed (unreachable); no cTrader orders staged." in out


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
# BTCUSD drift regression (runs #16/#18, 2026-12-07/08): BTCUSD was
# recorded SKIPPED_STALE with "entry drift 99589.99%" / "99615.09%"
# because spot ticks (fixed 1/100000 wire units) were divided by
# 10**digits, and BTCUSD's detail digits=2 is display precision
# only. The wire scale is now fixed at 10**5, so the quote comes
# out right; the desk ALSO sanity-checks any quote against the
# blueprint entry — a power-of-ten scale error is corrected when
# the entry lets the scale be derived, or the quote is dropped and
# the order stages on blueprint levels. Either way a ~1000x-off
# quote can never again be recorded as a fake SKIPPED_STALE, and
# the drift guard itself is unchanged for sane-scale quotes.
# ------------------------------------------------------------------


class BtcSession(FakeTradingSession):
    def symbols(self):
        out = super().symbols()
        # Live detail returns digits=2 for BTCUSD (display).
        out["BTCUSD"] = {"id": 223, "digits": 2, "min_units": 0.01, "step_units": 0.01, "max_units": 100.0}
        return out


def _btc_order():
    # Run #16's approved blueprint: entry 47,547.41, stop 45,398.65.
    return make_order(ticker="BTCUSD", qty=0.4897, entry=47547.41, sl=45398.65, tp=51844.93)


def test_stage_btcusd_submits_when_quote_unavailable(tmp_path):
    session = BtcSession(spots={223: (None, None)})
    (rec,) = desk(session).stage_orders([_btc_order()], now_utc=NOW, output_path=tmp_path / "s.json")
    assert rec["status"] == "SUBMITTED"
    assert session.placed[0]["volume_units"] == pytest.approx(0.48)  # floored to the 0.01 step


def test_stage_btcusd_guard_fires_on_genuine_drift(tmp_path, capsys):
    # Correct-scale quote ~5.3% above the entry: genuine drift, and
    # the guard must still reject it — the guard is unchanged for
    # sane-scale quotes.
    session = BtcSession(spots={223: (50000.0, 50100.0)})
    (rec,) = desk(session).stage_orders([_btc_order()], now_utc=NOW, output_path=tmp_path / "s.json")
    assert rec["status"] == "SKIPPED_STALE"
    assert "entry drift 5.26%" in rec["reason"]
    assert rec.get("scale_correction") is None


def test_stage_btcusd_misscaled_quote_is_corrected_not_skipped(tmp_path, capsys):
    # The quote runs #16/#18's rescale produced (~1000x the real
    # ~47,399.66): a power-of-ten scale error, not drift. The desk
    # corrects the scale (10**-3) and stages; the correction is
    # logged loudly and recorded on the record.
    session = BtcSession(spots={223: (47399660.0, 47400340.0)})
    (rec,) = desk(session).stage_orders([_btc_order()], now_utc=NOW, output_path=tmp_path / "s.json")
    assert rec["status"] == "SUBMITTED"
    assert rec.get("scale_correction") is not None
    assert "scale corrected" in rec["scale_correction"]
    assert "10**-3" in rec["scale_correction"]
    out = capsys.readouterr().out
    assert "quote scale corrected" in out
    assert session.placed[0]["limit_price"] == pytest.approx(47547.41)


def test_stage_btcusd_unfixable_scale_stages_on_blueprint(tmp_path, capsys):
    # ~500x off the entry: no power of ten lands near the entry, so
    # the quote is treated as unavailable and the order stages on
    # its blueprint levels — never a fake SKIPPED_STALE.
    session = BtcSession(spots={223: (23750000.0, 23760000.0)})
    (rec,) = desk(session).stage_orders([_btc_order()], now_utc=NOW, output_path=tmp_path / "s.json")
    assert rec["status"] == "SUBMITTED"
    out = capsys.readouterr().out
    assert "staging on blueprint levels" in out
    assert rec.get("quote") is None


def test_stage_orders_prints_symbol_digits_and_quote(tmp_path, capsys):
    session = FakeTradingSession()
    desk(session).stage_orders([make_order()], now_utc=NOW, output_path=tmp_path / "s.json")
    out = capsys.readouterr().out
    assert "[cTrader Staging] XAUUSD: digits=2, quote bid=2600.0 ask=2600.3" in out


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
