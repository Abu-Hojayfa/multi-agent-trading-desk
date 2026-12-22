"""Order Blotter honesty: staging records persisted with the run.

Run #30 (2026-12-21) EURUSD filled on cTrader and worked as an FXE
bracket on Alpaca, yet the blotter showed 0 orders / "100% cash":
it read a Railway-local staged_bracket_orders.json that the GitHub
Actions pipeline never writes to, and the cash lines were template
hardcodes derived from that empty list. Dispatch records now travel
through the shared ledger snapshot, per broker, with status+reason;
prediction lifecycle status (STAGED) is separated from actual broker
dispatch (broker_status) and displayed as OPEN.
"""

from __future__ import annotations

import json
import sqlite3
import sys
from pathlib import Path
from unittest.mock import MagicMock, patch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

try:
    import model  # noqa: F401
except ImportError:
    _stub = MagicMock()
    sys.modules.setdefault("model", _stub)
    sys.modules.setdefault("model.kronos", _stub.kronos)

import web.app as app_mod
import web.ledger as ledger_mod
from web.ledger import (
    list_predictions,
    list_runs,
    normalize_staging_records,
    record_pipeline_snapshot,
)

# Run #30's actual dispatch outcomes.
ALPACA_RECORDS = [
    {
        "ticker": "EURUSD",
        "action": "BUY",
        "broker_symbol": "FXE",
        "status": "SUBMITTED",
        "broker_order_id": "d068b539-6d12-4a98-baa9-70441bf642bc",
        "entry_price": 1.07098,
        "stop_loss": 1.06775,
        "take_profit_1": 1.07743,
        "take_profit_2": 1.08066,
        "take_profit_3": 1.09035,
        "quantity": 323849.0,
        "dollar_risk": 1045.80,
        "reward_to_risk": 2.0,
        "staged_at": "2026-12-21T13:09:28+00:00",
        "staging_reason": None,
    },
    {
        "ticker": "BTCUSD",
        "action": "BUY",
        "broker_symbol": "BTC/USD",
        "status": "UNSUPPORTED",
        "broker_order_id": None,
        "entry_price": 44036.58,
        "stop_loss": 42600.0,
        "take_profit_1": 46909.74,
        "quantity": 0.72,
        "dollar_risk": 1040.0,
        "reward_to_risk": 2.0,
        "staging_reason": "Alpaca does not support bracket orders for crypto symbol BTC/USD",
    },
]
CTRADER_RECORDS = [
    {
        "ticker": "EURUSD",
        "side": "BUY",
        "qty": 323000.0,
        "entry_price": 1.07098,
        "stop_loss": 1.06775,
        "take_profit": 1.07743,
        "status": "SUBMITTED",
        "reason": None,
        "broker_order_id": "12345",
        "payload": {"symbol_id": 1},
    },
    {
        "ticker": "XAUUSD",
        "side": "BUY",
        "qty": 16.0,
        "entry_price": 3715.10,
        "stop_loss": 3651.03,
        "take_profit": 3843.24,
        "status": "SKIPPED_DUPLICATE",
        "reason": "cTrader position already open for XAUUSD (LONG 16 @ 3652.94) — not stacking",
        "broker_order_id": None,
    },
]
FORECASTS = [
    {
        "ticker": "EURUSD",
        "consensus_direction": "BULLISH",
        "consensus_score": 1.0,
        "passes_filter": True,
        "expected_return_pct": 0.6,
        "last_close": 1.07098,
    },
    {
        "ticker": "XAUUSD",
        "consensus_direction": "BULLISH",
        "consensus_score": 0.65,
        "passes_filter": False,
        "expected_return_pct": 0.2,
        "last_close": 3715.10,
    },
]
ORDERS = [
    {
        "ticker": "EURUSD",
        "action": "BUY",
        "entry_price": 1.07098,
        "stop_loss": 1.06775,
        "take_profit_1": 1.07743,
        "why_this_could_fail": "test",
    }
]


def _snapshot(db, staging_records=None):
    return record_pipeline_snapshot(
        market_regime="Inflation Shock",
        geopolitical_risk_score=0.56,
        headlines=["h"],
        brief_text="brief",
        forecasts=FORECASTS,
        orders=ORDERS,
        db_path=db,
        staging_records=staging_records,
    )


def test_normalize_staging_records_unifies_brokers():
    rows = normalize_staging_records(ALPACA_RECORDS, CTRADER_RECORDS)
    assert [(r["broker"], r["ticker"], r["status"]) for r in rows] == [
        ("ALPACA", "EURUSD", "SUBMITTED"),
        ("ALPACA", "BTCUSD", "UNSUPPORTED"),
        ("CTRADER", "EURUSD", "SUBMITTED"),
        ("CTRADER", "XAUUSD", "SKIPPED_DUPLICATE"),
    ]
    # Reasons survive; payload blobs do not; JSON-safe throughout.
    assert "crypto" in rows[1]["reason"]
    assert "not stacking" in rows[3]["reason"]
    assert all("payload" not in r for r in rows)
    json.dumps(rows)
    # cTrader row gains blotter geometry: units, risk, R:R.
    ct = rows[2]
    assert ct["action"] == "BUY" and ct["position_units"] == 323000.0
    assert abs(ct["dollar_risk"] - abs(1.07098 - 1.06775) * 323000) < 0.01
    assert abs(ct["reward_to_risk"] - 2.0) < 0.01
    assert rows[0]["position_units"] == 323849.0


def test_snapshot_round_trips_staging_records_and_broker_status(tmp_path):
    db = tmp_path / "predictions.db"
    rows = normalize_staging_records(ALPACA_RECORDS, CTRADER_RECORDS)
    _snapshot(db, staging_records=rows)

    run = list_runs(db_path=db)[0]
    assert run["staged_orders"] == rows

    preds = {p["ticker"]: p for p in list_predictions(db_path=db)}
    # Lifecycle status unchanged; dispatch truth is separate.
    assert preds["EURUSD"]["status"] == "STAGED"
    assert preds["EURUSD"]["broker_status"] == "ALPACA SUBMITTED · CTRADER SUBMITTED"
    assert preds["XAUUSD"]["status"] == "FILTERED"
    assert preds["XAUUSD"]["broker_status"] == "CTRADER SKIPPED_DUPLICATE"


def test_snapshot_without_staging_records_reads_empty(tmp_path):
    db = tmp_path / "predictions.db"
    _snapshot(db)  # pre-fix caller shape
    assert list_runs(db_path=db)[0]["staged_orders"] == []
    preds = list_predictions(db_path=db)
    assert all(p["broker_status"] is None for p in preds)


def test_pre_existing_db_migrates_in_place(tmp_path):
    """Old schema: no fates/staged columns, no broker_status."""
    db = tmp_path / "old.db"
    conn = sqlite3.connect(db)
    conn.executescript(
        """
        CREATE TABLE pipeline_runs (
            run_id TEXT PRIMARY KEY, timestamp_utc TEXT NOT NULL,
            market_regime TEXT NOT NULL, geopolitical_risk_score REAL NOT NULL,
            headlines_json TEXT NOT NULL, brief_text TEXT NOT NULL
        );
        CREATE TABLE predictions (
            id INTEGER PRIMARY KEY AUTOINCREMENT, run_id TEXT NOT NULL,
            timestamp_utc TEXT NOT NULL, ticker TEXT NOT NULL,
            horizon_hours INTEGER NOT NULL DEFAULT 12,
            predicted_direction TEXT NOT NULL, consensus_score REAL NOT NULL,
            passes_filter INTEGER NOT NULL, expected_return_pct REAL NOT NULL,
            p10_price REAL, p50_price REAL, p90_price REAL,
            decision TEXT NOT NULL, entry_price REAL, stop_loss REAL,
            tp1 REAL, tp2 REAL, tp3 REAL, why_this_could_fail TEXT,
            status TEXT NOT NULL DEFAULT 'PENDING', actual_exit_price REAL,
            actual_outcome TEXT, realized_pnl REAL, resolved_at_utc TEXT
        );
        INSERT INTO pipeline_runs VALUES
            ('run_old', '2026-12-20T13:00:00+00:00', 'Risk-On', 0.2, '[]', 'old brief');
        INSERT INTO predictions (run_id, timestamp_utc, ticker, predicted_direction,
            consensus_score, passes_filter, expected_return_pct, decision, status)
            VALUES ('run_old', '2026-12-20T13:00:00+00:00', 'EURUSD', 'BULLISH',
                    1.0, 1, 0.6, 'BUY', 'STAGED');
        """
    )
    conn.commit()
    conn.close()

    rows = normalize_staging_records(ALPACA_RECORDS, CTRADER_RECORDS)
    _snapshot(db, staging_records=rows)

    runs = list_runs(db_path=db)
    assert runs[0]["staged_orders"] == rows
    old_run = [r for r in runs if r["run_id"] == "run_old"][0]
    assert old_run["staged_orders"] == [] and old_run["fates"] == []

    preds = list_predictions(db_path=db)
    historical = [p for p in preds if p["run_id"] == "run_old"][0]
    # Historical STAGED docs keep their lifecycle value and simply
    # have no broker dispatch record.
    assert historical["status"] == "STAGED"
    assert historical["broker_status"] is None


class _FakeCursor(list):
    def sort(self, *a, **k):
        return self

    def limit(self, n):
        return _FakeCursor(self[:n])


class _FakeCollection:
    def __init__(self):
        self.docs = []

    def create_index(self, *a, **k):
        pass

    def update_one(self, query, update, upsert=False):
        for doc in self.docs:
            if all(doc.get(k) == v for k, v in query.items()):
                doc.update(update["$set"])
                return
        if upsert:
            self.docs.append(dict(update["$set"]))

    def insert_many(self, docs):
        for d in docs:
            doc = dict(d)
            doc.setdefault("_id", f"fake-{len(self.docs)}")
            self.docs.append(doc)

    def find(self, query=None, projection=None):
        return _FakeCursor([dict(d) for d in self.docs])


class _FakeMongo:
    def __init__(self):
        self.cols = {}

    def __getitem__(self, name):
        return self.cols.setdefault(name, _FakeCollection())


def test_mongo_shaped_snapshot_round_trip():
    fake = _FakeMongo()
    rows = normalize_staging_records(ALPACA_RECORDS, CTRADER_RECORDS)
    with patch.object(ledger_mod, "_is_mongo", return_value=True), patch.object(
        ledger_mod, "_mongo_db", return_value=fake
    ):
        _snapshot(None, staging_records=rows)
        run = list_runs()[0]
        preds = {p["ticker"]: p for p in list_predictions()}
    assert run["staged_orders"] == rows
    assert preds["EURUSD"]["broker_status"] == "ALPACA SUBMITTED · CTRADER SUBMITTED"


def _overview_with(runs, artifacts):
    with patch.object(app_mod, "list_runs", return_value=runs), patch.object(
        app_mod, "load_fallback_artifacts", return_value=artifacts
    ), patch.object(app_mod, "list_predictions", return_value=[]):
        return app_mod.overview()


def test_overview_prefers_latest_run_records_over_local_file():
    run_rows = normalize_staging_records(ALPACA_RECORDS, CTRADER_RECORDS)
    file_rows = normalize_staging_records(ALPACA_RECORDS[:1], [])
    out = _overview_with(
        runs=[{"run_id": "run_x", "staged_orders": run_rows}],
        artifacts={
            "latest_brief_file": None,
            "latest_brief_text": "",
            "staged_orders": file_rows,
            "validation": None,
        },
    )
    assert out["staged_orders"] == run_rows
    assert out["staged_orders_source"] == "latest_run"


def test_overview_falls_back_to_local_file_then_honest_empty():
    file_rows = normalize_staging_records(ALPACA_RECORDS[:1], [])
    artifacts = {
        "latest_brief_file": None,
        "latest_brief_text": "",
        "staged_orders": file_rows,
        "validation": None,
    }
    # Latest run predates staging persistence (empty list).
    out = _overview_with(runs=[{"run_id": "run_old", "staged_orders": []}], artifacts=artifacts)
    assert out["staged_orders"] == file_rows
    assert out["staged_orders_source"] == "local_file"

    artifacts["staged_orders"] = []
    out = _overview_with(runs=[{"run_id": "run_x", "staged_orders": []}], artifacts=artifacts)
    assert out["staged_orders"] == []
    assert out["staged_orders_source"] == "latest_run"

    out = _overview_with(runs=[], artifacts=artifacts)
    assert out["staged_orders"] == []
    assert out["staged_orders_source"] == "none"


def test_template_has_no_cash_claims_and_honest_empty_state():
    html = (Path(__file__).resolve().parent.parent / "web" / "templates" / "index.html").read_text(
        encoding="utf-8"
    )
    assert "SITTING IN CASH" not in html
    assert "100% cash" not in html
    assert "Partially invested" not in html
    assert "NO STAGED RECORDS FROM LATEST RUN" in html
    # Prediction lifecycle displays as OPEN, dispatch status separate.
    assert 'if (s === "STAGED") return `<span class="tag tag-amber">OPEN</span>`;' in html
    assert "broker_status" in html
    # Exposure counts dispatched records only.
    assert 'o.status || "").toUpperCase() === "SUBMITTED"' in html


def test_normalize_coerces_passthrough_fields_to_str_or_none():
    """Numpy/datetime passthrough values must not break JSON-safety.

    A numpy int64 broker_order_id or datetime staged_at left as-is
    makes json.dumps raise, and the snapshot write is then skipped
    wholesale — the blotter loses the whole run, not just one field.
    """
    from datetime import datetime, timezone

    import numpy as np

    staged_at = datetime(2026, 12, 21, 13, 9, 28, tzinfo=timezone.utc)
    rows = normalize_staging_records(
        alpaca_records=[
            {
                "ticker": "EURUSD",
                "action": "BUY",
                "broker_symbol": "FXE",
                "status": "SUBMITTED",
                "broker_order_id": np.int64(12345),
                "entry_price": np.float64(1.07098),
                "quantity": np.int64(2742),
                "staged_at": staged_at,
                "staging_reason": None,
            }
        ],
        ctrader_records=[
            {
                "ticker": "EURUSD",
                "side": "BUY",
                "qty": np.float64(323000.0),
                "entry_price": 1.07098,
                "stop_loss": 1.06775,
                "take_profit": 1.07743,
                "status": "SUBMITTED",
                "reason": None,
                "broker_order_id": np.int64(67890),
                "staged_at": staged_at,
            }
        ],
    )
    json.dumps(rows)  # the contract that used to raise
    for row in rows:
        for field in ("broker_symbol", "reason", "broker_order_id", "staged_at"):
            assert row[field] is None or isinstance(row[field], str), (field, row[field])
    assert rows[0]["broker_order_id"] == "12345"
    assert rows[1]["broker_order_id"] == "67890"
    assert rows[0]["staged_at"] == staged_at.isoformat()
    assert rows[1]["staged_at"] == staged_at.isoformat()
    assert rows[0]["reason"] is None and rows[1]["reason"] is None


def test_ctrader_exception_records_reach_blotter_as_error_rows():
    """stage_orders raising must still produce per-blueprint rows.

    Previously the exception path recorded nothing and the blotter
    silently showed Alpaca rows only. Reason is the exception type
    name only — messages can carry endpoints/credentials.
    """
    import inspect
    from types import SimpleNamespace

    import scripts.run_pipeline as pipeline_mod

    orders = [
        SimpleNamespace(
            ticker="EURUSD", action="BUY", quantity=323000.0,
            entry_price=1.07098, stop_loss=1.06775, take_profit_1=1.07743,
        ),
        SimpleNamespace(
            ticker="XAUUSD", action="SELL", quantity=16.0,
            entry_price=3715.10, stop_loss=3781.03, take_profit_1=3583.24,
        ),
    ]
    exc = ConnectionError("dial tcp secret-endpoint.example:5035 refused")
    records = pipeline_mod._ctrader_failure_records(orders, "ERROR", type(exc).__name__)
    rows = normalize_staging_records(alpaca_records=[], ctrader_records=records)

    assert [(r["broker"], r["ticker"], r["status"], r["reason"]) for r in rows] == [
        ("CTRADER", "EURUSD", "ERROR", "ConnectionError"),
        ("CTRADER", "XAUUSD", "ERROR", "ConnectionError"),
    ]
    assert rows[0]["action"] == "BUY" and rows[1]["action"] == "SELL"
    assert rows[0]["position_units"] == 323000.0
    assert "secret-endpoint" not in json.dumps(rows)

    # The pipeline's exception path is wired to synthesize these
    # records (and the NOT_CONFIGURED path shares the same shape).
    src = inspect.getsource(pipeline_mod.run_overnight_pipeline)
    assert '_ctrader_failure_records(sized_trades, "ERROR", type(exc).__name__)' in src
    assert '_ctrader_failure_records(sized_trades, "NOT_CONFIGURED", c_why)' in src
