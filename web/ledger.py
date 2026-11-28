"""
SQLite-backed Prediction vs. Reality Ledger for the Live Trading Desk Web App.

Stores immutable overnight prediction snapshots (macro regime, Kronos consensus,
committee blueprint) and resolves matured predictions against actual market bars
to compute Prediction vs. Reality accuracy and realized PnL.
"""

from __future__ import annotations

from contextlib import closing
import json
import sqlite3
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional

from config.settings import get_config


def _db_path() -> Path:
    cfg = get_config()
    cfg.data_dir.mkdir(parents=True, exist_ok=True)
    return cfg.data_dir / "predictions.db"


def init_db(db_path: Optional[Path] = None) -> Path:
    path = db_path or _db_path()
    with closing(sqlite3.connect(path)) as conn:
        with conn:
            conn.execute(
            """
            CREATE TABLE IF NOT EXISTS pipeline_runs (
                run_id TEXT PRIMARY KEY,
                timestamp_utc TEXT NOT NULL,
                market_regime TEXT NOT NULL,
                geopolitical_risk_score REAL NOT NULL,
                headlines_json TEXT NOT NULL,
                brief_text TEXT NOT NULL
            )
            """
        )
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS predictions (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                run_id TEXT NOT NULL,
                timestamp_utc TEXT NOT NULL,
                ticker TEXT NOT NULL,
                horizon_hours INTEGER NOT NULL DEFAULT 12,
                predicted_direction TEXT NOT NULL,
                consensus_score REAL NOT NULL,
                passes_filter INTEGER NOT NULL,
                expected_return_pct REAL NOT NULL,
                p10_price REAL,
                p50_price REAL,
                p90_price REAL,
                decision TEXT NOT NULL,
                entry_price REAL,
                stop_loss REAL,
                tp1 REAL,
                tp2 REAL,
                tp3 REAL,
                why_this_could_fail TEXT,
                status TEXT NOT NULL DEFAULT 'PENDING',
                actual_exit_price REAL,
                actual_outcome TEXT,
                realized_pnl REAL,
                resolved_at_utc TEXT
            )
            """
        )
        conn.commit()
    return path


def record_pipeline_snapshot(
    market_regime: str,
    geopolitical_risk_score: float,
    headlines: List[str],
    brief_text: str,
    forecasts: List[Dict[str, Any]],
    orders: List[Dict[str, Any]],
    horizon_hours: int = 12,
    timestamp_utc: Optional[str] = None,
    db_path: Optional[Path] = None,
) -> str:
    """Persist an overnight pipeline run and all ticker predictions."""
    path = init_db(db_path)
    ts = timestamp_utc or datetime.now(timezone.utc).isoformat()
    run_id = datetime.now(timezone.utc).strftime("run_%Y%m%d_%H%M%S")
    order_by_ticker = {str(o.get("ticker", "")).upper(): o for o in orders}

    with closing(sqlite3.connect(path)) as conn:
        conn.execute(
            """
            INSERT OR REPLACE INTO pipeline_runs
            (run_id, timestamp_utc, market_regime, geopolitical_risk_score, headlines_json, brief_text)
            VALUES (?, ?, ?, ?, ?, ?)
            """,
            (run_id, ts, market_regime, float(geopolitical_risk_score), json.dumps(headlines), brief_text),
        )
        for fc in forecasts:
            tkr = str(fc.get("ticker", "")).upper()
            ord_item = order_by_ticker.get(tkr, {})
            decision = str(ord_item.get("action") or ("HOLD" if not fc.get("passes_filter") else "HOLD"))
            conn.execute(
                """
                INSERT INTO predictions (
                    run_id, timestamp_utc, ticker, horizon_hours, predicted_direction,
                    consensus_score, passes_filter, expected_return_pct,
                    p10_price, p50_price, p90_price, decision,
                    entry_price, stop_loss, tp1, tp2, tp3, why_this_could_fail, status
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    run_id,
                    ts,
                    tkr,
                    int(horizon_hours),
                    str(fc.get("consensus_direction", "NEUTRAL")),
                    float(fc.get("consensus_score", 0.0)),
                    1 if fc.get("passes_filter") else 0,
                    float(fc.get("expected_return_pct", 0.0)),
                    fc.get("p10_price"),
                    fc.get("p50_price"),
                    fc.get("p90_price"),
                    decision,
                    ord_item.get("entry_price") or fc.get("last_close"),
                    ord_item.get("stop_loss"),
                    ord_item.get("take_profit_1"),
                    ord_item.get("take_profit_2"),
                    ord_item.get("take_profit_3"),
                    ord_item.get("why_this_could_fail", ""),
                    "STAGED" if decision in ("BUY", "SELL") else "FILTERED",
                ),
            )
        conn.commit()
    return run_id


def list_runs(limit: int = 10, db_path: Optional[Path] = None) -> List[Dict[str, Any]]:
    path = init_db(db_path)
    with closing(sqlite3.connect(path)) as conn:
        conn.row_factory = sqlite3.Row
        rows = conn.execute(
            "SELECT * FROM pipeline_runs ORDER BY timestamp_utc DESC LIMIT ?", (int(limit),)
        ).fetchall()
    out = []
    for r in rows:
        d = dict(r)
        try:
            d["headlines"] = json.loads(d.pop("headlines_json", "[]"))
        except Exception:
            d["headlines"] = []
        out.append(d)
    return out


def list_predictions(limit: int = 200, ticker: Optional[str] = None, db_path: Optional[Path] = None) -> List[Dict[str, Any]]:
    path = init_db(db_path)
    with closing(sqlite3.connect(path)) as conn:
        conn.row_factory = sqlite3.Row
        if ticker:
            rows = conn.execute(
                "SELECT * FROM predictions WHERE ticker = ? ORDER BY timestamp_utc DESC, id DESC LIMIT ?",
                (ticker.upper(), int(limit)),
            ).fetchall()
        else:
            rows = conn.execute(
                "SELECT * FROM predictions ORDER BY timestamp_utc DESC, id DESC LIMIT ?",
                (int(limit),),
            ).fetchall()
    return [dict(r) for r in rows]


def resolve_pending_predictions(db_path: Optional[Path] = None) -> int:
    """
    Resolve matured STAGED predictions against actual market bars (Dukascopy/yfinance).
    Returns number of predictions newly resolved.
    """
    from modules.backtester.data_loader import SYMBOL_TO_DUKASCOPY, load_historical_data

    path = init_db(db_path)
    now = datetime.now(timezone.utc)
    resolved_count = 0

    with closing(sqlite3.connect(path)) as conn:
        conn.row_factory = sqlite3.Row
        pending = conn.execute(
            "SELECT * FROM predictions WHERE status = 'STAGED' AND decision IN ('BUY', 'SELL')"
        ).fetchall()

        for row in pending:
            entry_dt = datetime.fromisoformat(row["timestamp_utc"].replace("Z", "+00:00"))
            horizon_end = entry_dt + timedelta(hours=int(row["horizon_hours"]))
            if now < horizon_end + timedelta(hours=1):
                continue

            ticker = str(row["ticker"]).upper()
            if ticker not in SYMBOL_TO_DUKASCOPY:
                continue

            try:
                bars = load_historical_data(
                    symbol=ticker,
                    start_utc=entry_dt,
                    end_utc=horizon_end,
                    timeframe="1h",
                    use_cache=True,
                    allow_synthetic=False,
                )
            except Exception:
                continue

            if bars.empty:
                continue

            entry = float(row["entry_price"] or bars["open"].iloc[0])
            sl = row["stop_loss"]
            tp1 = row["tp1"]
            action = row["decision"]
            outcome = "TIMEOUT"
            exit_price = float(bars["close"].iloc[-1])

            for _, bar in bars.iterrows():
                hi = float(bar["high"])
                lo = float(bar["low"])
                if action == "BUY":
                    if sl is not None and lo <= float(sl):
                        outcome = "LOSS_SL"
                        exit_price = float(sl)
                        break
                    if tp1 is not None and hi >= float(tp1):
                        outcome = "WIN_TP"
                        exit_price = float(tp1)
                        break
                elif action == "SELL":
                    if sl is not None and hi >= float(sl):
                        outcome = "LOSS_SL"
                        exit_price = float(sl)
                        break
                    if tp1 is not None and lo <= float(tp1):
                        outcome = "WIN_TP"
                        exit_price = float(tp1)
                        break

            pnl_pct = ((exit_price - entry) / entry * 100.0) if action == "BUY" else ((entry - exit_price) / entry * 100.0)
            conn.execute(
                """
                UPDATE predictions
                SET status = 'RESOLVED',
                    actual_exit_price = ?,
                    actual_outcome = ?,
                    realized_pnl = ?,
                    resolved_at_utc = ?
                WHERE id = ?
                """,
                (round(exit_price, 5), outcome, round(pnl_pct, 4), now.isoformat(), row["id"]),
            )
            resolved_count += 1
        conn.commit()

    return resolved_count


def load_fallback_artifacts() -> Dict[str, Any]:
    """Read latest morning_brief_*.txt, staged_bracket_orders.json, and validation_*.json from data_dir."""
    cfg = get_config()
    data_dir = cfg.data_dir

    briefs = sorted(data_dir.glob("morning_brief_*.txt"), reverse=True)
    brief_text = briefs[0].read_text(encoding="utf-8", errors="ignore") if briefs else ""
    brief_name = briefs[0].name if briefs else None

    staged_file = data_dir / "staged_bracket_orders.json"
    staged_orders: List[Dict[str, Any]] = []
    if staged_file.exists():
        try:
            staged_orders = json.loads(staged_file.read_text(encoding="utf-8"))
        except Exception:
            staged_orders = []

    val_files = sorted(data_dir.glob("validation_*.json"), reverse=True)
    validation_data: Optional[Dict[str, Any]] = None
    if val_files:
        try:
            validation_data = json.loads(val_files[0].read_text(encoding="utf-8"))
        except Exception:
            validation_data = None

    return {
        "latest_brief_file": brief_name,
        "latest_brief_text": brief_text,
        "staged_orders": staged_orders,
        "validation": validation_data,
    }
