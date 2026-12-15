"""
SQLite-backed Prediction vs. Reality Ledger for the Live Trading Desk Web App.

Stores immutable overnight prediction snapshots (macro regime, Kronos consensus,
committee blueprint) and resolves matured predictions against actual market bars
to compute Prediction vs. Reality accuracy and realized PnL.
"""

from __future__ import annotations

from contextlib import closing
import json
import os
import sqlite3
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from config.settings import get_config


def _mongo_uri(db_path: Optional[Path] = None) -> Optional[str]:
    if db_path is not None:
        return None
    uri = (os.getenv("MONGODB_URI") or os.getenv("MONGO_URL") or "").strip()
    # Handle accidental KEY=value copy-paste into secret/env fields
    for prefix in ("MONGODB_URI=", "MONGO_URL="):
        if uri.startswith(prefix):
            uri = uri[len(prefix):].strip()
    # Strip surrounding quotes that users sometimes accidentally include
    if len(uri) >= 2 and uri[0] in ('"', "'") and uri[-1] == uri[0]:
        uri = uri[1:-1].strip()
    # Validate scheme — fall back to SQLite if URI is malformed
    if uri and not (uri.startswith("mongodb://") or uri.startswith("mongodb+srv://")):
        import logging as _log
        _log.getLogger(__name__).warning(
            "MONGODB_URI does not start with 'mongodb://' or 'mongodb+srv://'. "
            "Falling back to SQLite."
        )
        return None
    return uri or None


def _is_mongo(db_path: Optional[Path] = None) -> bool:
    return _mongo_uri(db_path) is not None


def _mongo_db(db_path: Optional[Path] = None):
    from pymongo import MongoClient

    uri = _mongo_uri(db_path)
    client = MongoClient(uri, serverSelectionTimeoutMS=5000)
    explicit_db = os.getenv("MONGODB_DB", "").strip()
    if explicit_db:
        return client[explicit_db]
    return client.get_default_database(default="trading_desk")


def _database_url(db_path: Optional[Path] = None) -> Optional[str]:
    if db_path is not None:
        return None
    url = os.getenv("DATABASE_URL", "").strip()
    if not url:
        return None
    if url.startswith("postgres://"):
        url = "postgresql://" + url[len("postgres://") :]
    return url


def _is_postgres(db_path: Optional[Path] = None) -> bool:
    return _database_url(db_path) is not None


def _db_path() -> Path:
    cfg = get_config()
    cfg.data_dir.mkdir(parents=True, exist_ok=True)
    return cfg.data_dir / "predictions.db"


def _connect(db_path: Optional[Path] = None):
    url = _database_url(db_path)
    if url:
        import psycopg
        from psycopg.rows import dict_row

        return psycopg.connect(url, row_factory=dict_row)
    path = db_path or _db_path()
    conn = sqlite3.connect(path)
    conn.row_factory = sqlite3.Row
    return conn


def _q(sql: str, is_pg: bool) -> str:
    return sql.replace("?", "%s") if is_pg else sql


def init_db(db_path: Optional[Path] = None) -> Path:
    if _is_mongo(db_path):
        db = _mongo_db(db_path)
        db["pipeline_runs"].create_index("run_id", unique=True)
        db["predictions"].create_index([("timestamp_utc", -1)])
        db["predictions"].create_index([("ticker", 1), ("status", 1)])
        return Path("mongodb")

    is_pg = _is_postgres(db_path)
    path = db_path or (_db_path() if not is_pg else Path("postgresql"))
    pk_def = "SERIAL PRIMARY KEY" if is_pg else "INTEGER PRIMARY KEY AUTOINCREMENT"

    with closing(_connect(db_path)) as conn:
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS pipeline_runs (
                run_id TEXT PRIMARY KEY,
                timestamp_utc TEXT NOT NULL,
                market_regime TEXT NOT NULL,
                geopolitical_risk_score REAL NOT NULL,
                headlines_json TEXT NOT NULL,
                brief_text TEXT NOT NULL,
                fates_json TEXT
            )
            """
        )
        # Pre-fates databases lack the column; add it in place.
        if is_pg:
            row = conn.execute(
                "SELECT 1 FROM information_schema.columns "
                "WHERE table_name = 'pipeline_runs' AND column_name = 'fates_json'"
            ).fetchone()
            has_fates_col = row is not None
        else:
            cols = conn.execute("PRAGMA table_info(pipeline_runs)").fetchall()
            has_fates_col = any(c[1] == "fates_json" for c in cols)
        if not has_fates_col:
            conn.execute("ALTER TABLE pipeline_runs ADD COLUMN fates_json TEXT")
        conn.execute(
            f"""
            CREATE TABLE IF NOT EXISTS predictions (
                id {pk_def},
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


def _to_dict(obj: Any) -> Dict[str, Any]:
    if isinstance(obj, dict):
        return obj
    if hasattr(obj, "model_dump"):
        return obj.model_dump()
    if hasattr(obj, "dict"):
        return obj.dict()
    if hasattr(obj, "__dict__"):
        return dict(obj.__dict__)
    return {}


def record_pipeline_snapshot(
    market_regime: str,
    geopolitical_risk_score: float,
    headlines: List[str],
    brief_text: str,
    forecasts: List[Dict[str, Any]],
    orders: List[Any],
    horizon_hours: int = 12,
    timestamp_utc: Optional[str] = None,
    db_path: Optional[Path] = None,
    fates: Optional[List[Dict[str, Any]]] = None,
) -> str:
    """Persist an overnight pipeline run and all ticker predictions.

    ``fates`` is the per-ticker outcome list recorded at each
    pipeline stage (FORECAST_FAILED / FILTERED / VETOED /
    DISCARDED / SIZED + reason); stored on the run as ``fates``
    (additive field — older runs read back with an empty list).
    """
    init_db(db_path)
    ts = timestamp_utc or datetime.now(timezone.utc).isoformat()
    run_id = datetime.now(timezone.utc).strftime("run_%Y%m%d_%H%M%S")
    norm_orders = [_to_dict(o) for o in (orders or [])]
    order_by_ticker = {str(o.get("ticker", "")).upper(): o for o in norm_orders if o.get("ticker")}

    pred_docs: List[Dict[str, Any]] = []
    for fc_raw in (forecasts or []):
        fc = _to_dict(fc_raw)
        tkr = str(fc.get("ticker", "")).upper()
        ord_item = order_by_ticker.get(tkr, {})
        decision = str(ord_item.get("action") or ("HOLD" if not fc.get("passes_filter") else "HOLD"))
        pred_docs.append(
            {
                "run_id": run_id,
                "timestamp_utc": ts,
                "ticker": tkr,
                "horizon_hours": int(horizon_hours),
                "predicted_direction": str(fc.get("consensus_direction", "NEUTRAL")),
                "consensus_score": float(fc.get("consensus_score", 0.0)),
                "passes_filter": 1 if fc.get("passes_filter") else 0,
                "expected_return_pct": float(fc.get("expected_return_pct", 0.0)),
                "p10_price": fc.get("p10_price"),
                "p50_price": fc.get("p50_price"),
                "p90_price": fc.get("p90_price"),
                "decision": decision,
                "entry_price": ord_item.get("entry_price") or fc.get("last_close"),
                "stop_loss": ord_item.get("stop_loss"),
                "tp1": ord_item.get("take_profit_1"),
                "tp2": ord_item.get("take_profit_2"),
                "tp3": ord_item.get("take_profit_3"),
                "why_this_could_fail": ord_item.get("why_this_could_fail", ""),
                "status": "STAGED" if decision in ("BUY", "SELL") else "FILTERED",
            }
        )

    if _is_mongo(db_path):
        db = _mongo_db(db_path)
        db["pipeline_runs"].update_one(
            {"run_id": run_id},
            {
                "$set": {
                    "run_id": run_id,
                    "timestamp_utc": ts,
                    "market_regime": market_regime,
                    "geopolitical_risk_score": float(geopolitical_risk_score),
                    "headlines_json": json.dumps(headlines),
                    "brief_text": brief_text,
                    "fates_json": json.dumps(fates or []),
                }
            },
            upsert=True,
        )
        if pred_docs:
            db["predictions"].insert_many(pred_docs)
        return run_id

    is_pg = _is_postgres(db_path)
    with closing(_connect(db_path)) as conn:
        conn.execute(
            _q(
                """
                INSERT INTO pipeline_runs
                (run_id, timestamp_utc, market_regime, geopolitical_risk_score, headlines_json, brief_text, fates_json)
                VALUES (?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(run_id) DO UPDATE SET
                    timestamp_utc = excluded.timestamp_utc,
                    market_regime = excluded.market_regime,
                    geopolitical_risk_score = excluded.geopolitical_risk_score,
                    headlines_json = excluded.headlines_json,
                    brief_text = excluded.brief_text,
                    fates_json = excluded.fates_json
                """,
                is_pg,
            ),
            (
                run_id,
                ts,
                market_regime,
                float(geopolitical_risk_score),
                json.dumps(headlines),
                brief_text,
                json.dumps(fates or []),
            ),
        )
        for doc in pred_docs:
            conn.execute(
                _q(
                    """
                    INSERT INTO predictions (
                        run_id, timestamp_utc, ticker, horizon_hours, predicted_direction,
                        consensus_score, passes_filter, expected_return_pct,
                        p10_price, p50_price, p90_price, decision,
                        entry_price, stop_loss, tp1, tp2, tp3, why_this_could_fail, status
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    is_pg,
                ),
                (
                    doc["run_id"],
                    doc["timestamp_utc"],
                    doc["ticker"],
                    doc["horizon_hours"],
                    doc["predicted_direction"],
                    doc["consensus_score"],
                    doc["passes_filter"],
                    doc["expected_return_pct"],
                    doc["p10_price"],
                    doc["p50_price"],
                    doc["p90_price"],
                    doc["decision"],
                    doc["entry_price"],
                    doc["stop_loss"],
                    doc["tp1"],
                    doc["tp2"],
                    doc["tp3"],
                    doc["why_this_could_fail"],
                    doc["status"],
                ),
            )
        conn.commit()
    return run_id


def list_runs(limit: int = 10, db_path: Optional[Path] = None) -> List[Dict[str, Any]]:
    init_db(db_path)
    if _is_mongo(db_path):
        db = _mongo_db(db_path)
        rows = list(db["pipeline_runs"].find({}, {"_id": 0}).sort("timestamp_utc", -1).limit(int(limit)))
    else:
        is_pg = _is_postgres(db_path)
        with closing(_connect(db_path)) as conn:
            rows = conn.execute(
                _q("SELECT * FROM pipeline_runs ORDER BY timestamp_utc DESC LIMIT ?", is_pg), (int(limit),)
            ).fetchall()
    out = []
    for r in rows:
        d = dict(r)
        try:
            d["headlines"] = json.loads(d.pop("headlines_json", "[]"))
        except Exception:
            d["headlines"] = []
        try:
            d["fates"] = json.loads(d.pop("fates_json", None) or "[]")
        except Exception:
            d["fates"] = []
        out.append(d)
    return out


def list_predictions(limit: int = 200, ticker: Optional[str] = None, db_path: Optional[Path] = None) -> List[Dict[str, Any]]:
    init_db(db_path)
    if _is_mongo(db_path):
        db = _mongo_db(db_path)
        query = {"ticker": ticker.upper()} if ticker else {}
        docs = list(db["predictions"].find(query).sort([("timestamp_utc", -1), ("_id", -1)]).limit(int(limit)))
        for d in docs:
            d["id"] = str(d.pop("_id"))
        return docs

    is_pg = _is_postgres(db_path)
    with closing(_connect(db_path)) as conn:
        if ticker:
            rows = conn.execute(
                _q("SELECT * FROM predictions WHERE ticker = ? ORDER BY timestamp_utc DESC, id DESC LIMIT ?", is_pg),
                (ticker.upper(), int(limit)),
            ).fetchall()
        else:
            rows = conn.execute(
                _q("SELECT * FROM predictions ORDER BY timestamp_utc DESC, id DESC LIMIT ?", is_pg),
                (int(limit),),
            ).fetchall()
    return [dict(r) for r in rows]


def _evaluate_prediction_outcome(row: Dict[str, Any], bars: Any) -> Tuple[float, str, float]:
    """Evaluate a matured prediction against actual OHLC bars."""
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
    return round(exit_price, 5), outcome, round(pnl_pct, 4)


def resolve_pending_predictions(db_path: Optional[Path] = None) -> int:
    """
    Resolve matured STAGED predictions against actual market bars (Dukascopy/yfinance).
    Returns number of predictions newly resolved.
    """
    from modules.backtester.data_loader import SYMBOL_TO_DUKASCOPY, load_historical_data

    init_db(db_path)
    now = datetime.now(timezone.utc)
    resolved_count = 0

    def _fetch_bars(row: Dict[str, Any]):
        entry_dt = datetime.fromisoformat(row["timestamp_utc"].replace("Z", "+00:00"))
        horizon_end = entry_dt + timedelta(hours=int(row["horizon_hours"]))
        if now < horizon_end + timedelta(hours=1):
            return None
        ticker = str(row["ticker"]).upper()
        if ticker not in SYMBOL_TO_DUKASCOPY:
            return None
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
            return None
        return None if bars.empty else bars

    if _is_mongo(db_path):
        db = _mongo_db(db_path)
        pending = list(db["predictions"].find({"status": "STAGED", "decision": {"$in": ["BUY", "SELL"]}}))
        for row in pending:
            bars = _fetch_bars(row)
            if bars is None:
                continue
            exit_px, outcome, pnl_pct = _evaluate_prediction_outcome(row, bars)
            db["predictions"].update_one(
                {"_id": row["_id"]},
                {
                    "$set": {
                        "status": "RESOLVED",
                        "actual_exit_price": exit_px,
                        "actual_outcome": outcome,
                        "realized_pnl": pnl_pct,
                        "resolved_at_utc": now.isoformat(),
                    }
                },
            )
            resolved_count += 1
        return resolved_count

    is_pg = _is_postgres(db_path)
    with closing(_connect(db_path)) as conn:
        pending = conn.execute(
            "SELECT * FROM predictions WHERE status = 'STAGED' AND decision IN ('BUY', 'SELL')"
        ).fetchall()

        for row_raw in pending:
            row = dict(row_raw)
            bars = _fetch_bars(row)
            if bars is None:
                continue
            exit_px, outcome, pnl_pct = _evaluate_prediction_outcome(row, bars)
            conn.execute(
                _q(
                    """
                    UPDATE predictions
                    SET status = 'RESOLVED',
                        actual_exit_price = ?,
                        actual_outcome = ?,
                        realized_pnl = ?,
                        resolved_at_utc = ?
                    WHERE id = ?
                    """,
                    is_pg,
                ),
                (exit_px, outcome, pnl_pct, now.isoformat(), row["id"]),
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
    if not val_files:
        bundled_val = Path(__file__).resolve().parent / "static_validation.json"
        if bundled_val.exists():
            val_files = [bundled_val]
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


def load_all_validations() -> Dict[str, Any]:
    """
    Load all per-symbol validation reports.

    Priority per symbol (best IS profit factor wins when multiple runs exist):
      1. data_dir/validation_<SYM>_*.json  (live data files, gitignored)
      2. web/static_validations/<SYM>.json  (bundled snapshots, committed)
      3. web/static_validation.json         (legacy single-file bundle)

    Returns a dict: { "XAUUSD": {...}, "EURUSD": {...}, ... }
    """
    cfg = get_config()
    data_dir = cfg.data_dir
    static_dir = Path(__file__).resolve().parent / "static_validations"

    result: Dict[str, Any] = {}

    # --- 1. Live data files ---
    by_symbol: Dict[str, List[Path]] = {}
    for f in data_dir.glob("validation_*.json"):
        parts = f.stem.split("_")          # validation_XAUUSD_20261128_173210
        if len(parts) >= 2:
            sym = parts[1].upper()
            by_symbol.setdefault(sym, []).append(f)

    for sym, files in by_symbol.items():
        best: Optional[Dict[str, Any]] = None
        best_pf = -1.0
        for f in sorted(files, reverse=True):
            try:
                d = json.loads(f.read_text(encoding="utf-8"))
                pf = float(d.get("in_sample", {}).get("profit_factor") or -1)
                if pf > best_pf:
                    best_pf = pf
                    best = d
            except Exception:
                pass
        if best:
            result[sym] = best

    # --- 2. Static bundle dir (committed, one file per symbol) ---
    if static_dir.exists():
        for f in static_dir.glob("*.json"):
            sym = f.stem.upper()
            if sym not in result:
                try:
                    result[sym] = json.loads(f.read_text(encoding="utf-8"))
                except Exception:
                    pass

    # --- 3. Legacy single-file fallback (backward compat) ---
    legacy = Path(__file__).resolve().parent / "static_validation.json"
    if legacy.exists() and not result:
        try:
            d = json.loads(legacy.read_text(encoding="utf-8"))
            sym = str(d.get("symbol", "XAUUSD")).upper()
            result[sym] = d
        except Exception:
            pass

    return result
