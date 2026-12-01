"""
FastAPI Live Dashboard & Prediction-vs-Reality Web Server.
Serves read-only market outlook, committee blueprints, paper status,
validation metrics, and Prediction vs. Reality ledger without exposing secrets.
"""

from __future__ import annotations

from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any, Dict, Optional

from fastapi import FastAPI, Query
from fastapi.responses import FileResponse, HTMLResponse, Response
from fastapi.staticfiles import StaticFiles

from config.settings import get_config
from web.alpaca_service import get_snapshot as get_alpaca_snapshot
from web.ctrader_service import get_snapshot as get_ctrader_snapshot
from web.ledger import (
    init_db,
    list_predictions,
    list_runs,
    load_all_validations,
    load_fallback_artifacts,
    resolve_pending_predictions,
)

BASE_DIR = Path(__file__).resolve().parent
TEMPLATES_DIR = BASE_DIR / "templates"
STATIC_DIR = BASE_DIR / "static"


@asynccontextmanager
async def _lifespan(app: FastAPI):
    init_db()
    yield


app = FastAPI(
    title="Multi-Agent Trading Desk",
    description="Live Overnight Market Outlook & Prediction vs. Reality Ledger",
    version="1.0.0",
    lifespan=_lifespan,
)

if STATIC_DIR.is_dir():
    app.mount("/static", StaticFiles(directory=STATIC_DIR), name="static")


@app.get("/favicon.ico", include_in_schema=False)
def favicon() -> Response:
    logo = STATIC_DIR / "logo.png"
    if logo.is_file():
        return FileResponse(logo, media_type="image/png")
    return Response(status_code=404)


@app.get("/", response_class=HTMLResponse)
@app.get("/history", response_class=HTMLResponse)
@app.get("/alpaca", response_class=HTMLResponse)
@app.get("/ctrader", response_class=HTMLResponse)
def index() -> HTMLResponse:
    html_path = TEMPLATES_DIR / "index.html"
    return HTMLResponse(content=html_path.read_text(encoding="utf-8"))


@app.get("/api/health")
def health() -> Dict[str, str]:
    return {"status": "ok"}


@app.get("/api/overview")
def overview() -> Dict[str, Any]:
    cfg = get_config()
    runs = list_runs(limit=5)
    artifacts = load_fallback_artifacts()
    preds = list_predictions(limit=100)

    resolved = [p for p in preds if p.get("status") == "RESOLVED"]
    wins = sum(1 for p in resolved if p.get("actual_outcome") == "WIN_TP" or (p.get("realized_pnl") or 0) > 0)
    win_rate = round((wins / len(resolved) * 100.0), 2) if resolved else None

    latest_run = runs[0] if runs else None

    return {
        "latest_run": latest_run,
        "latest_brief_file": artifacts["latest_brief_file"],
        "latest_brief_text": artifacts["latest_brief_text"],
        "staged_orders": artifacts["staged_orders"],
        "watchlist": cfg.default_tickers,
        "consensus_gate": cfg.kronos.min_consensus_pct,
        "risk_per_trade_pct": cfg.risk.max_risk_pct,
        "min_reward_to_risk": cfg.risk.min_reward_to_risk,
        "paper_mode": cfg.alpaca.paper,
        "live_stats": {
            "total_logged": len(preds),
            "resolved_count": len(resolved),
            "resolved_win_rate_pct": win_rate,
        },
    }


@app.get("/api/predictions")
def predictions(ticker: Optional[str] = Query(default=None), limit: int = Query(default=200, le=1000)) -> Dict[str, Any]:
    rows = list_predictions(limit=limit, ticker=ticker)
    return {
        "count": len(rows),
        "predictions": rows,
    }


@app.post("/api/resolve")
def resolve() -> Dict[str, Any]:
    resolved_count = resolve_pending_predictions()
    return {"resolved_now": resolved_count}


@app.get("/api/alpaca")
def alpaca(force: bool = Query(default=False)) -> Dict[str, Any]:
    """
    Alpaca paper-trading snapshot: account, positions, orders, fills,
    1M equity history and market clock. Returns {"available": false,
    "reason": ...} when keys are not configured or the broker errors —
    the dashboard renders an honest state either way.
    """
    return get_alpaca_snapshot(force=force)


@app.get("/api/ctrader")
def ctrader(force: bool = Query(default=False)) -> Dict[str, Any]:
    """
    cTrader demo-account snapshot: account, open positions with
    their live stop / take-profit, and pending orders for the real
    spot instruments (XAUUSD, EURUSD, ...). Returns
    {"available": false, "reason": ...} when the FIX credentials
    are not configured or the broker errors.
    """
    return get_ctrader_snapshot(force=force)


@app.get("/api/validation")
def validation() -> Dict[str, Any]:
    artifacts = load_fallback_artifacts()
    val = artifacts["validation"]
    if not val:
        return {"available": False}
    return {"available": True, "validation": val}


@app.get("/api/validations")
def all_validations() -> Dict[str, Any]:
    """Return all per-symbol validation tearsheets keyed by symbol."""
    data = load_all_validations()
    if not data:
        return {"available": False, "symbols": [], "validations": {}}
    return {"available": True, "symbols": sorted(data.keys()), "validations": data}
