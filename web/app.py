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
from web.ctrader_service import build_auth_url, exchange_code, list_accounts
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

    # Blotter rows come from the latest run's persisted dispatch
    # records (shared ledger). The local staged_bracket_orders.json
    # is only a fallback for a pipeline that ran on this host — in
    # the CI/watchdog era that file never reaches Railway, and
    # serving it made the blotter structurally always empty.
    run_staged = (latest_run or {}).get("staged_orders") or []
    if run_staged:
        staged_orders, staged_source = run_staged, "latest_run"
    elif artifacts["staged_orders"]:
        staged_orders, staged_source = artifacts["staged_orders"], "local_file"
    else:
        staged_orders = []
        staged_source = "latest_run" if latest_run else "none"

    return {
        "latest_run": latest_run,
        "latest_brief_file": artifacts["latest_brief_file"],
        "latest_brief_text": artifacts["latest_brief_text"],
        "staged_orders": staged_orders,
        "staged_orders_source": staged_source,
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
    {"available": false, "reason": ...} when the Open API app is
    not configured/authorized or the broker errors.
    """
    return get_ctrader_snapshot(force=force)


@app.get("/ctrader/connect")
def ctrader_connect():
    """Start the one-time cTrader OAuth approval: redirect the
    account holder to Spotware's granting-access page."""
    from fastapi.responses import RedirectResponse

    url = build_auth_url()
    if not url:
        return HTMLResponse(
            "<h1>cTrader app not configured</h1><p>Add CTRADER_CLIENT_ID and "
            "CTRADER_CLIENT_SECRET to the server environment first.</p>",
            status_code=503,
        )
    return RedirectResponse(url, status_code=307)


@app.get("/ctrader/callback", response_class=HTMLResponse)
def ctrader_callback(code: Optional[str] = Query(default=None), error: Optional[str] = Query(default=None)) -> HTMLResponse:
    """OAuth landing page: exchange the authorization code, persist
    the (rotating) refresh token server-side, and tell the account
    holder exactly what, if anything, is left to do."""
    import html as _html

    def page(body: str, status: int = 200) -> HTMLResponse:
        return HTMLResponse(
            "<!doctype html><html><head><meta charset='utf-8'>"
            "<title>MATD · cTrader connect</title>"
            "<style>body{background:#0a0c0e;color:#d7dce2;font-family:monospace;"
            "max-width:760px;margin:40px auto;padding:0 16px;line-height:1.7}"
            "code{background:#14181c;padding:2px 6px}b{color:#f5b93f}</style>"
            f"</head><body>{body}</body></html>",
            status_code=status,
            headers={"Cache-Control": "no-store"},
        )

    if error:
        return page(f"<h1>Authorization declined</h1><p>Spotware returned: <code>{_html.escape(error)}</code>. Nothing was connected. You can retry from the F4 tab.</p>", status=400)
    if not code:
        return page("<h1>No authorization code</h1><p>This page only works as the landing page of the cTrader approval flow. Start from <b>/ctrader/connect</b>.</p>", status=400)
    try:
        result = exchange_code(code)
    except Exception:
        return page("<h1>Token exchange failed</h1><p>The authorization code could not be exchanged. Codes expire after one minute — restart the flow from <b>/ctrader/connect</b> and approve promptly.</p>", status=502)
    accounts_html = ""
    try:
        accounts = list_accounts(result["access_token"])
        rows = "".join(
            f"<li>Login <b>{_html.escape(str(a['login']))}</b> · {'LIVE' if a['is_live'] else 'DEMO'} · account id <code>{a['ctid']}</code></li>"
            for a in accounts
        )
        accounts_html = f"<p>Accounts now visible to the desk:</p><ul>{rows}</ul>"
    except Exception:
        accounts_html = "<p>(Could not list accounts just now — the F4 tab will show the account once it loads.)</p>"
    if result.get("refresh_saved"):
        return page(f"<h1>cTrader connected</h1><p>The refresh token is stored server-side and rotates automatically. {accounts_html}</p><p>Open the <b>F4 · CTRADER</b> tab on the dashboard — it should now be live.</p>")
    return page(f"<h1>Connected, but the token could not be saved</h1><p>The authorization worked, but MongoDB is not reachable from this server, so the rotating refresh token could not be persisted. Check MONGODB_URI on the server, then re-approve from <b>/ctrader/connect</b>.</p>{accounts_html}", status=502)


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
