"""
cTrader demo-account snapshot service for the web dashboard (F4).

Read-only companion to the Alpaca view: shows the desk's cTrader
*demo* account (e.g. IC Markets) — an account that trades the real
spot instruments the strategy was backtested on (XAUUSD, EURUSD,
GBPUSD, USDJPY) instead of ETF proxies. cTrader demo accounts and
Open API access are free.

Protocol notes (Spotware Open API):
- Data flows over TLS protobuf sockets (demo.ctraderapi.com:5035),
  framed as length-prefixed ProtoMessage envelopes. The generated
  message stubs are vendored under web/ctrader_proto/ from
  Spotware's official OpenApiPy project.
- Auth is OAuth 2.0: the account holder creates an Open API app,
  approves it once via /ctrader/connect, and the resulting refresh
  token is stored server-side. Access tokens live ~30 days.
- IMPORTANT: every token refresh ROTATES the refresh token (the old
  one is invalidated), so the current refresh token is persisted to
  the desk's MongoDB (collection "ctrader_auth"); the
  CTRADER_REFRESH_TOKEN env var is only the initial seed.

Design rules (same as the other broker services):
- Credentials come only from env (CTRADER_CLIENT_ID /
  CTRADER_CLIENT_SECRET / CTRADER_REFRESH_TOKEN or
  CTRADER_ACCESS_TOKEN / CTRADER_ACCOUNT_ID / CTRADER_ENVIRONMENT).
  Nothing is logged; no secret ever leaves this module.
- Unconfigured / unauthorized states are reported honestly as
  {"available": False, "reason": ...}; no fake data, ever.
- Nothing polls cTrader server-side; refreshes are driven by open
  dashboard pages only, with a short cache (small hosting plan).
  Snapshot fetches are serialized, and a failed fetch serves the
  last good snapshot marked "stale" instead of blanking the page.
- The same module backs the execution desk
  (modules/execution/ctrader_execution.py) via open_trading_session():
  OAuth tokens are shared with the dashboard, so the pipeline and
  F4 always act on the same authorized account.
"""

from __future__ import annotations

import logging
import os
import socket
import ssl
import struct
import threading
import time
import uuid
from datetime import datetime, timezone
from typing import Any, Callable, Dict, Iterable, List, Optional, Tuple
from urllib.parse import urlencode

import requests

from web.ctrader_proto import OpenApiCommonMessages_pb2 as _common
from web.ctrader_proto import OpenApiCommonModelMessages_pb2 as _common_model
from web.ctrader_proto import OpenApiMessages_pb2 as _oa
from web.ctrader_proto import OpenApiModelMessages_pb2 as _oam

logger = logging.getLogger(__name__)

CORE_TTL_SECONDS = 30.0

TOKEN_URL = "https://openapi.ctrader.com/apps/token"
AUTH_URL = "https://id.ctrader.com/my/settings/openapi/grantingaccess/"
DEFAULT_REDIRECT_URI = "https://matd.up.railway.app/ctrader/callback"
_HOSTS = {"demo": ("demo.ctraderapi.com", 5035), "live": ("live.ctraderapi.com", 5035)}

_cache: Dict[str, Any] = {"at": 0.0, "data": None}
_last_good: Optional[Dict[str, Any]] = None
_fetch_lock = threading.Lock()
_token_cache: Dict[str, Any] = {"access": None, "expires_at": 0.0}


class _CTraderError(Exception):
    def __init__(self, reason: str, code: Optional[str] = None):
        super().__init__(reason)
        self.reason = reason  # auth_failed / unreachable / error
        self.code = code


# ---------------------------------------------------------------------------
# Config + token handling
# ---------------------------------------------------------------------------

def _env(name: str) -> Optional[str]:
    v = os.environ.get(name)
    return v.strip() if v and v.strip() else None


def _config() -> Dict[str, Optional[str]]:
    return {
        "client_id": _env("CTRADER_CLIENT_ID"),
        "client_secret": _env("CTRADER_CLIENT_SECRET"),
        "account_id": _env("CTRADER_ACCOUNT_ID"),
        "environment": (_env("CTRADER_ENVIRONMENT") or "demo").lower(),
    }


def redirect_uri() -> str:
    return _env("CTRADER_REDIRECT_URI") or DEFAULT_REDIRECT_URI


def build_auth_url() -> Optional[str]:
    """The Spotware granting-access URL Abu approves once, or None
    when the app credentials are not configured on the server."""
    cfg = _config()
    if not cfg["client_id"]:
        return None
    params = {
        "client_id": cfg["client_id"],
        "redirect_uri": redirect_uri(),
        "scope": "trading",
        "product": "web",
    }
    return f"{AUTH_URL}?{urlencode(params)}"


def _mongo_collection():
    """The desk's MongoDB, or None when unavailable. Used only to
    persist the rotated cTrader refresh token.

    Deliberately reuses the ledger's Mongo helpers (web/ledger.py)
    so this path inherits the exact behaviour the ledger runs in
    production: the env URI is sanitized first (an accidental
    leading "MONGODB_URI="/"MONGO_URL=" prefix and surrounding
    quotes are stripped, the scheme is validated) and the database
    resolves via get_default_database(default="trading_desk"), so a
    URI without a database name still works when MONGODB_DB is
    unset. The import is lazy — ledger imports only config.settings
    at module level, but keeping it inside the call also matches the
    lazy pymongo import this function has always used and keeps
    this module importable on its own. Only the exception TYPE is
    logged on failure: never the URI or any credential."""
    try:
        from web.ledger import _mongo_db, _mongo_uri

        if _mongo_uri() is None:
            return None
        return _mongo_db()["ctrader_auth"]
    except Exception as exc:
        logger.warning(
            "cTrader refresh-token store unavailable: MongoDB access failed (%s)",
            type(exc).__name__,
        )
        return None


def _load_refresh_token() -> Optional[str]:
    coll = _mongo_collection()
    if coll is not None:
        try:
            doc = coll.find_one({"_id": "refresh_token"})
            if doc and doc.get("token"):
                return str(doc["token"])
        except Exception:
            pass
    return _env("CTRADER_REFRESH_TOKEN")


def _save_refresh_token(token: str) -> bool:
    coll = _mongo_collection()
    if coll is None:
        return False
    try:
        coll.update_one(
            {"_id": "refresh_token"},
            {"$set": {"token": token, "updated_at": datetime.now(timezone.utc)}},
            upsert=True,
        )
        return True
    except Exception as exc:
        logger.warning(
            "cTrader refresh token could not be saved: MongoDB write failed (%s)",
            type(exc).__name__,
        )
        return False


def _token_request(params: Dict[str, str]) -> Dict[str, Any]:
    cfg = _config()
    full = {
        **params,
        "client_id": cfg["client_id"] or "",
        "client_secret": cfg["client_secret"] or "",
    }
    try:
        resp = requests.get(TOKEN_URL, params=full, timeout=10.0, headers={"Accept": "application/json"})
    except requests.RequestException as exc:
        raise _CTraderError("unreachable") from exc
    try:
        data = resp.json()
    except ValueError:
        data = {}
    if resp.status_code != 200 or not data.get("accessToken"):
        raise _CTraderError("auth_failed", code=str(data.get("errorCode") or resp.status_code))
    return data


def exchange_code(code: str) -> Dict[str, Any]:
    """Exchange an OAuth authorization code for tokens (used by the
    /ctrader/callback route). Persists the refresh token; returns a
    small summary including whether persistence succeeded."""
    data = _token_request(
        {"grant_type": "authorization_code", "code": code, "redirect_uri": redirect_uri()}
    )
    saved = False
    if data.get("refreshToken"):
        saved = _save_refresh_token(str(data["refreshToken"]))
    _token_cache["access"] = data.get("accessToken")
    _token_cache["expires_at"] = time.time() + float(data.get("expiresIn") or 2628000) - 120
    return {"access_token": data.get("accessToken"), "refresh_saved": saved}


def get_access_token(force: bool = False) -> Optional[str]:
    """Current access token: env override, memory cache, or a refresh
    (which rotates and re-persists the refresh token)."""
    direct = _env("CTRADER_ACCESS_TOKEN")
    if direct:
        return direct
    now = time.time()
    if not force and _token_cache["access"] and now < float(_token_cache["expires_at"]):
        return str(_token_cache["access"])
    refresh = _load_refresh_token()
    if not refresh:
        return None
    data = _token_request({"grant_type": "refresh_token", "refresh_token": refresh})
    if data.get("refreshToken"):
        if not _save_refresh_token(str(data["refreshToken"])):
            # This refresh just invalidated the previous refresh
            # token. If the rotated token is not persisted, every
            # other process (the dashboard, the next pipeline run)
            # is stranded holding a consumed token and fails auth
            # until Connect is repeated — so a failed save must be
            # loud, never silent. (The token value is never logged.)
            logger.warning(
                "cTrader refresh token rotated but the new token could NOT be persisted; "
                "other processes will fail authentication until the token store is reachable"
            )
    _token_cache["access"] = data.get("accessToken")
    _token_cache["expires_at"] = now + float(data.get("expiresIn") or 2628000) - 120
    return str(data["accessToken"])


# ---------------------------------------------------------------------------
# Protobuf socket session
# ---------------------------------------------------------------------------

_RES_CLASSES = {
    _oam.ProtoOAPayloadType.Value("PROTO_OA_APPLICATION_AUTH_RES"): _oa.ProtoOAApplicationAuthRes,
    _oam.ProtoOAPayloadType.Value("PROTO_OA_GET_ACCOUNTS_BY_ACCESS_TOKEN_RES"): _oa.ProtoOAGetAccountListByAccessTokenRes,
    _oam.ProtoOAPayloadType.Value("PROTO_OA_ACCOUNT_AUTH_RES"): _oa.ProtoOAAccountAuthRes,
    _oam.ProtoOAPayloadType.Value("PROTO_OA_TRADER_RES"): _oa.ProtoOATraderRes,
    _oam.ProtoOAPayloadType.Value("PROTO_OA_RECONCILE_RES"): _oa.ProtoOAReconcileRes,
    _oam.ProtoOAPayloadType.Value("PROTO_OA_SYMBOLS_LIST_RES"): _oa.ProtoOASymbolsListRes,
    _oam.ProtoOAPayloadType.Value("PROTO_OA_SYMBOL_BY_ID_RES"): _oa.ProtoOASymbolByIdRes,
    _oam.ProtoOAPayloadType.Value("PROTO_OA_ASSET_LIST_RES"): _oa.ProtoOAAssetListRes,
    _oam.ProtoOAPayloadType.Value("PROTO_OA_GET_POSITION_UNREALIZED_PNL_RES"): _oa.ProtoOAGetPositionUnrealizedPnLRes,
    _oam.ProtoOAPayloadType.Value("PROTO_OA_SUBSCRIBE_SPOTS_RES"): _oa.ProtoOASubscribeSpotsRes,
    _oam.ProtoOAPayloadType.Value("PROTO_OA_UNSUBSCRIBE_SPOTS_RES"): _oa.ProtoOAUnsubscribeSpotsRes,
}
_SPOT_EVENT_TYPE = _oam.ProtoOAPayloadType.Value("PROTO_OA_SPOT_EVENT")
_OA_ERROR_TYPE = _oam.ProtoOAPayloadType.Value("PROTO_OA_ERROR_RES")
_COMMON_ERROR_TYPE = _common_model.ProtoPayloadType.Value("ERROR_RES")
_EXEC_EVENT_TYPE = _oam.ProtoOAPayloadType.Value("PROTO_OA_EXECUTION_EVENT")
_ORDER_ERROR_TYPE = _oam.ProtoOAPayloadType.Value("PROTO_OA_ORDER_ERROR_EVENT")


class _Session:
    """One short-lived TLS protobuf session. Requests are correlated
    by clientMsgId; spot events arriving at any time are stashed."""

    def __init__(self, host: str, port: int):
        ctx = ssl.create_default_context()
        raw = socket.create_connection((host, port), timeout=10.0)
        self._sock = ctx.wrap_socket(raw, server_hostname=host)
        self._buf = b""
        self.spots: Dict[int, Tuple[Optional[int], Optional[int]]] = {}

    def close(self) -> None:
        try:
            self._sock.close()
        except Exception:
            pass

    def _read_exact(self, n: int) -> bytes:
        while len(self._buf) < n:
            chunk = self._sock.recv(65536)
            if not chunk:
                raise _CTraderError("unreachable")
            self._buf += chunk
        out, self._buf = self._buf[:n], self._buf[n:]
        return out

    def _read_msg(self, timeout: float) -> _common.ProtoMessage:
        self._sock.settimeout(timeout)
        try:
            (length,) = struct.unpack(">I", self._read_exact(4))
            payload = self._read_exact(length)
        except (socket.timeout, TimeoutError) as exc:
            raise _CTraderError("unreachable") from exc
        except OSError as exc:
            raise _CTraderError("unreachable") from exc
        msg = _common.ProtoMessage()
        msg.ParseFromString(payload)
        return msg

    def _stash(self, msg: _common.ProtoMessage) -> None:
        if msg.payloadType == _SPOT_EVENT_TYPE:
            ev = _oa.ProtoOASpotEvent()
            ev.ParseFromString(msg.payload)
            bid = ev.bid if ev.HasField("bid") else None
            ask = ev.ask if ev.HasField("ask") else None
            prev = self.spots.get(ev.symbolId, (None, None))
            self.spots[ev.symbolId] = (bid if bid is not None else prev[0], ask if ask is not None else prev[1])

    def call(self, req: Any, timeout: float = 10.0) -> Any:
        msg_id = uuid.uuid4().hex
        envelope = _common.ProtoMessage(
            payloadType=req.payloadType,
            payload=req.SerializeToString(),
            clientMsgId=msg_id,
        )
        data = envelope.SerializeToString()
        try:
            self._sock.sendall(struct.pack(">I", len(data)) + data)
        except OSError as exc:
            raise _CTraderError("unreachable") from exc
        deadline = time.time() + timeout
        while time.time() < deadline:
            incoming = self._read_msg(max(0.1, deadline - time.time()))
            if incoming.payloadType == _SPOT_EVENT_TYPE:
                self._stash(incoming)
                continue
            if incoming.payloadType == _OA_ERROR_TYPE:
                err = _oa.ProtoOAErrorRes()
                err.ParseFromString(incoming.payload)
                raise _CTraderError("auth_failed" if "TOKEN" in (err.errorCode or "") or "AUTH" in (err.errorCode or "") else "error", code=err.errorCode)
            if incoming.payloadType == _COMMON_ERROR_TYPE:
                raise _CTraderError("error")
            if incoming.clientMsgId == msg_id:
                res_cls = _RES_CLASSES.get(incoming.payloadType)
                if res_cls is None:
                    raise _CTraderError("error")
                res = res_cls()
                res.ParseFromString(incoming.payload)
                return res
        raise _CTraderError("unreachable")

    def await_execution(self, req: Any, timeout: float = 10.0) -> Dict[str, Any]:
        """Send an order/cancel request and wait for its execution
        event. Returns {"execution_type", "order_id", "error_code"};
        execution_type is None when the broker answered with an
        order-error event instead. Raises _CTraderError on protocol
        errors; a timeout raises _CTraderError("unconfirmed") so the
        caller can mark the order UNCONFIRMED rather than failed."""
        msg_id = uuid.uuid4().hex
        envelope = _common.ProtoMessage(
            payloadType=req.payloadType,
            payload=req.SerializeToString(),
            clientMsgId=msg_id,
        )
        data = envelope.SerializeToString()
        try:
            self._sock.sendall(struct.pack(">I", len(data)) + data)
        except OSError as exc:
            raise _CTraderError("unreachable") from exc
        deadline = time.time() + timeout
        while time.time() < deadline:
            incoming = self._read_msg(max(0.1, deadline - time.time()))
            if incoming.payloadType == _SPOT_EVENT_TYPE:
                self._stash(incoming)
                continue
            if incoming.payloadType == _OA_ERROR_TYPE:
                err = _oa.ProtoOAErrorRes()
                err.ParseFromString(incoming.payload)
                raise _CTraderError("error", code=err.errorCode)
            if incoming.payloadType == _COMMON_ERROR_TYPE:
                raise _CTraderError("error")
            if incoming.clientMsgId != msg_id:
                continue
            if incoming.payloadType == _EXEC_EVENT_TYPE:
                ev = _oa.ProtoOAExecutionEvent()
                ev.ParseFromString(incoming.payload)
                return {
                    "execution_type": _oam.ProtoOAExecutionType.Name(ev.executionType),
                    "order_id": ev.order.orderId if ev.HasField("order") else None,
                    "error_code": ev.errorCode or None,
                }
            if incoming.payloadType == _ORDER_ERROR_TYPE:
                ev = _oa.ProtoOAOrderErrorEvent()
                ev.ParseFromString(incoming.payload)
                return {
                    "execution_type": None,
                    "order_id": ev.order.orderId if ev.HasField("order") else None,
                    "error_code": ev.errorCode or None,
                }
        raise _CTraderError("unconfirmed")

    def get_spots(self, ctid: int, symbol_ids: List[int], wait: float = 1.2) -> Dict[int, Tuple[Optional[int], Optional[int]]]:
        if not symbol_ids:
            return {}
        req = _oa.ProtoOASubscribeSpotsReq(ctidTraderAccountId=ctid, symbolId=symbol_ids)
        self.call(req)
        deadline = time.time() + wait
        while time.time() < deadline and len(self.spots) < len(symbol_ids):
            try:
                self._stash(self._read_msg(max(0.05, deadline - time.time())))
            except _CTraderError:
                break
        try:
            self.call(_oa.ProtoOAUnsubscribeSpotsReq(ctidTraderAccountId=ctid, symbolId=symbol_ids), timeout=3.0)
        except _CTraderError:
            pass
        return dict(self.spots)


def _open_session() -> _Session:
    cfg = _config()
    host, port = _HOSTS.get(cfg["environment"] or "demo", _HOSTS["demo"])
    try:
        return _Session(host, port)
    except _CTraderError:
        raise
    except (OSError, ssl.SSLError) as exc:
        raise _CTraderError("unreachable") from exc


def _authed_session(access_token: str):
    """Open a session, authenticate the application, and return
    (session, chosen ctidTraderAccount, account list)."""
    cfg = _config()
    session = _open_session()
    try:
        session.call(_oa.ProtoOAApplicationAuthReq(clientId=cfg["client_id"] or "", clientSecret=cfg["client_secret"] or ""))
        res = session.call(_oa.ProtoOAGetAccountListByAccessTokenReq(accessToken=access_token))
        accounts = list(res.ctidTraderAccount)
        if not accounts:
            raise _CTraderError("auth_failed", code="no_accounts")
        chosen = None
        wanted = cfg["account_id"]
        if wanted:
            for a in accounts:
                if str(a.ctidTraderAccountId) == str(wanted):
                    chosen = a
                    break
        if chosen is None:
            demo = [a for a in accounts if not a.isLive]
            chosen = demo[0] if demo else accounts[0]
        session.call(_oa.ProtoOAAccountAuthReq(ctidTraderAccountId=chosen.ctidTraderAccountId, accessToken=access_token))
        return session, chosen, accounts
    except Exception:
        session.close()
        raise


def _authed_session_resilient(access_token: str):
    """_authed_session with one recovery attempt: when the session
    layer rejects the token (auth_failed) but the HTTP token layer
    believed it still valid — e.g. the cached access token was
    revoked, or the session disagrees with the cache — force ONE
    refresh (which re-reads the persisted refresh token) and retry
    the session ONCE with the fresh token. Any other failure, a
    failed refresh, or a refresh that returns the same token is
    propagated unchanged."""
    try:
        return _authed_session(access_token)
    except _CTraderError as exc:
        if exc.reason != "auth_failed":
            raise
        fresh = get_access_token(force=True)
        if not fresh or fresh == access_token:
            raise
        return _authed_session(fresh)


def list_accounts(access_token: str) -> List[Dict[str, Any]]:
    """Accounts visible to a fresh access token (callback page)."""
    cfg = _config()
    session = _open_session()
    try:
        session.call(_oa.ProtoOAApplicationAuthReq(clientId=cfg["client_id"] or "", clientSecret=cfg["client_secret"] or ""))
        res = session.call(_oa.ProtoOAGetAccountListByAccessTokenReq(accessToken=access_token))
        return [
            {"ctid": a.ctidTraderAccountId, "login": a.traderLogin, "is_live": bool(a.isLive)}
            for a in res.ctidTraderAccount
        ]
    finally:
        session.close()


# ---------------------------------------------------------------------------
# Trading session (execution desk)
# ---------------------------------------------------------------------------

def _token_store_label(coll: Any) -> str:
    """'database.collection' label for the refresh-token store, for
    diagnostics only — never the token value, never the URI."""
    if coll is None:
        return "MongoDB ctrader_auth (store unreachable)"
    database = getattr(coll, "database", None)
    db_name = getattr(database, "name", None) or getattr(coll, "db_name", None) or "?"
    return f"{db_name}.{getattr(coll, 'name', 'ctrader_auth')}"


def configuration_diagnosis() -> Tuple[bool, str]:
    """(configured, human-readable reason) for the Open API setup.

    Names exactly which check fails — app credentials vs token —
    so a pipeline run can print WHY the cTrader desk is off instead
    of skipping it silently. Mirrors execution_configured(); the
    token value is never included."""
    cfg = _config()
    if not cfg["client_id"]:
        return False, "CTRADER_CLIENT_ID is not set (Open API app credentials missing)"
    if not cfg["client_secret"]:
        return False, "CTRADER_CLIENT_SECRET is not set (Open API app credentials incomplete)"
    if _env("CTRADER_ACCESS_TOKEN"):
        return True, "app credentials set; direct access token from CTRADER_ACCESS_TOKEN"
    coll = _mongo_collection()
    if coll is not None:
        try:
            doc = coll.find_one({"_id": "refresh_token"})
        except Exception:
            doc = None
        if doc and doc.get("token"):
            return True, f"app credentials set; refresh token persisted in {_token_store_label(coll)}"
    if _env("CTRADER_REFRESH_TOKEN"):
        return True, "app credentials set; refresh token from the CTRADER_REFRESH_TOKEN env seed"
    if coll is None:
        return False, (
            "no refresh token available: the MongoDB token store is unreachable "
            "and no CTRADER_REFRESH_TOKEN seed is set — complete the one-time Connect approval"
        )
    return False, (
        f"no refresh token in {_token_store_label(coll)} and no CTRADER_REFRESH_TOKEN seed — "
        "complete the one-time Connect approval"
    )


def execution_configured() -> bool:
    """True when the Open API app credentials exist AND an authorized
    token is available (env seed / direct token / a refresh token in
    MongoDB from the dashboard Connect flow)."""
    return configuration_diagnosis()[0]


# Symbols the execution desk can stage (mirrors _SPOT_SYMBOLS in
# modules/execution/ctrader_execution.py, which imports this module
# and so cannot be imported from here). Full symbol detail is only
# ever fetched for these — see TradingSession.symbols().
DESK_SPOT_SYMBOLS = frozenset({"XAUUSD", "EURUSD", "BTCUSD", "USTEC", "US30"})


# Spot-event prices (ProtoOASpotEvent bid/ask) are encoded on the
# wire in FIXED 1/100000 units for every symbol — protocol value
# 123000 means 1.23, whatever the symbol. ProtoOASymbol.digits is
# only the DISPLAY precision (BTCUSD shows 2 decimals, EURUSD 5);
# it is NOT the wire scale. Rescaling ticks by 10**digits was the
# run #16 / run #18 BTCUSD defect: BTCUSD's detail returns
# digits=2, so its ticks divided by 10**2 read ~1000x high and
# tripped the entry-drift guard ("entry drift 99615.09%" in run
# #18, reproduced exactly in /tmp/repro_btcusd_scale.py). EURUSD
# only ever worked by coincidence (5 == the wire scale); XAUUSD
# (digits=2) had the identical latent defect. Never rescale a
# quote by digits.
SPOT_WIRE_SCALE = 100000.0


class TradingSession:
    """Plain-values adapter over an authed Open API session, used by
    the execution desk so it never touches protobuf directly.
    Volumes cross this boundary in real units; the wire's x100
    scaling is handled inside."""

    def __init__(self, session: _Session, ctid: int):
        self._s = session
        self.ctid = ctid

    def close(self) -> None:
        self._s.close()

    def symbols(self, only: Optional[Iterable[str]] = None) -> Dict[str, Dict[str, Any]]:
        """The account's symbol table (light list for every symbol).

        Full detail (digits, volume steps) is fetched ONLY for the
        symbols the desk can stage (`only`, defaulting to
        DESK_SPOT_SYMBOLS): the account lists 1000+ symbols, so a
        detail call per symbol is slow and failure-prone. The
        detail's `digits` is the symbol's DISPLAY precision only —
        it feeds order-price rounding in the desk, never a quote
        rescale (spot ticks are fixed 1/100000 wire units; see
        SPOT_WIRE_SCALE). A 0/None digits value means UNKNOWN and
        is stored as such — never guessed."""
        wanted = {str(n).upper() for n in (only if only is not None else DESK_SPOT_SYMBOLS)}
        out: Dict[str, Dict[str, Any]] = {}
        light = self._s.call(_oa.ProtoOASymbolsListReq(ctidTraderAccountId=self.ctid)).symbol
        for ls in light:
            out[ls.symbolName] = {"id": ls.symbolId}
        for name, info in out.items():
            if name.upper() not in wanted:
                continue
            try:
                detail = self._s.call(_oa.ProtoOASymbolByIdReq(ctidTraderAccountId=self.ctid, symbolId=[info["id"]]))
                for sym in detail.symbol:
                    # digits is display precision only (see
                    # SPOT_WIRE_SCALE): a 0/None value means the
                    # precision is unknown — never guessed as 2.
                    if sym.digits:
                        info["digits"] = sym.digits
                    info.update(
                        {
                            "min_units": (sym.minVolume or 0) / 100.0,
                            "step_units": (sym.stepVolume or 0) / 100.0,
                            "max_units": (sym.maxVolume or 0) / 100.0,
                        }
                    )
            except _CTraderError:
                # Digits stay UNKNOWN on purpose — see docstring.
                pass
        return out

    def spots(self, symbol_ids: List[int]) -> Dict[int, Tuple[Optional[float], Optional[float]]]:
        """Rescale raw spot ticks to prices.

        Raw tick ints are in fixed 1/100000 wire units for every
        symbol (SPOT_WIRE_SCALE) — the symbol's display digits play
        no part in the rescale. A symbol with no spot event in the
        window is simply absent from the result."""
        raw = self._s.get_spots(self.ctid, symbol_ids)
        out: Dict[int, Tuple[Optional[float], Optional[float]]] = {}
        for sid, (bid, ask) in raw.items():
            out[sid] = (bid / SPOT_WIRE_SCALE if bid else None, ask / SPOT_WIRE_SCALE if ask else None)
        return out

    def pending_orders(self) -> List[Dict[str, Any]]:
        reconcile = self._s.call(_oa.ProtoOAReconcileReq(ctidTraderAccountId=self.ctid))
        out: List[Dict[str, Any]] = []
        for o in reconcile.order:
            status = _oam.ProtoOAOrderStatus.Name(o.orderStatus)
            if any(bad in status for bad in ("FILLED", "CANCELLED", "EXPIRED", "REJECTED")):
                continue
            created = None
            ts = int(o.tradeData.openTimestamp or 0)
            if ts > 0:
                created = datetime.fromtimestamp(ts / 1000.0, tz=timezone.utc)
            out.append(
                {
                    "order_id": str(o.orderId),
                    "client_order_id": o.clientOrderId or "",
                    "symbol_id": o.tradeData.symbolId,
                    "side": "BUY" if _oam.ProtoOATradeSide.Name(o.tradeData.tradeSide) == "BUY" else "SELL",
                    "filled_units": abs(o.executedVolume or 0) / 100.0,
                    "created_at": created,
                }
            )
        return out

    def open_positions(self) -> List[Dict[str, Any]]:
        """Open positions on the account, whatever their origin.

        Same reconcile path fetch_snapshot() reads positions from.
        The desk checks this before staging so a new entry never
        stacks onto exposure the account already holds (Dec 10:
        second BTCUSD/XAUUSD entries staged while the previous
        day's positions were still open). A position carries no
        clientOrderId on the wire, so desk and manual positions
        are indistinguishable here — total exposure per symbol is
        what matters, so callers must not filter by origin."""
        reconcile = self._s.call(_oa.ProtoOAReconcileReq(ctidTraderAccountId=self.ctid))
        out: List[Dict[str, Any]] = []
        for p in reconcile.position:
            out.append(
                {
                    "position_id": str(p.positionId),
                    "symbol_id": p.tradeData.symbolId,
                    "side": "BUY" if _oam.ProtoOATradeSide.Name(p.tradeData.tradeSide) == "BUY" else "SELL",
                    "units": abs(p.tradeData.volume) / 100.0,
                    "avg_price": p.price or None,
                    "label": p.tradeData.label or "",
                }
            )
        return out

    def place_limit_order(
        self,
        *,
        symbol_id: int,
        side: str,
        volume_units: float,
        limit_price: float,
        stop_loss: float,
        take_profit: float,
        client_order_id: str,
    ) -> Dict[str, Any]:
        req = _oa.ProtoOANewOrderReq(
            ctidTraderAccountId=self.ctid,
            symbolId=symbol_id,
            orderType=_oam.ProtoOAOrderType.Value("LIMIT"),
            tradeSide=_oam.ProtoOATradeSide.Value(side),
            volume=int(round(volume_units * 100)),
            limitPrice=limit_price,
            stopLoss=stop_loss,
            takeProfit=take_profit,
            timeInForce=_oam.ProtoOATimeInForce.Value("GOOD_TILL_CANCEL"),
            clientOrderId=client_order_id,
        )
        try:
            result = self._s.await_execution(req)
        except _CTraderError as exc:
            if exc.reason == "unconfirmed":
                return {"status": "unconfirmed", "order_id": None, "error": "no execution event within timeout"}
            raise
        if result["execution_type"] == "ORDER_ACCEPTED":
            return {"status": "accepted", "order_id": str(result["order_id"]) if result["order_id"] else None, "error": None}
        return {
            "status": "rejected",
            "order_id": str(result["order_id"]) if result["order_id"] else None,
            "error": result["error_code"] or result["execution_type"] or "order rejected",
        }

    def cancel_order(self, order_id: str) -> bool:
        req = _oa.ProtoOACancelOrderReq(ctidTraderAccountId=self.ctid, orderId=int(order_id))
        try:
            result = self._s.await_execution(req)
        except _CTraderError:
            return False
        return result["execution_type"] == "ORDER_CANCELLED"


def open_trading_session() -> Optional[TradingSession]:
    """Authed trading session for the execution desk, or None when
    no access token is available yet (account holder has not
    completed the Connect flow). Raises _CTraderError on transport
    or auth failures so the desk can record them honestly."""
    token = get_access_token()
    if not token:
        return None
    session, chosen, _accounts = _authed_session_resilient(token)
    return TradingSession(session, chosen.ctidTraderAccountId)


# ---------------------------------------------------------------------------
# Snapshot
# ---------------------------------------------------------------------------

def _risk_home(symbol: str, account_currency: str, units: float, entry: Optional[float], stop: Optional[float], current: Optional[float]) -> Optional[float]:
    """Dollar risk at the stop in the account currency — same rule as
    the other broker views: exact when the quote currency is the
    account currency, price-converted for USDJPY-style symbols,
    otherwise None rather than a guess."""
    if entry is None or stop is None:
        return None
    dist = abs(entry - stop)
    s = str(symbol or "")
    if len(s) < 6:
        return None
    base, quote = s[:3], s[3:6]
    if quote == account_currency:
        return abs(units) * dist
    if base == account_currency and current:
        return abs(units) * dist / current
    return None


def _iso_ms(ms: Any) -> Optional[str]:
    try:
        v = int(ms)
    except (TypeError, ValueError):
        return None
    if v <= 0:
        return None
    return datetime.fromtimestamp(v / 1000.0, tz=timezone.utc).isoformat()


def fetch_snapshot(session_factory: Optional[Callable[[str], Any]] = None, access_token: Optional[str] = None) -> Dict[str, Any]:
    cfg = _config()
    demo = cfg["environment"] != "live"
    base: Dict[str, Any] = {
        "available": False,
        "reason": None,
        "practice": demo,
        "fetched_at": datetime.now(timezone.utc).isoformat(),
        "account": None,
        "positions": [],
        "orders": [],
    }
    if not cfg["client_id"] or not cfg["client_secret"]:
        base["reason"] = "not_configured"
        return base

    try:
        token = access_token or get_access_token()
    except _CTraderError as exc:
        base["reason"] = exc.reason
        return base
    if not token:
        base["reason"] = "not_authorized"
        return base

    session = None
    try:
        if session_factory is not None:
            session, chosen, _accounts = session_factory(token)
            ctid = chosen.ctidTraderAccountId
            is_live = bool(chosen.isLive)
            login = chosen.traderLogin
        else:
            session, chosen, _accounts = _authed_session_resilient(token)
            ctid = chosen.ctidTraderAccountId
            is_live = bool(chosen.isLive)
            login = chosen.traderLogin

        trader = session.call(_oa.ProtoOATraderReq(ctidTraderAccountId=ctid)).trader
        money_digits = trader.moneyDigits or 2
        money_scale = float(10 ** money_digits)
        balance = trader.balance / money_scale

        currency = "USD"
        try:
            assets = session.call(_oa.ProtoOAAssetListReq(ctidTraderAccountId=ctid)).asset
            for asset in assets:
                if asset.assetId == trader.depositAssetId:
                    currency = asset.name or currency
                    break
        except _CTraderError:
            pass

        reconcile = session.call(_oa.ProtoOAReconcileReq(ctidTraderAccountId=ctid))
        raw_positions = list(reconcile.position)
        raw_orders = list(reconcile.order)

        symbols = session.call(_oa.ProtoOASymbolsListReq(ctidTraderAccountId=ctid)).symbol
        names = {s.symbolId: s.symbolName for s in symbols}

        needed_ids = sorted(
            {p.tradeData.symbolId for p in raw_positions} | {o.tradeData.symbolId for o in raw_orders}
        )

        pnl_by_position: Dict[int, float] = {}
        if raw_positions:
            try:
                pnl_res = session.call(_oa.ProtoOAGetPositionUnrealizedPnLReq(ctidTraderAccountId=ctid))
                pnl_scale = float(10 ** (pnl_res.moneyDigits or money_digits))
                for entry in pnl_res.positionUnrealizedPnL:
                    pnl_by_position[entry.positionId] = entry.netUnrealizedPnL / pnl_scale
            except _CTraderError:
                pass

        raw_spots = session.get_spots(ctid, needed_ids) if needed_ids else {}

        positions: List[Dict[str, Any]] = []
        total_risk = 0.0
        any_risk = False
        total_unreal = 0.0
        margin_used = 0.0
        for p in raw_positions:
            sid = p.tradeData.symbolId
            name = names.get(sid, str(sid))
            side_name = _oam.ProtoOATradeSide.Name(p.tradeData.tradeSide)
            is_long = side_name == "BUY"
            units = abs(p.tradeData.volume) / 100.0
            # Raw spot ticks are fixed 1/100000 wire units for
            # every symbol (SPOT_WIRE_SCALE) — never rescaled by
            # the symbol's display digits (see TradingSession).
            scale = SPOT_WIRE_SCALE
            bid_raw, ask_raw = raw_spots.get(sid, (None, None))
            bid = bid_raw / scale if bid_raw else None
            ask = ask_raw / scale if ask_raw else None
            current = bid if is_long else ask
            stop = p.stopLoss if p.stopLoss else None
            tp = p.takeProfit if p.takeProfit else None
            unreal = pnl_by_position.get(p.positionId)
            if unreal is not None:
                total_unreal += unreal
            margin_used += (p.usedMargin or 0) / money_scale
            risk = _risk_home(name, currency, units, p.price, stop, current)
            if risk is not None:
                total_risk += risk
                any_risk = True
            positions.append(
                {
                    "instrument": name,
                    "symbol": name,
                    "side": "LONG" if is_long else "SHORT",
                    "units": units,
                    "avg_price": p.price,
                    "current_price": current,
                    "unrealized_pl": unreal,
                    "stop_price": stop,
                    "take_profit_price": tp,
                    "risk_dollars": risk,
                }
            )

        equity = balance + total_unreal
        login_str = str(login or "")
        base["account"] = {
            "id_masked": ("••••" + login_str[-4:]) if len(login_str) >= 4 else "••••",
            "alias": trader.brokerName or None,
            "login": login,
            "is_live": is_live,
            "currency": currency,
            "balance": balance,
            "nav": equity,
            "margin_used": margin_used,
            "margin_available": equity - margin_used,
            "unrealized_pl": total_unreal,
            "realized_pl": None,
            "open_position_count": len(positions),
            "open_trade_count": len(positions),
            "pending_order_count": len(raw_orders),
            "open_risk_dollars": total_risk if any_risk else None,
            "max_leverage": (trader.maxLeverage / 100.0) if trader.maxLeverage else None,
            "swap_free": bool(trader.swapFree),
        }
        base["positions"] = positions

        orders: List[Dict[str, Any]] = []
        for o in raw_orders:
            status = _oam.ProtoOAOrderStatus.Name(o.orderStatus)
            if any(bad in status for bad in ("FILLED", "CANCELLED", "EXPIRED", "REJECTED")):
                continue
            sid = o.tradeData.symbolId
            name = names.get(sid, str(sid))
            price = o.limitPrice or o.stopPrice or None
            orders.append(
                {
                    "id": str(o.orderId),
                    "created_at": _iso_ms(o.utcLastUpdateTimestamp),
                    "instrument": name,
                    "symbol": name,
                    "type": _oam.ProtoOAOrderType.Name(o.orderType),
                    "side": "BUY" if _oam.ProtoOATradeSide.Name(o.tradeData.tradeSide) == "BUY" else "SELL",
                    "units": abs(o.tradeData.volume) / 100.0,
                    "price": price,
                    "stop_loss_price": o.stopLoss if o.stopLoss else None,
                    "take_profit_price": o.takeProfit if o.takeProfit else None,
                    "time_in_force": _oam.ProtoOATimeInForce.Name(o.timeInForce) if o.HasField("timeInForce") else None,
                    "state": status.replace("ORDER_STATUS_", ""),
                }
            )
        base["orders"] = orders
        base["available"] = True
        return base
    except _CTraderError as exc:
        base["reason"] = exc.reason
        return base
    except Exception:
        base["reason"] = "error"
        return base
    finally:
        if session is not None:
            try:
                session.close()
            except Exception:
                pass


def get_snapshot(force: bool = False) -> Dict[str, Any]:
    """Cached, serialized snapshot access for the dashboard.

    Fetches are serialized with a lock so overlapping polls never
    run competing Open API sessions. A failed fetch is retried once;
    if it still fails and a previous good snapshot exists, that
    snapshot is served with "stale": True (its fetched_at shows its
    real age) instead of blanking the page."""
    global _last_good
    now = time.monotonic()
    if not force and _cache["data"] is not None and (now - float(_cache["at"])) < CORE_TTL_SECONDS:
        return _cache["data"]
    with _fetch_lock:
        now = time.monotonic()
        if not force and _cache["data"] is not None and (now - float(_cache["at"])) < CORE_TTL_SECONDS:
            return _cache["data"]
        data = fetch_snapshot()
        if not data.get("available"):
            time.sleep(1.0)
            data = fetch_snapshot()
        if data.get("available"):
            _cache["at"] = time.monotonic()
            _cache["data"] = data
            _last_good = data
            return data
        if _last_good is not None:
            stale = dict(_last_good)
            stale["stale"] = True
            stale["reason"] = data.get("reason")
            return stale
        return data
