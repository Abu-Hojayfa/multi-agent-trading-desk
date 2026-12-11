"""Tests for the cTrader demo snapshot service (F4), the OAuth
connect/callback routes, and the /api/ctrader endpoint.

The protobuf session is stubbed with canned messages built from the
vendored Spotware stubs — no network, no credentials.
"""

from __future__ import annotations

import pytest
from fastapi.testclient import TestClient

from web import ctrader_service
from web.ctrader_proto import OpenApiMessages_pb2 as oa
from web.ctrader_proto import OpenApiModelMessages_pb2 as oam

CTID = 999
LOGIN = 12345678


class FakeSession:
    def __init__(self):
        self.closed = False

    def call(self, req):
        name = type(req).__name__
        if name == "ProtoOATraderReq":
            trader = oam.ProtoOATrader(
                ctidTraderAccountId=CTID,
                balance=10000000,  # $100,000.00 at moneyDigits=2
                moneyDigits=2,
                depositAssetId=1,
                brokerName="IC Markets",
                traderLogin=LOGIN,
                maxLeverage=50000,  # 1:500 (cents)
                swapFree=False,
            )
            return oa.ProtoOATraderRes(trader=trader)
        if name == "ProtoOAAssetListReq":
            return oa.ProtoOAAssetListRes(
                asset=[oam.ProtoOAAsset(assetId=1, name="USD", displayName="USD", digits=2)]
            )
        if name == "ProtoOAReconcileReq":
            pos = oam.ProtoOAPosition(
                positionId=111,
                price=2600.0,
                stopLoss=2590.0,
                takeProfit=2620.0,
                usedMargin=52000,  # $520.00
                moneyDigits=2,
                tradeData=oam.ProtoOATradeData(
                    symbolId=41, volume=10000, tradeSide=oam.ProtoOATradeSide.BUY
                ),
            )
            order = oam.ProtoOAOrder(
                orderId=222,
                orderType=oam.ProtoOAOrderType.LIMIT,
                orderStatus=oam.ProtoOAOrderStatus.ORDER_STATUS_ACCEPTED,
                limitPrice=1.085,
                stopLoss=1.09,
                takeProfit=1.075,
                utcLastUpdateTimestamp=1764547200000,
                tradeData=oam.ProtoOATradeData(
                    symbolId=1, volume=500000, tradeSide=oam.ProtoOATradeSide.SELL
                ),
            )
            return oa.ProtoOAReconcileRes(position=[pos], order=[order])
        if name == "ProtoOASymbolsListReq":
            return oa.ProtoOASymbolsListRes(
                symbol=[
                    oam.ProtoOALightSymbol(symbolId=41, symbolName="XAUUSD"),
                    oam.ProtoOALightSymbol(symbolId=1, symbolName="EURUSD"),
                ]
            )
        if name == "ProtoOASymbolByIdReq":
            sid = req.symbolId[0]
            return oa.ProtoOASymbolByIdRes(
                symbol=[oam.ProtoOASymbol(symbolId=sid, digits=2 if sid == 41 else 5)]
            )
        if name == "ProtoOAGetPositionUnrealizedPnLReq":
            return oa.ProtoOAGetPositionUnrealizedPnLRes(
                moneyDigits=2,
                positionUnrealizedPnL=[
                    oam.ProtoOAPositionUnrealizedPnL(
                        positionId=111, grossUnrealizedPnL=25000, netUnrealizedPnL=25000
                    )
                ],
            )
        raise AssertionError(f"unexpected request {name}")

    def get_spots(self, ctid, symbol_ids):
        # Raw ints in fixed 1/100000 wire units: XAUUSD 2650.00/2650.35, EURUSD 1.08490/1.08510.
        return {41: (265000000, 265035000), 1: (108490, 108510)}

    def close(self):
        self.closed = True


def _factory(token):
    chosen = oam.ProtoOACtidTraderAccount(ctidTraderAccountId=CTID, isLive=False, traderLogin=LOGIN)
    return FakeSession(), chosen, [chosen]


@pytest.fixture(autouse=True)
def _env(monkeypatch):
    monkeypatch.setenv("CTRADER_CLIENT_ID", "12345")
    monkeypatch.setenv("CTRADER_CLIENT_SECRET", "test-secret")
    monkeypatch.delenv("CTRADER_ACCESS_TOKEN", raising=False)
    monkeypatch.delenv("CTRADER_ACCOUNT_ID", raising=False)


def test_snapshot_builds_positions_orders_and_risk():
    snap = ctrader_service.fetch_snapshot(session_factory=_factory, access_token="tok")
    assert snap["available"] is True
    assert snap["practice"] is True

    acct = snap["account"]
    assert acct["balance"] == 100000.0
    assert acct["unrealized_pl"] == 250.0
    assert acct["nav"] == 100250.0
    assert acct["margin_used"] == 520.0
    assert acct["margin_available"] == 100250.0 - 520.0
    assert acct["currency"] == "USD"
    assert acct["alias"] == "IC Markets"
    assert acct["max_leverage"] == 500.0
    assert acct["is_live"] is False
    # 100 units x $10 to the stop = $1,000 open risk.
    assert acct["open_risk_dollars"] == 1000.0

    (pos,) = snap["positions"]
    assert pos["symbol"] == "XAUUSD"
    assert pos["side"] == "LONG"
    assert pos["units"] == 100.0  # volume 10000 is in cents of a unit
    assert pos["avg_price"] == 2600.0
    assert pos["current_price"] == 2650.0  # bid, fixed 1/100000 wire units
    assert pos["stop_price"] == 2590.0
    assert pos["take_profit_price"] == 2620.0
    assert pos["risk_dollars"] == 1000.0
    assert pos["unrealized_pl"] == 250.0

    (order,) = snap["orders"]
    assert order["symbol"] == "EURUSD"
    assert order["side"] == "SELL"
    assert order["type"] == "LIMIT"
    assert order["units"] == 5000.0
    assert order["price"] == 1.085
    assert order["stop_loss_price"] == 1.09
    assert order["take_profit_price"] == 1.075
    assert order["state"] == "ACCEPTED"


def test_not_configured(monkeypatch):
    monkeypatch.delenv("CTRADER_CLIENT_ID")
    monkeypatch.delenv("CTRADER_CLIENT_SECRET")
    snap = ctrader_service.fetch_snapshot(session_factory=_factory, access_token="tok")
    assert snap["available"] is False
    assert snap["reason"] == "not_configured"


def test_not_authorized(monkeypatch):
    monkeypatch.setattr(ctrader_service, "_load_refresh_token", lambda: None)
    snap = ctrader_service.fetch_snapshot()
    assert snap["available"] is False
    assert snap["reason"] == "not_authorized"


def test_auth_url(monkeypatch):
    monkeypatch.delenv("CTRADER_REDIRECT_URI", raising=False)
    url = ctrader_service.build_auth_url()
    assert url is not None
    assert "client_id=12345" in url
    assert "scope=trading" in url
    assert "matd.up.railway.app%2Fctrader%2Fcallback" in url


def test_token_refresh_rotates_and_persists(monkeypatch):
    saved = {}
    monkeypatch.setattr(ctrader_service, "_load_refresh_token", lambda: "old-refresh")
    monkeypatch.setattr(
        ctrader_service,
        "_save_refresh_token",
        lambda t: saved.setdefault("token", t) or True,
    )
    monkeypatch.setattr(
        ctrader_service,
        "_token_request",
        lambda params: {"accessToken": "new-access", "refreshToken": "new-refresh", "expiresIn": 2628000},
    )
    ctrader_service._token_cache["access"] = None
    assert ctrader_service.get_access_token(force=True) == "new-access"
    assert saved["token"] == "new-refresh"


def test_exchange_code_persists_refresh(monkeypatch):
    monkeypatch.setattr(
        ctrader_service,
        "_token_request",
        lambda params: {"accessToken": "acc", "refreshToken": "ref", "expiresIn": 100},
    )
    monkeypatch.setattr(ctrader_service, "_save_refresh_token", lambda t: True)
    out = ctrader_service.exchange_code("the-code")
    assert out == {"access_token": "acc", "refresh_saved": True}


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

    ctrader_service._cache.update({"at": 0.0, "data": None})
    second = ctrader_service.get_snapshot(force=True)
    assert second["available"] is True
    assert second["stale"] is True
    assert second["reason"] == "unreachable"
    assert second["fetched_at"] == "t0"
    assert calls["n"] == 3  # 1 success + 2 failed attempts (initial + retry)


def test_endpoint_page_and_connect(monkeypatch):
    import web.app as app_module

    monkeypatch.setattr(
        app_module,
        "get_ctrader_snapshot",
        lambda force=False: {"available": True, "practice": True, "account": {}, "positions": [], "orders": []},
    )
    client = TestClient(app_module.app, follow_redirects=False)
    resp = client.get("/api/ctrader")
    assert resp.status_code == 200
    assert resp.json()["available"] is True

    page = client.get("/ctrader")
    assert page.status_code == 200
    assert 'id="view-ctrader"' in page.text
    assert "CTRADER DEMO" in page.text

    monkeypatch.setattr(app_module, "build_auth_url", lambda: None)
    assert client.get("/ctrader/connect").status_code == 503
    monkeypatch.setattr(app_module, "build_auth_url", lambda: "https://id.ctrader.com/example")
    redir = client.get("/ctrader/connect")
    assert redir.status_code == 307
    assert redir.headers["location"] == "https://id.ctrader.com/example"


def test_callback_success_and_error(monkeypatch):
    import web.app as app_module

    monkeypatch.setattr(
        app_module, "exchange_code", lambda code: {"access_token": "tok", "refresh_saved": True}
    )
    monkeypatch.setattr(
        app_module,
        "list_accounts",
        lambda token: [{"ctid": CTID, "login": LOGIN, "is_live": False}],
    )
    client = TestClient(app_module.app)
    ok = client.get("/ctrader/callback", params={"code": "abc"})
    assert ok.status_code == 200
    assert "cTrader connected" in ok.text
    assert str(LOGIN) in ok.text

    denied = client.get("/ctrader/callback", params={"error": "access_denied"})
    assert denied.status_code == 400
    assert "Authorization declined" in denied.text


# ---------------------------------------------------------------------------
# Refresh-token persistence (MongoDB)
#
# Regression tests for the live failure where the OAuth callback said
# "the token could not be saved — MongoDB is not reachable" on a server
# whose ledger uses the same MongoDB fine. _mongo_collection() now
# reuses the ledger's Mongo helpers: the env URI is sanitized (an
# accidental leading "MONGODB_URI=" prefix / surrounding quotes are
# stripped) and the database resolves with a "trading_desk" default
# when the URI names none. MongoClient is faked at the pymongo module
# (web.ledger._mongo_db imports it at call time) — no network.
# ---------------------------------------------------------------------------

import logging


class _FakeCollection:
    def __init__(self, db_name, name):
        self.db_name = db_name
        self.name = name
        self.docs = {}

    def find_one(self, query):
        doc = self.docs.get(query.get("_id"))
        return dict(doc) if doc else None

    def update_one(self, query, update, upsert=False):
        doc = self.docs.setdefault(query["_id"], {"_id": query["_id"]})
        doc.update(update.get("$set", {}))
        return object()


class _FakeDatabase:
    def __init__(self, name):
        self.name = name
        self.collections = {}

    def __getitem__(self, coll_name):
        return self.collections.setdefault(coll_name, _FakeCollection(self.name, coll_name))


def _db_name_from_uri(uri):
    rest = uri.split("://", 1)[1] if "://" in uri else uri
    path = rest.split("/", 1)[1] if "/" in rest else ""
    return path.split("?", 1)[0].strip() or None


class _FakeMongoClient:
    """Emulates the pymongo surface web.ledger._mongo_db relies on.
    Databases/collections live on the class because the service builds
    a fresh client per call, exactly like production."""

    instances = []
    databases = {}

    def __init__(self, uri, **kwargs):
        self.uri = uri
        self.kwargs = kwargs
        self.default_calls = []
        type(self).instances.append(self)

    def _db(self, name):
        return type(self).databases.setdefault(name, _FakeDatabase(name))

    def __getitem__(self, name):
        return self._db(name)

    def get_database(self, name):
        return self._db(name)

    def get_default_database(self, default=None):
        self.default_calls.append(default)
        name = _db_name_from_uri(self.uri)
        if name:
            return self._db(name)
        if default:
            return self._db(default)
        raise ValueError("No default database defined")


@pytest.fixture
def _fake_mongo(monkeypatch):
    _FakeMongoClient.instances = []
    _FakeMongoClient.databases = {}
    monkeypatch.setattr("pymongo.MongoClient", _FakeMongoClient)
    monkeypatch.delenv("MONGODB_URI", raising=False)
    monkeypatch.delenv("MONGO_URL", raising=False)
    monkeypatch.delenv("MONGODB_DB", raising=False)
    monkeypatch.delenv("CTRADER_REFRESH_TOKEN", raising=False)
    return _FakeMongoClient


def test_mongo_collection_strips_accidental_key_prefix(monkeypatch, _fake_mongo):
    # The Railway paste accident the ledger already survives: the env
    # value itself carries the "MONGODB_URI=" key name.
    monkeypatch.setenv(
        "MONGODB_URI", "MONGODB_URI=mongodb://user:pass@mongo.example:27017/trading_desk"
    )
    coll = ctrader_service._mongo_collection()
    assert coll is not None
    assert coll.name == "ctrader_auth"
    assert coll.db_name == "trading_desk"
    (client,) = _FakeMongoClient.instances
    # MongoClient received the cleaned URI, prefix gone.
    assert client.uri == "mongodb://user:pass@mongo.example:27017/trading_desk"


def test_mongo_collection_defaults_db_when_uri_has_none(monkeypatch, _fake_mongo):
    # Old code called get_default_database() with no fallback and
    # raised here, so _mongo_collection() returned None.
    monkeypatch.setenv("MONGODB_URI", "mongodb://mongo.example:27017")
    coll = ctrader_service._mongo_collection()
    assert coll is not None
    assert coll.name == "ctrader_auth"
    assert coll.db_name == "trading_desk"
    (client,) = _FakeMongoClient.instances
    assert client.default_calls == ["trading_desk"]


def test_mongo_collection_none_and_save_false_when_client_raises(monkeypatch, _fake_mongo):
    class _BoomClient:
        def __init__(self, *args, **kwargs):
            raise RuntimeError("cannot connect")

    monkeypatch.setattr("pymongo.MongoClient", _BoomClient)
    monkeypatch.setenv("MONGODB_URI", "mongodb://mongo.example:27017/trading_desk")
    assert ctrader_service._mongo_collection() is None
    assert ctrader_service._save_refresh_token("tok") is False


def test_mongo_failure_logs_exception_type_not_uri(monkeypatch, _fake_mongo, caplog):
    class _BoomClient:
        def __init__(self, *args, **kwargs):
            raise RuntimeError("cannot connect")

    monkeypatch.setattr("pymongo.MongoClient", _BoomClient)
    monkeypatch.setenv("MONGODB_URI", "mongodb://user:pass@mongo.example:27017/trading_desk")
    with caplog.at_level(logging.WARNING, logger="web.ctrader_service"):
        assert ctrader_service._mongo_collection() is None
    assert "RuntimeError" in caplog.text
    assert "mongo.example" not in caplog.text
    assert "user:pass" not in caplog.text


def test_save_false_and_load_falls_back_when_collection_io_raises(monkeypatch, _fake_mongo):
    monkeypatch.setenv("MONGODB_URI", "mongodb://mongo.example:27017/trading_desk")
    coll = ctrader_service._mongo_collection()
    assert coll is not None

    def _boom(*args, **kwargs):
        raise RuntimeError("io failed")

    # The fake's databases are class-level, so this is the same
    # collection object _save/_load will resolve on their own calls.
    monkeypatch.setattr(coll, "update_one", _boom)
    monkeypatch.setattr(coll, "find_one", _boom)
    assert ctrader_service._save_refresh_token("tok") is False
    monkeypatch.setenv("CTRADER_REFRESH_TOKEN", "seed-token")
    assert ctrader_service._load_refresh_token() == "seed-token"


def test_mongo_collection_none_without_uri(monkeypatch, _fake_mongo):
    assert ctrader_service._mongo_collection() is None
    assert ctrader_service._save_refresh_token("tok") is False
    assert ctrader_service._load_refresh_token() is None


def test_refresh_token_round_trip_via_mongo(monkeypatch, _fake_mongo):
    # SRV URI with no database name: also exercises the default-db
    # resolution on the save/load path itself.
    monkeypatch.setenv(
        "MONGODB_URI", "mongodb+srv://user:pass@cluster.example.net/?retryWrites=true"
    )
    assert ctrader_service._save_refresh_token("rotated-token") is True
    assert ctrader_service._load_refresh_token() == "rotated-token"


# ---------------------------------------------------------------------------
# TradingSession spot scale (runs #16/#18 BTCUSD defect, round 2)
#
# Spot-event ticks (ProtoOASpotEvent bid/ask) are encoded on the wire
# in FIXED 1/100000 units for every symbol (protocol value 123000
# means 1.23). ProtoOASymbol.digits is only the DISPLAY precision
# (BTCUSD shows 2 decimals, EURUSD 5) — it is NOT the wire scale.
# Round 1 assumed the detail call FAILS for BTCUSD and that its
# true digits are 5; run #18 proved both wrong: the detail call
# succeeds live and returns digits=2, while the ticks are 10^5
# scaled, so dividing by 10**digits read BTCUSD ~1000x high
# ("entry drift 99615.09%"). spots() now always divides by 10**5;
# detail digits only feed order-price rounding, and a 0/None digits
# value means unknown, never guessed.
# ---------------------------------------------------------------------------

BTC_ID = 223


class _FakeRawSession:
    """_Session-level fake for TradingSession. BTCUSD's detail call
    fails (its digits never land) unless btc_detail_ok; live detail
    returns digits=2 for BTCUSD (display precision). Raw spot ints
    are in fixed 1/100000 wire units for every symbol."""

    def __init__(self, btc_detail_ok=False, btc_digits=2):
        self.detail_calls = []
        self.closed = False
        self._btc_detail_ok = btc_detail_ok
        self._btc_digits = btc_digits

    def call(self, req):
        name = type(req).__name__
        if name == "ProtoOASymbolsListReq":
            return oa.ProtoOASymbolsListRes(
                symbol=[
                    oam.ProtoOALightSymbol(symbolId=41, symbolName="XAUUSD"),
                    oam.ProtoOALightSymbol(symbolId=1, symbolName="EURUSD"),
                    oam.ProtoOALightSymbol(symbolId=BTC_ID, symbolName="BTCUSD"),
                    oam.ProtoOALightSymbol(symbolId=99, symbolName="GBPUSD"),
                ]
            )
        if name == "ProtoOASymbolByIdReq":
            sid = req.symbolId[0]
            self.detail_calls.append(sid)
            if sid == BTC_ID and not self._btc_detail_ok:
                raise ctrader_service._CTraderError("error", code="SYMBOL_NOT_FOUND")
            digits = {41: 2, 1: 5, BTC_ID: self._btc_digits}[sid]
            return oa.ProtoOASymbolByIdRes(
                symbol=[
                    oam.ProtoOASymbol(
                        symbolId=sid,
                        digits=digits,
                        minVolume=100,
                        stepVolume=100,
                        maxVolume=100000000,
                    )
                ]
            )
        raise AssertionError(f"unexpected request {name}")

    def get_spots(self, ctid, symbol_ids):
        # BTC mid ~47,399.66, EURUSD 1.08500/1.08520, XAUUSD
        # 3757.10/3757.13 — raw ints in fixed 1/100000 wire units.
        raw = {
            BTC_ID: (4739966000, 4740034000),
            1: (108500, 108520),
            41: (375710000, 375713000),
        }
        return {sid: raw[sid] for sid in symbol_ids if sid in raw}

    def close(self):
        self.closed = True


def test_trading_session_fetches_detail_only_for_desk_symbols():
    raw = _FakeRawSession()
    ts = ctrader_service.TradingSession(raw, CTID)
    table = ts.symbols()
    # GBPUSD (id 99) is listed but NOT a desk symbol: no detail call.
    assert sorted(raw.detail_calls) == [1, 41, BTC_ID]
    assert table["GBPUSD"] == {"id": 99}


def test_trading_session_spot_scale_is_fixed_wire_units():
    # Run #18: BTCUSD's detail call SUCCEEDS live and returns
    # digits=2 (display precision), yet its ticks are 1/100000
    # wire units — dividing by 10**digits read ~1000x high. spots()
    # now always divides by 10**5, so the quote is right whether
    # or not the detail landed; a failed detail only leaves the
    # display digits unknown.
    raw = _FakeRawSession()
    ts = ctrader_service.TradingSession(raw, CTID)
    table = ts.symbols()
    assert "digits" not in table["BTCUSD"]  # detail failed: precision unknown
    spots = ts.spots([BTC_ID, 1, 41])
    # Before the round-2 fix this was (47399660.0, 47400340.0) for
    # BTCUSD — the ~1000x quote behind run #18's
    # "entry drift 99615.09%" SKIPPED_STALE.
    assert spots[BTC_ID] == (47399.66, 47400.34)
    assert spots[1] == (1.085, 1.0852)
    # XAUUSD has the same latent defect (digits=2): its quote must
    # also come out at the true scale, not 1000x high.
    assert spots[41] == (3757.10, 3757.13)


def test_trading_session_btc_scales_correctly_when_detail_lands():
    raw = _FakeRawSession(btc_detail_ok=True)
    ts = ctrader_service.TradingSession(raw, CTID)
    table = ts.symbols()
    # Live detail returns digits=2 (display); the wire scale is
    # still fixed 1/100000, so the quote must come out right.
    assert table["BTCUSD"]["digits"] == 2
    assert ts.spots([BTC_ID])[BTC_ID] == (47399.66, 47400.34)


def test_trading_session_zero_digits_means_unknown_not_two():
    raw = _FakeRawSession(btc_detail_ok=True, btc_digits=0)
    ts = ctrader_service.TradingSession(raw, CTID)
    table = ts.symbols()
    assert "digits" not in table["BTCUSD"]  # 0 means unknown, never guessed as 2
    assert ts.spots([BTC_ID])[BTC_ID] == (47399.66, 47400.34)


def test_trading_session_open_positions_reads_reconcile():
    # The desk's anti-stacking check reads open positions through
    # the same reconcile path as fetch_snapshot. Volumes cross the
    # boundary in real units (wire volume is x100).
    class _ReconcileRawSession:
        def call(self, req):
            assert type(req).__name__ == "ProtoOAReconcileReq"
            return oa.ProtoOAReconcileRes(
                position=[
                    oam.ProtoOAPosition(
                        positionId=777,
                        price=49676.0,
                        tradeData=oam.ProtoOATradeData(
                            symbolId=BTC_ID, volume=65, tradeSide=oam.ProtoOATradeSide.BUY
                        ),
                    ),
                    oam.ProtoOAPosition(
                        positionId=778,
                        price=3779.17,
                        tradeData=oam.ProtoOATradeData(
                            symbolId=41, volume=1900, tradeSide=oam.ProtoOATradeSide.SELL
                        ),
                    ),
                ]
            )

        def close(self):
            pass

    ts = ctrader_service.TradingSession(_ReconcileRawSession(), CTID)
    assert ts.open_positions() == [
        {
            "position_id": "777",
            "symbol_id": BTC_ID,
            "side": "BUY",
            "units": 0.65,
            "avg_price": 49676.0,
            "label": "",
        },
        {
            "position_id": "778",
            "symbol_id": 41,
            "side": "SELL",
            "units": 19.0,
            "avg_price": 3779.17,
            "label": "",
        },
    ]


# ---------------------------------------------------------------------------
# Session auth recovery (dashboard frozen at auth_failed)
#
# The dashboard process caches the access token; when the protobuf
# session rejected that cached token, fetch_snapshot failed with
# auth_failed on every poll and get_snapshot kept serving the last
# good snapshot forever — while a fresh process (the pipeline
# runner) authenticated fine. A session-level auth failure now
# forces ONE token refresh and ONE session retry.
# ---------------------------------------------------------------------------


def test_snapshot_session_auth_failure_forces_refresh_and_retries(monkeypatch):
    attempts = []
    token_calls = []

    def fake_authed(token):
        attempts.append(token)
        if token == "stale-access":
            raise ctrader_service._CTraderError("auth_failed", code="INVALID_TOKEN")
        return _factory(token)

    def fake_get_token(force=False):
        token_calls.append(force)
        return "fresh-access" if force else "stale-access"

    monkeypatch.setattr(ctrader_service, "_authed_session", fake_authed)
    monkeypatch.setattr(ctrader_service, "get_access_token", fake_get_token)
    snap = ctrader_service.fetch_snapshot()
    assert snap["available"] is True
    assert attempts == ["stale-access", "fresh-access"]
    assert token_calls == [False, True]  # cached first, then ONE forced refresh


def test_snapshot_non_auth_session_failure_does_not_refresh(monkeypatch):
    attempts = []
    token_calls = []

    def fake_authed(token):
        attempts.append(token)
        raise ctrader_service._CTraderError("unreachable")

    def fake_get_token(force=False):
        token_calls.append(force)
        return "tok"

    monkeypatch.setattr(ctrader_service, "_authed_session", fake_authed)
    monkeypatch.setattr(ctrader_service, "get_access_token", fake_get_token)
    snap = ctrader_service.fetch_snapshot()
    assert snap["available"] is False
    assert snap["reason"] == "unreachable"
    assert attempts == ["tok"]
    assert token_calls == [False]  # no forced refresh for non-auth failures


def test_refresh_save_failure_is_logged_loudly(monkeypatch, caplog):
    # A silently unsaved rotated token strands every other process
    # on a consumed refresh token; the failure must be logged (and
    # must never contain the token value).
    monkeypatch.setattr(ctrader_service, "_load_refresh_token", lambda: "old-refresh")
    monkeypatch.setattr(ctrader_service, "_save_refresh_token", lambda t: False)
    monkeypatch.setattr(
        ctrader_service,
        "_token_request",
        lambda params: {"accessToken": "new-access", "refreshToken": "rotated-refresh-value", "expiresIn": 2628000},
    )
    ctrader_service._token_cache["access"] = None
    with caplog.at_level(logging.WARNING, logger="web.ctrader_service"):
        assert ctrader_service.get_access_token(force=True) == "new-access"
    assert "could NOT be persisted" in caplog.text
    assert "rotated-refresh-value" not in caplog.text
    assert "old-refresh" not in caplog.text


# ---------------------------------------------------------------------------
# configuration_diagnosis: which check failed, named — so the
# pipeline can print "[cTrader Staging] NOT CONFIGURED: <reason>"
# instead of skipping the desk in silence. Must agree with
# execution_configured() in every scenario.
# ---------------------------------------------------------------------------


def test_configuration_diagnosis_missing_client_id(monkeypatch):
    monkeypatch.delenv("CTRADER_CLIENT_ID")
    ok, why = ctrader_service.configuration_diagnosis()
    assert ok is False
    assert "CTRADER_CLIENT_ID" in why
    assert ctrader_service.execution_configured() is False


def test_configuration_diagnosis_missing_client_secret(monkeypatch):
    monkeypatch.delenv("CTRADER_CLIENT_SECRET")
    ok, why = ctrader_service.configuration_diagnosis()
    assert ok is False
    assert "CTRADER_CLIENT_SECRET" in why
    assert ctrader_service.execution_configured() is False


def test_configuration_diagnosis_no_token_names_store(monkeypatch, _fake_mongo):
    monkeypatch.setenv("MONGODB_URI", "mongodb://mongo.example:27017/trading_desk")
    ok, why = ctrader_service.configuration_diagnosis()
    assert ok is False
    assert "no refresh token" in why
    assert "trading_desk.ctrader_auth" in why  # names the store checked
    assert ctrader_service.execution_configured() is False


def test_configuration_diagnosis_token_in_mongo(monkeypatch, _fake_mongo):
    monkeypatch.setenv("MONGODB_URI", "mongodb://mongo.example:27017/trading_desk")
    assert ctrader_service._save_refresh_token("refresh-value-123") is True
    ok, why = ctrader_service.configuration_diagnosis()
    assert ok is True
    assert "trading_desk.ctrader_auth" in why
    assert "refresh-value-123" not in why  # never surfaces the token
    assert ctrader_service.execution_configured() is True


def test_configuration_diagnosis_store_unreachable_no_seed(monkeypatch, _fake_mongo):
    # No MONGODB_URI: the token store cannot even be reached.
    ok, why = ctrader_service.configuration_diagnosis()
    assert ok is False
    assert "unreachable" in why
    assert ctrader_service.execution_configured() is False


def test_configuration_diagnosis_env_seed(monkeypatch, _fake_mongo):
    monkeypatch.setenv("CTRADER_REFRESH_TOKEN", "seed-value-9")
    ok, why = ctrader_service.configuration_diagnosis()
    assert ok is True
    assert "CTRADER_REFRESH_TOKEN" in why
    assert "seed-value-9" not in why
    assert ctrader_service.execution_configured() is True
