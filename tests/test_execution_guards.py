"""
Guards added after the 2026-11-30 live incidents:

1. Duplicate staging — the same GLD bracket was submitted twice in one
   run, doubling the position's risk. stage_bracket_orders now allows
   one bracket per broker symbol + side per run and marks repeats
   SKIPPED_DUPLICATE.
2. Deterministic client_order_id — re-submitting an identical bracket
   on the same day is rejected by Alpaca itself (cross-run safety net).
3. Bracket TIF defaults to GTC — DAY brackets expired at the first
   close and left the GLD position without a live stop.
"""

from __future__ import annotations

import sys
from datetime import datetime, timezone
from pathlib import Path
from unittest.mock import MagicMock

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

# The execution module's import chain reaches the Kronos forecaster,
# which needs the vendored Kronos model package (vendor/Kronos — not
# part of this repo). When it is absent (e.g. a web-only checkout),
# stub it so the execution guards can still be tested; the stub never
# shadows the real package when it is present.
try:
    import model  # noqa: F401
except ImportError:
    _stub = MagicMock()
    sys.modules.setdefault("model", _stub)
    sys.modules.setdefault("model.kronos", _stub.kronos)

from config.settings import AlpacaConfig, RiskConfig
from modules.execution.risk_and_order import RiskAndOrderManager, SizedTradeOrder
from modules.trading_agents.committee import TradeProposal
from modules.world_monitor.scout import MacroBrief


def _order(ticker="SPY", action="BUY", qty=10.0, entry=500.0, sl=495.0, tp=510.0):
    return SizedTradeOrder(
        ticker=ticker,
        action=action,
        order_type="BRACKET",
        quantity=qty,
        entry_price=entry,
        stop_loss=sl,
        take_profit_1=tp,
        take_profit_2=515.0,
        take_profit_3=520.0,
        dollar_risk=50.0,
        reward_to_risk=2.0,
        why_this_could_fail="test",
        staged_at="2026-12-01T00:00:00+00:00",
        status="STAGED",
    )


def _manager():
    return RiskAndOrderManager(use_alpaca_client=False)


def test_duplicate_bracket_skipped_in_same_run(tmp_path):
    mgr = _manager()
    first, dupe, other = _order(), _order(), _order(ticker="NVDA", entry=180.0, sl=175.0, tp=190.0)
    # Fresh staged_at: the fixture default (2026-12-01) ages past the
    # signal-age guard as wall-clock time passes, which made this test
    # fail on the untouched tree from 2026-12-03 onward.
    fresh = datetime.now(timezone.utc).isoformat()
    for o in (first, dupe, other):
        o.staged_at = fresh
    out = tmp_path / "staged.json"
    results = mgr.stage_bracket_orders([first, dupe, other], dry_run=True, output_file=out)
    assert [o.status for o in results] == ["SIMULATED", "SKIPPED_DUPLICATE", "SIMULATED"]


def test_opposite_side_same_symbol_is_not_a_duplicate(tmp_path):
    mgr = _manager()
    buy, sell = _order(action="BUY"), _order(action="SELL", entry=500.0, sl=505.0, tp=490.0)
    fresh = datetime.now(timezone.utc).isoformat()
    buy.staged_at = sell.staged_at = fresh
    results = mgr.stage_bracket_orders([buy, sell], dry_run=True, output_file=tmp_path / "s.json")
    assert [o.status for o in results] == ["SIMULATED", "SIMULATED"]


def test_client_order_id_is_deterministic():
    mgr = _manager()
    now = datetime(2026, 12, 1, 14, 25, tzinfo=timezone.utc)

    def fresh_order(**kw):
        o = _order(**kw)
        o.staged_at = "2026-12-01T13:30:00+00:00"  # within the 12h staleness window of `now`
        return o

    r1 = mgr.stage_alpaca_bracket_order(fresh_order(), dry_run=True, now_utc=now)
    r2 = mgr.stage_alpaca_bracket_order(fresh_order(), dry_run=True, now_utc=now)
    cid1 = r1["payload"]["client_order_id"]
    cid2 = r2["payload"]["client_order_id"]
    assert cid1 == cid2
    assert cid1.startswith("matd-SPY-BUY-")
    assert cid1.endswith("-20261201")
    # A different bracket must produce a different id.
    r3 = mgr.stage_alpaca_bracket_order(fresh_order(qty=11.0), dry_run=True, now_utc=now)
    assert r3["payload"]["client_order_id"] != cid1


def _proposal(entry, stop, tp1, ticker="EURUSD"):
    return TradeProposal(
        ticker=ticker,
        decision="BUY",
        confidence_score=0.8,
        entry_price=entry,
        stop_loss=stop,
        take_profit_1=tp1,
        take_profit_2=tp1,
        take_profit_3=tp1,
        reward_to_risk=2.0,
        bull_arguments=[],
        bear_arguments=[],
        why_this_could_fail="test",
        committee_verdict_summary="test",
    )


def _sizer():
    return RiskAndOrderManager(
        risk_config=RiskConfig(), alpaca_config=AlpacaConfig(), use_alpaca_client=False
    )


def test_brief_replica_sizes_to_full_one_percent_under_new_caps():
    # The 2026-11-29 brief's EURUSD setup: under the old 2x cap this sized
    # to ~$535 (0.53%); at 4x it must reach the intended 1% ($1,000).
    sized = _sizer().size_trade(_proposal(1.09378, 1.09086, 1.09963), equity=100_000.0)
    assert sized is not None
    assert sized.leverage_capped is False
    assert sized.intended_dollar_risk == 1000.0
    assert sized.dollar_risk > 990.0


def test_ultra_tight_stop_is_capped_and_flagged():
    # 0.1% stop distance needs 10x notional for 1% risk -> 4x cap binds.
    sized = _sizer().size_trade(_proposal(1.10000, 1.09890, 1.10220), equity=100_000.0)
    assert sized is not None
    assert sized.leverage_capped is True
    assert sized.intended_dollar_risk == 1000.0
    assert 395.0 < sized.dollar_risk < 405.0  # 4x x 0.1% = 0.4% of equity


def test_brief_flags_leverage_capped_trades(tmp_path):
    mgr = _sizer()
    capped = mgr.size_trade(_proposal(1.10000, 1.09890, 1.10220), equity=100_000.0)
    normal = mgr.size_trade(_proposal(1.09378, 1.09086, 1.09963), equity=100_000.0)
    macro = MacroBrief(
        timestamp="2026-12-01T00:00:00+00:00",
        headline_summary=["Test headline"],
        geopolitical_risk_score=0.5,
        market_regime="Inflation Shock",
        flagged_tickers=[],
    )
    brief = mgr.generate_morning_brief(macro, [capped], output_file=tmp_path / "b1.txt")
    assert "LEVERAGE-CAPPED" in brief
    brief2 = mgr.generate_morning_brief(macro, [normal], output_file=tmp_path / "b2.txt")
    assert "LEVERAGE-CAPPED" not in brief2


class _SweepClient:
    def __init__(self, orders):
        self._orders = orders
        self.cancelled = []

    def get_orders(self, filter=None):
        return list(self._orders)

    def cancel_order_by_id(self, order_id):
        self.cancelled.append(order_id)


def _open_order(oid, cid, order_class="bracket", filled="0", status="new",
                submitted=datetime(2026, 11, 28, 14, 25, tzinfo=timezone.utc), symbol="GLD"):
    from types import SimpleNamespace

    return SimpleNamespace(
        id=oid, client_order_id=cid, order_class=order_class, filled_qty=filled,
        status=status, submitted_at=submitted, symbol=symbol,
    )


def _sweep_orders():
    return [
        _open_order("o1", "matd-GLD-BUY-205-333.49-328.62-343.23-20261128"),  # stale desk entry -> cancel
        _open_order("o2", "matd-GLD-BUY-205-333.49-328.62-343.23-20261201",
                    submitted=datetime(2026, 12, 1, 11, 0, tzinfo=timezone.utc)),  # same-day -> keep
        _open_order("o3", "a1b2-manual-order"),  # manual -> keep
        _open_order("o4", "matd-GLD-BUY-205-333.49-328.62-343.23-20261128", filled="205"),  # filled -> keep
        _open_order("o5", "matd-GLD-SELL-410", order_class="simple"),  # not a bracket -> keep
    ]


def test_expiry_sweep_cancels_only_stale_desk_entries():
    mgr = _manager()
    client = _SweepClient(_sweep_orders())
    mgr.alpaca_client = client
    now = datetime(2026, 12, 1, 12, 0, tzinfo=timezone.utc)
    results = mgr.cancel_stale_entries(now_utc=now)
    assert client.cancelled == ["o1"]
    assert len(results) == 1 and results[0]["result"] == "CANCELLED"
    assert results[0]["symbol"] == "GLD"


def test_expiry_sweep_dry_run_cancels_nothing():
    mgr = _manager()
    client = _SweepClient(_sweep_orders())
    mgr.alpaca_client = client
    now = datetime(2026, 12, 1, 12, 0, tzinfo=timezone.utc)
    results = mgr.cancel_stale_entries(now_utc=now, dry_run=True)
    assert client.cancelled == []
    assert len(results) == 1 and results[0]["result"] == "WOULD_CANCEL"


def test_expiry_sweep_without_client_is_noop():
    mgr = _manager()
    assert mgr.cancel_stale_entries() == []


def test_brief_renders_desk_ops_notes(tmp_path):
    mgr = _sizer()
    normal = mgr.size_trade(_proposal(1.09378, 1.09086, 1.09963), equity=100_000.0)
    macro = MacroBrief(
        timestamp="2026-12-01T00:00:00+00:00",
        headline_summary=["Test headline"],
        geopolitical_risk_score=0.5,
        market_regime="Inflation Shock",
        flagged_tickers=[],
    )
    brief = mgr.generate_morning_brief(
        macro, [normal], output_file=tmp_path / "b.txt",
        notes=["Expired stale entry: GLD bracket staged 2026-11-28 never filled — CANCELLED."],
    )
    assert "DESK OPS" in brief and "Expired stale entry" in brief


def test_bracket_tif_defaults_to_gtc(monkeypatch):
    monkeypatch.delenv("ALPACA_ORDER_TIF", raising=False)
    assert AlpacaConfig().order_tif == "gtc"
    from alpaca.trading.enums import TimeInForce

    assert RiskAndOrderManager._resolve_tif(AlpacaConfig().order_tif) is TimeInForce.GTC
    # Explicit override still honoured.
    monkeypatch.setenv("ALPACA_ORDER_TIF", "day")
    assert AlpacaConfig().order_tif == "day"


# ------------------------------------------------------------------
# Buying-power guard (added after run #10, 2026-12-02): sizing had
# approved a EURUSD/FXE bracket whose $355,409 cost basis exceeded
# the account's $239,371 buying power; Alpaca rejected it (40310000)
# and the trade silently stayed a paper staged order. Staging now
# scales the share quantity down to fit live buying power.
# ------------------------------------------------------------------

from types import SimpleNamespace


class _BPClient:
    """Fake Alpaca client with a configurable buying power."""

    def __init__(self, buying_power):
        self._bp = buying_power
        self.submitted = []

    def get_account(self):
        return SimpleNamespace(buying_power=self._bp)

    def submit_order(self, order_data=None):
        self.submitted.append(order_data)
        return SimpleNamespace(id="bp-order-1")


_NOW_BP = datetime(2026, 12, 2, 14, 23, tzinfo=timezone.utc)


def _fxe_order():
    # Run #10's approved EURUSD setup, verbatim.
    o = _order(ticker="EURUSD", qty=327589.16, entry=1.08448, sl=1.08140, tp=1.09064)
    o.dollar_risk = 1009.44
    o.staged_at = "2026-12-02T14:00:00+00:00"
    return o


def _qqq_order():
    o = _order(ticker="QQQ", qty=77.0, entry=670.005, sl=657.04608, tp=695.92285)
    o.staged_at = "2026-12-02T14:00:00+00:00"
    return o


def test_buying_power_scales_oversized_proxy_bracket():
    mgr = _manager()
    client = _BPClient("239370.68")  # run #10's live buying power
    mgr.alpaca_client = client
    res = mgr.stage_alpaca_bracket_order(_fxe_order(), proxy_price=97.14, now_utc=_NOW_BP)
    assert res["status"] == "SUBMITTED"
    assert res["buying_power_scaled"] is True
    requested = res["requested_broker_qty"]
    fitted = int(res["payload"]["qty"])
    assert 1 <= fitted < requested
    assert fitted * res["payload"]["limit_price"] <= 239370.68
    # The deterministic client order id carries the SCALED quantity.
    assert f"-{fitted}-" in res["payload"]["client_order_id"]


def test_buying_power_leaves_fitting_bracket_untouched():
    mgr = _manager()
    mgr.alpaca_client = _BPClient("10000000.00")
    res = mgr.stage_alpaca_bracket_order(_qqq_order(), now_utc=_NOW_BP)
    assert res["status"] == "SUBMITTED"
    assert res["payload"]["qty"] == 77
    assert "buying_power_scaled" not in res


def test_buying_power_rejects_when_not_one_share_fits():
    mgr = _manager()
    client = _BPClient("10.00")
    mgr.alpaca_client = client
    res = mgr.stage_alpaca_bracket_order(_qqq_order(), now_utc=_NOW_BP)
    assert res["status"] == "REJECTED"
    assert "Insufficient buying power" in res["reason"]
    assert client.submitted == []


def test_buying_power_fetch_failure_fails_open():
    class _DownClient(_BPClient):
        def get_account(self):
            raise RuntimeError("api down")

    mgr = _manager()
    mgr.alpaca_client = _DownClient("0")
    res = mgr.stage_alpaca_bracket_order(_qqq_order(), now_utc=_NOW_BP)
    assert res["status"] == "SUBMITTED"
    assert res["payload"]["qty"] == 77


# ------------------------------------------------------------------
# Staging count honesty (run #26, 2026-12-15): the log claimed
# "Staged 2 bracket orders" when only the EURUSD/FXE bracket was
# dispatched — BTCUSD is UNSUPPORTED on Alpaca (no crypto brackets)
# but was still counted, because stage_bracket_orders returns every
# blueprint (audit trail) and both log lines printed len(results).
# The summary must count only SUBMITTED as dispatched and name the
# rest with their status.
# ------------------------------------------------------------------


def test_staging_log_counts_only_dispatched_orders(tmp_path, capsys):
    mgr = _manager()
    client = _BPClient("10000000.00")
    mgr.alpaca_client = client
    fresh = datetime.now(timezone.utc).isoformat()
    eur = _fxe_order()
    eur.staged_at = fresh
    btc = _order(ticker="BTCUSD", qty=0.5, entry=90000.0, sl=88000.0, tp=94000.0)
    btc.staged_at = fresh
    results = mgr.stage_bracket_orders(
        [eur, btc], dry_run=False, output_file=tmp_path / "s.json",
        proxy_prices={"EURUSD": 97.14},
    )
    # Audit trail unchanged: both blueprints returned and persisted.
    assert [o.status for o in results] == ["SUBMITTED", "UNSUPPORTED"]
    assert len(client.submitted) == 1
    out = capsys.readouterr().out
    assert "1/2 dispatched" in out
    assert "not dispatched: BTCUSD=UNSUPPORTED" in out
    assert "Saved 2 orders" not in out


def test_staging_summary_dry_run_simulated_is_not_a_failure():
    orders = [_order(), _order(ticker="NVDA", entry=180.0, sl=175.0, tp=190.0)]
    for o in orders:
        o.status = "SIMULATED"
    assert RiskAndOrderManager.staging_summary(orders, dry_run=True) == (
        "0/2 dispatched; 2 simulated"
    )
    # Same statuses in a live run mean nothing reached the broker.
    assert RiskAndOrderManager.staging_summary(orders, dry_run=False) == (
        "0/2 dispatched; not dispatched: SPY=SIMULATED, NVDA=SIMULATED"
    )
    assert RiskAndOrderManager.staging_summary([], dry_run=False) == "0/0 dispatched"
