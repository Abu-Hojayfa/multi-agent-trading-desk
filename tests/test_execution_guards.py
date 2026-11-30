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
    out = tmp_path / "staged.json"
    results = mgr.stage_bracket_orders([first, dupe, other], dry_run=True, output_file=out)
    assert [o.status for o in results] == ["SIMULATED", "SKIPPED_DUPLICATE", "SIMULATED"]


def test_opposite_side_same_symbol_is_not_a_duplicate(tmp_path):
    mgr = _manager()
    buy, sell = _order(action="BUY"), _order(action="SELL", entry=500.0, sl=505.0, tp=490.0)
    results = mgr.stage_bracket_orders([buy, sell], dry_run=True, output_file=tmp_path / "s.json")
    assert results[1].status != "SKIPPED_DUPLICATE"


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


def test_bracket_tif_defaults_to_gtc(monkeypatch):
    monkeypatch.delenv("ALPACA_ORDER_TIF", raising=False)
    assert AlpacaConfig().order_tif == "gtc"
    from alpaca.trading.enums import TimeInForce

    assert RiskAndOrderManager._resolve_tif(AlpacaConfig().order_tif) is TimeInForce.GTC
    # Explicit override still honoured.
    monkeypatch.setenv("ALPACA_ORDER_TIF", "day")
    assert AlpacaConfig().order_tif == "day"
