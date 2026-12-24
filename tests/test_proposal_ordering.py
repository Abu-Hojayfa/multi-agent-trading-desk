"""Strongest-first proposal ordering before Risk Manager sizing.

Runs #29-#31 (2026-12-18/21/22) discarded the strongest signals at
the 4-position cap: proposals were sized in scout order and
size_trade rejected whoever arrived after the slots filled (run #29:
US30, SNR 2.44 / NetE +4.69%, cut while weaker earlier proposals
took the slots). Abu's decision 2026-12-23: sort proposals SNR
descending, then NetE descending, immediately before sizing.
"""

from __future__ import annotations

import math
import sys
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

try:
    import model  # noqa: F401
except ImportError:
    _stub = MagicMock()
    sys.modules.setdefault("model", _stub)
    sys.modules.setdefault("model.kronos", _stub.kronos)

from config.settings import AlpacaConfig, RiskConfig
from modules.execution.risk_and_order import RiskAndOrderManager
from modules.trading_agents.committee import TradeProposal
from modules.world_monitor.scout import MacroBrief
from scripts.run_pipeline import sort_proposals_strongest_first


def _proposal(ticker, confidence=0.8, entry=100.0, sl=95.0, tp1=110.0):
    return TradeProposal(
        ticker=ticker,
        decision="BUY",
        confidence_score=confidence,
        entry_price=entry,
        stop_loss=sl,
        take_profit_1=tp1,
        take_profit_2=tp1,
        take_profit_3=tp1,
        reward_to_risk=2.0,
        bull_arguments=[],
        bear_arguments=[],
        why_this_could_fail="test",
        committee_verdict_summary="test",
    )


def _fates(**metrics):
    """metrics: ticker -> (path_snr, net_expected_return_pct)."""
    return {
        ticker: {"ticker": ticker, "path_snr": snr, "net_expected_return_pct": net}
        for ticker, (snr, net) in metrics.items()
    }


def _tickers(proposals):
    return [p.ticker for p in proposals]


def test_snr_is_primary_over_nete():
    weak_snr_big_net = _proposal("EURUSD")
    strong_snr_small_net = _proposal("US30")
    fates = _fates(EURUSD=(0.30, 9.99), US30=(2.44, 0.10))
    ordered = sort_proposals_strongest_first([weak_snr_big_net, strong_snr_small_net], fates)
    assert _tickers(ordered) == ["US30", "EURUSD"]


def test_nete_breaks_snr_tie_then_confidence_then_ticker():
    proposals = [
        _proposal("QQQ", confidence=0.99),
        _proposal("SPY", confidence=0.80),
        _proposal("USTEC", confidence=0.90),
        _proposal("BTCUSD", confidence=0.90),
        _proposal("XAUUSD", confidence=0.90),
    ]
    fates = _fates(
        QQQ=(1.00, 1.00),     # same SNR, lower NetE -> after the 2.00 group
        SPY=(1.00, 2.00),     # NetE group, lowest confidence -> last of group
        USTEC=(1.00, 2.00),   # confidence tie with BTCUSD/XAUUSD -> ticker asc
        BTCUSD=(1.00, 2.00),
        XAUUSD=(1.00, 2.00),
    )
    ordered = sort_proposals_strongest_first(proposals, fates)
    assert _tickers(ordered) == ["BTCUSD", "USTEC", "XAUUSD", "SPY", "QQQ"]


def test_missing_metrics_sort_last_never_first():
    proposals = [
        _proposal("NOFATE"),                    # no fate entry at all
        _proposal("NANSNR"),                    # NaN SNR, huge NetE
        _proposal("NONESNR"),                   # None SNR
        _proposal("INFSNR"),                    # inf SNR is broken telemetry, not strength
        _proposal("NONET"),                     # present SNR, missing NetE
        _proposal("WEAK"),                      # present but weakest real metrics
    ]
    fates = _fates(
        NANSNR=(float("nan"), 99.0),
        NONESNR=(None, 99.0),
        INFSNR=(float("inf"), 99.0),
        NONET=(0.20, None),
        WEAK=(0.20, -5.0),
    )
    ordered = sort_proposals_strongest_first(proposals, fates)
    # Present-SNR proposals first (missing NetE after present NetE at
    # equal SNR); every missing-SNR proposal after all of them —
    # among those, present NetE still ranks ahead of missing NetE,
    # then ticker ascending (equal confidence).
    assert _tickers(ordered) == ["WEAK", "NONET", "INFSNR", "NANSNR", "NONESNR", "NOFATE"]


def test_cap_admits_strongest_when_slots_scarce():
    """Run-#29 shape through the real size_trade cap: 3 positions
    open (cap 4), weaker proposal earlier in scout order, stronger
    later. Strongest-first sizing must size the strong one and
    discard the weak one at the cap — not the reverse."""
    manager = RiskAndOrderManager(
        risk_config=RiskConfig(), alpaca_config=AlpacaConfig(), use_alpaca_client=False
    )
    assert manager.risk_config.max_concurrent_positions == 4

    weak = _proposal("EURUSD", confidence=0.90, entry=1.0700, sl=1.0650, tp1=1.0800)
    strong = _proposal("US30", confidence=1.00, entry=46000.0, sl=45500.0, tp1=47000.0)
    fates = _fates(EURUSD=(0.40, 0.80), US30=(2.44, 4.69))

    open_positions = [
        {"ticker": t, "symbol": t, "action": "BUY", "qty": 10.0,
         "entry_price": 100.0, "dollar_risk": 50.0, "notional": 1000.0}
        for t in ("SPY", "QQQ", "GLD")
    ]

    sized, discarded = [], {}
    for prop in sort_proposals_strongest_first([weak, strong], fates):
        discard = {}
        order = manager.size_trade(
            prop, equity=100000.0, open_positions=open_positions,
            current_drawdown_pct=0.0, discard=discard,
        )
        if order:
            sized.append(order.ticker)
            open_positions.append(
                {"ticker": order.ticker, "symbol": order.broker_symbol or order.ticker,
                 "action": order.action, "qty": order.quantity,
                 "entry_price": order.entry_price, "dollar_risk": order.dollar_risk,
                 "notional": order.notional_value or order.quantity * order.entry_price}
            )
        else:
            discarded[prop.ticker] = discard.get("reason")

    assert sized == ["US30"]
    assert "max concurrent positions (4) reached" in discarded["EURUSD"]


def test_pipeline_sizes_strongest_first_at_cap(monkeypatch):
    """End-to-end: scout flags the weak ticker first, cap allows one
    new position; the strong later ticker is sized, the weak one is
    DISCARDED at the cap, and the brief states the selection order."""
    import scripts.run_pipeline as pipe_mod
    import web.ledger as ledger_mod

    monkeypatch.setenv("MAX_CONCURRENT_POSITIONS", "1")

    macro = MacroBrief(
        timestamp="2026-12-23T13:00:00+00:00",
        headline_summary=["Test headline"],
        geopolitical_risk_score=0.47,
        market_regime="Inflation Shock",
        flagged_tickers=["EURUSD", "US30"],  # weak first in scout order
    )

    def fake_forecast(ticker, **kw):
        metrics = {
            "EURUSD": dict(consensus_score=0.90, path_snr=0.40,
                           net_expected_return_pct=0.80, last_close=1.07),
            "US30": dict(consensus_score=1.00, path_snr=2.44,
                         net_expected_return_pct=4.69, last_close=46000.0),
        }[ticker]
        return SimpleNamespace(
            consensus_direction="BULLISH", bullish_paths=90, bearish_paths=10,
            passes_filter=True, expected_return_pct=metrics["net_expected_return_pct"],
            p10_price=metrics["last_close"] * 0.98,
            p50_price=metrics["last_close"] * 1.02,
            p90_price=metrics["last_close"] * 1.05,
            **metrics,
        )

    def fake_fetch(ticker, lookback_bars=None):
        idx = pd.date_range("2026-09-01", periods=120, freq="1h", tz="UTC")
        closes = [100.0 + i for i in range(120)]
        return pd.DataFrame(
            {"open": closes, "high": [c + 1 for c in closes],
             "low": [c - 1 for c in closes], "close": closes,
             "volume": [1000.0] * 120},
            index=idx,
        )

    proposals = {
        "EURUSD": _proposal("EURUSD", confidence=0.90, entry=1.0700, sl=1.0650, tp1=1.0800),
        "US30": _proposal("US30", confidence=1.00, entry=46000.0, sl=45500.0, tp1=47000.0),
    }

    snapshot_kwargs = {}

    def fake_snapshot(**kw):
        snapshot_kwargs.update(kw)
        return "run_test"

    with patch.object(pipe_mod.WorldMonitorScout, "run_scout", return_value=macro), \
            patch.object(pipe_mod, "fetch_recent_market_data", side_effect=fake_fetch), \
            patch.object(pipe_mod.KronosPathForecaster, "run_100_paths", side_effect=fake_forecast), \
            patch.object(pipe_mod.TradingCommittee, "evaluate_candidate",
                         side_effect=lambda ticker, *a, **kw: proposals[ticker]), \
            patch.object(ledger_mod, "record_pipeline_snapshot", side_effect=fake_snapshot):
        out = pipe_mod.run_overnight_pipeline(
            tickers=["EURUSD", "US30"], sample_count=5, dry_run=True,
        )

    assert [o.ticker for o in out["sized_trades"]] == ["US30"]
    fates = {f["ticker"]: f for f in out["fates"]}
    assert fates["US30"]["outcome"] == "SIZED"
    assert fates["EURUSD"]["outcome"] == "DISCARDED"
    assert "max concurrent positions (1) reached" in fates["EURUSD"]["reason"]
    assert (
        "Selection order (strongest first, SNR then NetE): "
        "US30 (SNR 2.44, NetE +4.69%) > EURUSD (SNR 0.40, NetE +0.80%)"
        in snapshot_kwargs["brief_text"]
    )
    assert math.isfinite(out["sized_trades"][0].quantity)
