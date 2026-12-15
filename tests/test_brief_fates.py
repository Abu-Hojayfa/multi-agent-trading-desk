"""Brief ticker fates + USTEC/US30 forecast mapping.

Run #25 (2026-12-14) sized zero trades because the committee macro
veto fired at geo_risk 0.98, but the morning brief blamed the
consensus filter — generate_morning_brief received only sized
trades. Fates are now recorded at each pipeline stage and threaded
into the brief and the persisted snapshot.

USTEC/US30 had no yfinance mapping in fetch_recent_market_data, so
they failed to forecast on every run since run #13 (2026-12-04).
They now map to the Yahoo index symbols ^NDX / ^DJI.
"""

from __future__ import annotations

import sys
from pathlib import Path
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
from web.ledger import list_runs, record_pipeline_snapshot


def _manager():
    return RiskAndOrderManager(
        risk_config=RiskConfig(), alpaca_config=AlpacaConfig(), use_alpaca_client=False
    )


def _macro():
    return MacroBrief(
        timestamp="2026-12-14T13:00:00+00:00",
        headline_summary=["Test headline"],
        geopolitical_risk_score=0.98,
        market_regime="Inflation Shock",
        flagged_tickers=["XAUUSD", "EURUSD", "BTCUSD", "USTEC", "US30", "SPY", "QQQ"],
    )


def _proposal(ticker="EURUSD", decision="BUY", entry=1.09378, sl=1.09086, tp1=1.09963):
    return TradeProposal(
        ticker=ticker,
        decision=decision,
        confidence_score=0.8,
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


# Run #25's actual fates: consensus passed, macro veto fired.
RUN25_FATES = [
    {
        "ticker": "XAUUSD",
        "outcome": "FILTERED",
        "reason": "consensus 52% < 70%",
        "consensus_direction": "BEARISH",
        "consensus_score": 0.52,
        "path_snr": 0.40,
        "net_expected_return_pct": 0.30,
    },
    {
        "ticker": "BTCUSD",
        "outcome": "VETOED",
        "reason": "Extreme geopolitical risk (0.98) blocks long BTCUSD",
        "consensus_direction": "BULLISH",
        "consensus_score": 1.0,
        "path_snr": 0.84,
        "net_expected_return_pct": 2.37,
    },
    {
        "ticker": "QQQ",
        "outcome": "VETOED",
        "reason": "Extreme geopolitical risk (0.98) blocks long QQQ",
        "consensus_direction": "BULLISH",
        "consensus_score": 1.0,
        "path_snr": 0.50,
        "net_expected_return_pct": 0.80,
    },
]


def test_brief_all_vetoed_states_vetoes_not_blanket_sentence(tmp_path):
    brief = _manager().generate_morning_brief(
        _macro(), [], output_file=tmp_path / "b.txt", fates=RUN25_FATES
    )
    assert "No trades passed the strict 70% Kronos consensus" not in brief
    assert "TICKER FATES" in brief
    assert "BTCUSD: VETOED — Extreme geopolitical risk (0.98) blocks long BTCUSD" in brief
    assert "QQQ: VETOED" in brief
    assert "XAUUSD: FILTERED — consensus 52% < 70%" in brief
    assert "100% BULLISH" in brief


def test_brief_empty_without_fates_is_honest(tmp_path):
    brief = _manager().generate_morning_brief(_macro(), [], output_file=tmp_path / "b.txt")
    assert "No trades sized today." in brief
    assert "strict 70% Kronos consensus" not in brief


def test_brief_with_sized_trade_unchanged_in_substance(tmp_path):
    mgr = _manager()
    sized = mgr.size_trade(_proposal(), equity=100_000.0)
    assert sized is not None
    fates = [
        {
            "ticker": "EURUSD",
            "outcome": "SIZED",
            "side": "BUY",
            "entry_price": sized.entry_price,
            "stop_loss": sized.stop_loss,
            "take_profit_1": sized.take_profit_1,
        },
        RUN25_FATES[1],
    ]
    brief = mgr.generate_morning_brief(
        _macro(), [sized], output_file=tmp_path / "b.txt", fates=fates
    )
    # Setup block intact.
    assert "[1] EURUSD - BUY" in brief
    assert "Entry Price:" in brief
    assert "WHY THIS COULD FAIL" in brief
    # Non-sized fate listed; sized ticker not repeated in fates.
    assert "BTCUSD: VETOED" in brief
    assert "EURUSD: SIZED" not in brief


def test_snapshot_carries_fates_and_old_runs_read_empty(tmp_path):
    db = tmp_path / "predictions.db"
    record_pipeline_snapshot(
        market_regime="Inflation Shock",
        geopolitical_risk_score=0.98,
        headlines=["h"],
        brief_text="brief",
        forecasts=[],
        orders=[],
        db_path=db,
        fates=RUN25_FATES,
    )
    runs = list_runs(db_path=db)
    assert len(runs) == 1
    assert runs[0]["fates"] == RUN25_FATES
    assert runs[0]["headlines"] == ["h"]
    assert runs[0]["brief_text"] == "brief"

    # A snapshot recorded without fates (pre-fix callers) reads back
    # with an empty list, not an error or a missing key.
    db2 = tmp_path / "predictions2.db"
    record_pipeline_snapshot(
        market_regime="Risk-On",
        geopolitical_risk_score=0.25,
        headlines=[],
        brief_text="brief",
        forecasts=[],
        orders=[],
        db_path=db2,
    )
    assert list_runs(db_path=db2)[0]["fates"] == []


def test_size_trade_discard_reason_captured_at_source():
    mgr = _manager()

    discard = {}
    assert mgr.size_trade(_proposal(decision="HOLD"), equity=100_000.0, discard=discard) is None
    assert "HOLD" in discard["reason"]

    discard = {}
    low_rr = _proposal(tp1=1.09670)  # R:R ~1.0
    low_rr.reward_to_risk = 1.0
    assert mgr.size_trade(low_rr, equity=100_000.0, discard=discard) is None
    assert "R:R" in discard["reason"]

    discard = {}
    open_pos = [{"ticker": "FXE", "action": "BUY", "notional": 50_000.0}]
    assert (
        mgr.size_trade(_proposal(), equity=100_000.0, open_positions=open_pos, discard=discard)
        is None
    )
    assert "position already open (FXE)" in discard["reason"]

    # Without the discard dict, behaviour is unchanged.
    assert mgr.size_trade(_proposal(decision="HOLD"), equity=100_000.0) is None
    assert mgr.size_trade(_proposal(), equity=100_000.0) is not None


def _fake_yf_frame(base=25_000.0, n=450):
    idx = pd.date_range("2026-09-01", periods=n, freq="1h", tz="UTC")
    closes = [base + i for i in range(n)]
    return pd.DataFrame(
        {
            "Open": closes,
            "High": [c + 10 for c in closes],
            "Low": [c - 10 for c in closes],
            "Close": closes,
            "Volume": [1000.0] * n,
        },
        index=idx,
    )


def test_ustec_us30_yfinance_mapping_resolves():
    import scripts.run_pipeline as pipe_mod

    seen = {}

    def fake_download(symbol, period=None, interval=None, progress=False):
        seen[symbol] = (period, interval)
        return _fake_yf_frame()

    with patch.object(pipe_mod.yf, "download", side_effect=fake_download):
        df_ustec = pipe_mod.fetch_recent_market_data("USTEC", lookback_bars=400)
        df_us30 = pipe_mod.fetch_recent_market_data("US30", lookback_bars=400)
        df_spy = pipe_mod.fetch_recent_market_data("SPY", lookback_bars=400)

    # Index symbols, at the forecaster's requested shape.
    assert seen["^NDX"] == ("3mo", "1h")
    assert seen["^DJI"] == ("3mo", "1h")
    # Direct Alpaca tickers pass through unchanged.
    assert "SPY" in seen
    for df in (df_ustec, df_us30, df_spy):
        assert len(df) == 450
        assert {"open", "high", "low", "close", "volume"} <= set(df.columns)


def test_pipeline_records_fates_at_each_stage():
    """End-to-end fate flow: vetoed / filtered / forecast-failed /
    not-flagged tickers each carry the deciding stage's reason into
    the pipeline result, the brief, and the snapshot call."""
    from types import SimpleNamespace

    import scripts.run_pipeline as pipe_mod
    import web.ledger as ledger_mod

    macro = MacroBrief(
        timestamp="2026-12-14T13:00:00+00:00",
        headline_summary=["Test headline"],
        geopolitical_risk_score=0.98,
        market_regime="Inflation Shock",
        flagged_tickers=["BTCUSD", "XAUUSD", "USTEC"],
    )

    def fake_forecast(ticker, **kw):
        if ticker == "BTCUSD":
            return SimpleNamespace(
                consensus_direction="BULLISH", consensus_score=1.0,
                bullish_paths=100, bearish_paths=0, path_snr=0.84,
                net_expected_return_pct=2.37, passes_filter=True,
                expected_return_pct=2.42, p10_price=90.0, p50_price=102.0,
                p90_price=110.0, last_close=100.0,
            )
        return SimpleNamespace(
            consensus_direction="BEARISH", consensus_score=0.52,
            bullish_paths=48, bearish_paths=52, path_snr=0.40,
            net_expected_return_pct=0.30, passes_filter=False,
            expected_return_pct=-0.30, p10_price=90.0, p50_price=99.0,
            p90_price=110.0, last_close=100.0,
        )

    def fake_fetch(ticker, lookback_bars=None):
        if ticker == "USTEC":
            raise RuntimeError("Could not retrieve candlestick data for USTEC (empty yfinance response)")
        df = _fake_yf_frame(base=100.0, n=120)
        df.columns = [c.lower() for c in df.columns]
        return df

    veto = _proposal(ticker="BTCUSD", decision="HOLD", entry=100.0, sl=95.0, tp1=110.0)
    veto.veto_reason = "Extreme geopolitical risk (0.98) blocks long BTCUSD"

    snapshot_kwargs = {}

    def fake_snapshot(**kw):
        snapshot_kwargs.update(kw)
        return "run_test"

    with patch.object(pipe_mod.WorldMonitorScout, "run_scout", return_value=macro), \
            patch.object(pipe_mod, "fetch_recent_market_data", side_effect=fake_fetch), \
            patch.object(pipe_mod.KronosPathForecaster, "run_100_paths", side_effect=fake_forecast), \
            patch.object(pipe_mod.TradingCommittee, "evaluate_candidate", return_value=veto), \
            patch.object(ledger_mod, "record_pipeline_snapshot", side_effect=fake_snapshot):
        out = pipe_mod.run_overnight_pipeline(
            tickers=["BTCUSD", "XAUUSD", "USTEC", "SPY"],
            sample_count=5,
            dry_run=True,
        )

    fates = {f["ticker"]: f for f in out["fates"]}
    assert fates["BTCUSD"]["outcome"] == "VETOED"
    assert "geo" in fates["BTCUSD"]["reason"].lower() or "geopolitical" in fates["BTCUSD"]["reason"]
    assert fates["XAUUSD"]["outcome"] == "FILTERED"
    assert "consensus 52% < 70%" in fates["XAUUSD"]["reason"]
    assert fates["USTEC"]["outcome"] == "FORECAST_FAILED"
    assert "empty yfinance response" in fates["USTEC"]["reason"]
    assert fates["SPY"]["outcome"] == "NOT_FLAGGED"
    assert out["sized_trades"] == []

    # Same fates reach the snapshot and the brief text.
    assert snapshot_kwargs["fates"] == out["fates"]
    assert "BTCUSD: VETOED" in snapshot_kwargs["brief_text"]
    assert "USTEC: FORECAST FAILED" in snapshot_kwargs["brief_text"]
    assert "strict 70% Kronos consensus" not in snapshot_kwargs["brief_text"]
