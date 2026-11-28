"""
Shared pytest configuration, strict offline/workspace isolation, and edge-boundary
stubs for the 4-Tier Opaque-Box E2E Test Suite (`tests/e2e/`).
"""

from __future__ import annotations

import os
import sys
from datetime import datetime, timedelta, timezone
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Callable, Dict, Iterable, List, Optional

import numpy as np
import pandas as pd
import pytest

# Ensure project root and vendor/Kronos are importable regardless of runner invocation
ROOT = Path(__file__).resolve().parents[2]
VENDOR_KRONOS = ROOT / "vendor" / "Kronos"
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
if str(VENDOR_KRONOS) not in sys.path:
    sys.path.insert(0, str(VENDOR_KRONOS))


_SECRET_ENV_KEYS = (
    "ANTHROPIC_API_KEY",
    "GEMINI_API_KEY",
    "GOOGLE_API_KEY",
    "OPENAI_API_KEY",
    "WORLDMONITOR_API_KEY",
    "FINNHUB_API_KEY",
    "ALPACA_API_KEY",
    "ALPACA_SECRET_KEY",
    "HF_TOKEN",
    "HUGGINGFACE_TOKEN",
)


def _reset_forecaster_singletons() -> None:
    """Clear any cached Kronos model/tokenizer/predictor singletons between tests."""
    mod = sys.modules.get("modules.kronos_engine.forecaster")
    if mod is not None and hasattr(mod, "KronosPathForecaster"):
        cls = mod.KronosPathForecaster
        for attr in ("_model", "_tokenizer", "_predictor", "_prefix_cache"):
            if hasattr(cls, attr):
                setattr(cls, attr, None)


@pytest.fixture(autouse=True)
def isolated_workspace(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """
    Isolate every E2E test from live `.env` secrets and `x:\\MULTIAGENT Type Shit\\data\\`.
    Overrides `config.settings.get_config` (and any already-imported aliases) to point
    `data_dir` and cache directories into `tmp_path`.
    """
    import dotenv
    monkeypatch.setattr(dotenv, "load_dotenv", lambda *a, **kw: False)

    import config.settings as settings_mod
    monkeypatch.setattr(settings_mod, "load_dotenv", lambda *a, **kw: False, raising=False)

    for key in _SECRET_ENV_KEYS:
        monkeypatch.delenv(key, raising=False)

    monkeypatch.setenv("TRADINGAGENTS_LLM_PROVIDER", "deterministic")
    monkeypatch.setenv("KRONOS_SAMPLE_COUNT", "10")
    monkeypatch.setenv("KRONOS_PRED_LEN", "6")
    monkeypatch.setenv("KRONOS_LOOKBACK_BARS", "120")

    data_dir = tmp_path / "e2e_data"
    data_dir.mkdir(parents=True, exist_ok=True)
    forecast_cache_dir = tmp_path / "e2e_forecast_cache"
    forecast_cache_dir.mkdir(parents=True, exist_ok=True)
    market_cache_dir = tmp_path / "e2e_market_cache"
    market_cache_dir.mkdir(parents=True, exist_ok=True)

    def _build_isolated_config():
        llm_cfg = settings_mod.LLMConfig(
            provider="deterministic",
            anthropic_api_key=None,
            gemini_api_key=None,
            openai_api_key=None,
            model_name=None,
            max_debate_rounds=2,
        )
        wm_cfg = settings_mod.WorldMonitorConfig(
            api_key=None,
            finnhub_api_key=None,
        )
        kronos_kwargs: Dict[str, Any] = dict(
            hf_token=None,
            sample_count=10,
            min_consensus_pct=0.70,
            lookback_bars=120,
            pred_len=6,
            temperature=1.0,
            top_p=0.9,
        )
        # Populate optional cache directory fields if M1 added them on KronosConfig
        kronos_fields = getattr(settings_mod.KronosConfig, "__dataclass_fields__", {})
        for opt_field in ("cache_dir", "forecast_cache_dir", "disk_cache_dir"):
            if opt_field in kronos_fields:
                kronos_kwargs[opt_field] = forecast_cache_dir
        kronos_cfg = settings_mod.KronosConfig(**kronos_kwargs)

        risk_cfg = settings_mod.RiskConfig(
            portfolio_equity=100000.0,
            max_risk_pct=0.01,
            min_reward_to_risk=2.0,
        )
        alpaca_cfg = settings_mod.AlpacaConfig(
            api_key=None,
            secret_key=None,
            paper=True,
        )
        pipe_kwargs: Dict[str, Any] = dict(
            base_dir=ROOT,
            data_dir=data_dir,
            llm=llm_cfg,
            world_monitor=wm_cfg,
            kronos=kronos_cfg,
            risk=risk_cfg,
            alpaca=alpaca_cfg,
        )
        pipe_fields = getattr(settings_mod.PipelineConfig, "__dataclass_fields__", {})
        for opt_field in ("cache_dir", "market_cache_dir"):
            if opt_field in pipe_fields:
                pipe_kwargs[opt_field] = market_cache_dir
        if "forecast_cache_dir" in pipe_fields:
            pipe_kwargs["forecast_cache_dir"] = forecast_cache_dir
        return settings_mod.PipelineConfig(**pipe_kwargs)

    # Patch get_config everywhere it may already have been imported
    monkeypatch.setattr(settings_mod, "get_config", _build_isolated_config)
    for mod_name, mod in list(sys.modules.items()):
        if (mod_name.startswith("modules.") or mod_name.startswith("scripts.")) and mod is not None:
            if hasattr(mod, "get_config"):
                monkeypatch.setattr(mod, "get_config", _build_isolated_config)

    _reset_forecaster_singletons()
    yield data_dir
    _reset_forecaster_singletons()


@pytest.fixture(autouse=True)
def offline_network_guard(monkeypatch: pytest.MonkeyPatch) -> None:
    """
    Block unstubbed external network/broker/HF calls so no E2E test can silently hit live APIs.
    Individual tests explicitly monkeypatch the exact edge boundary they exercise.
    """
    def _blocked(name: str):
        def _raiser(*args, **kwargs):
            raise RuntimeError(f"Unstubbed external boundary call blocked in offline E2E test: {name}")
        return _raiser

    import requests
    monkeypatch.setattr(requests, "get", _blocked("requests.get"))
    monkeypatch.setattr(requests, "post", _blocked("requests.post"))
    monkeypatch.setattr(requests.Session, "request", _blocked("requests.Session.request"))

    import yfinance as yf
    monkeypatch.setattr(yf, "download", _blocked("yfinance.download"))

    import dukascopy_python
    monkeypatch.setattr(dukascopy_python, "fetch_candles", _blocked("dukascopy_python.fetch_candles"))

    import worldmonitor_sdk
    monkeypatch.setattr(worldmonitor_sdk, "Client", _blocked("worldmonitor_sdk.Client"))

    from alpaca.trading.client import TradingClient
    monkeypatch.setattr(TradingClient, "__init__", _blocked("alpaca.TradingClient.__init__"))

    from model.kronos import Kronos, KronosTokenizer
    monkeypatch.setattr(Kronos, "from_pretrained", classmethod(_blocked("Kronos.from_pretrained")))
    monkeypatch.setattr(KronosTokenizer, "from_pretrained", classmethod(_blocked("KronosTokenizer.from_pretrained")))

    # Block unstubbed LLM transports and SDK clients
    import importlib

    try:
        httpx = importlib.import_module("httpx")
        monkeypatch.setattr(httpx.Client, "send", _blocked("httpx.Client.send"))
        monkeypatch.setattr(httpx.AsyncClient, "send", _blocked("httpx.AsyncClient.send"))
    except ImportError:
        pass

    for mod_name, cls_name in (
        ("langchain_google_genai", "ChatGoogleGenerativeAI"),
        ("langchain_anthropic", "ChatAnthropic"),
        ("langchain_openai", "ChatOpenAI"),
        ("google.genai", "Client"),
    ):
        try:
            llm_mod = importlib.import_module(mod_name)
            cls = getattr(llm_mod, cls_name, None)
            if cls is not None:
                monkeypatch.setattr(cls, "__init__", _blocked(f"{mod_name}.{cls_name}.__init__"))
                if hasattr(cls, "invoke"):
                    monkeypatch.setattr(cls, "invoke", _blocked(f"{mod_name}.{cls_name}.invoke"))
        except ImportError:
            pass


def install_tiny_kronos(monkeypatch: pytest.MonkeyPatch, seed: int = 7) -> tuple:
    """
    Construct real small-dimension PyTorch `KronosTokenizer` and `Kronos` instances
    from `vendor/Kronos/model/kronos.py` and patch `from_pretrained` to return them.
    This runs genuine PyTorch tokenization, transformer decoding, KV-caching, and
    sampling on CPU in milliseconds without downloading HuggingFace weights.
    """
    import torch
    from model.kronos import Kronos, KronosTokenizer

    torch.manual_seed(seed)
    tokenizer = KronosTokenizer(
        d_in=6,
        d_model=16,
        n_heads=2,
        ff_dim=32,
        n_enc_layers=2,
        n_dec_layers=2,
        ffn_dropout_p=0.0,
        attn_dropout_p=0.0,
        resid_dropout_p=0.0,
        s1_bits=4,
        s2_bits=4,
        beta=0.25,
        gamma0=1.0,
        gamma=1.0,
        zeta=1.0,
        group_size=4,
    ).eval()
    model = Kronos(
        s1_bits=4,
        s2_bits=4,
        n_layers=2,
        d_model=16,
        n_heads=2,
        ff_dim=32,
        ffn_dropout_p=0.0,
        attn_dropout_p=0.0,
        resid_dropout_p=0.0,
        token_dropout_p=0.0,
        learn_te=True,
    ).eval()

    monkeypatch.setattr(KronosTokenizer, "from_pretrained", classmethod(lambda cls, *a, **kw: tokenizer))
    monkeypatch.setattr(Kronos, "from_pretrained", classmethod(lambda cls, *a, **kw: model))

    fc_mod = sys.modules.get("modules.kronos_engine.forecaster")
    if fc_mod is not None:
        if hasattr(fc_mod, "KronosTokenizer"):
            monkeypatch.setattr(fc_mod.KronosTokenizer, "from_pretrained", classmethod(lambda cls, *a, **kw: tokenizer))
        if hasattr(fc_mod, "Kronos"):
            monkeypatch.setattr(fc_mod.Kronos, "from_pretrained", classmethod(lambda cls, *a, **kw: model))

    _reset_forecaster_singletons()
    return tokenizer, model


@pytest.fixture
def tiny_kronos_model_pair(monkeypatch: pytest.MonkeyPatch):
    """Fixture providing real small-dim PyTorch KronosTokenizer & Kronos instances."""
    return install_tiny_kronos(monkeypatch, seed=7)


def generate_ohlcv_df(
    n_bars: int = 160,
    start: str | datetime = "2025-01-06T00:00:00Z",
    base_price: float = 2400.0,
    drift: float = 0.0004,
    volatility: float = 0.0015,
    spread: float = 0.30,
    include_bid_ask: bool = True,
    respect_fx_calendar: bool = False,
    seed: int = 42,
    freq: str = "1h",
) -> pd.DataFrame:
    """
    Generate deterministic UTC-indexed OHLCV DataFrame (with optional dual BID+ASK columns).
    """
    rng = np.random.default_rng(seed)
    start_ts = pd.Timestamp(start)
    if start_ts.tzinfo is None:
        start_ts = start_ts.tz_localize("UTC")
    else:
        start_ts = start_ts.tz_convert("UTC")

    if not respect_fx_calendar:
        idx = pd.date_range(start=start_ts, periods=n_bars, freq=freq, tz="UTC")
    else:
        stamps: List[pd.Timestamp] = []
        cur = start_ts
        step = pd.Timedelta(freq)
        while len(stamps) < n_bars:
            wd = cur.weekday()  # 0=Mon..6=Sun
            hr = cur.hour
            is_weekend_closed = (
                (wd == 4 and hr >= 21)
                or (wd == 5)
                or (wd == 6 and hr < 22)
            )
            is_maintenance = hr == 21
            if not is_weekend_closed and not is_maintenance:
                stamps.append(cur)
            cur = cur + step
        idx = pd.DatetimeIndex(stamps, tz="UTC", name="timestamp")

    returns = rng.normal(loc=drift, scale=volatility, size=n_bars)
    closes = base_price * np.exp(np.cumsum(returns))
    opens = np.roll(closes, 1)
    opens[0] = base_price
    wiggle = np.abs(rng.normal(0.0, volatility * 0.6, size=n_bars)) + volatility * 0.25
    highs = np.maximum(opens, closes) * (1.0 + wiggle)
    lows = np.minimum(opens, closes) * (1.0 - wiggle)
    volumes = rng.uniform(500.0, 4000.0, size=n_bars)

    data: Dict[str, Any] = {
        "open": opens.astype(np.float64),
        "high": highs.astype(np.float64),
        "low": lows.astype(np.float64),
        "close": closes.astype(np.float64),
        "volume": volumes.astype(np.float64),
    }

    if include_bid_ask:
        half = spread / 2.0
        data.update(
            {
                "bid_open": (opens - half).astype(np.float64),
                "bid_high": (highs - half).astype(np.float64),
                "bid_low": (lows - half).astype(np.float64),
                "bid_close": (closes - half).astype(np.float64),
                "ask_open": (opens + half).astype(np.float64),
                "ask_high": (highs + half).astype(np.float64),
                "ask_low": (lows + half).astype(np.float64),
                "ask_close": (closes + half).astype(np.float64),
                "spread": np.full(n_bars, float(spread), dtype=np.float64),
            }
        )

    df = pd.DataFrame(data, index=idx)
    df.index.name = "timestamp"
    return df


def df_to_dukascopy_candles(df: pd.DataFrame, offer_side: str = "BID", spread: float = 0.30) -> list:
    """Convert an OHLCV DataFrame into `dukascopy_python.Candle` objects for edge stubs."""
    from dukascopy_python import Candle, TimeUnit

    candles = []
    use_bid = offer_side.upper() == "BID"
    for ts, row in df.iterrows():
        ts_dt = pd.Timestamp(ts).to_pydatetime()
        if use_bid:
            o = float(row.get("bid_open", row["open"]))
            h = float(row.get("bid_high", row["high"]))
            l = float(row.get("bid_low", row["low"]))
            c = float(row.get("bid_close", row["close"]))
        else:
            o = float(row.get("ask_open", row["open"] + spread))
            h = float(row.get("ask_high", row["high"] + spread))
            l = float(row.get("ask_low", row["low"] + spread))
            c = float(row.get("ask_close", row["close"] + spread))
        candles.append(
            Candle(
                timestamp=ts_dt,
                open=o,
                high=h,
                low=l,
                close=c,
                volume=float(row.get("volume", 1000.0)),
                time_unit=TimeUnit.HOUR,
                interval=1,
            )
        )
    return candles


class FakeLLMClient:
    """Programmable fake LangChain chat model returning scripted responses."""

    def __init__(self, responses: Iterable[str]):
        self._responses = list(responses)
        self.calls: List[Any] = []

    def invoke(self, messages: Any, **kwargs: Any) -> SimpleNamespace:
        self.calls.append(messages)
        idx = min(len(self.calls) - 1, len(self._responses) - 1)
        return SimpleNamespace(content=self._responses[idx])


class FakeAlpacaClient:
    """Edge stub for `alpaca.trading.client.TradingClient`."""

    def __init__(
        self,
        equity: float = 100000.0,
        latest_prices: Optional[Dict[str, float]] = None,
        submit_error: Optional[Exception] = None,
    ):
        self.equity = equity
        self.latest_prices = latest_prices or {}
        self.submit_error = submit_error
        self.submitted_orders: List[Any] = []

    def get_account(self) -> SimpleNamespace:
        return SimpleNamespace(equity=str(self.equity), cash=str(self.equity))

    def get_latest_trade(self, symbol: str) -> SimpleNamespace:
        price = self.latest_prices.get(symbol, 120.0)
        return SimpleNamespace(price=price)

    def get_stock_latest_trade(self, req: Any) -> Dict[str, SimpleNamespace]:
        sym = getattr(req, "symbol_or_symbols", None) or "NVDA"
        if isinstance(sym, (list, tuple)):
            return {s: SimpleNamespace(price=self.latest_prices.get(s, 120.0)) for s in sym}
        return {sym: SimpleNamespace(price=self.latest_prices.get(sym, 120.0))}

    def get_snapshot(self, symbol: str) -> SimpleNamespace:
        price = self.latest_prices.get(symbol, 120.0)
        return SimpleNamespace(latest_trade=SimpleNamespace(price=price))

    def submit_order(self, order_data: Any) -> SimpleNamespace:
        if self.submit_error is not None:
            raise self.submit_error
        self.submitted_orders.append(order_data)
        return SimpleNamespace(id=f"mock-order-{len(self.submitted_orders)}")


@pytest.fixture
def make_fake_llm():
    def _factory(responses: Iterable[str]) -> FakeLLMClient:
        return FakeLLMClient(responses)
    return _factory


@pytest.fixture
def make_fake_alpaca():
    def _factory(**kwargs) -> FakeAlpacaClient:
        return FakeAlpacaClient(**kwargs)
    return _factory
