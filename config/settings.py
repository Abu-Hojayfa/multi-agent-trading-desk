"""
Global configuration loader for the Multi-Agent Quantitative Overnight Pipeline.
"""

import os
from pathlib import Path
from dataclasses import dataclass, field, replace
from typing import Any, Dict, List, Optional, Tuple
from dotenv import load_dotenv

# Load .env file from project root
BASE_DIR = Path(__file__).resolve().parent.parent
load_dotenv(BASE_DIR / ".env")


def _env_str(name: str, default: str = "") -> str:
    val = os.getenv(name)
    if val is None or val.strip() == "":
        return default
    return val.strip()


def _env_opt_str(name: str, fallback_name: Optional[str] = None) -> Optional[str]:
    val = os.getenv(name)
    if val is not None and val.strip() != "":
        return val.strip()
    if fallback_name:
        fb = os.getenv(fallback_name)
        if fb is not None and fb.strip() != "":
            return fb.strip()
    return None


def _env_bool(name: str, default: bool) -> bool:
    val = os.getenv(name)
    if val is None or val.strip() == "":
        return default
    return val.strip().lower() in ("true", "1", "yes", "on")


def _env_int(name: str, default: int) -> int:
    val = os.getenv(name)
    if val is None or val.strip() == "":
        return default
    return int(val.strip())


def _env_float(name: str, default: float) -> float:
    val = os.getenv(name)
    if val is None or val.strip() == "":
        return default
    return float(val.strip())


def _env_path(name: str, default: Path) -> Path:
    val = os.getenv(name)
    if val is None or val.strip() == "":
        return default
    return Path(val.strip())


@dataclass
class LLMConfig:
    provider: str = field(default_factory=lambda: _env_str("TRADINGAGENTS_LLM_PROVIDER", "anthropic").lower())
    anthropic_api_key: Optional[str] = field(default_factory=lambda: _env_opt_str("ANTHROPIC_API_KEY"))
    gemini_api_key: Optional[str] = field(default_factory=lambda: _env_opt_str("GEMINI_API_KEY", "GOOGLE_API_KEY"))
    openai_api_key: Optional[str] = field(default_factory=lambda: _env_opt_str("OPENAI_API_KEY"))
    ollama_base_url: str = field(default_factory=lambda: _env_str("OLLAMA_BASE_URL", "http://localhost:11434/v1"))
    model_name: Optional[str] = field(default_factory=lambda: _env_opt_str("TRADINGAGENTS_DEEP_THINK_LLM"))
    max_debate_rounds: int = field(default_factory=lambda: _env_int("TRADINGAGENTS_MAX_DEBATE_ROUNDS", 2))


@dataclass
class WorldMonitorConfig:
    api_key: Optional[str] = field(default_factory=lambda: _env_opt_str("WORLDMONITOR_API_KEY"))
    finnhub_api_key: Optional[str] = field(default_factory=lambda: _env_opt_str("FINNHUB_API_KEY"))
    base_url: str = field(default_factory=lambda: _env_str("WORLDMONITOR_BASE_URL", "https://api.worldmonitor.app"))
    mcp_url: str = field(default_factory=lambda: _env_str("WORLDMONITOR_MCP_URL", "https://worldmonitor.app/mcp"))


@dataclass
class KronosConfig:
    model_name: str = field(default_factory=lambda: _env_str("KRONOS_MODEL_NAME", "NeoQuasar/Kronos-base"))
    tokenizer_name: str = field(default_factory=lambda: _env_str("KRONOS_TOKENIZER_NAME", "NeoQuasar/Kronos-Tokenizer-base"))
    hf_token: Optional[str] = field(default_factory=lambda: _env_opt_str("HF_TOKEN", "HUGGINGFACE_TOKEN"))
    sample_count: int = field(default_factory=lambda: _env_int("KRONOS_SAMPLE_COUNT", 100))
    min_consensus_pct: float = field(default_factory=lambda: _env_float("KRONOS_MIN_CONSENSUS_PCT", 0.70))
    lookback_bars: int = field(default_factory=lambda: _env_int("KRONOS_LOOKBACK_BARS", 400))
    pred_len: int = field(default_factory=lambda: _env_int("KRONOS_PRED_LEN", 60))
    temperature: float = field(default_factory=lambda: _env_float("KRONOS_TEMPERATURE", 1.0))
    top_p: float = field(default_factory=lambda: _env_float("KRONOS_TOP_P", 0.9))
    use_kv_cache: bool = field(default_factory=lambda: _env_bool("KRONOS_USE_KV_CACHE", True))
    forecast_cache_dir: Path = field(
        default_factory=lambda: _env_path("KRONOS_FORECAST_CACHE_DIR", BASE_DIR / "data" / "forecast_cache")
    )
    min_atr_stop_mult: float = field(default_factory=lambda: _env_float("MIN_ATR_STOP_MULT", 1.0))
    max_stop_atr_mult: float = field(default_factory=lambda: _env_float("MAX_STOP_ATR_MULT", 3.0))
    min_path_snr: float = field(default_factory=lambda: _env_float("MIN_PATH_SNR", 0.15))
    min_net_expected_return_pct: float = field(default_factory=lambda: _env_float("MIN_NET_EXPECTED_RETURN_PCT", 0.05))
    seed: Optional[int] = field(
        default_factory=lambda: _env_int("KRONOS_SEED", 42) if _env_opt_str("KRONOS_SEED") is not None else None
    )
    skip_maintenance_hours: Tuple[int, ...] = (21,)
    skip_weekends: bool = True
    use_atr_stop_bounds: bool = field(default_factory=lambda: _env_bool("KRONOS_USE_ATR_STOP_BOUNDS", True))
    estimated_slippage_bps: float = field(default_factory=lambda: _env_float("BACKTEST_SLIPPAGE_BPS", 1.0))
    estimated_commission_bps: float = field(default_factory=lambda: _env_float("BACKTEST_COMMISSION_BPS", 0.0))

    @property
    def cache_dir(self) -> Path:
        return self.forecast_cache_dir


@dataclass
class RiskConfig:
    portfolio_equity: float = field(default_factory=lambda: _env_float("PORTFOLIO_EQUITY", 100000.0))
    max_risk_pct: float = field(default_factory=lambda: _env_float("MAX_RISK_PER_TRADE_PCT", 0.01))
    min_reward_to_risk: float = field(default_factory=lambda: _env_float("MIN_REWARD_TO_RISK", 2.0))
    max_leverage_per_trade: float = field(default_factory=lambda: _env_float("MAX_LEVERAGE_PER_TRADE", 4.0))
    max_portfolio_leverage: float = field(default_factory=lambda: _env_float("MAX_PORTFOLIO_LEVERAGE", 6.0))
    max_concurrent_positions: int = field(default_factory=lambda: _env_int("MAX_CONCURRENT_POSITIONS", 4))
    max_correlated_usd_risk_pct: float = field(default_factory=lambda: _env_float("MAX_CORRELATED_USD_RISK_PCT", 0.02))
    drawdown_circuit_breaker_pct: float = field(default_factory=lambda: _env_float("DRAWDOWN_CIRCUIT_BREAKER_PCT", 0.10))
    max_entry_drift_pct: float = field(default_factory=lambda: _env_float("MAX_ENTRY_DRIFT_PCT", 0.015))
    max_signal_age_hours: float = field(default_factory=lambda: _env_float("MAX_SIGNAL_AGE_HOURS", 12.0))
    min_atr_stop_mult: float = field(default_factory=lambda: _env_float("MIN_ATR_STOP_MULT", 1.0))
    min_path_snr: float = field(default_factory=lambda: _env_float("MIN_PATH_SNR", 0.15))
    min_net_expected_return_pct: float = field(default_factory=lambda: _env_float("MIN_NET_EXPECTED_RETURN_PCT", 0.05))


@dataclass
class AlpacaConfig:
    api_key: Optional[str] = field(default_factory=lambda: _env_opt_str("ALPACA_API_KEY"))
    secret_key: Optional[str] = field(default_factory=lambda: _env_opt_str("ALPACA_SECRET_KEY"))
    paper: bool = field(default_factory=lambda: _env_bool("ALPACA_PAPER", True))
    base_url: str = field(default_factory=lambda: _env_str("ALPACA_BASE_URL", "https://paper-api.alpaca.markets"))
    broker_symbol_map: Dict[str, str] = field(
        default_factory=lambda: {
            "XAUUSD": "GLD",
            "EURUSD": "FXE",
            "GBPUSD": "FXB",
            "USDJPY": "FXY",
            "BTCUSD": "BTC/USD",
            "USTEC": "QQQ",
            "US30": "DIA",
            "SPY": "SPY",
            "QQQ": "QQQ",
            "NVDA": "NVDA",
        }
    )
    inverse_broker_symbols: Dict[str, str] = field(
        default_factory=lambda: {
            "USDJPY": "FXY",
        }
    )
    # GTC by default: with DAY, bracket legs expire at the first close
    # and a held-over position is left without a live stop (observed on
    # the GLD position, 2026-11-30). GTC keeps entry + legs working
    # until filled or cancelled. Override with ALPACA_ORDER_TIF=day.
    order_tif: str = field(default_factory=lambda: _env_str("ALPACA_ORDER_TIF", "gtc").lower())
    use_limit_orders: bool = field(default_factory=lambda: _env_bool("ALPACA_USE_LIMIT_ORDERS", True))
    max_price_staleness_pct: float = field(default_factory=lambda: _env_float("ALPACA_MAX_PRICE_STALENESS_PCT", 0.02))

    @property
    def symbol_map(self) -> Dict[str, str]:
        return self.broker_symbol_map


@dataclass
class BacktestCostConfig:
    spread_bps: float = field(default_factory=lambda: _env_float("BACKTEST_SPREAD_BPS", 2.5))
    slippage_bps: float = field(default_factory=lambda: _env_float("BACKTEST_SLIPPAGE_BPS", 1.0))
    commission_bps: float = field(default_factory=lambda: _env_float("BACKTEST_COMMISSION_BPS", 0.35))
    swap_bps_per_night: float = field(default_factory=lambda: _env_float("BACKTEST_SWAP_BPS_PER_NIGHT", 1.0))
    use_bid_ask_spread: bool = field(default_factory=lambda: _env_bool("BACKTEST_USE_BID_ASK_SPREAD", True))
    symbol_spread_bps: Dict[str, float] = field(
        default_factory=lambda: {
            "XAUUSD": 3.5,
            "EURUSD": 1.2,
            "GBPUSD": 1.8,
            "USDJPY": 1.5,
            "SPY": 1.0,
            "QQQ": 1.2,
            "NVDA": 2.0,
            "BTCUSD": 8.0,
            "USTEC": 2.0,
            "US30": 2.5,
        }
    )


@dataclass
class BacktestConfig:
    eval_hour_utc: int = field(default_factory=lambda: _env_int("BACKTEST_EVAL_HOUR_UTC", 13))
    entry_mode: str = field(default_factory=lambda: _env_str("BACKTEST_ENTRY_MODE", "next_bar_open").lower())
    step_bars: int = field(default_factory=lambda: _env_int("BACKTEST_STEP_BARS", 24))
    max_holding_bars: Optional[int] = field(default_factory=lambda: _env_int("BACKTEST_MAX_HOLDING_BARS", 360))
    allow_overlapping_positions: bool = field(
        default_factory=lambda: _env_bool("BACKTEST_ALLOW_OVERLAPPING", False)
    )
    circuit_breaker_cooldown_bars: int = field(
        default_factory=lambda: _env_int("BACKTEST_CB_COOLDOWN_BARS", 168)
    )
    recovery_risk_mult: float = field(default_factory=lambda: _env_float("BACKTEST_RECOVERY_RISK_MULT", 0.5))
    is_start_utc: str = "2021-11-01T00:00:00Z"
    is_end_utc: str = "2024-10-31T23:59:59Z"
    oos_start_utc: str = "2024-11-01T00:00:00Z"
    oos_end_utc: str = "2026-11-25T23:59:59Z"
    monte_carlo_sims: int = field(default_factory=lambda: _env_int("BACKTEST_MONTE_CARLO_SIMS", 1000))


@dataclass
class StrategyConfig:
    use_momentum_override: bool = field(default_factory=lambda: _env_bool("STRATEGY_USE_MOMENTUM_OVERRIDE", True))
    signal_mode: str = field(default_factory=lambda: _env_str("STRATEGY_SIGNAL_MODE", "momentum").lower())
    momentum_lookback_bars: int = field(default_factory=lambda: _env_int("STRATEGY_MOMENTUM_LOOKBACK_BARS", 72))
    momentum_min_return_pct: float = field(default_factory=lambda: _env_float("STRATEGY_MOMENTUM_MIN_RETURN_PCT", 0.008))
    breakout_lookback_days: int = field(default_factory=lambda: _env_int("STRATEGY_BREAKOUT_LOOKBACK_DAYS", 10))
    daily_atr_sl_mult: float = field(default_factory=lambda: _env_float("STRATEGY_DAILY_ATR_SL_MULT", 1.5))
    momentum_rr_target: float = field(default_factory=lambda: _env_float("STRATEGY_MOMENTUM_RR_TARGET", 2.2))
    kronos_chaos_atr_mult: float = field(default_factory=lambda: _env_float("STRATEGY_KRONOS_CHAOS_ATR_MULT", 4.0))
    kronos_contrary_veto_pct: float = field(default_factory=lambda: _env_float("STRATEGY_KRONOS_CONTRARY_VETO_PCT", 0.95))
    symbol_overrides: Dict[str, Dict[str, Any]] = field(
        default_factory=lambda: {
            "USDJPY": {
                "signal_mode": "breakout",
                "breakout_lookback_days": 10,
                "daily_atr_sl_mult": 1.5,
                "momentum_rr_target": 3.0,
            },
            "EURUSD": {
                "signal_mode": "momentum",
                "momentum_lookback_bars": 48,
                "momentum_min_return_pct": 0.004,
                "daily_atr_sl_mult": 1.2,
                "momentum_rr_target": 2.0,
            },
        }
    )

    def for_symbol(self, symbol: str) -> "StrategyConfig":
        """Return a StrategyConfig with per-symbol calibrated overrides applied."""
        sym = str(symbol or "").upper()
        overrides = self.symbol_overrides.get(sym)
        if not overrides:
            return self
        valid = {k: v for k, v in overrides.items() if hasattr(self, k) and k != "symbol_overrides"}
        return replace(self, **valid)


@dataclass
class PipelineConfig:
    base_dir: Path = BASE_DIR
    data_dir: Path = BASE_DIR / "data"
    llm: LLMConfig = field(default_factory=LLMConfig)
    world_monitor: WorldMonitorConfig = field(default_factory=WorldMonitorConfig)
    kronos: KronosConfig = field(default_factory=KronosConfig)
    risk: RiskConfig = field(default_factory=RiskConfig)
    alpaca: AlpacaConfig = field(default_factory=AlpacaConfig)
    backtest: BacktestCostConfig = field(default_factory=BacktestCostConfig)
    backtest_sim: BacktestConfig = field(default_factory=BacktestConfig)
    strategy: StrategyConfig = field(default_factory=StrategyConfig)
    default_tickers: List[str] = field(
        # Trading universe set by Abu 2026-12-01: gold, euro, bitcoin,
        # the two big US index CFDs, plus SPY and QQQ kept as direct
        # Alpaca tickers. GBPUSD/USDJPY (sub-1.0 OOS profit factors)
        # and NVDA were dropped. NOTE: BTCUSD, USTEC and US30 have no
        # validation-suite results yet — they trade on the same
        # signal stack unvalidated, by Abu's call. QQQ and USTEC are
        # both Nasdaq-100 exposure; on Alpaca both map to QQQ, and
        # the staging dedupe guard (per broker symbol + side) stops
        # a same-day double bracket.
        default_factory=lambda: ["XAUUSD", "EURUSD", "BTCUSD", "USTEC", "US30", "SPY", "QQQ"]
    )


def get_config() -> PipelineConfig:
    """Retrieve initialized configuration."""
    cfg = PipelineConfig()
    cfg.data_dir.mkdir(parents=True, exist_ok=True)
    return cfg

