"""
Global configuration loader for the Multi-Agent Quantitative Overnight Pipeline.
"""

import os
from pathlib import Path
from dataclasses import dataclass, field
from typing import Dict, List, Optional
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
    min_path_snr: float = field(default_factory=lambda: _env_float("MIN_PATH_SNR", 0.15))
    min_net_expected_return_pct: float = field(default_factory=lambda: _env_float("MIN_NET_EXPECTED_RETURN_PCT", 0.05))

    @property
    def cache_dir(self) -> Path:
        return self.forecast_cache_dir


@dataclass
class RiskConfig:
    portfolio_equity: float = field(default_factory=lambda: _env_float("PORTFOLIO_EQUITY", 100000.0))
    max_risk_pct: float = field(default_factory=lambda: _env_float("MAX_RISK_PER_TRADE_PCT", 0.01))
    min_reward_to_risk: float = field(default_factory=lambda: _env_float("MIN_REWARD_TO_RISK", 2.0))
    max_leverage_per_trade: float = field(default_factory=lambda: _env_float("MAX_LEVERAGE_PER_TRADE", 2.0))
    max_portfolio_leverage: float = field(default_factory=lambda: _env_float("MAX_PORTFOLIO_LEVERAGE", 4.0))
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
    order_tif: str = field(default_factory=lambda: _env_str("ALPACA_ORDER_TIF", "day").lower())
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
        }
    )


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
    default_tickers: List[str] = field(
        default_factory=lambda: ["EURUSD", "GBPUSD", "USDJPY", "XAUUSD", "SPY", "QQQ", "NVDA", "BTCUSD"]
    )


def get_config() -> PipelineConfig:
    """Retrieve initialized configuration."""
    cfg = PipelineConfig()
    cfg.data_dir.mkdir(parents=True, exist_ok=True)
    return cfg

