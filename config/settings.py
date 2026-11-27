"""
Global configuration loader for the Multi-Agent Quantitative Overnight Pipeline.
"""

import os
from pathlib import Path
from dataclasses import dataclass, field
from typing import List, Optional
from dotenv import load_dotenv

# Load .env file from project root
BASE_DIR = Path(__file__).resolve().parent.parent
load_dotenv(BASE_DIR / ".env")


@dataclass
class LLMConfig:
    provider: str = os.getenv("TRADINGAGENTS_LLM_PROVIDER", "anthropic").lower()
    anthropic_api_key: Optional[str] = os.getenv("ANTHROPIC_API_KEY")
    gemini_api_key: Optional[str] = os.getenv("GEMINI_API_KEY") or os.getenv("GOOGLE_API_KEY")
    openai_api_key: Optional[str] = os.getenv("OPENAI_API_KEY")
    ollama_base_url: str = os.getenv("OLLAMA_BASE_URL", "http://localhost:11434/v1")
    model_name: Optional[str] = os.getenv("TRADINGAGENTS_DEEP_THINK_LLM")
    max_debate_rounds: int = int(os.getenv("TRADINGAGENTS_MAX_DEBATE_ROUNDS", "2"))


@dataclass
class WorldMonitorConfig:
    api_key: Optional[str] = os.getenv("WORLDMONITOR_API_KEY")
    finnhub_api_key: Optional[str] = os.getenv("FINNHUB_API_KEY")
    base_url: str = os.getenv("WORLDMONITOR_BASE_URL", "https://api.worldmonitor.app")
    mcp_url: str = os.getenv("WORLDMONITOR_MCP_URL", "https://worldmonitor.app/mcp")


@dataclass
class KronosConfig:
    model_name: str = os.getenv("KRONOS_MODEL_NAME", "NeoQuasar/Kronos-base")
    tokenizer_name: str = os.getenv("KRONOS_TOKENIZER_NAME", "NeoQuasar/Kronos-Tokenizer-base")
    hf_token: Optional[str] = os.getenv("HF_TOKEN") or os.getenv("HUGGINGFACE_TOKEN")
    sample_count: int = int(os.getenv("KRONOS_SAMPLE_COUNT", "100"))
    min_consensus_pct: float = float(os.getenv("KRONOS_MIN_CONSENSUS_PCT", "0.70"))
    lookback_bars: int = int(os.getenv("KRONOS_LOOKBACK_BARS", "400"))
    pred_len: int = int(os.getenv("KRONOS_PRED_LEN", "60"))
    temperature: float = float(os.getenv("KRONOS_TEMPERATURE", "1.0"))
    top_p: float = float(os.getenv("KRONOS_TOP_P", "0.9"))


@dataclass
class RiskConfig:
    portfolio_equity: float = float(os.getenv("PORTFOLIO_EQUITY", "100000.0"))
    max_risk_pct: float = float(os.getenv("MAX_RISK_PER_TRADE_PCT", "0.01"))
    min_reward_to_risk: float = float(os.getenv("MIN_REWARD_TO_RISK", "2.0"))


@dataclass
class AlpacaConfig:
    api_key: Optional[str] = os.getenv("ALPACA_API_KEY")
    secret_key: Optional[str] = os.getenv("ALPACA_SECRET_KEY")
    paper: bool = os.getenv("ALPACA_PAPER", "true").lower() in ("true", "1", "yes")
    base_url: str = os.getenv("ALPACA_BASE_URL", "https://paper-api.alpaca.markets")


@dataclass
class PipelineConfig:
    base_dir: Path = BASE_DIR
    data_dir: Path = BASE_DIR / "data"
    llm: LLMConfig = field(default_factory=LLMConfig)
    world_monitor: WorldMonitorConfig = field(default_factory=WorldMonitorConfig)
    kronos: KronosConfig = field(default_factory=KronosConfig)
    risk: RiskConfig = field(default_factory=RiskConfig)
    alpaca: AlpacaConfig = field(default_factory=AlpacaConfig)
    default_tickers: List[str] = field(
        default_factory=lambda: ["EURUSD", "GBPUSD", "USDJPY", "XAUUSD", "SPY", "QQQ", "NVDA", "BTCUSD"]
    )


def get_config() -> PipelineConfig:
    """Retrieve initialized configuration."""
    cfg = PipelineConfig()
    cfg.data_dir.mkdir(parents=True, exist_ok=True)
    return cfg

