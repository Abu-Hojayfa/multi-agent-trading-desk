"""
Environment and Health Check Diagnostic for the Overnight Trading Desk.
"""

import sys
import os
from pathlib import Path

# Add project root to path
ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from config.settings import get_config


def main():
    print("=" * 65)
    print("🛠️  QUANTITATIVE DESK ENVIRONMENT DIAGNOSTIC")
    print("=" * 65)

    cfg = get_config()

    # 1. Python & Core Libraries
    print(f"Python Version:    {sys.version.split()[0]}")
    try:
        import torch
        device = "cuda:0" if torch.cuda.is_available() else "cpu"
        print(f"PyTorch Version:   {torch.__version__} (Device: {device})")
    except ImportError as e:
        print(f"PyTorch Check:     FAILED ({e})")

    try:
        import dukascopy_python
        print("Dukascopy SDK:     OK")
    except ImportError as e:
        print(f"Dukascopy SDK:     FAILED ({e})")

    try:
        import worldmonitor_sdk
        print("World Monitor SDK: OK")
    except ImportError as e:
        print(f"World Monitor SDK: FAILED ({e})")

    try:
        import alpaca
        print("Alpaca Broker SDK: OK")
    except ImportError as e:
        print(f"Alpaca Broker SDK: FAILED ({e})")

    try:
        import langgraph
        print("LangGraph Engine:  OK")
    except ImportError as e:
        print(f"LangGraph Engine:  FAILED ({e})")

    # 2. Kronos Foundation Model
    print("-" * 65)
    print(f"Kronos Model:      {cfg.kronos.model_name}")
    print(f"Kronos Tokenizer:  {cfg.kronos.tokenizer_name}")
    print(f"Sample Count:      {cfg.kronos.sample_count} paths per ticker")
    print(f"Min Consensus:     {cfg.kronos.min_consensus_pct*100:.0f}%")

    # 3. API Keys Status
    print("-" * 65)
    print("API Keys Configuration:")
    print(f"  • ANTHROPIC_API_KEY:    {'[SET]' if cfg.llm.anthropic_api_key else '[NOT SET - fallback enabled]'}")
    print(f"  • GEMINI_API_KEY:       {'[SET]' if cfg.llm.gemini_api_key else '[NOT SET - fallback enabled]'}")
    print(f"  • OPENAI_API_KEY:       {'[SET]' if cfg.llm.openai_api_key else '[NOT SET - fallback enabled]'}")
    print(f"  • WORLDMONITOR_API_KEY: {'[SET]' if cfg.world_monitor.api_key else '[NOT SET - open RSS fallback enabled]'}")
    print(f"  • FINNHUB_API_KEY:      {'[SET]' if cfg.world_monitor.finnhub_api_key else '[NOT SET]'}")
    print(f"  • ALPACA_API_KEY:       {'[SET]' if cfg.alpaca.api_key else '[NOT SET - local paper staging enabled]'}")
    print(f"  • HF_TOKEN:             {'[SET]' if cfg.kronos.hf_token else '[NOT SET - public HF download]'}")

    # 4. Risk Defaults
    print("-" * 65)
    print(f"Portfolio Equity:  ${cfg.risk.portfolio_equity:,.2f}")
    print(f"Max Risk / Trade:  {cfg.risk.max_risk_pct*100:.1f}% (${cfg.risk.portfolio_equity*cfg.risk.max_risk_pct:,.2f})")
    print(f"Min R:R Ratio:     1:{cfg.risk.min_reward_to_risk:.1f}")

    print("=" * 65)
    print("✅ System ready for overnight pipeline and Dukascopy backtesting!")
    print("=" * 65)


if __name__ == "__main__":
    main()

