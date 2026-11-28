"""
Launch the FastAPI Live Trading Desk & Prediction-vs-Reality Dashboard.

Reads PORT from the environment (Railway / Render inject it automatically).
Local default: http://127.0.0.1:8000
"""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

import uvicorn

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))


def main() -> None:
    # Platforms like Railway / Render set $PORT automatically.
    env_port = int(os.environ.get("PORT", 8000))

    parser = argparse.ArgumentParser(description="Run Multi-Agent Trading Desk Web Dashboard")
    parser.add_argument("--host", type=str, default="0.0.0.0" if os.environ.get("PORT") else "127.0.0.1")
    parser.add_argument("--port", type=int, default=env_port)
    args = parser.parse_args()
    uvicorn.run("web.app:app", host=args.host, port=args.port, reload=False)


if __name__ == "__main__":
    main()
