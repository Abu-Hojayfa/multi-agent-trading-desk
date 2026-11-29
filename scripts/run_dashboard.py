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


def _parse_int(value: str | None, default: int) -> int:
    """Parse a positive integer port, falling back when unexpanded vars like '$PORT' are passed."""
    if value is None:
        return default
    cleaned = value.strip()
    if not cleaned:
        return default
    try:
        return int(cleaned)
    except ValueError:
        return default


def main() -> None:
    # Platforms like Railway / Render set $PORT automatically.
    env_port = _parse_int(os.environ.get("PORT"), 8000)
    default_host = (
        "0.0.0.0"
        if (os.environ.get("PORT") or os.environ.get("RAILWAY_ENVIRONMENT"))
        else "127.0.0.1"
    )

    parser = argparse.ArgumentParser(description="Run Multi-Agent Trading Desk Web Dashboard")
    parser.add_argument("--host", type=str, default=default_host)
    parser.add_argument("--port", type=str, default=None)
    args, _unknown = parser.parse_known_args()

    port = _parse_int(args.port, env_port)
    uvicorn.run("web.app:app", host=args.host, port=port, reload=False)


if __name__ == "__main__":
    main()
