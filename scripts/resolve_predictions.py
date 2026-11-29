"""
Resolve matured STAGED predictions against actual market bars.
Run after the overnight pipeline to score yesterday's calls.
"""
from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from web.ledger import resolve_pending_predictions

if __name__ == "__main__":
    resolved = resolve_pending_predictions()
    print(f"Resolved matured predictions: {resolved}")
