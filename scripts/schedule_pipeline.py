"""
Automated Daily Schedule Runner for the Quantitative Trading Desk.
Executes the overnight routine on a UTC schedule aligned to US market-open staging:
  01:00 UTC - Scout reads the world (World Monitor)
  02:00 UTC - Forecaster runs Kronos Monte Carlo paths per ticker
  03:00 UTC - Committee: Bull vs Bear 2 rounds + quantitative/macro vetoes
  05:00 UTC - Risk Manager sizes trades with equity/leverage/correlation/DD guards
  07:30 UTC - Morning Brief lands in terminal / channel
  09:25 EST/EDT (13:25/14:25 UTC) - Bracket orders staged before NYSE open
"""

import argparse
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import List, Optional

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from scripts.run_pipeline import run_overnight_pipeline


def schedule_daemon(
    tickers: Optional[List[str]] = None,
    sample_count: Optional[int] = None,
    pred_len: Optional[int] = None,
    dry_run: bool = False,
    run_immediately: bool = False,
):
    print("=" * 70)
    print("QUANTITATIVE DESK OVERNIGHT SCHEDULER ACTIVE")
    print("Schedule Timetable:")
    print("  * 01:00 UTC            - Scout reads the world (World Monitor)")
    print("  * 02:00 UTC            - Forecaster runs Kronos Monte Carlo paths")
    print("  * 03:00 UTC            - Committee: Bull vs Bear 2 rounds (TradingAgents)")
    print("  * 05:00 UTC            - Risk Manager sizes every trade (1% equity, guards)")
    print("  * 07:30 UTC            - Morning Brief delivery")
    print("  * 09:25 EST/EDT        - Bracket orders staged before US market open")
    print("=" * 70)

    if run_immediately:
        print("\n[Scheduler] Running overnight pipeline immediately for cycle...")
        run_overnight_pipeline(
            tickers=tickers,
            sample_count=sample_count,
            pred_len=pred_len,
            dry_run=dry_run,
        )

    print("\n[Scheduler] Listening for next scheduled 01:00 UTC execution window...")
    last_run_date = None
    while True:
        now = datetime.now(timezone.utc)
        if now.hour == 1 and now.minute == 0 and last_run_date != now.date():
            last_run_date = now.date()
            print(f"\n[Scheduler] Scheduled trigger active at {now.isoformat()}!")
            try:
                run_overnight_pipeline(
                    tickers=tickers,
                    sample_count=sample_count,
                    pred_len=pred_len,
                    dry_run=dry_run,
                )
            except Exception as exc:
                print(f"[Scheduler] Pipeline error: {exc}")
            time.sleep(65)

        time.sleep(10)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Overnight Trading Pipeline Scheduler")
    parser.add_argument("--run-now", action="store_true", help="Run the pipeline immediately upon startup")
    parser.add_argument("--tickers", nargs="+", default=None, help="Candidate tickers")
    parser.add_argument("--sample-count", type=int, default=None, help="Kronos paths per ticker (default: cfg.kronos.sample_count)")
    parser.add_argument("--pred-len", type=int, default=None, help="Prediction horizon bars (default: cfg.kronos.pred_len)")
    parser.add_argument("--dry-run", action="store_true", help="Run pipeline in dry-run simulation mode")
    args = parser.parse_args()

    schedule_daemon(
        tickers=args.tickers,
        sample_count=args.sample_count,
        pred_len=args.pred_len,
        dry_run=args.dry_run,
        run_immediately=args.run_now,
    )
