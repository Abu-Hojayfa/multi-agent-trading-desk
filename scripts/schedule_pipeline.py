"""
Automated Daily Schedule Runner for the Quantitative Trading Desk.
Simulates and executes the automated overnight routine:
  01:00 Scout reads the world
  02:00 Forecaster runs 100 Kronos paths per ticker
  03:00 Committee: bull vs bear, 2 rounds
  05:00 Risk sizes every trade to 1% of equity
  07:30 Morning brief lands in your chat
  09:25 Bracket orders staged on paper
"""

import sys
import time
import argparse
from datetime import datetime, time as dtime
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from scripts.run_pipeline import run_overnight_pipeline


def schedule_daemon(tickers=None, sample_count=100, run_immediately=False):
    print("=" * 70)
    print("⏰ QUANTITATIVE DESK OVERNIGHT SCHEDULER ACTIVE")
    print("Schedule Timetable:")
    print("  • 01:00 UTC - Scout reads the world (World Monitor)")
    print("  • 02:00 UTC - Forecaster runs 100 Kronos paths per ticker")
    print("  • 03:00 UTC - Committee: Bull vs Bear 2 rounds (TradingAgents)")
    print("  • 05:00 UTC - Risk sizes every trade to 1% of equity")
    print("  • 07:30 UTC - Morning brief delivery")
    print("  • 09:25 UTC - Bracket orders staged on paper")
    print("=" * 70)

    if run_immediately:
        print("\n[Scheduler] Running overnight pipeline immediately for test cycle...")
        run_overnight_pipeline(tickers=tickers, sample_count=sample_count)

    print("\n[Scheduler] Listening for next scheduled 01:00 UTC execution window...")
    while True:
        now = datetime.utcnow()
        # Trigger window at 01:00 UTC
        if now.hour == 1 and now.minute == 0:
            print(f"\n[Scheduler] Scheduled trigger active at {now.isoformat()}!")
            try:
                run_overnight_pipeline(tickers=tickers, sample_count=sample_count)
            except Exception as e:
                print(f"[Scheduler] Pipeline error: {e}")
            # Sleep 65 seconds so it doesn't re-trigger in the same minute
            time.sleep(65)

        time.sleep(10)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Overnight Trading Pipeline Scheduler")
    parser.add_argument("--run-now", action="store_true", help="Run the pipeline immediately upon startup")
    parser.add_argument("--tickers", nargs="+", default=None, help="Candidate tickers")
    parser.add_argument("--sample-count", type=int, default=100, help="Kronos paths per ticker")
    args = parser.parse_args()

    schedule_daemon(tickers=args.tickers, sample_count=args.sample_count, run_immediately=args.run_now)

