"""
Unit and Integration Tests for Pipeline Components.
"""

import sys
import unittest
from pathlib import Path
import pandas as pd
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from modules.world_monitor.scout import WorldMonitorScout, MacroBrief
from modules.trading_agents.committee import TradingCommittee, TradeProposal
from modules.execution.risk_and_order import RiskAndOrderManager, SizedTradeOrder
from modules.kronos_engine.forecaster import ForecastConsensus


class TestPipelineComponents(unittest.TestCase):

    def test_scout(self):
        scout = WorldMonitorScout()
        brief = scout.run_scout(watchlist=["EURUSD", "GBPUSD", "XAUUSD"])
        self.assertIsInstance(brief, MacroBrief)
        self.assertGreaterEqual(len(brief.headline_summary), 3)
        self.assertIn(brief.market_regime, ["Risk-On", "Risk-Off", "Neutral"])
        self.assertTrue(len(brief.flagged_tickers) > 0)

    def test_committee_and_risk_sizing(self):
        # Create a mock forecast consensus
        mock_forecast = ForecastConsensus(
            ticker="EURUSD",
            last_close=1.08500,
            consensus_direction="BULLISH",
            consensus_score=0.82,  # 82% agreement
            bullish_paths=82,
            bearish_paths=18,
            total_paths=100,
            passes_filter=True,
            expected_return_pct=0.45,
            median_return_pct=0.42,
            p10_price=1.08150,
            p50_price=1.08950,
            p90_price=1.09450,
            suggested_entry=1.08500,
            suggested_stop_loss=1.08150,
            suggested_tp1=1.09200,
            suggested_tp2=1.09550,
            suggested_tp3=1.09900,
            median_path=pd.DataFrame(),
            all_paths=np.zeros((100, 24, 4))
        )

        mock_brief = MacroBrief(
            timestamp="2026-11-02T00:00:00",
            headline_summary=["- Macro: Fed signals stability"],
            geopolitical_risk_score=0.35,
            market_regime="Risk-On",
            flagged_tickers=["EURUSD"]
        )

        committee = TradingCommittee()
        proposal = committee.evaluate_candidate("EURUSD", mock_brief, mock_forecast)

        self.assertIsInstance(proposal, TradeProposal)
        self.assertEqual(proposal.decision, "BUY")
        self.assertGreaterEqual(proposal.reward_to_risk, 1.5)
        self.assertTrue(len(proposal.why_this_could_fail) > 0)

        # Risk Manager Sizing
        risk_manager = RiskAndOrderManager()
        order = risk_manager.size_trade(proposal)

        self.assertIsNotNone(order)
        self.assertIsInstance(order, SizedTradeOrder)
        self.assertEqual(order.ticker, "EURUSD")
        self.assertEqual(order.action, "BUY")
        # Exactly 1% of $100,000 equity = $1,000
        self.assertAlmostEqual(order.dollar_risk, 1000.0, delta=1.0)
        # Quantity * per unit risk should equal dollar risk
        per_unit_risk = abs(order.entry_price - order.stop_loss)
        self.assertAlmostEqual(order.quantity * per_unit_risk, 1000.0, delta=50.0)

        # Morning Brief generation
        brief = risk_manager.generate_morning_brief(mock_brief, [order])
        self.assertIn("07:30 QUANTITATIVE DESK MORNING BRIEF", brief)
        self.assertIn("EURUSD", brief)
        self.assertIn("WHY THIS COULD FAIL", brief)


if __name__ == "__main__":
    unittest.main()
