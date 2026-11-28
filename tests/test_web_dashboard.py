"""Smoke tests for the FastAPI live dashboard and Prediction vs. Reality ledger."""

import tempfile
import unittest
from pathlib import Path

from fastapi.testclient import TestClient

from web.app import app
from web.ledger import list_predictions, list_runs, record_pipeline_snapshot


class TestWebDashboard(unittest.TestCase):
    def test_ledger_record_and_query(self):
        # ignore_cleanup_errors suppresses Windows file-lock race on SQLite cleanup
        kw = {"ignore_cleanup_errors": True}
        with tempfile.TemporaryDirectory(**kw) as tmp:
            db = Path(tmp) / "test_predictions.db"
            run_id = record_pipeline_snapshot(
                market_regime="Risk-On",
                geopolitical_risk_score=0.25,
                headlines=["Gold holds support ahead of CPI"],
                brief_text="Morning Brief Test",
                forecasts=[
                    {
                        "ticker": "XAUUSD",
                        "consensus_direction": "BULLISH",
                        "consensus_score": 0.80,
                        "passes_filter": True,
                        "expected_return_pct": 0.45,
                        "last_close": 2650.0,
                    }
                ],
                orders=[
                    {
                        "ticker": "XAUUSD",
                        "action": "BUY",
                        "entry_price": 2650.0,
                        "stop_loss": 2635.0,
                        "take_profit_1": 2680.0,
                        "why_this_could_fail": "Surprise hawkish Fed",
                    }
                ],
                db_path=db,
            )
            self.assertTrue(run_id.startswith("run_"))
            runs = list_runs(db_path=db)
            self.assertEqual(len(runs), 1)
            self.assertEqual(runs[0]["market_regime"], "Risk-On")
            preds = list_predictions(db_path=db)
            self.assertEqual(len(preds), 1)
            self.assertEqual(preds[0]["status"], "STAGED")
            self.assertEqual(preds[0]["decision"], "BUY")

    def test_fastapi_endpoints(self):
        client = TestClient(app)
        self.assertEqual(client.get("/api/health").json(), {"status": "ok"})
        self.assertEqual(client.get("/").status_code, 200)
        ov = client.get("/api/overview")
        self.assertEqual(ov.status_code, 200)
        self.assertIn("watchlist", ov.json())
        pr = client.get("/api/predictions")
        self.assertEqual(pr.status_code, 200)
        self.assertIn("predictions", pr.json())
        val = client.get("/api/validation")
        self.assertEqual(val.status_code, 200)
        self.assertIn("available", val.json())


if __name__ == "__main__":
    unittest.main()
