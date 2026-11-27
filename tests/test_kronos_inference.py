"""
Test Kronos Base Model loading from Hugging Face and 100-path consensus inference.
"""

import sys
from pathlib import Path
import pandas as pd
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from modules.kronos_engine.forecaster import KronosPathForecaster


def test_kronos_live():
    print("Testing Kronos Base Foundation Model download and 100-path forecast...")
    forecaster = KronosPathForecaster()

    # Create 150 bars of sample candlestick data
    dates = pd.date_range(end=pd.Timestamp.now(), periods=150, freq='5min')
    np.random.seed(42)
    base = 1.0850
    returns = np.random.normal(0.0001, 0.0005, size=len(dates))
    prices = base * np.exp(np.cumsum(returns))
    highs = prices * 1.0003
    lows = prices * 0.9997

    df = pd.DataFrame({
        'timestamps': dates,
        'open': np.roll(prices, 1),
        'high': highs,
        'low': lows,
        'close': prices,
        'volume': np.random.uniform(500, 2000, len(dates)),
        'amount': np.random.uniform(500, 2000, len(dates)) * prices
    })
    df.loc[0, 'open'] = base

    # Run sampling
    print("Executing run_100_paths with pred_len=10, sample_count=10 for rapid test...")
    forecast = forecaster.run_100_paths(
        ticker="EURUSD",
        df=df,
        sample_count=10,
        pred_len=10
    )

    print("\nKronos Base Model Inference Succeeded!")
    print(f"Ticker:               {forecast.ticker}")
    print(f"Last Close:           {forecast.last_close:.5f}")
    print(f"Direction:            {forecast.consensus_direction}")
    print(f"Agreement Score:      {forecast.consensus_score*100:.1f}%")
    print(f"Bullish / Bearish:    {forecast.bullish_paths} / {forecast.bearish_paths}")
    print(f"Expected Return:      {forecast.expected_return_pct:+.2f}%")
    print(f"Suggested Entry:      {forecast.suggested_entry:.5f}")
    print(f"Suggested Stop:       {forecast.suggested_stop_loss:.5f}")
    print(f"Suggested TP1:        {forecast.suggested_tp1:.5f}")
    print(f"Passes 70% Filter:    {forecast.passes_filter}")


if __name__ == "__main__":
    test_kronos_live()

