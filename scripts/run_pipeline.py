"""
End-to-End Runner for the Quantitative Overnight Trading Pipeline.
Orchestrates:
  01:00 Scout (World Monitor)
  02:00 Forecaster (Kronos Foundation Model 100 Paths)
  03:00 Committee (TradingAgents Bull vs Bear Debate)
  05:00 Risk Manager (1% Equity Sizing & R:R Validation)
  07:30 Morning Brief (Delivery)
  09:25 Order Staging (Alpaca Paper Bracket Orders)
"""

import sys
import argparse
from pathlib import Path
from datetime import datetime, timedelta
import pandas as pd
import yfinance as yf

# Add project root to python path
ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(line_buffering=True)

from config.settings import get_config
from modules.world_monitor.scout import WorldMonitorScout
from modules.kronos_engine.forecaster import KronosPathForecaster
from modules.trading_agents.committee import TradingCommittee
from modules.execution.risk_and_order import RiskAndOrderManager


def fetch_recent_market_data(ticker: str, lookback_bars: int = 200) -> pd.DataFrame:
    """Fetch recent historical candlestick data using Dukascopy for FX or yfinance for equities/crypto."""
    import dukascopy_python
    from dukascopy_python import TimeUnit, OfferSide, to_dataframe

    # Check if FX or Commodity on Dukascopy
    dukas_map = {
        "EURUSD": "EUR-USD",
        "GBPUSD": "GBP-USD",
        "USDJPY": "USD-JPY",
        "XAUUSD": "XAU-USD",
    }

    if ticker.upper() in dukas_map:
        try:
            end = datetime.utcnow()
            start = end - timedelta(days=20)
            candles = dukascopy_python.fetch_candles(
                instrument=dukas_map[ticker.upper()],
                interval=1,
                time_unit=TimeUnit.HOUR,
                offer_side=OfferSide.BID,
                start=start,
                end=end
            )
            df = to_dataframe(candles)
            if not df.empty:
                df = df.reset_index()
                if 'timestamp' in df.columns:
                    df.rename(columns={'timestamp': 'timestamps'}, inplace=True)
                return df
        except Exception as e:
            print(f"[Pipeline] Dukascopy live fetch notice ({e}). Falling back to yfinance.")

    # yfinance fallback
    yf_symbol = ticker
    if ticker.upper() == "EURUSD":
        yf_symbol = "EURUSD=X"
    elif ticker.upper() == "GBPUSD":
        yf_symbol = "GBPUSD=X"
    elif ticker.upper() == "USDJPY":
        yf_symbol = "JPY=X"
    elif ticker.upper() == "XAUUSD":
        yf_symbol = "GC=F"
    elif ticker.upper() == "BTCUSD":
        yf_symbol = "BTC-USD"

    yf_df = yf.download(yf_symbol, period="1mo", interval="1h", progress=False)
    if yf_df.empty:
        raise ValueError(f"Could not retrieve candlestick data for {ticker}")

    yf_df = yf_df.reset_index()
    # Flatten MultiIndex columns if present
    if isinstance(yf_df.columns, pd.MultiIndex):
        yf_df.columns = [col[0].lower() if col[0] else col[1].lower() for col in yf_df.columns]
    else:
        yf_df.columns = [col.lower() for col in yf_df.columns]

    if 'datetime' in yf_df.columns:
        yf_df.rename(columns={'datetime': 'timestamps'}, inplace=True)
    elif 'date' in yf_df.columns:
        yf_df.rename(columns={'date': 'timestamps'}, inplace=True)

    return yf_df


def run_overnight_pipeline(tickers: list = None, sample_count: int = 50, pred_len: int = 12):
    print("\n" + "=" * 70, flush=True)
    print("🌙 STARTING OVERNIGHT QUANTITATIVE PIPELINE", flush=True)
    print(f"Timestamp: {datetime.utcnow().strftime('%Y-%m-%d %H:%M:%S UTC')}", flush=True)
    print("=" * 70, flush=True)

    cfg = get_config()
    watchlist = tickers or cfg.default_tickers

    # 1. 01:00 Scout: World Monitor
    scout = WorldMonitorScout()
    macro_brief = scout.run_scout(watchlist=watchlist)

    print("\n[01:00 Scout Results]", flush=True)
    print(f"Market Regime:        {macro_brief.market_regime}", flush=True)
    print(f"Geopolitical Risk:    {macro_brief.geopolitical_risk_score:.2f}", flush=True)
    print(f"Flagged Tickers:      {', '.join(macro_brief.flagged_tickers)}", flush=True)

    # 2. 02:00 Forecaster: Kronos Base Multi-Path Sampling
    forecaster = KronosPathForecaster()
    surviving_candidates = []

    print(f"\n[02:00 Forecaster: Running Kronos {sample_count} Monte Carlo Paths per Ticker (Horizon: {pred_len} bars)]", flush=True)
    for ticker in macro_brief.flagged_tickers:
        try:
            df = fetch_recent_market_data(ticker)
            print(f"  --> Sampling {sample_count} paths for {ticker} (Last close: {df['close'].iloc[-1]:.4f})...", flush=True)
            forecast = forecaster.run_100_paths(
                ticker=ticker,
                df=df,
                sample_count=sample_count,
                pred_len=pred_len
            )

            status = "PASSED (Consensus >= 70%)" if forecast.passes_filter else "FILTERED (Chop/Uncertain)"
            print(f"      {ticker}: {forecast.consensus_score*100:.1f}% {forecast.consensus_direction} ({forecast.bullish_paths} bull / {forecast.bearish_paths} bear) -> {status}")

            if forecast.passes_filter:
                surviving_candidates.append((ticker, forecast))
        except Exception as e:
            print(f"      [!] Failed to forecast {ticker}: {e}")

    # 3. 03:00 Committee: TradingAgents Debate
    committee = TradingCommittee()
    trade_proposals = []

    print(f"\n[03:00 Committee: Debating {len(surviving_candidates)} Surviving Candidates (Bull vs Bear)]")
    for ticker, forecast in surviving_candidates:
        proposal = committee.evaluate_candidate(ticker, macro_brief, forecast)
        trade_proposals.append(proposal)

    # 4. 05:00 Risk Manager: 1% Equity Sizing
    risk_manager = RiskAndOrderManager()
    sized_trades = []

    print("\n[05:00 Risk Manager: Sizing Trades to 1% of Equity & Validating R:R >= 2.0]")
    for prop in trade_proposals:
        order = risk_manager.size_trade(prop)
        if order:
            sized_trades.append(order)
            print(f"  --> Approved {order.ticker} {order.action}: Entry={order.entry_price}, Stop={order.stop_loss}, Qty={order.quantity}, Risk=${order.dollar_risk:,.2f}, R:R=1:{order.reward_to_risk}")

    # 5. 07:30 Morning Brief Delivery
    print("\n[07:30 Morning Brief]")
    brief_text = risk_manager.generate_morning_brief(macro_brief, sized_trades)
    print(brief_text)

    # 6. 09:25 Order Staging
    if sized_trades:
        print("\n[09:25 Order Staging]")
        staged = risk_manager.stage_bracket_orders(sized_trades)
        print(f"Staged {len(staged)} bracket orders for market open.")

    print("\n" + "=" * 70)
    print("🌙 OVERNIGHT PIPELINE COMPLETE")
    print("=" * 70)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Run Overnight Quantitative Trading Pipeline")
    parser.add_argument("--tickers", nargs="+", default=None, help="List of candidate tickers (e.g. EURUSD GBPUSD XAUUSD SPY)")
    parser.add_argument("--sample-count", type=int, default=30, help="Number of Kronos paths to sample per ticker (default: 30)")
    parser.add_argument("--pred-len", type=int, default=12, help="Prediction horizon bars (default: 12)")
    args = parser.parse_args()

    run_overnight_pipeline(tickers=args.tickers, sample_count=args.sample_count, pred_len=args.pred_len)

