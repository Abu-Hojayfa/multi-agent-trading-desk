"""
Risk Management and Order Execution Module.
Sizes positions to 1% of equity, compiles the 07:30 Morning Brief,
and stages bracket orders on Alpaca Paper Trading or local paper journal.
"""

from dataclasses import dataclass, asdict
from datetime import datetime
from typing import Dict, List, Optional
import json
from pathlib import Path

from config.settings import RiskConfig, AlpacaConfig, get_config
from modules.world_monitor.scout import MacroBrief
from modules.trading_agents.committee import TradeProposal


@dataclass
class SizedTradeOrder:
    ticker: str
    action: str  # "BUY" or "SELL"
    order_type: str  # "BRACKET"
    quantity: float
    entry_price: float
    stop_loss: float
    take_profit_1: float
    take_profit_2: float
    take_profit_3: float
    dollar_risk: float
    reward_to_risk: float
    why_this_could_fail: str
    staged_at: str
    status: str  # "STAGED", "SUBMITTED", "SIMULATED"
    broker_order_id: Optional[str] = None


class RiskAndOrderManager:
    """Manages quantitative position sizing and staging bracket orders."""

    def __init__(self, risk_config: Optional[RiskConfig] = None, alpaca_config: Optional[AlpacaConfig] = None):
        cfg = get_config()
        self.risk_config = risk_config or cfg.risk
        self.alpaca_config = alpaca_config or cfg.alpaca
        self.alpaca_client = self._init_alpaca_client()

    def _init_alpaca_client(self):
        """Initialize Alpaca Paper Trading client if credentials are configured."""
        if self.alpaca_config.api_key and self.alpaca_config.secret_key:
            try:
                from alpaca.trading.client import TradingClient
                client = TradingClient(
                    api_key=self.alpaca_config.api_key,
                    secret_key=self.alpaca_config.secret_key,
                    paper=self.alpaca_config.paper
                )
                print("[Execution] Connected to Alpaca Paper Trading API.")
                return client
            except Exception as e:
                print(f"[Execution] Alpaca client initialization notice: {e}. Running in local paper staging mode.")
        return None

    def size_trade(self, proposal: TradeProposal) -> Optional[SizedTradeOrder]:
        """Size a trade to strictly 1.0% of portfolio equity."""
        if proposal.decision == "HOLD":
            return None

        # R:R check
        if proposal.reward_to_risk < self.risk_config.min_reward_to_risk:
            print(f"[Risk Manager] Discarding {proposal.ticker}: R:R ({proposal.reward_to_risk}) < minimum ({self.risk_config.min_reward_to_risk})")
            return None

        equity = self.risk_config.portfolio_equity

        # If Alpaca paper client is active, get real account equity
        if self.alpaca_client:
            try:
                account = self.alpaca_client.get_account()
                equity = float(account.equity)
            except Exception:
                pass

        dollar_risk = equity * self.risk_config.max_risk_pct  # Exactly 1% of equity
        per_unit_risk = abs(proposal.entry_price - proposal.stop_loss)

        if per_unit_risk <= 0:
            return None

        raw_qty = dollar_risk / per_unit_risk

        # For forex or crypto vs stocks, round appropriately
        qty = round(raw_qty, 2) if raw_qty >= 1 else round(raw_qty, 4)

        return SizedTradeOrder(
            ticker=proposal.ticker,
            action="BUY" if proposal.decision == "BUY" else "SELL",
            order_type="BRACKET",
            quantity=qty,
            entry_price=round(proposal.entry_price, 5),
            stop_loss=round(proposal.stop_loss, 5),
            take_profit_1=round(proposal.take_profit_1, 5),
            take_profit_2=round(proposal.take_profit_2, 5),
            take_profit_3=round(proposal.take_profit_3, 5),
            dollar_risk=round(dollar_risk, 2),
            reward_to_risk=proposal.reward_to_risk,
            why_this_could_fail=proposal.why_this_could_fail,
            staged_at=datetime.utcnow().isoformat(),
            status="STAGED"
        )

    def stage_bracket_orders(self, orders: List[SizedTradeOrder]) -> List[SizedTradeOrder]:
        """Stage or dispatch bracket orders for market open."""
        cfg = get_config()
        output_file = cfg.data_dir / "staged_bracket_orders.json"

        results = []
        for o in orders:
            # If Alpaca client is available, stage to Alpaca
            if self.alpaca_client:
                try:
                    from alpaca.trading.requests import MarketOrderRequest, TakeProfitRequest, StopLossRequest
                    from alpaca.trading.enums import OrderSide, TimeInForce

                    side = OrderSide.BUY if o.action == "BUY" else OrderSide.SELL
                    req = MarketOrderRequest(
                        symbol=o.ticker,
                        qty=o.quantity,
                        side=side,
                        time_in_force=TimeInForce.GTC,
                        take_profit=TakeProfitRequest(limit_price=o.take_profit_1),
                        stop_loss=StopLossRequest(stop_price=o.stop_loss)
                    )
                    res = self.alpaca_client.submit_order(order_data=req)
                    o.broker_order_id = str(res.id)
                    o.status = "SUBMITTED"
                    print(f"[09:25 Order Staging] Dispatched Alpaca Paper bracket order for {o.ticker} (ID: {o.broker_order_id})")
                except Exception as e:
                    print(f"[09:25 Order Staging] Notice staging on Alpaca ({e}). Kept as paper staged order.")
                    o.status = "SIMULATED"
            else:
                o.status = "SIMULATED"

            results.append(o)

        # Save to local staged journal
        with open(output_file, "w", encoding="utf-8") as f:
            json.dump([asdict(o) for o in results], f, indent=2)

        print(f"[09:25 Order Staging] Saved {len(results)} orders to {output_file.name}")
        return results

    def generate_morning_brief(
        self,
        macro: MacroBrief,
        trades: List[SizedTradeOrder]
    ) -> str:
        """Format the authoritative 07:30 Morning Brief."""
        lines = []
        lines.append("=" * 70)
        lines.append("☀️ 07:30 QUANTITATIVE DESK MORNING BRIEF")
        lines.append(f"Timestamp: {datetime.utcnow().strftime('%Y-%m-%d %H:%M:%S UTC')} | Regime: {macro.market_regime}")
        lines.append("=" * 70)
        lines.append("\n🌍 THE WORLD IN 5 LINES:")
        for h in macro.headline_summary[:5]:
            lines.append(f"  {h}")

        lines.append("\n🎯 TOP VETTED TRADE SETUPS (KRONOS CONSENSUS + 1% RISK SIZING):")
        if not trades:
            lines.append("  [No trades passed the strict 70% Kronos consensus and 1:2 R:R filter today.]")
        else:
            for idx, t in enumerate(trades[:3], 1):
                lines.append(f"\n[{idx}] {t.ticker} - {t.action} (Risk: ${t.dollar_risk:,.2f} | R:R 1:{t.reward_to_risk})")
                lines.append(f"    • Entry Price:   {t.entry_price:.5f} (Size: {t.quantity} units)")
                lines.append(f"    • Stop Loss:     {t.stop_loss:.5f}")
                lines.append(f"    • Take Profit 1: {t.take_profit_1:.5f}")
                lines.append(f"    • Take Profit 2: {t.take_profit_2:.5f}")
                lines.append(f"    • Take Profit 3: {t.take_profit_3:.5f}")
                lines.append(f"    ⚠️ WHY THIS COULD FAIL: {t.why_this_could_fail}")

        lines.append("\n" + "=" * 70)
        lines.append("Orders staged for execution at 09:25. Paper monitoring engaged.")
        lines.append("=" * 70)

        brief_text = "\n".join(lines)

        # Save brief to disk
        cfg = get_config()
        brief_file = cfg.data_dir / f"morning_brief_{datetime.utcnow().strftime('%Y%m%d')}.txt"
        with open(brief_file, "w", encoding="utf-8") as f:
            f.write(brief_text)

        return brief_text

