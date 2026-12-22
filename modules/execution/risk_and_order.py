"""
Risk Management and Order Execution Module.
Sizes positions to 1% of equity, compiles the 07:30 Morning Brief,
and stages bracket orders on Alpaca Paper Trading or local paper journal.
"""

from dataclasses import dataclass, asdict
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional
import json
import math
from pathlib import Path

from config.settings import RiskConfig, AlpacaConfig, get_config
from modules.world_monitor.scout import MacroBrief
from modules.trading_agents.committee import TradeProposal


_FX_CRYPTO_TICKERS = {"EURUSD", "GBPUSD", "USDJPY", "XAUUSD", "BTCUSD"}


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
    status: str  # "STAGED", "SUBMITTED", "SIMULATED", "SKIPPED_STALE", "UNSUPPORTED", "REJECTED"
    broker_order_id: Optional[str] = None
    broker_symbol: Optional[str] = None
    notional_value: float = 0.0
    # Sizing transparency: the risk the 1% rule intended, and whether a
    # leverage cap cut the size below it. The morning brief flags capped
    # trades so a sub-1% size is never silent.
    intended_dollar_risk: float = 0.0
    leverage_capped: bool = False
    # Why staging ended where it did (rejection/skip reason from
    # stage_alpaca_bracket_order). Persisted with the run snapshot so
    # the blotter can show per-broker dispatch outcomes, not just a
    # status word.
    staging_reason: Optional[str] = None


class RiskAndOrderManager:
    """Manages quantitative position sizing, portfolio risk guards, and staging bracket orders."""

    def __init__(
        self,
        risk_config: Optional[RiskConfig] = None,
        alpaca_config: Optional[AlpacaConfig] = None,
        data_dir: Optional[Path] = None,
        use_alpaca_client: bool = True,
    ):
        cfg = get_config()
        self.risk_config = risk_config or cfg.risk
        self.alpaca_config = alpaca_config or cfg.alpaca
        self.data_dir = Path(data_dir) if data_dir is not None else None
        self.alpaca_client = self._init_alpaca_client() if use_alpaca_client else None

    def _init_alpaca_client(self):
        """Initialize Alpaca Paper Trading client if credentials are configured."""
        if self.alpaca_config.api_key and self.alpaca_config.secret_key:
            try:
                from alpaca.trading.client import TradingClient
                client = TradingClient(
                    api_key=self.alpaca_config.api_key,
                    secret_key=self.alpaca_config.secret_key,
                    paper=self.alpaca_config.paper,
                )
                print("[Execution] Connected to Alpaca Paper Trading API.")
                return client
            except Exception as e:
                print(f"[Execution] Alpaca client initialization notice: {e}. Running in local paper staging mode.")
        return None

    def _resolve_data_dir(self) -> Path:
        if self.data_dir is not None:
            self.data_dir.mkdir(parents=True, exist_ok=True)
            return self.data_dir
        cfg_dir = get_config().data_dir
        cfg_dir.mkdir(parents=True, exist_ok=True)
        return cfg_dir

    @staticmethod
    def _usd_direction(symbol: str, action: str) -> int:
        sym = symbol.upper().replace("/", "").strip()
        act = action.upper().strip()
        if act in ("BUY", "LONG"):
            is_buy = True
        elif act in ("SELL", "SHORT"):
            is_buy = False
        else:
            return 0

        if sym in {"EURUSD", "GBPUSD", "XAUUSD", "BTCUSD", "FXE", "FXB", "GLD", "FXY"}:
            return -1 if is_buy else 1
        if sym in {"USDJPY", "UUP"}:
            return 1 if is_buy else -1
        return 0

    def _symbol_aliases(self, symbol: str) -> set:
        raw = str(symbol or "").upper().strip()
        if not raw:
            return set()
        norm = raw.replace("/", "")
        aliases = {raw, norm}
        bmap = getattr(self.alpaca_config, "broker_symbol_map", {}) or {}
        for spot, broker in bmap.items():
            s_up = str(spot).upper().strip()
            b_up = str(broker).upper().strip()
            b_norm = b_up.replace("/", "")
            if raw in (s_up, b_up) or norm in (s_up, b_norm):
                aliases.update({s_up, b_up, b_norm})
        return aliases

    def _resolve_usd_direction(self, symbol: str, action: str) -> int:
        direct = self._usd_direction(symbol, action)
        if direct != 0:
            return direct
        raw = str(symbol or "").upper().strip()
        norm = raw.replace("/", "")
        bmap = getattr(self.alpaca_config, "broker_symbol_map", {}) or {}
        inv_map = getattr(self.alpaca_config, "inverse_broker_symbols", {}) or {}
        for spot, broker in bmap.items():
            s_up = str(spot).upper().strip()
            b_up = str(broker).upper().strip()
            if raw == b_up or norm == b_up.replace("/", ""):
                spot_dir = self._usd_direction(s_up, action)
                if spot_dir != 0:
                    if str(inv_map.get(s_up, "")).upper().strip() == b_up:
                        return -spot_dir
                    return spot_dir
        return 0

    @staticmethod
    def _is_fractional_instrument(ticker: str) -> bool:
        t_up = ticker.upper().strip()
        return t_up in _FX_CRYPTO_TICKERS or "/" in t_up

    @staticmethod
    def _safe_finite_float(value: Any) -> Optional[float]:
        if value is None or isinstance(value, bool):
            return None
        try:
            num = float(value)
        except (TypeError, ValueError):
            return None
        return num if math.isfinite(num) else None

    def size_trade(
        self,
        proposal: TradeProposal,
        equity: Optional[float] = None,
        open_positions: Optional[List[Dict[str, Any]]] = None,
        current_drawdown_pct: float = 0.0,
        discard: Optional[Dict[str, Any]] = None,
    ) -> Optional[SizedTradeOrder]:
        """Size a trade strictly under 1% risk, R:R, leverage, position, correlation, and drawdown guards.

        Args:
            proposal: Committee TradeProposal (`BUY`/`SELL`/`HOLD`).
            equity: Optional equity override; defaults to Alpaca account equity or `RiskConfig.portfolio_equity`.
            open_positions: Optional active positions used for concurrency, duplicate-symbol, leverage, and USD correlation checks.
            current_drawdown_pct: Portfolio drawdown as a decimal fraction (e.g. ``0.10`` = 10% drawdown).
                Values ``> 1.0`` are treated as percentage points (e.g. ``10.0`` = 10% -> ``0.10``);
                sub-1% drawdowns must be passed as decimals (e.g. ``0.005`` for 0.5%).
            discard: Optional dict; when sizing is refused, ``discard["reason"]``
                is set to the refusal reason at the point of refusal, so callers
                (morning brief ticker fates) report the actual gate instead of
                reconstructing it. Behaviour is identical when omitted.
        """

        def _fail(reason: str) -> None:
            if discard is not None:
                discard["reason"] = reason
            return None

        decision = str(getattr(proposal, "decision", None) or getattr(proposal, "action", "HOLD")).upper().strip()
        if decision not in ("BUY", "SELL"):
            return _fail(f"decision is {decision or 'empty'}, not BUY/SELL")

        entry = self._safe_finite_float(getattr(proposal, "entry_price", None))
        stop = self._safe_finite_float(getattr(proposal, "stop_loss", None))
        tp1 = self._safe_finite_float(getattr(proposal, "take_profit_1", None))
        if entry is None or stop is None or tp1 is None:
            return _fail("non-finite entry/stop/take-profit in proposal")
        per_unit_risk = abs(entry - stop)

        if entry <= 0.0 or stop <= 0.0 or tp1 <= 0.0 or per_unit_risk <= 1e-12:
            return _fail("non-positive entry/stop/take-profit or zero stop distance")

        if decision == "BUY" and not (stop < entry < tp1):
            return _fail("invalid BUY bracket geometry (need stop < entry < TP1)")
        if decision == "SELL" and not (tp1 < entry < stop):
            return _fail("invalid SELL bracket geometry (need TP1 < entry < stop)")

        # R:R check (both proposal attribute and price-implied geometry)
        actual_rr = abs(tp1 - entry) / per_unit_risk
        min_rr = float(self.risk_config.min_reward_to_risk)
        prop_rr = self._safe_finite_float(getattr(proposal, "reward_to_risk", None))
        if prop_rr is None or actual_rr + 1e-9 < min_rr or prop_rr + 1e-9 < min_rr:
            print(f"[Risk Manager] Discarding {proposal.ticker}: R:R ({actual_rr:.2f}) < minimum ({min_rr:.2f})")
            return _fail(f"R:R ({actual_rr:.2f}) < minimum ({min_rr:.2f})")

        # Drawdown circuit breaker (accepts decimal 0.10 or percentage 10.0)
        dd_val = self._safe_finite_float(current_drawdown_pct)
        if dd_val is None:
            return _fail("non-finite drawdown input")
        dd = abs(dd_val)
        if dd > 1.0:
            dd = dd / 100.0
        if dd >= float(self.risk_config.drawdown_circuit_breaker_pct):
            print(
                f"[Risk Manager] Circuit breaker active: drawdown {dd*100:.2f}% >= "
                f"{self.risk_config.drawdown_circuit_breaker_pct*100:.2f}%"
            )
            return _fail(
                f"drawdown circuit breaker active ({dd*100:.2f}% >= "
                f"{self.risk_config.drawdown_circuit_breaker_pct*100:.2f}%)"
            )

        # Equity resolution
        if equity is not None:
            resolved_equity = self._safe_finite_float(equity)
            if resolved_equity is None or resolved_equity <= 0.0:
                return _fail("equity override non-finite or non-positive")
        else:
            fallback_equity = self._safe_finite_float(self.risk_config.portfolio_equity)
            resolved_equity = fallback_equity if fallback_equity is not None else 0.0
            if self.alpaca_client is not None:
                try:
                    account = self.alpaca_client.get_account()
                    acct_equity = self._safe_finite_float(getattr(account, "equity", None))
                    if acct_equity is not None:
                        resolved_equity = acct_equity
                except Exception:
                    pass
            if not math.isfinite(resolved_equity) or resolved_equity <= 0.0:
                return _fail("resolved equity non-finite or non-positive")

        # Concurrent positions & duplicate ticker check
        positions = list(open_positions or [])
        if len(positions) >= int(self.risk_config.max_concurrent_positions):
            print(f"[Risk Manager] Discarding {proposal.ticker}: max concurrent positions ({self.risk_config.max_concurrent_positions}) reached")
            return _fail(f"max concurrent positions ({self.risk_config.max_concurrent_positions}) reached")

        target_ticker = proposal.ticker.upper().strip()
        target_aliases = self._symbol_aliases(target_ticker)
        for pos in positions:
            pos_sym = str(pos.get("ticker") or pos.get("symbol") or "").upper().strip()
            if pos_sym and (pos_sym == target_ticker or bool(target_aliases & self._symbol_aliases(pos_sym))):
                print(f"[Risk Manager] Discarding {proposal.ticker}: position already open ({pos_sym})")
                return _fail(f"position already open ({pos_sym})")

        # Notional leverage cap
        target_dollar_risk = resolved_equity * float(self.risk_config.max_risk_pct)
        raw_qty = target_dollar_risk / per_unit_risk

        open_notional = 0.0
        for pos in positions:
            raw_notional = pos.get("notional")
            if raw_notional is not None:
                n_val = self._safe_finite_float(raw_notional)
                if n_val is None:
                    print(f"[Risk Manager] Discarding {proposal.ticker}: non-finite open position notional")
                    return _fail("non-finite open position notional")
                open_notional += abs(n_val)
            else:
                raw_qty_pos = pos.get("qty") if pos.get("qty") is not None else pos.get("quantity")
                if raw_qty_pos is not None:
                    p_qty = self._safe_finite_float(raw_qty_pos)
                    if p_qty is None:
                        print(f"[Risk Manager] Discarding {proposal.ticker}: non-finite open position qty")
                        return _fail("non-finite open position qty")
                else:
                    p_qty = 0.0

                raw_px_pos = pos.get("entry_price") if pos.get("entry_price") is not None else pos.get("current_price")
                if raw_px_pos is not None:
                    p_px = self._safe_finite_float(raw_px_pos)
                    if p_px is None:
                        print(f"[Risk Manager] Discarding {proposal.ticker}: non-finite open position price")
                        return _fail("non-finite open position price")
                else:
                    p_px = 0.0

                open_notional += abs(p_qty) * abs(p_px)

        if not math.isfinite(open_notional):
            return _fail("non-finite aggregate open notional")

        max_trade_notional = resolved_equity * float(self.risk_config.max_leverage_per_trade)
        remaining_port_notional = max(0.0, resolved_equity * float(self.risk_config.max_portfolio_leverage) - open_notional)
        allowed_notional = min(max_trade_notional, remaining_port_notional)
        if not math.isfinite(allowed_notional) or allowed_notional <= 1e-9:
            print(f"[Risk Manager] Discarding {proposal.ticker}: portfolio leverage capacity exhausted")
            return _fail("portfolio leverage capacity exhausted")

        capped_qty = min(raw_qty, allowed_notional / entry)
        if not math.isfinite(capped_qty) or capped_qty <= 0.0:
            return _fail("leverage-capped quantity non-finite or zero")

        if self._is_fractional_instrument(target_ticker):
            if capped_qty >= 1.0:
                qty = math.floor(capped_qty * 100.0) / 100.0
            else:
                qty = math.floor(capped_qty * 10000.0) / 10000.0
        else:
            qty = float(math.floor(capped_qty))

        if qty <= 0.0:
            return _fail("quantity floors to zero at instrument step")

        actual_dollar_risk = round(qty * per_unit_risk, 2)
        actual_notional = round(qty * entry, 2)

        # Correlated USD directional risk guard
        usd_dir = self._resolve_usd_direction(target_ticker, decision)
        if usd_dir != 0:
            same_dir_usd_risk = 0.0
            for pos in positions:
                pos_sym = str(pos.get("ticker") or pos.get("symbol") or "")
                pos_act = str(pos.get("action") or pos.get("side") or "BUY")
                if self._resolve_usd_direction(pos_sym, pos_act) == usd_dir:
                    raw_pos_risk = pos.get("dollar_risk")
                    if raw_pos_risk is not None:
                        pos_risk_val = self._safe_finite_float(raw_pos_risk)
                        if pos_risk_val is None:
                            print(f"[Risk Manager] Discarding {proposal.ticker}: non-finite open position dollar_risk")
                            return _fail("non-finite open position dollar_risk")
                        pos_risk = abs(pos_risk_val)
                    else:
                        raw_qty_pos = pos.get("qty") if pos.get("qty") is not None else pos.get("quantity")
                        if raw_qty_pos is not None:
                            p_qty = self._safe_finite_float(raw_qty_pos)
                            if p_qty is None:
                                print(f"[Risk Manager] Discarding {proposal.ticker}: non-finite open position qty")
                                return _fail("non-finite open position qty")
                        else:
                            p_qty = 0.0

                        raw_entry_pos = pos.get("entry_price")
                        if raw_entry_pos is not None:
                            p_entry = self._safe_finite_float(raw_entry_pos)
                            if p_entry is None:
                                print(f"[Risk Manager] Discarding {proposal.ticker}: non-finite open position entry_price")
                                return _fail("non-finite open position entry_price")
                        else:
                            p_entry = 0.0

                        raw_sl_pos = pos.get("stop_loss")
                        if raw_sl_pos is not None:
                            p_sl = self._safe_finite_float(raw_sl_pos)
                            if p_sl is None:
                                print(f"[Risk Manager] Discarding {proposal.ticker}: non-finite open position stop_loss")
                                return _fail("non-finite open position stop_loss")
                        else:
                            p_sl = p_entry

                        if p_entry > 0.0 and p_sl > 0.0 and p_entry != p_sl:
                            pos_risk = abs(p_qty) * abs(p_entry - p_sl)
                        else:
                            pos_risk = resolved_equity * float(self.risk_config.max_risk_pct)
                    same_dir_usd_risk += abs(pos_risk)

            max_corr_risk = resolved_equity * float(self.risk_config.max_correlated_usd_risk_pct)
            if not math.isfinite(same_dir_usd_risk) or same_dir_usd_risk + actual_dollar_risk > max_corr_risk + 1e-6:
                print(
                    f"[Risk Manager] Discarding {proposal.ticker}: correlated USD risk "
                    f"(${same_dir_usd_risk + actual_dollar_risk:,.2f} > ${max_corr_risk:,.2f})"
                )
                return _fail(
                    f"correlated USD risk (${same_dir_usd_risk + actual_dollar_risk:,.2f} "
                    f"> ${max_corr_risk:,.2f})"
                )

        tp2 = self._safe_finite_float(getattr(proposal, "take_profit_2", None))
        tp3 = self._safe_finite_float(getattr(proposal, "take_profit_3", None))
        tp2_val = tp2 if tp2 is not None else tp1
        tp3_val = tp3 if tp3 is not None else tp2_val

        broker_sym = self.alpaca_config.broker_symbol_map.get(target_ticker, target_ticker)
        return SizedTradeOrder(
            ticker=proposal.ticker,
            action=decision,
            order_type="BRACKET",
            quantity=qty,
            entry_price=round(entry, 5),
            stop_loss=round(stop, 5),
            take_profit_1=round(tp1, 5),
            take_profit_2=round(tp2_val, 5),
            take_profit_3=round(tp3_val, 5),
            dollar_risk=actual_dollar_risk,
            reward_to_risk=round(actual_rr, 2),
            why_this_could_fail=proposal.why_this_could_fail,
            staged_at=datetime.now(timezone.utc).isoformat(),
            status="STAGED",
            broker_symbol=broker_sym,
            notional_value=actual_notional,
            intended_dollar_risk=round(target_dollar_risk, 2),
            leverage_capped=bool(capped_qty < raw_qty * (1 - 1e-9)),
        )

    @staticmethod
    def _parse_utc_dt(value: Any) -> Optional[datetime]:
        if isinstance(value, datetime):
            dt = value
        elif isinstance(value, str) and value.strip():
            try:
                dt = datetime.fromisoformat(value.strip().replace("Z", "+00:00"))
            except ValueError:
                return None
        else:
            return None
        if dt.tzinfo is None:
            return dt.replace(tzinfo=timezone.utc)
        return dt.astimezone(timezone.utc)

    @staticmethod
    def _resolve_tif(tif_str: str):
        from alpaca.trading.enums import TimeInForce

        mapping = {
            "day": TimeInForce.DAY,
            "gtc": TimeInForce.GTC,
            "opg": TimeInForce.OPG,
            "cls": TimeInForce.CLS,
            "ioc": TimeInForce.IOC,
            "fok": TimeInForce.FOK,
        }
        return mapping.get((tif_str or "day").lower().strip(), TimeInForce.DAY)

    def _fetch_buying_power(self) -> Optional[float]:
        """Live Alpaca buying power, or None when unavailable.

        Any failure (no client, API error, unparseable value) returns
        None and the caller proceeds unscaled — the broker remains
        the final check, exactly as before the buying-power guard
        existed.
        """
        client = getattr(self, "alpaca_client", None)
        if client is None:
            return None
        try:
            account = client.get_account()
        except Exception:
            return None
        if isinstance(account, dict):
            raw = account.get("buying_power")
        else:
            raw = getattr(account, "buying_power", None)
        # Only a real numeric/string value counts as buying power —
        # anything else (a mock, an ORM object, a missing field) is
        # "unavailable", never a number invented by float() coercion.
        if not isinstance(raw, (int, float, str)):
            return None
        value = self._safe_finite_float(raw)
        return value if value is not None and value > 0.0 else None

    def stage_alpaca_bracket_order(
        self,
        order: SizedTradeOrder,
        dry_run: bool = False,
        current_price: Optional[float] = None,
        proxy_price: Optional[float] = None,
        now_utc: Optional[datetime] = None,
    ) -> Dict[str, Any]:
        """Validate staleness, map spot symbols to broker proxies, and build/submit a bracket order."""
        # 0a. Action validation BEFORE proxy/symbol branches
        action_norm = str(getattr(order, "action", "")).upper().strip()
        if action_norm not in ("BUY", "SELL"):
            order.status = "REJECTED"
            return {
                "ticker": order.ticker,
                "broker_symbol": None,
                "status": "REJECTED",
                "reason": f"Non-actionable or invalid order action '{order.action}'",
                "payload": None,
            }

        # 0b. Strict broker_symbol_map validation BEFORE quote checks or order construction
        orig_sym = str(getattr(order, "ticker", "")).upper().strip()
        broker_map = {
            str(k).upper().strip(): str(v).upper().strip()
            for k, v in (getattr(self.alpaca_config, "broker_symbol_map", None) or {}).items()
        }
        if not orig_sym or orig_sym not in broker_map or not broker_map[orig_sym]:
            order.broker_symbol = None
            order.status = "REJECTED"
            return {
                "ticker": order.ticker,
                "broker_symbol": None,
                "status": "REJECTED",
                "reason": f"Unmapped or unsupported symbol '{orig_sym}' not in broker_symbol_map",
                "payload": None,
            }
        broker_sym = broker_map[orig_sym]

        # 1. Signal age check
        ref_now = self._parse_utc_dt(now_utc) if now_utc is not None else datetime.now(timezone.utc)
        staged_dt = self._parse_utc_dt(order.staged_at)
        if staged_dt is not None and ref_now is not None:
            age_hours = (ref_now - staged_dt).total_seconds() / 3600.0
            if age_hours > float(self.risk_config.max_signal_age_hours):
                order.status = "SKIPPED_STALE"
                return {
                    "ticker": order.ticker,
                    "status": "SKIPPED_STALE",
                    "reason": f"Signal age {age_hours:.2f}h exceeds max {self.risk_config.max_signal_age_hours:.2f}h",
                    "payload": None,
                }

        # 2. Live spot price drift & stop-breach guard
        if current_price is not None:
            cp = self._safe_finite_float(current_price)
            if cp is None or cp <= 0.0:
                order.status = "SKIPPED_STALE"
                return {
                    "ticker": order.ticker,
                    "status": "SKIPPED_STALE",
                    "reason": "Non-finite or non-positive current_price",
                    "payload": None,
                }
            chk_entry = self._safe_finite_float(order.entry_price)
            chk_sl = self._safe_finite_float(order.stop_loss)
            if chk_entry is None or chk_entry <= 0.0 or chk_sl is None or chk_sl <= 0.0:
                order.status = "REJECTED"
                return {
                    "ticker": order.ticker,
                    "status": "REJECTED",
                    "reason": "Non-finite or non-positive order price levels",
                    "payload": None,
                }
            if (action_norm == "BUY" and cp <= chk_sl) or (action_norm == "SELL" and cp >= chk_sl):
                order.status = "SKIPPED_STALE"
                return {
                    "ticker": order.ticker,
                    "status": "SKIPPED_STALE",
                    "reason": f"Stop loss {chk_sl} already breached at market price {cp}",
                    "payload": None,
                }
            drift_pct = abs(cp - chk_entry) / max(chk_entry, 1e-9)
            max_drift = min(
                float(self.risk_config.max_entry_drift_pct),
                float(self.alpaca_config.max_price_staleness_pct),
            )
            if drift_pct > max_drift:
                order.status = "SKIPPED_STALE"
                return {
                    "ticker": order.ticker,
                    "status": "SKIPPED_STALE",
                    "reason": f"Entry drift {drift_pct*100:.2f}% exceeds limit {max_drift*100:.2f}%",
                    "payload": None,
                }

        # 3. Broker symbol mapping & crypto bracket check
        order.broker_symbol = broker_sym

        if "/" in broker_sym or orig_sym == "BTCUSD":
            order.status = "UNSUPPORTED"
            return {
                "ticker": order.ticker,
                "broker_symbol": broker_sym,
                "status": "UNSUPPORTED",
                "reason": f"Alpaca does not support bracket orders for crypto symbol {broker_sym}",
                "payload": None,
            }

        # 4. Proxy price validation, scaling (including inverse proxies), & integer equity qty
        p_px: Optional[float] = None
        if broker_sym != orig_sym:
            p_px = self._safe_finite_float(proxy_price)
            if p_px is None or p_px <= 0.0:
                order.status = "REJECTED"
                return {
                    "ticker": order.ticker,
                    "broker_symbol": broker_sym,
                    "status": "REJECTED",
                    "reason": "Mapped broker symbol requires finite positive proxy_price to avoid spot/ETF price mismatch",
                    "payload": None,
                }

        inverse_map = getattr(self.alpaca_config, "inverse_broker_symbols", {"USDJPY": "FXY"}) or {}
        is_inverse_proxy = (
            broker_sym != orig_sym
            and str(inverse_map.get(orig_sym, "")).upper().strip() == broker_sym
        )

        entry_px = self._safe_finite_float(order.entry_price)
        sl_px = self._safe_finite_float(order.stop_loss)
        tp1_px = self._safe_finite_float(order.take_profit_1)
        dollar_risk = self._safe_finite_float(order.dollar_risk)
        if (
            entry_px is None or entry_px <= 0.0
            or sl_px is None or sl_px <= 0.0
            or tp1_px is None or tp1_px <= 0.0
            or dollar_risk is None or dollar_risk <= 0.0
        ):
            order.status = "REJECTED"
            return {
                "ticker": order.ticker,
                "broker_symbol": broker_sym,
                "status": "REJECTED",
                "reason": "Non-finite or non-positive order price levels or dollar_risk",
                "payload": None,
            }

        if broker_sym != orig_sym:
            assert p_px is not None
            if is_inverse_proxy:
                broker_action = "SELL" if action_norm == "BUY" else "BUY"
                raw_limit = p_px
                raw_sl = p_px * (entry_px / sl_px)
                raw_tp = p_px * (entry_px / tp1_px)
            else:
                broker_action = action_norm
                scale = p_px / max(entry_px, 1e-9)
                raw_limit = entry_px * scale
                raw_sl = sl_px * scale
                raw_tp = tp1_px * scale
            per_share_risk = abs(raw_limit - raw_sl)
            broker_qty = (
                int(math.floor(dollar_risk / per_share_risk))
                if per_share_risk > 1e-9 and math.isfinite(per_share_risk)
                else 0
            )
        else:
            broker_action = action_norm
            raw_limit = entry_px
            raw_sl = sl_px
            raw_tp = tp1_px
            qty_val = self._safe_finite_float(order.quantity)
            broker_qty = int(math.floor(qty_val)) if qty_val is not None and qty_val > 0.0 else 0

        if not (math.isfinite(raw_limit) and math.isfinite(raw_sl) and math.isfinite(raw_tp)):
            order.status = "REJECTED"
            return {
                "ticker": order.ticker,
                "broker_symbol": broker_sym,
                "status": "REJECTED",
                "reason": "Scaled bracket levels are non-finite",
                "payload": None,
            }

        decimals = 2 if raw_limit >= 1.0 else 4
        limit_price = round(raw_limit, decimals)
        sl_price = round(raw_sl, decimals)
        tp_price = round(raw_tp, decimals)

        valid_bracket = (
            broker_qty >= 1
            and (
                (broker_action == "BUY" and sl_price < limit_price < tp_price)
                or (broker_action == "SELL" and tp_price < limit_price < sl_price)
            )
        )
        if not valid_bracket:
            order.status = "REJECTED"
            return {
                "ticker": order.ticker,
                "broker_symbol": broker_sym,
                "status": "REJECTED",
                "reason": f"Invalid equity bracket qty ({broker_qty}) or rounded bracket levels",
                "payload": None,
            }

        # 5. Buying-power guard. Sizing approves trades against the
        # desk's own leverage caps, but the broker's live buying power
        # is the binding constraint — on 2026-12-02 (run #10) the
        # EURUSD/FXE bracket needed $355,409 of cost basis against
        # $239,371 of buying power and Alpaca rejected it (40310000)
        # after sizing had approved it. Scale the share quantity down
        # to fit instead: the bracket levels (and therefore the R:R)
        # are unchanged; only the size — and the dollar risk — shrink.
        # Buying power is fetched fresh for every order, so brackets
        # staged earlier in the same run are already reflected in it.
        bp_requested_qty: Optional[int] = None
        if not dry_run and self.alpaca_client is not None and limit_price > 0:
            buying_power = self._fetch_buying_power()
            if buying_power is not None:
                cost_basis = broker_qty * limit_price
                if cost_basis > buying_power:
                    fitted_qty = int(math.floor(buying_power * 0.99 / limit_price))
                    if fitted_qty < 1:
                        order.status = "REJECTED"
                        return {
                            "ticker": order.ticker,
                            "broker_symbol": broker_sym,
                            "status": "REJECTED",
                            "reason": (
                                f"Insufficient buying power: bracket cost basis "
                                f"${cost_basis:,.2f} exceeds available buying power "
                                f"${buying_power:,.2f} and not even 1 share fits"
                            ),
                            "payload": None,
                        }
                    bp_requested_qty = broker_qty
                    broker_qty = fitted_qty
                    print(
                        f"[09:25 Order Staging] Scaled {broker_sym} qty {bp_requested_qty} -> {broker_qty} "
                        f"to fit buying power (${cost_basis:,.2f} needed vs ${buying_power:,.2f} available); "
                        f"dollar risk scales down proportionally."
                    )
        scale_note: Dict[str, Any] = (
            {"buying_power_scaled": True, "requested_broker_qty": bp_requested_qty}
            if bp_requested_qty is not None
            else {}
        )

        # 6. Build alpaca-py OrderClass.BRACKET request
        from alpaca.trading.requests import LimitOrderRequest, MarketOrderRequest, TakeProfitRequest, StopLossRequest
        from alpaca.trading.enums import OrderSide, OrderClass

        side = OrderSide.BUY if broker_action == "BUY" else OrderSide.SELL
        tif = self._resolve_tif(self.alpaca_config.order_tif)

        # Deterministic client order id: re-submitting the identical
        # bracket on the same day (e.g. a pipeline re-run) is rejected
        # by Alpaca itself, so a duplicate can never reach the book
        # twice even across separate runs.
        id_day = (now_utc or datetime.now(timezone.utc)).strftime("%Y%m%d")
        client_order_id = (
            f"matd-{broker_sym.replace('/', '-')}-{broker_action}-{broker_qty}-"
            f"{limit_price}-{sl_price}-{tp_price}-{id_day}"
        )[:128]

        if self.alpaca_config.use_limit_orders:
            req = LimitOrderRequest(
                symbol=broker_sym,
                qty=broker_qty,
                side=side,
                time_in_force=tif,
                limit_price=limit_price,
                order_class=OrderClass.BRACKET,
                take_profit=TakeProfitRequest(limit_price=tp_price),
                stop_loss=StopLossRequest(stop_price=sl_price),
                client_order_id=client_order_id,
            )
        else:
            req = MarketOrderRequest(
                symbol=broker_sym,
                qty=broker_qty,
                side=side,
                time_in_force=tif,
                order_class=OrderClass.BRACKET,
                take_profit=TakeProfitRequest(limit_price=tp_price),
                stop_loss=StopLossRequest(stop_price=sl_price),
                client_order_id=client_order_id,
            )

        payload = req.model_dump(exclude_none=True, mode="json")

        if dry_run or self.alpaca_client is None:
            order.status = "SIMULATED"
            return {
                "ticker": order.ticker,
                "broker_symbol": broker_sym,
                "status": "SIMULATED",
                "payload": payload,
                "request": req,
            }

        try:
            res = self.alpaca_client.submit_order(order_data=req)
            order.broker_order_id = str(getattr(res, "id", ""))
            order.status = "SUBMITTED"
            print(f"[09:25 Order Staging] Dispatched Alpaca Paper bracket order for {broker_sym} (ID: {order.broker_order_id})")
            return {
                "ticker": order.ticker,
                "broker_symbol": broker_sym,
                "status": "SUBMITTED",
                "broker_order_id": order.broker_order_id,
                "payload": payload,
                "request": req,
                **scale_note,
            }
        except Exception as e:
            print(f"[09:25 Order Staging] Notice staging on Alpaca ({e}). Kept as paper staged order.")
            order.status = "SIMULATED"
            return {
                "ticker": order.ticker,
                "broker_symbol": broker_sym,
                "status": "SIMULATED",
                "error": str(e),
                "payload": payload,
                "request": req,
                **scale_note,
            }

    @staticmethod
    def staging_summary(orders: List[SizedTradeOrder], dry_run: bool = False) -> str:
        """Count only SUBMITTED orders as dispatched, naming the rest.

        ``stage_bracket_orders`` returns every blueprint it was given —
        including REJECTED / SKIPPED_* / UNSUPPORTED ones kept for the
        audit trail — so ``len(results)`` is not a dispatched count.
        Run #26 (2026-12-15) logged "Staged 2 bracket orders" when only
        the EURUSD/FXE bracket was dispatched; BTCUSD was UNSUPPORTED
        (Alpaca has no crypto brackets). In a live run a SIMULATED
        status likewise means nothing reached the broker (submit
        failed or no client); in dry-run it is the expected outcome
        and is reported as simulated, not as a failure.
        """
        dispatched = 0
        simulated = 0
        not_dispatched: List[str] = []
        for order in orders:
            status = str(getattr(order, "status", "") or "").upper().strip()
            if status == "SUBMITTED":
                dispatched += 1
            elif status == "SIMULATED" and dry_run:
                simulated += 1
            else:
                ticker = str(getattr(order, "ticker", "") or "?").upper().strip()
                not_dispatched.append(f"{ticker}={status or 'UNKNOWN'}")
        parts = [f"{dispatched}/{len(orders)} dispatched"]
        if simulated:
            parts.append(f"{simulated} simulated")
        if not_dispatched:
            parts.append("not dispatched: " + ", ".join(not_dispatched))
        return "; ".join(parts)

    def stage_bracket_orders(
        self,
        orders: List[SizedTradeOrder],
        dry_run: bool = False,
        output_file: Optional[Path] = None,
        output_path: Optional[Path] = None,
        current_prices: Optional[Dict[str, float]] = None,
        proxy_prices: Optional[Dict[str, float]] = None,
    ) -> List[SizedTradeOrder]:
        """Stage or dispatch bracket orders for market open."""
        target = output_file or output_path
        dest = Path(target) if target is not None else self._resolve_data_dir() / "staged_bracket_orders.json"
        dest.parent.mkdir(parents=True, exist_ok=True)

        cp_map = {str(k).upper().strip(): v for k, v in (current_prices or {}).items()}
        pp_map = {str(k).upper().strip(): v for k, v in (proxy_prices or {}).items()}

        results = []
        seen_keys = set()
        for order in orders:
            t_key = order.ticker.upper().strip()
            b_key = str(
                order.broker_symbol or self.alpaca_config.broker_symbol_map.get(t_key, t_key)
            ).upper().strip()
            # Dedupe guard: one bracket per broker symbol + side per
            # staging run. An identical blueprint listed twice (as
            # happened with GLD on 2026-11-30) must not double the
            # position's risk; the duplicate is kept in the results
            # with an explicit status for the audit trail.
            dedupe_key = (b_key, str(order.action or "").upper().strip())
            if dedupe_key in seen_keys:
                order.status = "SKIPPED_DUPLICATE"
                order.staging_reason = (
                    f"Duplicate {dedupe_key[1]} bracket for {b_key} in this staging run "
                    "(one bracket per symbol/side per run)"
                )
                print(
                    f"[09:25 Order Staging] Skipped duplicate {dedupe_key[1]} bracket for "
                    f"{b_key} — one bracket per symbol/side per run."
                )
                results.append(order)
                continue
            seen_keys.add(dedupe_key)
            c_price = cp_map.get(t_key)
            p_price = pp_map.get(t_key) if t_key in pp_map else pp_map.get(b_key)
            outcome = self.stage_alpaca_bracket_order(
                order,
                dry_run=dry_run,
                current_price=c_price,
                proxy_price=p_price,
            )
            # Keep the refusal reason on the order itself: the audit
            # record is what gets persisted with the run snapshot.
            if isinstance(outcome, dict):
                reason = outcome.get("reason") or outcome.get("error")
                if reason:
                    order.staging_reason = str(reason)
            results.append(order)

        with open(dest, "w", encoding="utf-8") as f:
            json.dump([asdict(o) for o in results], f, indent=2)

        print(
            f"[09:25 Order Staging] Saved {len(results)} order records to {dest.name} "
            f"({self.staging_summary(results, dry_run=dry_run)})"
        )
        return results

    def cancel_stale_entries(
        self,
        now_utc: Optional[datetime] = None,
        dry_run: bool = False,
    ) -> List[Dict[str, Any]]:
        """Cancel the desk's own unfilled bracket entries from previous days.

        GTC entries no longer self-expire at the close, so without a sweep
        a stale signal could fill days later. Eligibility is deliberately
        narrow — an order is cancelled only if ALL hold:
          * client_order_id carries the desk's deterministic ``matd-``
            tag (manual orders are untouchable by construction),
          * it is a bracket parent (never a leg or a standalone exit),
          * filled_qty is exactly 0 (a filled position is never touched),
          * it was submitted on a previous UTC day and is still working.
        Returns one dict per cancelled (or, in dry-run, cancellable) order.
        """
        if self.alpaca_client is None:
            return []
        from alpaca.trading.enums import QueryOrderStatus
        from alpaca.trading.requests import GetOrdersRequest

        now = now_utc or datetime.now(timezone.utc)
        today = now.date()
        request = GetOrdersRequest(status=QueryOrderStatus.OPEN, limit=500, nested=True)
        open_orders = self.alpaca_client.get_orders(filter=request)

        def _val(v: Any) -> str:
            return str(getattr(v, "value", v) or "").lower()

        results: List[Dict[str, Any]] = []
        for o in open_orders:
            client_id = str(getattr(o, "client_order_id", "") or "")
            if not client_id.startswith("matd-"):
                continue
            if _val(getattr(o, "order_class", "")) != "bracket":
                continue
            filled = self._safe_finite_float(getattr(o, "filled_qty", None))
            if filled is None or filled > 0:
                continue
            if _val(getattr(o, "status", "")) not in (
                "new", "accepted", "pending_new", "held",
                "accepted_for_bidding", "calculated",
            ):
                continue
            submitted = getattr(o, "submitted_at", None)
            if not isinstance(submitted, datetime) or submitted.date() >= today:
                continue
            record = {
                "order_id": str(getattr(o, "id", "")),
                "client_order_id": client_id,
                "symbol": str(getattr(o, "symbol", "") or ""),
                "submitted_at": submitted.isoformat(),
                "result": "WOULD_CANCEL" if dry_run else "CANCELLED",
            }
            if not dry_run:
                try:
                    self.alpaca_client.cancel_order_by_id(str(getattr(o, "id", "")))
                except Exception as exc:
                    record["result"] = f"CANCEL_FAILED: {exc}"
            print(
                f"[Expiry Sweep] {record['result']}: {record['symbol']} "
                f"staged {record['submitted_at'][:10]} ({client_id})",
                flush=True,
            )
            results.append(record)
        return results

    @staticmethod
    def _format_fate_line(fate: Dict[str, Any]) -> str:
        """One compact line stating a non-sized ticker's actual fate."""
        ticker = str(fate.get("ticker") or "?").upper()
        outcome = str(fate.get("outcome") or "").upper().replace("_", " ")
        reason = str(fate.get("reason") or "").strip()
        line = f"  - {ticker}: {outcome}"
        if reason:
            line += f" — {reason}"
        score = fate.get("consensus_score")
        direction = str(fate.get("consensus_direction") or "").strip()
        if isinstance(score, (int, float)) and direction:
            detail = f"{score*100:.0f}% {direction}"
            snr = fate.get("path_snr")
            net = fate.get("net_expected_return_pct")
            if isinstance(snr, (int, float)):
                detail += f", SNR {snr:.2f}"
            if isinstance(net, (int, float)):
                detail += f", NetE {net:+.2f}%"
            line += f" ({detail})"
        return line

    def generate_morning_brief(
        self,
        macro: MacroBrief,
        trades: List[SizedTradeOrder],
        output_file: Optional[Path] = None,
        output_path: Optional[Path] = None,
        notes: Optional[List[str]] = None,
        fates: Optional[List[Dict[str, Any]]] = None,
    ) -> str:
        """Format the authoritative 07:30 Morning Brief.

        ``fates`` carries the per-ticker outcome recorded at each
        pipeline stage (FORECAST_FAILED / FILTERED / VETOED /
        DISCARDED / SIZED, with the gate's own reason). Non-sized
        fates are listed verbatim so a zero-trade morning states
        what actually stopped each ticker — the brief previously
        blamed the consensus filter for every empty day, including
        run #25 where consensus passed and a macro veto fired.
        """
        now_utc = datetime.now(timezone.utc)
        lines = []
        lines.append("=" * 70)
        lines.append("☀️ 07:30 QUANTITATIVE DESK MORNING BRIEF")
        lines.append(f"Timestamp: {now_utc.strftime('%Y-%m-%d %H:%M:%S UTC')} | Regime: {macro.market_regime}")
        lines.append("=" * 70)
        lines.append("\n🌍 THE WORLD IN 5 LINES:")
        for h in (macro.headline_summary or macro.headlines)[:5]:
            lines.append(f"  {h}")

        lines.append("\n🎯 TOP VETTED TRADE SETUPS (KRONOS CONSENSUS + 1% RISK SIZING):")
        if not trades:
            if fates:
                lines.append("  [No trades sized today — per-ticker fates below.]")
            else:
                lines.append("  [No trades sized today.]")
        else:
            for idx, t in enumerate(trades[:3], 1):
                lines.append(f"\n[{idx}] {t.ticker} - {t.action} (Risk: ${t.dollar_risk:,.2f} | R:R 1:{t.reward_to_risk})")
                lines.append(f"    • Entry Price:   {t.entry_price:.5f} (Size: {t.quantity} units)")
                lines.append(f"    • Stop Loss:     {t.stop_loss:.5f}")
                lines.append(f"    • Take Profit 1: {t.take_profit_1:.5f}")
                lines.append(f"    • Take Profit 2: {t.take_profit_2:.5f}")
                lines.append(f"    • Take Profit 3: {t.take_profit_3:.5f}")
                if getattr(t, "leverage_capped", False) and getattr(t, "intended_dollar_risk", 0):
                    pct = t.dollar_risk / t.intended_dollar_risk * 100 if t.intended_dollar_risk else 0.0
                    lines.append(
                        f"    ⚠️ LEVERAGE-CAPPED: sized ${t.dollar_risk:,.2f} "
                        f"({pct:.0f}% of the intended ${t.intended_dollar_risk:,.2f}) — "
                        "notional leverage cap bound, not the 1% risk target."
                    )
                lines.append(f"    ⚠️ WHY THIS COULD FAIL: {t.why_this_could_fail}")

        non_sized_fates = [
            f for f in (fates or [])
            if str(f.get("outcome") or "").upper() != "SIZED"
        ]
        if non_sized_fates:
            lines.append("\n📋 TICKER FATES (NOT SIZED):")
            for fate in non_sized_fates:
                lines.append(self._format_fate_line(fate))

        if notes:
            lines.append("\n🧹 DESK OPS:")
            for n in notes:
                lines.append(f"  - {n}")

        lines.append("\n" + "=" * 70)
        lines.append("Orders staged for execution at 09:25. Paper monitoring engaged.")
        lines.append("=" * 70)

        brief_text = "\n".join(lines)

        target = output_file or output_path
        brief_file = (
            Path(target)
            if target is not None
            else self._resolve_data_dir() / f"morning_brief_{now_utc.strftime('%Y%m%d')}.txt"
        )
        brief_file.parent.mkdir(parents=True, exist_ok=True)
        with open(brief_file, "w", encoding="utf-8") as f:
            f.write(brief_text)

        return brief_text


def stage_alpaca_bracket_order(
    order: SizedTradeOrder,
    dry_run: bool = False,
    current_price: Optional[float] = None,
    proxy_price: Optional[float] = None,
    now_utc: Optional[datetime] = None,
    risk_config: Optional[RiskConfig] = None,
    alpaca_config: Optional[AlpacaConfig] = None,
    use_alpaca_client: bool = True,
) -> Dict[str, Any]:
    """Module-level convenience wrapper for staging a single Alpaca bracket order."""
    manager = RiskAndOrderManager(
        risk_config=risk_config,
        alpaca_config=alpaca_config,
        use_alpaca_client=(use_alpaca_client and not dry_run),
    )
    return manager.stage_alpaca_bracket_order(
        order=order,
        dry_run=dry_run,
        current_price=current_price,
        proxy_price=proxy_price,
        now_utc=now_utc,
    )

