"""
cTrader execution desk: stages the desk's sized blueprints on the
cTrader demo account via the FIX API, mirroring the Alpaca staging
in risk_and_order.py.

Semantics deliberately match the Alpaca path:
- One limit entry per blueprint with the stop-loss and TP1 attached
  (FIX tags 1002 / 1000). On cTrader the SL/TP become attributes of
  the position when the entry fills — the same bracket economics.
- One entry per symbol + side per run (duplicates are recorded as
  SKIPPED_DUPLICATE, never silently dropped), plus a cross-run
  guard: if a desk-tagged entry for the same symbol/side is already
  working on the account, the new one is skipped too.
- Deterministic ClOrdID (``matd-...``), also sent as the order's
  Designation (tag 494) so the expiry sweep can recognise desk
  orders — and only desk orders — later.
- Signal-age, stop-breach and entry-drift guards use the same
  RiskConfig limits as Alpaca staging, evaluated against live FIX
  quotes.
- The expiry sweep cancels only desk-tagged, never-filled entries
  from previous UTC days. Manual orders are untouchable.

Quantities: SizedTradeOrder.quantity is already in spot units
(dollar risk / |entry - stop|). cTrader order quantities are whole
units with broker minimums/steps, so quantities are floored to the
instrument step (1000 units for FX pairs, 1 unit for XAUUSD);
orders that fall below one step are rejected, not rounded up —
risk is never increased by rounding.

FIX credentials come from the same CTRADER_FIX_* env as the F4
dashboard view (see web/ctrader_service.py). When they are not
configured the desk is simply off: stage_orders returns [].
"""

from __future__ import annotations

import json
import math
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional

from config.settings import get_config
from modules.execution.risk_and_order import SizedTradeOrder
from web.ctrader_service import _FixError, _config, _configured, _open_session, first

_SPOT_SYMBOLS = {"XAUUSD", "EURUSD", "BTCUSD", "USTEC", "US30"}


def _qty_step(symbol: str) -> float:
    # Quantity steps on cTrader: FX pairs in 1000-unit steps
    # (0.01 lot); XAUUSD in 1-unit (1 oz) steps; BTCUSD in
    # 0.01 BTC steps; the index CFDs in 0.1-unit steps.
    if symbol == "BTCUSD":
        return 0.01
    if symbol in ("USTEC", "US30"):
        return 0.1
    return 1000.0 if len(symbol) == 6 and symbol.isalpha() and symbol != "XAUUSD" else 1.0


def _fmt_price(value: float, digits: int) -> str:
    return f"{value:.{digits}f}"


def _parse_fix_dt(value: Optional[str]) -> Optional[datetime]:
    if not value:
        return None
    try:
        return datetime.strptime(value.split(".")[0], "%Y%m%d-%H:%M:%S").replace(tzinfo=timezone.utc)
    except ValueError:
        return None


class CTraderExecutionDesk:
    """Stages bracket entries on the cTrader demo via FIX."""

    def __init__(self, session_factory: Optional[Callable[[str], Any]] = None):
        self._cfg = _config()
        self._session_factory = session_factory

    def configured(self) -> bool:
        return _configured(self._cfg)

    def _open(self, sub_id: str):
        if self._session_factory is not None:
            return self._session_factory(sub_id)
        return _open_session(self._cfg, sub_id)

    # -- pending-order helpers -----------------------------------------

    @staticmethod
    def _pending_orders(raw_reports: List[Any]) -> List[Dict[str, Any]]:
        out: List[Dict[str, Any]] = []
        for msg in raw_reports:
            if first(msg, "39") not in ("0", "1"):
                continue
            out.append(
                {
                    "order_id": first(msg, "37") or "",
                    "cl_ord_id": first(msg, "11"),
                    "designation": first(msg, "494"),
                    "symbol_id": int(first(msg, "55") or 0),
                    "side": "BUY" if first(msg, "54") == "1" else "SELL",
                    "cum_qty": float(first(msg, "14") or 0),
                    "transact_time": first(msg, "60"),
                }
            )
        return out

    @staticmethod
    def _is_desk_order(p: Dict[str, Any]) -> bool:
        return str(p.get("designation") or p.get("cl_ord_id") or "").startswith("matd-")

    # -- expiry sweep ----------------------------------------------------

    def cancel_stale_entries(
        self,
        now_utc: Optional[datetime] = None,
        dry_run: bool = False,
        session: Any = None,
    ) -> List[Dict[str, Any]]:
        """Cancel the desk's own unfilled cTrader entries from
        previous UTC days. Mirrors the Alpaca sweep's eligibility:
        desk-tagged (matd-), filled_qty exactly 0, still working,
        submitted on a previous UTC day. Manual orders and filled
        positions are untouchable by construction."""
        if not self.configured():
            return []
        now = now_utc or datetime.now(timezone.utc)
        today = now.date()
        own_session = session is None
        trade = session
        try:
            if trade is None:
                trade = self._open("TRADE")
            pending = self._pending_orders(trade.orders())
            results: List[Dict[str, Any]] = []
            for p in pending:
                if not self._is_desk_order(p):
                    continue
                if p["cum_qty"] != 0:
                    continue
                submitted = _parse_fix_dt(p["transact_time"])
                if submitted is None or submitted.date() >= today:
                    continue
                record = {
                    "order_id": p["order_id"],
                    "client_order_id": p["cl_ord_id"] or p["designation"] or "",
                    "symbol": str(p["symbol_id"]),
                    "submitted_at": submitted.isoformat(),
                    "result": "WOULD_CANCEL" if dry_run else "CANCELLED",
                }
                if not dry_run:
                    cancel_id = f"matd-cancel-{p['order_id']}-{today.strftime('%Y%m%d')}"
                    try:
                        report = trade.cancel_order(p["cl_ord_id"] or "", p["order_id"], cancel_id)
                    except _FixError:
                        report = None
                    if report is None:
                        record["result"] = "CANCEL_UNCONFIRMED"
                    elif first(report, "35") == "9":
                        record["result"] = f"CANCEL_FAILED: {first(report, '58') or 'rejected'}"
                    elif first(report, "150") != "4":
                        record["result"] = "CANCEL_UNCONFIRMED"
                print(
                    f"[cTrader Expiry Sweep] {record['result']}: order {record['order_id']} "
                    f"staged {record['submitted_at'][:10]} ({record['client_order_id']})",
                    flush=True,
                )
                results.append(record)
            return results
        except _FixError:
            return []
        finally:
            if own_session and trade is not None:
                try:
                    trade.close()
                except Exception:
                    pass

    # -- staging ---------------------------------------------------------

    def stage_orders(
        self,
        orders: List[SizedTradeOrder],
        dry_run: bool = False,
        now_utc: Optional[datetime] = None,
        output_path: Optional[Path] = None,
    ) -> List[Dict[str, Any]]:
        if not self.configured():
            return []
        cfg = get_config()
        risk_cfg = cfg.risk
        now = now_utc or datetime.now(timezone.utc)
        id_day = now.strftime("%Y%m%d")

        results: List[Dict[str, Any]] = []

        if dry_run:
            for order in orders:
                results.append(self._record(order, "SIMULATED", reason="dry run"))
            self._write(results, output_path)
            self._print_records(results)
            return results

        quote = None
        trade = None
        try:
            quote = self._open("QUOTE")
            symbols = quote.security_list()
            name_to_id = {name.upper(): sid for sid, (name, _d) in symbols.items() if name}
            digits_by_id = {sid: d for sid, (_n, d) in symbols.items()}

            staged_ids = [name_to_id[o.ticker.upper().strip()] for o in orders if o.ticker.upper().strip() in name_to_id]
            raw_quotes = quote.quotes(sorted(set(staged_ids))) if staged_ids else {}

            trade = self._open("TRADE")
            pending = self._pending_orders(trade.orders())
            pending_desk = [p for p in pending if self._is_desk_order(p)]

            seen: set = set()
            for order in orders:
                record = self._stage_one(
                    order,
                    trade=trade,
                    name_to_id=name_to_id,
                    digits_by_id=digits_by_id,
                    raw_quotes=raw_quotes,
                    pending_desk=pending_desk,
                    seen=seen,
                    risk_cfg=risk_cfg,
                    now=now,
                    id_day=id_day,
                )
                results.append(record)
                if record["status"] == "SUBMITTED":
                    pending_desk.append(
                        {
                            "order_id": record.get("broker_order_id") or "",
                            "cl_ord_id": record["cl_ord_id"],
                            "designation": record["cl_ord_id"],
                            "symbol_id": record.get("symbol_id") or 0,
                            "side": str(order.action).upper(),
                            "cum_qty": 0.0,
                            "transact_time": None,
                        }
                    )
        except _FixError as exc:
            print(f"[cTrader Staging] session failed ({exc.reason}); no cTrader orders staged.", flush=True)
            for order in orders:
                if not any(r["ticker"] == order.ticker for r in results):
                    results.append(self._record(order, "REJECTED", reason=f"FIX session: {exc.reason}"))
        finally:
            for s in (trade, quote):
                if s is not None:
                    try:
                        s.close()
                    except Exception:
                        pass

        self._write(results, output_path)
        self._print_records(results)
        print(f"[cTrader Staging] {len(results)} order records written.", flush=True)
        return results

    @staticmethod
    def _print_records(results: List[Dict[str, Any]]) -> None:
        # One line per order in the run log. Before this, a record's
        # status and reason existed only in staged_ctrader_orders.json
        # inside the CI workspace, so a run that submitted 0 orders
        # (2026-12-02, run #10) left no trace of why each one failed.
        for r in results:
            line = f"[cTrader Staging] {r.get('ticker')} {r.get('side')}: {r.get('status')}"
            if r.get("reason"):
                line += f" — {r['reason']}"
            print(line, flush=True)

    def _record(self, order: SizedTradeOrder, status: str, **kw: Any) -> Dict[str, Any]:
        rec: Dict[str, Any] = {
            "ticker": order.ticker,
            "side": str(order.action).upper(),
            "qty": order.quantity,
            "entry_price": order.entry_price,
            "stop_loss": order.stop_loss,
            "take_profit": order.take_profit_1,
            "status": status,
            "cl_ord_id": kw.get("cl_ord_id"),
            "broker_order_id": kw.get("broker_order_id"),
            "symbol_id": kw.get("symbol_id"),
            "reason": kw.get("reason"),
            "payload": kw.get("payload"),
        }
        return rec

    def _stage_one(
        self,
        order: SizedTradeOrder,
        *,
        trade: Any,
        name_to_id: Dict[str, int],
        digits_by_id: Dict[int, int],
        raw_quotes: Dict[int, Any],
        pending_desk: List[Dict[str, Any]],
        seen: set,
        risk_cfg: Any,
        now: datetime,
        id_day: str,
    ) -> Dict[str, Any]:
        symbol = str(order.ticker or "").upper().strip()
        action = str(order.action or "").upper().strip()

        if action not in ("BUY", "SELL"):
            return self._record(order, "REJECTED", reason=f"invalid action '{order.action}'")
        if symbol not in _SPOT_SYMBOLS or symbol not in name_to_id:
            return self._record(order, "UNSUPPORTED", reason=f"symbol '{symbol}' not available on the cTrader account")
        symbol_id = name_to_id[symbol]
        digits = digits_by_id.get(symbol_id, 5)

        # Signal age guard (same limit as Alpaca staging).
        staged_dt = None
        try:
            staged_dt = datetime.fromisoformat(str(order.staged_at).replace("Z", "+00:00"))
            if staged_dt.tzinfo is None:
                staged_dt = staged_dt.replace(tzinfo=timezone.utc)
        except (TypeError, ValueError):
            staged_dt = None
        if staged_dt is not None:
            age_hours = (now - staged_dt).total_seconds() / 3600.0
            if age_hours > float(risk_cfg.max_signal_age_hours):
                return self._record(order, "SKIPPED_STALE", reason=f"signal age {age_hours:.2f}h exceeds max {float(risk_cfg.max_signal_age_hours):.2f}h")

        # Dedupe: one entry per symbol + side per run...
        dedupe_key = (symbol, action)
        if dedupe_key in seen:
            return self._record(order, "SKIPPED_DUPLICATE", reason="one entry per symbol/side per run")
        seen.add(dedupe_key)
        # ...and one already-working desk entry per symbol + side.
        for p in pending_desk:
            if p["symbol_id"] == symbol_id and p["side"] == action:
                return self._record(order, "SKIPPED_DUPLICATE", reason="a desk entry for this symbol/side is already working on cTrader")

        # Live-quote guards: stop breach + entry drift.
        bid, ask = raw_quotes.get(symbol_id, (None, None))
        cp = None
        if bid is not None and ask is not None:
            cp = (bid + ask) / 2.0
        elif bid is not None or ask is not None:
            cp = bid if bid is not None else ask
        entry = float(order.entry_price)
        sl = float(order.stop_loss)
        tp = float(order.take_profit_1)
        if cp is not None:
            if (action == "BUY" and cp <= sl) or (action == "SELL" and cp >= sl):
                return self._record(order, "SKIPPED_STALE", reason=f"stop loss {sl} already breached at market {cp}")
            drift = abs(cp - entry) / max(entry, 1e-9)
            if drift > float(risk_cfg.max_entry_drift_pct):
                return self._record(order, "SKIPPED_STALE", reason=f"entry drift {drift*100:.2f}% exceeds limit {float(risk_cfg.max_entry_drift_pct)*100:.2f}%")

        # Quantize quantity down to the instrument step — never up.
        step = _qty_step(symbol)
        qty = round(math.floor(float(order.quantity) / step) * step, 8)
        if qty < step:
            return self._record(order, "REJECTED", reason=f"quantity {order.quantity} below cTrader minimum step {step:g} for {symbol}")

        entry_r = round(entry, digits)
        sl_r = round(sl, digits)
        tp_r = round(tp, digits)
        if not ((action == "BUY" and sl_r < entry_r < tp_r) or (action == "SELL" and tp_r < entry_r < sl_r)):
            return self._record(order, "REJECTED", reason="rounded bracket levels are not ordered (sl < entry < tp for BUY)")

        # Integer quantities print bare (136); fractional ones
        # (BTCUSD, index CFDs) print trimmed (0.34, 12.3).
        qty_str = str(int(qty)) if float(qty).is_integer() else f"{qty:.8f}".rstrip("0").rstrip(".")
        cl_ord_id = (
            f"matd-{symbol}-{action}-{qty_str}-{_fmt_price(entry_r, digits)}-"
            f"{_fmt_price(sl_r, digits)}-{_fmt_price(tp_r, digits)}-{id_day}"
        )[:64]
        fields = [
            (11, cl_ord_id),
            (55, str(symbol_id)),
            (54, "1" if action == "BUY" else "2"),
            (60, now.strftime("%Y%m%d-%H:%M:%S")),
            (40, "2"),  # Limit entry, like the Alpaca bracket parent
            (38, qty_str),
            (44, _fmt_price(entry_r, digits)),
            (59, "1"),  # GTC
            (1000, _fmt_price(tp_r, digits)),
            (1002, _fmt_price(sl_r, digits)),
            (494, cl_ord_id),
        ]
        payload = {str(tag): value for tag, value in fields}

        try:
            report = trade.new_order_single(fields, cl_ord_id)
        except _FixError as exc:
            return self._record(order, "REJECTED", reason=f"FIX session: {exc.reason}", cl_ord_id=cl_ord_id, symbol_id=symbol_id, payload=payload)
        if report is None:
            return self._record(order, "UNCONFIRMED", reason="no execution report within timeout — check F4", cl_ord_id=cl_ord_id, symbol_id=symbol_id, payload=payload)
        if first(report, "35") == "j":
            return self._record(order, "REJECTED", reason=first(report, "58") or "business reject", cl_ord_id=cl_ord_id, symbol_id=symbol_id, payload=payload)
        status = first(report, "39")
        if status in ("0", "1"):
            return self._record(order, "SUBMITTED", cl_ord_id=cl_ord_id, broker_order_id=first(report, "37"), symbol_id=symbol_id, payload=payload)
        if status == "8":
            return self._record(order, "REJECTED", reason=first(report, "58") or "order rejected", cl_ord_id=cl_ord_id, symbol_id=symbol_id, payload=payload)
        return self._record(order, "UNCONFIRMED", reason=f"unexpected order status {status}", cl_ord_id=cl_ord_id, symbol_id=symbol_id, payload=payload)

    @staticmethod
    def _write(results: List[Dict[str, Any]], output_path: Optional[Path]) -> None:
        dest = Path(output_path) if output_path is not None else get_config().data_dir / "staged_ctrader_orders.json"
        dest.parent.mkdir(parents=True, exist_ok=True)
        with open(dest, "w", encoding="utf-8") as f:
            json.dump(results, f, indent=2)
