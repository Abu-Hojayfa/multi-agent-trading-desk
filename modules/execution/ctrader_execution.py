"""
cTrader execution desk: stages the desk's sized blueprints on the
cTrader demo account via the Spotware Open API, mirroring the
Alpaca staging in risk_and_order.py.

Semantics deliberately match the Alpaca path:
- One GTC limit entry per blueprint with the stop-loss and TP1
  attached (ProtoOANewOrderReq stopLoss / takeProfit). On cTrader
  the SL/TP become attributes of the position when the entry
  fills — the same bracket economics.
- One entry per symbol + side per run (duplicates are recorded as
  SKIPPED_DUPLICATE, never silently dropped), plus cross-run
  guards: if ANY entry (either side, desk or manual) is already
  working in the symbol, or ANY position (either side, desk or
  manual) is already open in it, the new entry is skipped rather
  than stacking exposure on top of it (Dec 10 stacking cascade).
- Deterministic clientOrderId (``matd-...``) so the expiry sweep
  can recognise desk orders — and only desk orders — later.
- Signal-age, stop-breach and entry-drift guards use the same
  RiskConfig limits as Alpaca staging, evaluated against live
  spot quotes.
- The expiry sweep cancels only desk-tagged, never-filled
  entries from previous UTC days. Manual orders are untouchable.

Quantities: SizedTradeOrder.quantity is already in spot units
(dollar risk / |entry - stop|). cTrader volumes must respect the
symbol's minimum/step from the broker, so quantities are floored
to the step; orders below the minimum are rejected, not rounded
up — risk is never increased by rounding.

Auth is the Open API OAuth flow shared with the F4 dashboard
(web/ctrader_service.py): app credentials from env, refresh token
persisted in MongoDB by the one-time Connect approval. When not
configured/authorized the desk is simply off: stage_orders
returns [].
"""

from __future__ import annotations

import json
import math
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple

from config.settings import get_config
from modules.execution.risk_and_order import SizedTradeOrder
from web.ctrader_service import (
    _CTraderError,
    configuration_diagnosis,
    execution_configured,
    open_trading_session,
)

_SPOT_SYMBOLS = {"XAUUSD", "EURUSD", "BTCUSD", "USTEC", "US30"}


def _qty_step(symbol: str) -> float:
    # Fallback steps when the broker's symbol spec is unavailable:
    # FX pairs trade in 1000-unit steps (0.01 lot) on cTrader;
    # XAUUSD in 1-unit (1 oz) steps; BTCUSD in 0.01 BTC steps;
    # the index CFDs in 0.1-unit steps.
    if symbol == "BTCUSD":
        return 0.01
    if symbol in ("USTEC", "US30"):
        return 0.1
    return 1000.0 if len(symbol) == 6 and symbol.isalpha() and symbol != "XAUUSD" else 1.0


def _fmt_price(value: float, digits: int) -> str:
    return f"{value:.{digits}f}"


# A rescaled quote that sits a power of ten away from the
# blueprint entry is a SCALE error, not market drift (run #18:
# BTCUSD read ~1000x high, "entry drift 99615.09%"). Real prices
# cannot move 10x+ intraday for these symbols, so a cp/entry
# ratio outside this band is never genuine drift.
_QUOTE_SCALE_BAND = (0.1, 10.0)
# After a power-of-ten correction the quote must land inside this
# band around the entry to be trusted: adjacent powers of ten are
# 10x apart, so at most one correction can land in the band, and a
# non-power-of-ten error (e.g. 500x) lands in none.
_QUOTE_CORRECT_BAND = (0.8, 1.25)


def _sanitize_quote(cp: Optional[float], entry: float, *, symbol: str, digits: Optional[int]) -> Tuple[Optional[float], Optional[str]]:
    """Guard the live quote against a power-of-ten scale error.

    Returns (cp_to_use, note). A quote inside the sane band is
    returned unchanged with no note. A quote a power of ten away
    from the entry is auto-corrected to the unique scale that lands
    near the entry (note describes the correction). A quote no
    power of ten brings near the entry is treated as unavailable
    (None — the order then stages on its blueprint levels, exactly
    as with no quote at all) and the note says why. Either way a
    ~1000x-off quote can never again reach the drift guard and be
    recorded as a fake SKIPPED_STALE."""
    if cp is None or entry is None or entry <= 0:
        return cp, None
    ratio = cp / entry
    if _QUOTE_SCALE_BAND[0] < ratio < _QUOTE_SCALE_BAND[1]:
        return cp, None
    digits_txt = str(digits) if digits else "unknown"
    best: Optional[Tuple[int, float]] = None
    for k in sorted(range(-6, 7), key=lambda kk: (abs(kk), kk)):
        if k == 0:
            continue
        corrected = cp / (10.0 ** k)
        r = corrected / entry
        if _QUOTE_CORRECT_BAND[0] <= r <= _QUOTE_CORRECT_BAND[1]:
            if best is None or abs(math.log10(r)) < abs(math.log10(best[1] / entry)):
                best = (k, corrected)
    if best is not None:
        k, corrected = best
        note = (
            f"quote scale corrected by 10**{-k}: rescaled quote {cp:,.2f} "
            f"({ratio:,.2f}x the entry {entry:,.2f}) -> {corrected:,.2f} "
            f"(digits={digits_txt}) — scale error, not drift"
        )
        return corrected, note
    note = (
        f"quote scale unreliable: rescaled quote {cp:,.2f} is {ratio:,.1f}x "
        f"the entry {entry:,.2f} (digits={digits_txt}); no power-of-ten "
        f"correction lands near the entry — staging on blueprint levels"
    )
    return None, note


class CTraderExecutionDesk:
    """Stages bracket entries on the cTrader demo via the Open API."""

    def __init__(self, session_factory: Optional[Callable[[], Any]] = None):
        # session_factory() returns a TradingSession-compatible
        # object (web.ctrader_service.TradingSession in production).
        self._session_factory = session_factory

    def configured(self) -> bool:
        if self._session_factory is not None:
            return True
        return execution_configured()

    def configuration_status(self) -> Tuple[bool, str]:
        """(configured, reason) — the reason names WHICH check
        failed (app credentials vs token) so callers can print it
        instead of skipping the desk silently."""
        if self._session_factory is not None:
            return True, "injected session factory (embedded/test session)"
        return configuration_diagnosis()

    def _open(self):
        if self._session_factory is not None:
            return self._session_factory()
        session = open_trading_session()
        if session is None:
            raise _CTraderError("auth_failed")
        return session

    # -- pending-order helpers -----------------------------------------

    @staticmethod
    def _is_desk_order(p: Dict[str, Any]) -> bool:
        return str(p.get("client_order_id") or "").startswith("matd-")

    # -- expiry sweep ----------------------------------------------------

    def cancel_stale_entries(
        self,
        now_utc: Optional[datetime] = None,
        dry_run: bool = False,
        session: Any = None,
    ) -> List[Dict[str, Any]]:
        """Cancel the desk's own unfilled cTrader entries from
        previous UTC days. Mirrors the Alpaca sweep's eligibility:
        desk-tagged (matd-), filled volume exactly 0, still
        working, submitted on a previous UTC day. Manual orders
        and filled positions are untouchable by construction."""
        if not self.configured():
            return []
        now = now_utc or datetime.now(timezone.utc)
        today = now.date()
        own_session = session is None
        trade = session
        try:
            if trade is None:
                trade = self._open()
            pending = trade.pending_orders()
            results: List[Dict[str, Any]] = []
            for p in pending:
                if not self._is_desk_order(p):
                    continue
                if float(p.get("filled_units") or 0) != 0:
                    continue
                submitted = p.get("created_at")
                if submitted is None or submitted.date() >= today:
                    continue
                record = {
                    "order_id": p["order_id"],
                    "client_order_id": p.get("client_order_id") or "",
                    "symbol": str(p.get("symbol_id")),
                    "submitted_at": submitted.isoformat(),
                    "result": "WOULD_CANCEL" if dry_run else "CANCELLED",
                }
                if not dry_run:
                    try:
                        ok = trade.cancel_order(p["order_id"])
                    except _CTraderError:
                        ok = False
                    if not ok:
                        record["result"] = "CANCEL_UNCONFIRMED"
                print(
                    f"[cTrader Expiry Sweep] {record['result']}: order {record['order_id']} "
                    f"staged {record['submitted_at'][:10]} ({record['client_order_id']})",
                    flush=True,
                )
                results.append(record)
            return results
        except _CTraderError as exc:
            # Never fail silently: an unauthenticated/unreachable
            # sweep leaves stale entries working with no trace in
            # the run log unless the reason is printed here.
            print(
                f"[cTrader Expiry Sweep] session failed ({exc.reason}); no stale entries cancelled.",
                flush=True,
            )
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

        session = None
        try:
            session = self._open()
            symbols = session.symbols()
            name_to_info = {name.upper(): info for name, info in symbols.items()}
            name_to_id = {name: info["id"] for name, info in name_to_info.items()}

            staged_ids = [name_to_id[o.ticker.upper().strip()] for o in orders if o.ticker.upper().strip() in name_to_id]
            raw_quotes = session.spots(sorted(set(staged_ids))) if staged_ids else {}

            # All working entries, desk or manual: a manual pending
            # order is the same exposure one step earlier, so it
            # blocks staging exactly like a desk entry (the expiry
            # sweep below still cancels desk orders only).
            pending_entries = list(session.pending_orders())
            # Open positions are fetched in the same session/try as
            # the pending entries: if either fetch fails, the whole
            # staging block fails (session-failed path below) and
            # nothing is staged — never stage blind on a symbol the
            # account may already hold.
            open_positions = session.open_positions()

            # One self-diagnosing line per staged symbol: the
            # display digits from detail and the rescaled live
            # quote, so the next run's log shows the scale directly
            # instead of hiding it behind a drift percentage.
            _logged_symbols: set = set()
            for order in orders:
                _sym = str(order.ticker or "").upper().strip()
                if _sym in _logged_symbols or _sym not in name_to_info:
                    continue
                _logged_symbols.add(_sym)
                _info = name_to_info[_sym]
                _bid, _ask = raw_quotes.get(_info["id"], (None, None))
                print(
                    f"[cTrader Staging] {_sym}: digits={_info.get('digits')}, "
                    f"quote bid={_bid} ask={_ask}",
                    flush=True,
                )

            seen: set = set()
            for order in orders:
                record = self._stage_one(
                    order,
                    session=session,
                    name_to_info=name_to_info,
                    raw_quotes=raw_quotes,
                    pending_entries=pending_entries,
                    open_positions=open_positions,
                    seen=seen,
                    risk_cfg=risk_cfg,
                    now=now,
                    id_day=id_day,
                )
                results.append(record)
                if record["status"] == "SUBMITTED":
                    pending_entries.append(
                        {
                            "order_id": record.get("broker_order_id") or "",
                            "client_order_id": record["cl_ord_id"],
                            "symbol_id": record.get("symbol_id") or 0,
                            "side": str(order.action).upper(),
                            "filled_units": 0.0,
                            "created_at": now,
                        }
                    )
        except _CTraderError as exc:
            print(f"[cTrader Staging] session failed ({exc.reason}); no cTrader orders staged.", flush=True)
            for order in orders:
                if not any(r["ticker"] == order.ticker for r in results):
                    results.append(self._record(order, "REJECTED", reason=f"Open API session: {exc.reason}"))
        finally:
            if session is not None:
                try:
                    session.close()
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
            # Scale-trust diagnostics: the display digits from
            # detail (None when unknown), the live quote actually
            # evaluated (after any scale correction), and the
            # correction note, if one was applied.
            "digits": kw.get("digits"),
            "quote": kw.get("quote"),
            "scale_correction": kw.get("scale_correction"),
        }
        return rec

    def _stage_one(
        self,
        order: SizedTradeOrder,
        *,
        session: Any,
        name_to_info: Dict[str, Dict[str, Any]],
        raw_quotes: Dict[int, Any],
        pending_entries: List[Dict[str, Any]],
        open_positions: List[Dict[str, Any]],
        seen: set,
        risk_cfg: Any,
        now: datetime,
        id_day: str,
    ) -> Dict[str, Any]:
        symbol = str(order.ticker or "").upper().strip()
        action = str(order.action or "").upper().strip()

        if action not in ("BUY", "SELL"):
            return self._record(order, "REJECTED", reason=f"invalid action '{order.action}'")
        if symbol not in _SPOT_SYMBOLS or symbol not in name_to_info:
            return self._record(order, "UNSUPPORTED", reason=f"symbol '{symbol}' not available on the cTrader account")
        info = name_to_info[symbol]
        symbol_id = info["id"]
        # digits is DISPLAY precision (for rounding order prices
        # only) — never a quote scale. A missing/0 value means
        # unknown; the rounding fallback is 5, the finest display
        # precision among desk symbols, which can only add
        # precision, never rescale a price.
        raw_digits = info.get("digits")
        digits = int(raw_digits) if isinstance(raw_digits, (int, float)) and raw_digits > 0 else 5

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
        # ...and one already-working entry per symbol, either side,
        # desk or manual: opposite-side pendings can both fill into
        # a hedged stack, and a manual pending is the same exposure
        # one step earlier — the same total-exposure rule as the
        # open-position guard below.
        for p in pending_entries:
            if p["symbol_id"] == symbol_id:
                return self._record(
                    order,
                    "SKIPPED_DUPLICATE",
                    reason=(
                        f"a {str(p.get('side') or '').upper()} entry for {symbol} "
                        "is already working on cTrader — not stacking"
                    ),
                )
        # ...and never stack onto an open position in the symbol,
        # either side, desk or manual: a reverse signal must not
        # hedge-stack either, and total exposure per symbol is
        # what the 1%-per-trade mandate budgets. (Dec 10: second
        # BTCUSD/XAUUSD entries staged while the previous day's
        # positions were still open; everything stopped out.)
        for pos in open_positions:
            if pos.get("symbol_id") != symbol_id:
                continue
            side_label = "LONG" if str(pos.get("side") or "").upper() == "BUY" else "SHORT"
            units = float(pos.get("units") or 0)
            avg = pos.get("avg_price")
            avg_txt = f" @ {_fmt_price(float(avg), digits)}" if avg else ""
            return self._record(
                order,
                "SKIPPED_DUPLICATE",
                reason=(
                    f"cTrader position already open for {symbol} "
                    f"({side_label} {units:g}{avg_txt}) — not stacking"
                ),
            )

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
        # Scale-trust layer: a quote a power of ten away from the
        # entry is a scale error, not drift — correct it when the
        # entry lets the scale be derived, or drop the quote and
        # stage on blueprint levels. The drift guard below then
        # only ever sees a sane-scale quote.
        cp, scale_note = _sanitize_quote(cp, entry, symbol=symbol, digits=raw_digits if isinstance(raw_digits, (int, float)) and raw_digits > 0 else None)
        if scale_note is not None:
            print(f"[cTrader Staging] {symbol}: {scale_note}", flush=True)
        if cp is not None:
            if (action == "BUY" and cp <= sl) or (action == "SELL" and cp >= sl):
                return self._record(order, "SKIPPED_STALE", reason=f"stop loss {sl} already breached at market {cp}", digits=raw_digits, quote=cp, scale_correction=scale_note)
            drift = abs(cp - entry) / max(entry, 1e-9)
            if drift > float(risk_cfg.max_entry_drift_pct):
                return self._record(order, "SKIPPED_STALE", reason=f"entry drift {drift*100:.2f}% exceeds limit {float(risk_cfg.max_entry_drift_pct)*100:.2f}%", digits=raw_digits, quote=cp, scale_correction=scale_note)

        # Quantize quantity down to the broker's step — never up —
        # and respect the broker minimum.
        step = float(info.get("step_units") or 0) or _qty_step(symbol)
        min_units = float(info.get("min_units") or 0) or step
        qty = math.floor(float(order.quantity) / step) * step
        if qty < min_units:
            return self._record(order, "REJECTED", reason=f"quantity {order.quantity} below cTrader minimum {min_units:g} units for {symbol}", digits=raw_digits, quote=cp, scale_correction=scale_note)

        entry_r = round(entry, digits)
        sl_r = round(sl, digits)
        tp_r = round(tp, digits)
        if not ((action == "BUY" and sl_r < entry_r < tp_r) or (action == "SELL" and tp_r < entry_r < sl_r)):
            return self._record(order, "REJECTED", reason="rounded bracket levels are not ordered (sl < entry < tp for BUY)", digits=raw_digits, quote=cp, scale_correction=scale_note)

        qty_str = str(int(qty)) if float(qty).is_integer() else str(qty)
        cl_ord_id = (
            f"matd-{symbol}-{action}-{qty_str}-{_fmt_price(entry_r, digits)}-"
            f"{_fmt_price(sl_r, digits)}-{_fmt_price(tp_r, digits)}-{id_day}"
        )[:64]
        payload = {
            "symbol_id": symbol_id,
            "side": action,
            "volume_units": qty,
            "limit_price": entry_r,
            "stop_loss": sl_r,
            "take_profit": tp_r,
            "time_in_force": "GOOD_TILL_CANCEL",
            "client_order_id": cl_ord_id,
        }

        try:
            result = session.place_limit_order(
                symbol_id=symbol_id,
                side=action,
                volume_units=qty,
                limit_price=entry_r,
                stop_loss=sl_r,
                take_profit=tp_r,
                client_order_id=cl_ord_id,
            )
        except _CTraderError as exc:
            return self._record(order, "REJECTED", reason=f"Open API session: {exc.reason}", cl_ord_id=cl_ord_id, symbol_id=symbol_id, payload=payload, digits=raw_digits, quote=cp, scale_correction=scale_note)
        if result.get("status") == "accepted":
            return self._record(order, "SUBMITTED", cl_ord_id=cl_ord_id, broker_order_id=result.get("order_id"), symbol_id=symbol_id, payload=payload, digits=raw_digits, quote=cp, scale_correction=scale_note)
        if result.get("status") == "rejected":
            return self._record(order, "REJECTED", reason=result.get("error") or "order rejected", cl_ord_id=cl_ord_id, symbol_id=symbol_id, payload=payload, digits=raw_digits, quote=cp, scale_correction=scale_note)
        return self._record(order, "UNCONFIRMED", reason=result.get("error") or "no execution event — check F4", cl_ord_id=cl_ord_id, symbol_id=symbol_id, payload=payload, digits=raw_digits, quote=cp, scale_correction=scale_note)

    @staticmethod
    def _write(results: List[Dict[str, Any]], output_path: Optional[Path]) -> None:
        dest = Path(output_path) if output_path is not None else get_config().data_dir / "staged_ctrader_orders.json"
        dest.parent.mkdir(parents=True, exist_ok=True)
        with open(dest, "w", encoding="utf-8") as f:
            json.dump(results, f, indent=2)
