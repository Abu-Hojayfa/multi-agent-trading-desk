#!/usr/bin/env python3
"""Preflight diagnostic for the cTrader Open API integration.

Prints whether the desk is configured and WHY (which check fails),
where the refresh token comes from, and — when a token is
available — which account the desk would act on and how many
tradable symbols it sees. Read-only: it opens one session, lists
accounts/symbols, and closes. No orders are placed, and no secret
or token value is ever printed.

Usage: python scripts/check_ctrader.py
Exit code 0 when configured (session opened), 1 otherwise.
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from web import ctrader_service as svc  # noqa: E402


def main() -> int:
    ok, why = svc.configuration_diagnosis()
    print(f"configured: {ok}")
    print(f"diagnosis:  {why}")
    if not ok:
        return 1

    try:
        token = svc.get_access_token()
    except svc._CTraderError as exc:
        print(f"token:      FAILED ({exc.reason})")
        return 1
    if not token:
        print("token:      none available")
        return 1
    print("token:      obtained (value not shown)")

    try:
        accounts = svc.list_accounts(token)
    except svc._CTraderError as exc:
        print(f"accounts:   FAILED ({exc.reason})")
        return 1
    for a in accounts:
        kind = "LIVE" if a["is_live"] else "DEMO"
        print(f"account:    login {a['login']} · {kind} · ctid {a['ctid']}")

    try:
        session = svc.open_trading_session()
    except svc._CTraderError as exc:
        print(f"session:    FAILED ({exc.reason})")
        return 1
    if session is None:
        print("session:    none (no access token)")
        return 1
    try:
        table = session.symbols()
        tradable = sorted(n for n in table if n.upper() in svc.DESK_SPOT_SYMBOLS)
        with_digits = [n for n in tradable if "digits" in table[n]]
        print(f"session:    open (ctid {session.ctid})")
        print(f"symbols:    {len(table)} listed; tradable with detail: {with_digits}")
        missing = [n for n in tradable if n not in with_digits]
        if missing:
            # Missing detail only means order prices round to 5
            # decimals for these symbols; spot quotes do not depend
            # on detail (fixed 1/100000 wire units).
            print(f"WARNING:    no symbol detail for {missing} — order prices will round to 5 decimals for these")
        quotes = session.spots([table[n]["id"] for n in tradable]) if tradable else {}
        for n in tradable:
            bid, ask = quotes.get(table[n]["id"], (None, None))
            d = table[n].get("digits")
            if bid is None and ask is None:
                print(f"quote:      {n}: digits={d} — no spot quote")
            else:
                print(f"quote:      {n}: digits={d} bid={bid} ask={ask}")
    finally:
        session.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
