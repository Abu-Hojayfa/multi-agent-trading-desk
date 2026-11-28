"""
Resumable Multi-Year Dukascopy V1 (BID + ASK) Historical Data Fetcher CLI.

Fetches UTC-aware dual-side OHLCV bars in monthly resumable checkpoints under
`data/historical/_chunks/{SYMBOL}/{timeframe}/{YYYY-MM}.{ext}`, validates
full-span integrity (zero NaNs, monotonic UTC, OHLC bounds, non-crossed quotes),
and writes final datasets `{SYMBOL}_{timeframe}.{ext}` + `{SYMBOL}_{timeframe}.meta.json`.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(line_buffering=True)

from config.settings import get_config
from modules.backtester.data_loader import (
    ensure_utc_datetime,
    fetch_dukascopy_v1_chunked,
    has_parquet_engine,
    read_cached_dataframe,
    resolve_dukascopy_instrument,
    validate_ohlcv_dataframe,
    write_cached_dataframe_atomic,
)


def parse_utc_date(date_str: str) -> datetime:
    """Parse YYYY-MM-DD or ISO datetime into a timezone-aware UTC datetime."""
    ts = pd.Timestamp(date_str)
    if pd.isna(ts):
        raise ValueError(f"Invalid date string: {date_str!r}")
    if ts.tzinfo is None:
        ts = ts.tz_localize("UTC")
    else:
        ts = ts.tz_convert("UTC")
    return ensure_utc_datetime(ts, strict_tz=True)


def iter_monthly_windows(start_dt: datetime, end_dt: datetime) -> List[Tuple[str, datetime, datetime]]:
    """Split [start_dt, end_dt) into calendar-month windows (label YYYY-MM, c_start, c_end)."""
    windows: List[Tuple[str, datetime, datetime]] = []
    cur = start_dt
    while cur < end_dt:
        if cur.month == 12:
            next_month = datetime(cur.year + 1, 1, 1, 0, 0, 0, tzinfo=timezone.utc)
        else:
            next_month = datetime(cur.year, cur.month + 1, 1, 0, 0, 0, tzinfo=timezone.utc)
        c_end = min(next_month, end_dt)
        label = cur.strftime("%Y-%m")
        windows.append((label, cur, c_end))
        cur = c_end
    return windows


def compute_integrity_metrics(df: pd.DataFrame, file_path: Path) -> Dict[str, Any]:
    """Compute integrity & spread diagnostics for a validated dataset."""
    nan_count = int(df.isna().sum().sum())
    dup_count = int(df.index.duplicated().sum())

    oc_max = df[["open", "close"]].max(axis=1)
    oc_min = df[["open", "close"]].min(axis=1)
    ohlc_errors = int(
        ((df["high"] + 1e-12 < oc_max) | (df["low"] - 1e-12 > oc_min) | (df["high"] + 1e-12 < df["low"])).sum()
    )

    if "spread" in df.columns:
        neg_spread_count = int((df["spread"] < -1e-12).sum())
        median_spread = float(df["spread"].median())
        mean_spread = float(df["spread"].mean())
    else:
        neg_spread_count = 0
        median_spread = 0.0
        mean_spread = 0.0

    diffs = df.index.to_series().diff().dropna()
    max_gap = str(diffs.max()) if not diffs.empty else "0 days 00:00:00"
    file_size_mb = round(file_path.stat().st_size / (1024.0 * 1024.0), 4) if file_path.exists() else 0.0

    return {
        "rows": int(len(df)),
        "first_bar_utc": df.index.min().isoformat(),
        "last_bar_utc": df.index.max().isoformat(),
        "nan_count": nan_count,
        "dup_count": dup_count,
        "ohlc_errors": ohlc_errors,
        "neg_spread_count": neg_spread_count,
        "median_spread": round(median_spread, 6),
        "mean_spread": round(mean_spread, 6),
        "max_gap": max_gap,
        "file_size_mb": file_size_mb,
    }


def fetch_symbol_dataset(
    symbol: str,
    start_dt: datetime,
    end_dt: datetime,
    timeframe: str,
    out_dir: Path,
    fmt: str = "csv.gz",
    force: bool = False,
    sleep_sec: float = 0.2,
) -> Dict[str, Any]:
    """Fetch, cache monthly chunks, merge, validate, and persist one symbol."""
    safe_sym = symbol.upper().replace("/", "_").replace("-", "_")
    dukas_code = resolve_dukascopy_instrument(symbol)
    tf_key = timeframe.lower().strip()

    final_path = out_dir / f"{safe_sym}_{tf_key}.{fmt}"
    meta_path = out_dir / f"{safe_sym}_{tf_key}.meta.json"
    chunk_dir = out_dir / "_chunks" / safe_sym / tf_key
    chunk_dir.mkdir(parents=True, exist_ok=True)

    windows = iter_monthly_windows(start_dt, end_dt)
    chunk_dfs: List[pd.DataFrame] = []

    print(
        f"\n[Fetch] {symbol} ({dukas_code}) | {tf_key} | "
        f"{start_dt.date()} -> {end_dt.date()} | {len(windows)} monthly chunks",
        flush=True,
    )

    for idx, (label, c_start, c_end) in enumerate(windows, 1):
        chunk_path = chunk_dir / f"{label}.{fmt}"
        if chunk_path.exists() and not force:
            try:
                cdf = read_cached_dataframe(chunk_path)
                cdf = validate_ohlcv_dataframe(cdf, require_dual_side=True)
                chunk_dfs.append(cdf)
                print(f"  [{idx:02d}/{len(windows):02d}] {label}: cached ({len(cdf)} rows)", flush=True)
                continue
            except Exception as exc:
                print(f"  [{idx:02d}/{len(windows):02d}] {label}: cached chunk invalid ({exc}); re-fetching...", flush=True)

        cdf = fetch_dukascopy_v1_chunked(
            symbol=symbol,
            start_utc=c_start,
            end_utc=c_end,
            timeframe=tf_key,
            dual_side=True,
            chunk_days=31,
            sleep_sec=sleep_sec,
        )
        write_cached_dataframe_atomic(cdf, chunk_path)
        chunk_dfs.append(cdf)
        print(f"  [{idx:02d}/{len(windows):02d}] {label}: fetched ({len(cdf)} rows)", flush=True)

        if sleep_sec > 0 and idx < len(windows):
            time.sleep(sleep_sec)

    if not chunk_dfs:
        raise RuntimeError(f"No chunks collected for {symbol}")

    combined = pd.concat(chunk_dfs, axis=0).sort_index()
    combined = combined[~combined.index.duplicated(keep="last")]
    combined = combined.loc[(combined.index >= start_dt) & (combined.index <= end_dt)]
    validated = validate_ohlcv_dataframe(combined, require_dual_side=True)

    write_cached_dataframe_atomic(validated, final_path)
    metrics = compute_integrity_metrics(validated, final_path)
    meta = {
        "symbol": safe_sym,
        "dukascopy_instrument": dukas_code,
        "timeframe": tf_key,
        "requested_start_utc": start_dt.isoformat(),
        "requested_end_utc": end_dt.isoformat(),
        "format": fmt,
        "data_file": final_path.name,
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "status": "OK",
        **metrics,
    }
    meta_path.write_text(json.dumps(meta, indent=2), encoding="utf-8")
    return meta


def main(argv: List[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Fetch multi-year Dukascopy V1 BID+ASK historical OHLCV datasets."
    )
    parser.add_argument("--start", default="2021-11-01", help="Start UTC date YYYY-MM-DD (default: 2021-11-01)")
    parser.add_argument("--end", default="2026-11-26", help="End UTC date YYYY-MM-DD (default: 2026-11-26)")
    parser.add_argument(
        "--symbols",
        nargs="+",
        default=["XAUUSD", "EURUSD", "USDJPY", "USA500"],
        help="Symbols to fetch (default: XAUUSD EURUSD USDJPY USA500)",
    )
    parser.add_argument(
        "--timeframe",
        default="1h",
        choices=["1m", "5m", "15m", "30m", "1h", "4h", "1d"],
        help="Candle timeframe (default: 1h)",
    )
    parser.add_argument("--force", action="store_true", help="Ignore existing monthly/final caches and re-fetch")
    parser.add_argument("--sleep", type=float, default=0.2, help="Inter-chunk sleep in seconds (default: 0.2)")
    parser.add_argument(
        "--format",
        default="csv.gz",
        choices=["csv.gz", "csv", "parquet"],
        help="Output storage format (default: csv.gz)",
    )
    parser.add_argument(
        "--allow-partial",
        action="store_true",
        help="Continue fetching remaining symbols if one symbol fails (still exits 1 if any failed)",
    )
    parser.add_argument(
        "--output-dir",
        default=None,
        help="Target output directory (default: data/historical)",
    )
    args = parser.parse_args(argv)

    if args.format == "parquet" and not has_parquet_engine():
        print(
            "[ERROR] --format parquet requested, but neither pyarrow nor fastparquet is installed. "
            "Use --format csv.gz (default).",
            file=sys.stderr,
        )
        return 1

    start_dt = parse_utc_date(args.start)
    end_dt = parse_utc_date(args.end)
    if start_dt >= end_dt:
        print(f"[ERROR] --start ({start_dt.isoformat()}) must be earlier than --end ({end_dt.isoformat()}).", file=sys.stderr)
        return 1

    out_dir = Path(args.output_dir) if args.output_dir else (get_config().data_dir / "historical")
    out_dir.mkdir(parents=True, exist_ok=True)

    results: List[Dict[str, Any]] = []
    any_failed = False

    for sym in args.symbols:
        try:
            meta = fetch_symbol_dataset(
                symbol=sym,
                start_dt=start_dt,
                end_dt=end_dt,
                timeframe=args.timeframe,
                out_dir=out_dir,
                fmt=args.format,
                force=args.force,
                sleep_sec=args.sleep,
            )
            results.append(meta)
        except Exception as exc:
            any_failed = True
            err_meta = {
                "symbol": sym.upper(),
                "timeframe": args.timeframe,
                "rows": 0,
                "first_bar_utc": "-",
                "last_bar_utc": "-",
                "nan_count": "-",
                "dup_count": "-",
                "ohlc_errors": "-",
                "neg_spread_count": "-",
                "median_spread": "-",
                "mean_spread": "-",
                "max_gap": "-",
                "file_size_mb": 0.0,
                "status": f"FAIL: {exc}",
            }
            results.append(err_meta)
            print(f"[ERROR] Failed fetching {sym}: {exc}", file=sys.stderr, flush=True)
            if not args.allow_partial:
                break

    print("\n" + "=" * 110)
    print("DUKASCOPY V1 HISTORICAL DATA INTEGRITY SUMMARY")
    print("=" * 110)
    header = (
        f"{'Symbol':<10} {'Rows':>7} {'First UTC':<22} {'Last UTC':<22} "
        f"{'NaN':>4} {'Dup':>4} {'OHLC':>4} {'NegSpd':>6} {'MedSpd':>8} {'SizeMB':>7} {'Status'}"
    )
    print(header)
    print("-" * 110)
    for r in results:
        first_s = str(r["first_bar_utc"])[:19]
        last_s = str(r["last_bar_utc"])[:19]
        med_s = f"{r['median_spread']:.5f}" if isinstance(r["median_spread"], float) else str(r["median_spread"])
        print(
            f"{str(r['symbol']):<10} {str(r['rows']):>7} {first_s:<22} {last_s:<22} "
            f"{str(r['nan_count']):>4} {str(r['dup_count']):>4} {str(r['ohlc_errors']):>4} "
            f"{str(r['neg_spread_count']):>6} {med_s:>8} {r['file_size_mb']:>7.3f} {r['status']}"
        )
    print("=" * 110)

    return 1 if any_failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
