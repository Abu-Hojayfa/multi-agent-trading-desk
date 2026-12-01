"""
Dukascopy V1 Historical Market Data Loader, BID+ASK Merger, Validator, and Calendar Helpers.

Enforces:
- Timezone-aware UTC datetimes everywhere (naive datetimes rejected with ValueError).
- Dukascopy V1 API (version=1) via dukascopy_python.fetch_candles with TimeUnit & OfferSide.
  (Never V2, which truncates open prices via round(o) in DataFeedV2._parse_ohlc.)
- Explicit timeout-enforced requests.Session via create_session hook.
- Chunked fetching with exponential backoff + jitter and silent-truncation detection.
- Strict BID+ASK inner-join alignment, OHLC/positivity/crossed-quote validation.
- No silent synthetic fallback when allow_synthetic=False (raises RuntimeError).
- Calendar-aware bar timedelta inference and future market timestamp generation.
"""

from __future__ import annotations

import importlib.util
import json
import logging
import os
import random
import threading
import time
import uuid
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Callable, Dict, Optional, Tuple, Union

import numpy as np
import pandas as pd
import requests
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry

logger = logging.getLogger(__name__)

try:
    import dukascopy_python
    from dukascopy_python import OfferSide, TimeUnit, to_dataframe
    from dukascopy_python.instruments.instruments import INSTRUMENT_CODE_TO_DATA
    _DUKASCOPY_AVAILABLE = True
except Exception as _duka_err:  # pragma: no cover
    logger.warning("dukascopy_python unavailable (%s) — will use yfinance for all tickers.", _duka_err)
    _DUKASCOPY_AVAILABLE = False
    # Stub sentinel values so references below don't NameError at import time
    dukascopy_python = None  # type: ignore[assignment]
    OfferSide = None         # type: ignore[assignment]
    TimeUnit = None          # type: ignore[assignment]
    to_dataframe = None      # type: ignore[assignment]
    INSTRUMENT_CODE_TO_DATA = {}  # type: ignore[assignment]

from config.settings import get_config

_ATOMIC_WRITE_LOCK = threading.Lock()

# Canonical symbol -> Dukascopy INSTRUMENT_CODE_TO_DATA key
SYMBOL_TO_DUKASCOPY: Dict[str, str] = {
    # Core FX & Metals
    "XAUUSD": "XAU-USD",
    "EURUSD": "EUR-USD",
    "USDJPY": "USD-JPY",
    "GBPUSD": "GBP-USD",
    # Equity / Index & Macro Proxies
    "USA500": "USA500.IDX-USD",
    "USA500.IDX": "USA500.IDX-USD",
    "SPY": "USA500.IDX-USD",
    "SPY_ETF": "SPY.US-USD",
    "USATECH": "USATECH.IDX-USD",
    "QQQ": "USATECH.IDX-USD",
    "USTEC": "USATECH.IDX-USD",
    "NASDAQ": "USATECH.IDX-USD",
    "US30": "USA30.IDX-USD",
    "DJIA": "USA30.IDX-USD",
    "NVDA": "NVDA.US-USD",
    "GLD": "GLD.US-USD",
    "DXY": "DOLLAR.IDX-USD",
    "DOLLAR": "DOLLAR.IDX-USD",
    "BRENT": "BRENT.CMD-USD",
    "WTI": "LIGHT.CMD-USD",
    "USTBOND": "USTBOND.TR-USD",
    "BTCUSD": "BTC-USD",
}

# Timeframe -> (TimeUnit, interval, bar_delta, default_chunk_days)
# When dukascopy is unavailable TimeUnit is None; guard with sentinel tuples.
if _DUKASCOPY_AVAILABLE:
    TIMEFRAME_MAP: Dict[str, Any] = {
        "1m": (TimeUnit.MINUTE, 1, pd.Timedelta(minutes=1), 3),
        "5m": (TimeUnit.MINUTE, 5, pd.Timedelta(minutes=5), 10),
        "15m": (TimeUnit.MINUTE, 15, pd.Timedelta(minutes=15), 14),
        "30m": (TimeUnit.MINUTE, 30, pd.Timedelta(minutes=30), 21),
        "1h": (TimeUnit.HOUR, 1, pd.Timedelta(hours=1), 30),
        "4h": (TimeUnit.HOUR, 4, pd.Timedelta(hours=4), 90),
        "1d": (TimeUnit.DAY, 1, pd.Timedelta(days=1), 365),
    }
else:
    TIMEFRAME_MAP: Dict[str, Any] = {  # type: ignore[no-redef]
        "1m": (None, 1, pd.Timedelta(minutes=1), 3),
        "5m": (None, 5, pd.Timedelta(minutes=5), 10),
        "15m": (None, 15, pd.Timedelta(minutes=15), 14),
        "30m": (None, 30, pd.Timedelta(minutes=30), 21),
        "1h": (None, 1, pd.Timedelta(hours=1), 30),
        "4h": (None, 4, pd.Timedelta(hours=4), 90),
        "1d": (None, 1, pd.Timedelta(days=1), 365),
    }

PRIMARY_COLUMNS = ["open", "high", "low", "close", "volume"]
DUAL_SIDE_COLUMNS = [
    "open",
    "high",
    "low",
    "close",
    "volume",
    "bid_open",
    "bid_high",
    "bid_low",
    "bid_close",
    "ask_open",
    "ask_high",
    "ask_low",
    "ask_close",
    "spread",
]


class _TimeoutSession(requests.Session):
    """requests.Session subclass enforcing default socket (connect, read) timeouts."""

    def __init__(self, default_timeout: Tuple[float, float] = (10.0, 30.0)) -> None:
        super().__init__()
        self._default_timeout = default_timeout

    def request(self, method: str, url: str, **kwargs: Any) -> requests.Response:
        if "timeout" not in kwargs or kwargs["timeout"] is None:
            kwargs["timeout"] = self._default_timeout
        return super().request(method, url, **kwargs)


def make_timeout_session_factory(
    retries: int = 7,
    backoff_factor: float = 0.5,
    timeout: Tuple[float, float] = (10.0, 30.0),
) -> Callable[[], requests.Session]:
    """Return a create_session callable compatible with dukascopy_python.fetch_candles."""

    def _factory() -> requests.Session:
        retry_strategy = Retry(
            total=retries,
            connect=retries,
            read=retries,
            status=retries,
            backoff_factor=backoff_factor,
            status_forcelist=(429, 500, 502, 503, 504),
            allowed_methods=frozenset({"GET"}),
            respect_retry_after_header=True,
        )
        adapter = HTTPAdapter(
            max_retries=retry_strategy,
            pool_connections=10,
            pool_maxsize=10,
        )
        session = _TimeoutSession(default_timeout=timeout)
        session.mount("https://", adapter)
        session.mount("http://", adapter)
        return session

    return _factory


def resolve_dukascopy_instrument(symbol: str) -> str:
    """Resolve a user ticker/symbol to a validated Dukascopy INSTRUMENT_CODE_TO_DATA key."""
    if not isinstance(symbol, str) or not symbol.strip():
        raise ValueError(f"Unsupported Dukascopy symbol: {symbol!r}")

    raw = symbol.strip()
    key = raw.upper()

    if key in SYMBOL_TO_DUKASCOPY:
        code = SYMBOL_TO_DUKASCOPY[key]
    elif raw in INSTRUMENT_CODE_TO_DATA:
        code = raw
    elif key in INSTRUMENT_CODE_TO_DATA:
        code = key
    elif key.replace("/", "-") in INSTRUMENT_CODE_TO_DATA:
        code = key.replace("/", "-")
    else:
        raise ValueError(f"Unsupported Dukascopy symbol: {symbol}")

    if code not in INSTRUMENT_CODE_TO_DATA:
        raise ValueError(f"Resolved Dukascopy code '{code}' is missing from INSTRUMENT_CODE_TO_DATA")
    return code


def ensure_utc_datetime(
    dt: Union[datetime, pd.Timestamp, str],
    *,
    strict_tz: bool = True,
) -> datetime:
    """
    Validate and normalize a datetime/Timestamp/ISO string to a timezone-aware UTC datetime.
    Rejects naive datetimes with ValueError when strict_tz=True.
    """
    if dt is None:
        raise ValueError("Datetime must not be None; timezone-aware UTC datetime required.")

    if isinstance(dt, str):
        ts = pd.Timestamp(dt)
        if pd.isna(ts):
            raise ValueError(f"Invalid datetime string: {dt!r}")
        if ts.tzinfo is None or ts.utcoffset() is None:
            if strict_tz:
                raise ValueError(
                    f"Datetime string {dt!r} must be timezone-aware (UTC); naive datetimes are forbidden."
                )
            ts = ts.tz_localize("UTC")
        return ts.tz_convert("UTC").to_pydatetime()

    if isinstance(dt, pd.Timestamp):
        if pd.isna(dt):
            raise ValueError("Datetime must not be NaT; timezone-aware UTC datetime required.")
        if dt.tzinfo is None or dt.utcoffset() is None:
            if strict_tz:
                raise ValueError(
                    "Datetime must be timezone-aware (UTC); naive datetimes are forbidden."
                )
            return dt.tz_localize("UTC").to_pydatetime()
        return dt.tz_convert("UTC").to_pydatetime()

    if isinstance(dt, datetime):
        if dt.tzinfo is None or dt.utcoffset() is None:
            if strict_tz:
                raise ValueError(
                    "Datetime must be timezone-aware (UTC); naive datetimes are forbidden."
                )
            return dt.replace(tzinfo=timezone.utc)
        return dt.astimezone(timezone.utc)

    raise TypeError(f"Unsupported datetime type: {type(dt).__name__}")


def infer_bar_timedelta(timestamps: Union[pd.Series, pd.DatetimeIndex]) -> pd.Timedelta:
    """
    Infer the nominal bar spacing from a timestamp sequence using positive-diff
    mode/median logic so 2h rollover and 50h weekend gaps never corrupt bar frequency.
    """
    if timestamps is None or len(timestamps) < 2:
        return pd.Timedelta(hours=1)

    ts = pd.DatetimeIndex(pd.to_datetime(timestamps, utc=True)).sort_values().unique()
    if len(ts) < 2:
        return pd.Timedelta(hours=1)

    diffs = ts.to_series().diff().dropna()
    pos = diffs[diffs > pd.Timedelta(0)]
    if pos.empty:
        return pd.Timedelta(hours=1)

    modes = pos.mode()
    if len(pos) <= 2:
        return pd.Timedelta(pos.min())
    if not modes.empty:
        top_mode = modes.iloc[0]
        mode_count = int((pos == top_mode).sum())
        if float((pos == top_mode).mean()) >= 0.5 or mode_count >= 2:
            return pd.Timedelta(top_mode)
    return pd.Timedelta(pos.median())


def generate_future_market_timestamps(
    last_ts: pd.Timestamp,
    pred_len: int,
    bar_delta: pd.Timedelta,
    skip_maintenance_hours: Tuple[int, ...] = (21,),
    skip_weekends: bool = True,
) -> pd.DatetimeIndex:
    """
    Generate `pred_len` future UTC market timestamps spaced by `bar_delta`,
    skipping FX/metals daily rollover maintenance hours and weekend market closures.
    """
    if pred_len < 0:
        raise ValueError(f"pred_len must be >= 0, got {pred_len}")
    bar_delta = pd.Timedelta(bar_delta)
    if bar_delta <= pd.Timedelta(0):
        raise ValueError(f"bar_delta must be positive, got {bar_delta}")

    cur = pd.Timestamp(last_ts)
    if pd.isna(cur):
        raise ValueError("last_ts must be a valid timestamp")
    if cur.tzinfo is None:
        cur = cur.tz_localize("UTC")
    else:
        cur = cur.tz_convert("UTC")

    if pred_len == 0:
        return pd.DatetimeIndex([], tz="UTC", name="timestamp")

    maint_hours = tuple(int(h) for h in skip_maintenance_hours)
    close_hr = min(maint_hours) if maint_hours else 21
    reopen_hr = (close_hr + 1) % 24
    if bar_delta >= pd.Timedelta(hours=24):
        maint_hours = ()

    out = []
    # Guard against infinite loops if someone passes degenerate parameters
    max_iters = max(pred_len * 200, 10000)
    iters = 0
    while len(out) < pred_len:
        iters += 1
        if iters > max_iters:
            raise RuntimeError("Exceeded maximum iterations generating market timestamps")
        cur = cur + bar_delta
        wd = cur.day_of_week  # 0=Mon .. 6=Sun
        hr = cur.hour
        if skip_weekends:
            if wd == 5:
                continue
            if wd == 4 and hr >= close_hr:
                continue
            if wd == 6 and hr < reopen_hr:
                continue
        if maint_hours and hr in maint_hours:
            continue
        out.append(cur)

    return pd.DatetimeIndex(out, tz="UTC", name="timestamp")


def _normalize_raw_dukascopy_df(raw_df: pd.DataFrame) -> pd.DataFrame:
    """Normalize a raw dukascopy_python DataFrame to ascending deduplicated UTC index."""
    if raw_df is None or raw_df.empty:
        return pd.DataFrame(columns=["open", "high", "low", "close", "volume"])

    df = raw_df.copy()
    if not isinstance(df.index, pd.DatetimeIndex):
        if "timestamp" in df.columns:
            df["timestamp"] = pd.to_datetime(df["timestamp"], utc=True)
            df = df.set_index("timestamp")
        elif "timestamps" in df.columns:
            df["timestamps"] = pd.to_datetime(df["timestamps"], utc=True)
            df = df.set_index("timestamps")
        else:
            raise ValueError("Raw DataFrame lacks DatetimeIndex or timestamp column")

    if df.index.tz is None:
        df.index = df.index.tz_localize("UTC")
    else:
        df.index = df.index.tz_convert("UTC")
    df.index.name = "timestamp"

    if not df.index.is_monotonic_increasing:
        raise ValueError("Raw Dukascopy DataFrame timestamps must be monotonically increasing.")
    if df.index.has_duplicates:
        raise ValueError("Raw Dukascopy DataFrame contains duplicate timestamps.")

    keep_cols = [c for c in ["open", "high", "low", "close", "volume"] if c in df.columns]
    if "volume" not in keep_cols:
        df["volume"] = 0.0
        keep_cols.append("volume")

    out = df[keep_cols].astype(np.float64)
    return out


def merge_bid_ask_dataframes(
    bid_df: pd.DataFrame,
    ask_df: pd.DataFrame,
    *,
    max_unpaired_ratio: float = 0.05,
) -> Tuple[pd.DataFrame, Dict[str, Any]]:
    """
    Align BID and ASK candle DataFrames via strict UTC inner join.
    Raises RuntimeError if no overlap or unpaired bar ratio exceeds `max_unpaired_ratio`.
    """
    b = _normalize_raw_dukascopy_df(bid_df)
    a = _normalize_raw_dukascopy_df(ask_df)

    n_bid = len(b)
    n_ask = len(a)
    common_idx = b.index.intersection(a.index)
    n_common = len(common_idx)

    unpaired_count = (n_bid - n_common) + (n_ask - n_common)
    denom = max(n_bid, n_ask, 1)
    unpaired_ratio = float(unpaired_count / denom)

    if n_common == 0 or unpaired_ratio > max_unpaired_ratio:
        raise RuntimeError(
            f"BID/ASK alignment mismatch: n_bid={n_bid}, n_ask={n_ask}, "
            f"common={n_common}, unpaired_ratio={unpaired_ratio:.2%} > {max_unpaired_ratio:.2%}"
        )

    b = b.loc[common_idx]
    a = a.loc[common_idx]

    merged = pd.DataFrame(index=common_idx)
    merged.index.name = "timestamp"

    for col in ["open", "high", "low", "close"]:
        merged[f"bid_{col}"] = b[col].astype(np.float64)
        merged[f"ask_{col}"] = a[col].astype(np.float64)
        merged[col] = 0.5 * (merged[f"bid_{col}"] + merged[f"ask_{col}"])

    if "volume" in b.columns and "volume" in a.columns:
        merged["volume"] = 0.5 * (b["volume"].astype(np.float64) + a["volume"].astype(np.float64))
    elif "volume" in b.columns:
        merged["volume"] = b["volume"].astype(np.float64)
    else:
        merged["volume"] = 0.0

    merged["spread"] = merged["ask_close"] - merged["bid_close"]

    # Order columns consistently with PROJECT.md contract
    merged = merged[DUAL_SIDE_COLUMNS].astype(np.float64)

    diag = {
        "n_bid": n_bid,
        "n_ask": n_ask,
        "n_common": n_common,
        "unpaired_count": unpaired_count,
        "unpaired_ratio": unpaired_ratio,
    }
    return merged, diag


def validate_ohlcv_dataframe(
    df: pd.DataFrame,
    *,
    require_dual_side: bool = False,
) -> pd.DataFrame:
    """
    Validate OHLCV (and optional BID/ASK) DataFrame for UTC index monotonicity,
    no duplicates, finiteness, positivity, OHLC bar bounds, and non-crossed quotes.
    Returns normalized float64 DataFrame (copy) or raises ValueError.
    """
    if df is None or not isinstance(df, pd.DataFrame) or df.empty:
        raise ValueError("OHLCV DataFrame must be non-empty.")

    out = df.copy()

    if not isinstance(out.index, pd.DatetimeIndex):
        raise ValueError("OHLCV DataFrame index must be a timezone-aware UTC DatetimeIndex.")
    if out.index.tz is None:
        raise ValueError("OHLCV DataFrame DatetimeIndex must be timezone-aware (UTC); naive index forbidden.")

    out.index = out.index.tz_convert("UTC")
    out.index.name = "timestamp"

    if not out.index.is_monotonic_increasing:
        raise ValueError("OHLCV DataFrame index must be monotonically increasing.")
    if out.index.has_duplicates:
        raise ValueError("OHLCV DataFrame index contains duplicate timestamps.")

    for col in PRIMARY_COLUMNS:
        if col not in out.columns:
            raise ValueError(f"Missing required column: {col}")

    has_dual = all(c in out.columns for c in DUAL_SIDE_COLUMNS)
    if require_dual_side and not has_dual:
        missing = [c for c in DUAL_SIDE_COLUMNS if c not in out.columns]
        raise ValueError(f"Missing required dual-side BID/ASK columns: {missing}")

    check_cols = DUAL_SIDE_COLUMNS if has_dual else PRIMARY_COLUMNS
    for col in check_cols:
        out[col] = pd.to_numeric(out[col], errors="raise").astype(np.float64)

    vals = out[check_cols].to_numpy(dtype=np.float64)
    if not np.isfinite(vals).all():
        raise ValueError("OHLCV DataFrame contains NaN or infinite values.")

    price_groups = [("open", "high", "low", "close")]
    if has_dual:
        price_groups.extend([
            ("bid_open", "bid_high", "bid_low", "bid_close"),
            ("ask_open", "ask_high", "ask_low", "ask_close"),
        ])

    tol = 1e-12
    for o_col, h_col, l_col, c_col in price_groups:
        if (out[[o_col, h_col, l_col, c_col]] <= 0.0).any().any():
            raise ValueError(f"Non-positive prices detected in columns {(o_col, h_col, l_col, c_col)}")
        oc_max = out[[o_col, c_col]].max(axis=1)
        oc_min = out[[o_col, c_col]].min(axis=1)
        if not (out[h_col] + tol >= oc_max).all():
            raise ValueError(f"OHLC violation: {h_col} < max({o_col}, {c_col})")
        if not (out[l_col] - tol <= oc_min).all():
            raise ValueError(f"OHLC violation: {l_col} > min({o_col}, {c_col})")
        if not (out[h_col] + tol >= out[l_col]).all():
            raise ValueError(f"OHLC violation: {h_col} < {l_col}")

    if (out["volume"] < 0.0).any():
        raise ValueError("Negative volume detected in OHLCV DataFrame.")

    if has_dual:
        for side_col in ["open", "high", "low", "close"]:
            if not (out[f"ask_{side_col}"] + tol >= out[f"bid_{side_col}"]).all():
                raise ValueError(f"Crossed quote detected: ask_{side_col} < bid_{side_col}")
        if not (out["spread"] + tol >= 0.0).all():
            raise ValueError("Negative spread detected in dual-side DataFrame.")

    return out


def _count_weekdays(start_dt: datetime, end_dt: datetime) -> int:
    """Count calendar weekdays (Mon-Fri) overlapping [start_dt, end_dt)."""
    cur = start_dt.date()
    end_d = end_dt.date()
    if end_dt.hour == 0 and end_dt.minute == 0 and end_dt.second == 0 and end_d > cur:
        end_d = end_d - timedelta(days=1)
    count = 0
    while cur <= end_d:
        if cur.weekday() < 5:
            count += 1
        cur += timedelta(days=1)
    return count


def _fetch_single_window_with_retry(
    dukas_code: str,
    interval: int,
    unit: TimeUnit,
    offer_side: OfferSide,
    c_start: datetime,
    c_end: datetime,
    session_factory: Callable[[], requests.Session],
    max_attempts: int = 5,
    _bisect_depth: int = 0,
) -> pd.DataFrame:
    """Fetch a single [c_start, c_end) Dukascopy V1 window with retries and truncation guards."""
    last_exc: Optional[Exception] = None
    weekdays = _count_weekdays(c_start, c_end)
    span_days = (c_end - c_start).total_seconds() / 86400.0

    for attempt in range(1, max_attempts + 1):
        try:
            candles = dukascopy_python.fetch_candles(
                instrument=dukas_code,
                interval=interval,
                time_unit=unit,
                offer_side=offer_side,
                start=c_start,
                end=c_end,
                version=1,
                create_session=session_factory,
            )
            raw_df = to_dataframe(candles)
            norm_df = _normalize_raw_dukascopy_df(raw_df)

            if norm_df.empty:
                if weekdays >= 3:
                    raise RuntimeError(
                        f"Empty V1 response for {dukas_code} ({offer_side}) across {weekdays} weekdays "
                        f"[{c_start.isoformat()} .. {c_end.isoformat()}]"
                    )
                return norm_df

            # Truncation guard: if chunk spans > 7 days and tail stops > 5 days early,
            # suspect silent cursor termination in DataFeedV1 and bisect once if possible.
            tail_gap = (pd.Timestamp(c_end) - norm_df.index.max()).total_seconds() / 86400.0
            if tail_gap > 5.0 and span_days > 7.0 and _bisect_depth < 2:
                mid = c_start + (c_end - c_start) / 2
                left = _fetch_single_window_with_retry(
                    dukas_code, interval, unit, offer_side, c_start, mid, session_factory, max_attempts, _bisect_depth + 1
                )
                right = _fetch_single_window_with_retry(
                    dukas_code, interval, unit, offer_side, mid, c_end, session_factory, max_attempts, _bisect_depth + 1
                )
                parts = [p for p in (left, right) if not p.empty]
                if not parts:
                    return norm_df
                stitched = pd.concat(parts, axis=0).sort_index()
                stitched = stitched[~stitched.index.duplicated(keep="last")]
                return stitched

            return norm_df
        except ValueError:
            raise
        except Exception as exc:
            last_exc = exc
            if attempt < max_attempts:
                delay = min(30.0, (1.5 ** attempt) + random.uniform(0.1, 0.6))
                logger.warning(
                    "Dukascopy V1 fetch attempt %d/%d failed for %s (%s) [%s..%s]: %s. Retrying in %.2fs",
                    attempt,
                    max_attempts,
                    dukas_code,
                    offer_side,
                    c_start.isoformat(),
                    c_end.isoformat(),
                    exc,
                    delay,
                )
                time.sleep(delay)

    raise RuntimeError(
        f"Dukascopy V1 fetch failed after {max_attempts} attempts for {dukas_code} ({offer_side}) "
        f"[{c_start.isoformat()}..{c_end.isoformat()}]: {last_exc}"
    ) from last_exc


def _sanitize_rare_raw_crossed_quotes(df: pd.DataFrame) -> pd.DataFrame:
    """
    In raw Dukascopy V1 BID+ASK ingestion, sub-pip rounding or isolated rollover quotes
    can produce tiny negative spreads. Clamp tiny float rounding noise (>= -1e-6) if rare (<=0.1%);
    fail loudly if genuine crossed quotes exceed tolerance.
    """
    if "ask_close" not in df.columns or "bid_close" not in df.columns or df.empty:
        return df

    out = df.copy()
    bad_mask = np.zeros(len(out), dtype=bool)
    for col in ["open", "high", "low", "close"]:
        diff = out[f"ask_{col}"] - out[f"bid_{col}"]
        sub_pip = (diff < 0.0) & (diff >= -1e-6)
        if sub_pip.any():
            if float(sub_pip.mean()) > 0.001:
                raise ValueError(f"Excessive negative spread rows ({sub_pip.mean():.2%}) in {col}")
            out.loc[sub_pip, f"ask_{col}"] = out.loc[sub_pip, f"bid_{col}"]
            out.loc[sub_pip, col] = out.loc[sub_pip, f"bid_{col}"]
        bad_mask |= (out[f"ask_{col}"] + 1e-12 < out[f"bid_{col}"])

    if bad_mask.any():
        ratio = float(bad_mask.mean())
        raise ValueError(f"Crossed quote detected in raw Dukascopy data ({ratio:.2%} rows)")

    out["spread"] = np.maximum(0.0, out["ask_close"] - out["bid_close"])
    return out


def fetch_dukascopy_v1_chunked(
    symbol: str,
    start_utc: datetime,
    end_utc: datetime,
    timeframe: str = "1h",
    *,
    dual_side: bool = True,
    chunk_days: Optional[int] = None,
    sleep_sec: float = 0.2,
    max_attempts: int = 5,
    max_unpaired_ratio: float = 0.05,
    session_factory: Optional[Callable[[], requests.Session]] = None,
) -> pd.DataFrame:
    """
    Fetch historical candles from Dukascopy V1 over [start_utc, end_utc] in contiguous chunks.
    Always enforces UTC datetimes, version=1, timeout-protected sessions, and BID+ASK alignment.
    """
    if not _DUKASCOPY_AVAILABLE:
        raise RuntimeError(
            "dukascopy_python is not available in this environment. "
            "Cannot fetch Dukascopy data for symbol '%s'." % symbol
        )

    start_dt = ensure_utc_datetime(start_utc, strict_tz=True)
    end_dt = ensure_utc_datetime(end_utc, strict_tz=True)
    if start_dt >= end_dt:
        raise ValueError(f"start_utc ({start_dt.isoformat()}) must be < end_utc ({end_dt.isoformat()})")

    tf_key = timeframe.lower().strip()
    if tf_key not in TIMEFRAME_MAP:
        raise ValueError(f"Unsupported timeframe '{timeframe}'. Allowed: {list(TIMEFRAME_MAP.keys())}")

    unit, interval, _, default_chunk_days = TIMEFRAME_MAP[tf_key]
    step_days = int(chunk_days if chunk_days is not None else default_chunk_days)
    if step_days <= 0:
        raise ValueError(f"chunk_days must be positive, got {step_days}")

    dukas_code = resolve_dukascopy_instrument(symbol)
    sess_factory = session_factory or make_timeout_session_factory()

    windows: list[Tuple[datetime, datetime]] = []
    cur = start_dt
    while cur < end_dt:
        nxt = min(cur + timedelta(days=step_days), end_dt)
        windows.append((cur, nxt))
        cur = nxt

    bid_parts: list[pd.DataFrame] = []
    ask_parts: list[pd.DataFrame] = []

    for idx, (w_start, w_end) in enumerate(windows):
        b_df = _fetch_single_window_with_retry(
            dukas_code=dukas_code,
            interval=interval,
            unit=unit,
            offer_side=OfferSide.BID,
            c_start=w_start,
            c_end=w_end,
            session_factory=sess_factory,
            max_attempts=max_attempts,
        )
        if not b_df.empty:
            bid_parts.append(b_df)

        if dual_side:
            a_df = _fetch_single_window_with_retry(
                dukas_code=dukas_code,
                interval=interval,
                unit=unit,
                offer_side=OfferSide.ASK,
                c_start=w_start,
                c_end=w_end,
                session_factory=sess_factory,
                max_attempts=max_attempts,
            )
            if not a_df.empty:
                ask_parts.append(a_df)

        if sleep_sec > 0 and idx < len(windows) - 1:
            time.sleep(sleep_sec)

    if not bid_parts:
        raise RuntimeError(
            f"No BID candles returned from Dukascopy V1 for {symbol} ({dukas_code}) "
            f"[{start_dt.isoformat()}..{end_dt.isoformat()}]"
        )

    bid_all = pd.concat(bid_parts, axis=0).sort_index()
    bid_all = bid_all[~bid_all.index.duplicated(keep="last")]
    bid_all = bid_all.loc[(bid_all.index >= start_dt) & (bid_all.index <= end_dt)]

    if dual_side:
        if not ask_parts:
            raise RuntimeError(
                f"No ASK candles returned from Dukascopy V1 for {symbol} ({dukas_code}) "
                f"[{start_dt.isoformat()}..{end_dt.isoformat()}]"
            )
        ask_all = pd.concat(ask_parts, axis=0).sort_index()
        ask_all = ask_all[~ask_all.index.duplicated(keep="last")]
        ask_all = ask_all.loc[(ask_all.index >= start_dt) & (ask_all.index <= end_dt)]
        merged, _ = merge_bid_ask_dataframes(bid_all, ask_all, max_unpaired_ratio=max_unpaired_ratio)
        merged = _sanitize_rare_raw_crossed_quotes(merged)
        return validate_ohlcv_dataframe(merged, require_dual_side=True)

    return validate_ohlcv_dataframe(bid_all, require_dual_side=False)


def _generate_synthetic_ohlcv(
    symbol: str,
    start_dt: datetime,
    end_dt: datetime,
    timeframe: str,
) -> pd.DataFrame:
    """Explicit test-only deterministic synthetic OHLCV generator (never written to cache)."""
    tf_key = timeframe.lower().strip()
    _, _, bar_delta, _ = TIMEFRAME_MAP.get(tf_key, (TimeUnit.HOUR, 1, pd.Timedelta(hours=1), 30))

    cur = pd.Timestamp(start_dt)
    end_ts = pd.Timestamp(end_dt)
    timestamps = []
    while cur <= end_ts:
        wd = cur.day_of_week
        hr = cur.hour
        if not (wd == 5 or (wd == 4 and hr >= 21) or (wd == 6 and hr < 22) or hr == 21):
            timestamps.append(cur)
        cur += bar_delta

    if not timestamps:
        timestamps = [pd.Timestamp(start_dt)]

    idx = pd.DatetimeIndex(timestamps, tz="UTC", name="timestamp")
    n = len(idx)

    sym_u = symbol.upper()
    if "XAU" in sym_u:
        base_price, half_spread = 2350.0, 0.25
    elif "JPY" in sym_u:
        base_price, half_spread = 150.0, 0.015
    elif "USA500" in sym_u or "SPY" in sym_u:
        base_price, half_spread = 5200.0, 0.35
    elif "BTC" in sym_u:
        base_price, half_spread = 65000.0, 15.0
    else:
        base_price, half_spread = 1.0850, 0.00010

    rng = np.random.default_rng(42)
    rets = rng.normal(loc=0.00005, scale=0.0012, size=n)
    closes = base_price * np.exp(np.cumsum(rets))
    opens = np.roll(closes, 1)
    opens[0] = base_price
    wick = np.abs(rng.normal(0.0004, 0.0005, size=n)) * closes
    highs = np.maximum(opens, closes) + wick
    lows = np.maximum(1e-6, np.minimum(opens, closes) - wick)
    vols = rng.uniform(500.0, 5000.0, size=n)

    df = pd.DataFrame(
        {
            "open": opens,
            "high": highs,
            "low": lows,
            "close": closes,
            "volume": vols,
            "bid_open": opens - half_spread,
            "bid_high": highs - half_spread,
            "bid_low": lows - half_spread,
            "bid_close": closes - half_spread,
            "ask_open": opens + half_spread,
            "ask_high": highs + half_spread,
            "ask_low": lows + half_spread,
            "ask_close": closes + half_spread,
            "spread": np.full(n, 2.0 * half_spread, dtype=np.float64),
        },
        index=idx,
        dtype=np.float64,
    )
    validated = validate_ohlcv_dataframe(df, require_dual_side=True)
    validated.attrs["is_synthetic"] = True
    return validated


def has_parquet_engine() -> bool:
    return bool(importlib.util.find_spec("pyarrow") or importlib.util.find_spec("fastparquet"))


def read_cached_dataframe(path: Path) -> pd.DataFrame:
    """Read a cached historical dataset (.csv.gz, .csv, or .parquet) into a UTC DataFrame."""
    name_lower = path.name.lower()
    if name_lower.endswith(".parquet"):
        df = pd.read_parquet(path)
    elif name_lower.endswith(".csv.gz"):
        df = pd.read_csv(path, compression="gzip")
    else:
        df = pd.read_csv(path)

    if not isinstance(df.index, pd.DatetimeIndex):
        ts_col = "timestamp" if "timestamp" in df.columns else ("timestamps" if "timestamps" in df.columns else None)
        if ts_col is None:
            raise ValueError(f"Cached file {path} missing timestamp column")
        df[ts_col] = pd.to_datetime(df[ts_col], utc=True)
        df = df.set_index(ts_col)

    df.index = pd.to_datetime(df.index, utc=True)
    df.index.name = "timestamp"
    return df


def write_cached_dataframe_atomic(df: pd.DataFrame, path: Path) -> None:
    """Atomically write a validated DataFrame to disk (.csv.gz, .csv, or .parquet)."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = path.with_name(
        f".{path.name}.tmp.{os.getpid()}.{threading.get_ident()}.{uuid.uuid4().hex[:8]}"
    )
    name_lower = path.name.lower()

    try:
        if name_lower.endswith(".parquet"):
            if not has_parquet_engine():
                raise ImportError("Parquet output requires pyarrow or fastparquet.")
            df.to_parquet(tmp_path)
        elif name_lower.endswith(".csv.gz"):
            df.to_csv(tmp_path, compression="gzip", index=True, index_label="timestamp")
        else:
            df.to_csv(tmp_path, index=True, index_label="timestamp")

        with _ATOMIC_WRITE_LOCK:
            last_perm_err: Optional[PermissionError] = None
            for attempt in range(5):
                try:
                    os.replace(tmp_path, path)
                    last_perm_err = None
                    break
                except PermissionError as exc:
                    last_perm_err = exc
                    time.sleep(0.01 * (attempt + 1))
            if last_perm_err is not None:
                raise last_perm_err
    finally:
        if tmp_path.exists():
            try:
                tmp_path.unlink()
            except OSError:
                pass


def _has_meta_sidecar(cache_path: Path, symbol: str, timeframe: str) -> bool:
    safe_sym = symbol.upper().replace("/", "_").replace("-", "_")
    tf_key = timeframe.lower().strip()
    return (
        cache_path.with_name(f"{safe_sym}_{tf_key}.meta.json").exists()
        or cache_path.with_suffix(".meta.json").exists()
    )


def _find_cached_dataset(cache_dir: Path, symbol: str, timeframe: str) -> Optional[Path]:
    safe_sym = symbol.upper().replace("/", "_").replace("-", "_")
    tf_key = timeframe.lower().strip()
    candidates = [
        cache_dir / f"{safe_sym}_{tf_key}.csv.gz",
        cache_dir / f"{safe_sym}_{tf_key}.csv",
    ]
    if has_parquet_engine():
        candidates.insert(0, cache_dir / f"{safe_sym}_{tf_key}.parquet")
    for p in candidates:
        if p.exists():
            return p
    return None


def _has_open_fx_bars(range_start: pd.Timestamp, range_end: pd.Timestamp, bar_delta: pd.Timedelta) -> bool:
    """Return True if at least one non-weekend, non-21:00-UTC bar exists in [range_start, range_end]."""
    if range_start > range_end:
        return False
    cur = range_start
    while cur <= range_end:
        wd = cur.day_of_week
        hr = cur.hour
        is_closed = (wd == 5) or (wd == 4 and hr >= 21) or (wd == 6 and hr < 22) or (hr == 21)
        if not is_closed:
            return True
        cur = cur + bar_delta
    return False


def _count_open_fx_hours(prev_ts: pd.Timestamp, next_ts: pd.Timestamp) -> int:
    """Count open (non-weekend, non-21:00-UTC) hourly slots strictly between prev_ts and next_ts."""
    cur = prev_ts + pd.Timedelta(hours=1)
    end = next_ts - pd.Timedelta(hours=1)
    if cur > end:
        return 0
    open_hours = 0
    step = pd.Timedelta(hours=1)
    while cur <= end:
        wd = cur.day_of_week
        hr = cur.hour
        is_closed = (wd == 5) or (wd == 4 and hr >= 21) or (wd == 6 and hr < 22) or (hr == 21)
        if not is_closed:
            open_hours += 1
        cur = cur + step
    return open_hours


def _ranges_are_contiguous(
    df_a: pd.DataFrame,
    df_b: pd.DataFrame,
    bar_delta: pd.Timedelta,
    symbol: str,
) -> bool:
    """Return True iff df_a and df_b overlap or touch without an open-market gap between them."""
    if df_a.empty or df_b.empty:
        return False
    a_min, a_max = df_a.index.min(), df_a.index.max()
    b_min, b_max = df_b.index.min(), df_b.index.max()
    if a_max >= b_min and b_max >= a_min:
        return True

    earlier_max, later_min = (a_max, b_min) if a_max < b_min else (b_max, a_min)
    gap = later_min - earlier_max
    if gap <= bar_delta:
        return True

    sym_u = symbol.upper()
    is_24_7 = ("BTC" in sym_u) or ("ETH" in sym_u)
    if is_24_7:
        return False

    if bar_delta < pd.Timedelta(days=1):
        if gap > pd.Timedelta(days=3):
            return False
        return not _has_open_fx_bars(earlier_max + bar_delta, later_min - bar_delta, bar_delta)

    if gap > pd.Timedelta(days=3):
        return False
    cur = earlier_max + bar_delta
    while cur < later_min:
        if cur.day_of_week < 5:
            return False
        cur = cur + bar_delta
    return True


def _sliced_has_unexpected_gap(sliced: pd.DataFrame, bar_delta: pd.Timedelta, symbol: str) -> bool:
    """
    Defense-in-depth check rejecting cached slices containing unexpected internal holes
    (e.g., non-contiguous multi-day gaps) while preserving real market holidays (<= 26 open FX hours).
    """
    if len(sliced) < 2:
        return False
    diffs = sliced.index.to_series().diff().dropna()
    if diffs.empty:
        return False

    sym_u = symbol.upper()
    is_24_7 = ("BTC" in sym_u) or ("ETH" in sym_u)
    if is_24_7:
        return bool(diffs.max() > max(pd.Timedelta(hours=6), 4 * bar_delta))

    if bar_delta >= pd.Timedelta(days=1):
        return bool(diffs.max() > pd.Timedelta(days=5))

    if diffs.max() > pd.Timedelta(days=4):
        return True

    large_gaps = diffs[diffs > pd.Timedelta(hours=28)]
    for ts, gap in large_gaps.items():
        if _count_open_fx_hours(ts - gap, ts) > 30:
            return True
    return False


def _cache_covers_requested_range(
    cached_start: pd.Timestamp,
    cached_end: pd.Timestamp,
    start_ts: pd.Timestamp,
    end_ts: pd.Timestamp,
    bar_delta: pd.Timedelta,
    symbol: str,
) -> bool:
    """Check whether cached bounds cover [start_ts, end_ts] without tolerating missing mid-week tails."""
    sym_u = symbol.upper()
    is_24_7 = ("BTC" in sym_u) or ("ETH" in sym_u)
    max_boundary_gap = pd.Timedelta(days=3)

    if cached_start <= start_ts + bar_delta:
        covers_start = True
    elif (not is_24_7) and bar_delta < pd.Timedelta(days=1) and (cached_start - start_ts) <= max_boundary_gap:
        covers_start = not _has_open_fx_bars(start_ts, cached_start - bar_delta, bar_delta)
    else:
        covers_start = False

    if cached_end >= end_ts - bar_delta:
        covers_end = True
    elif (not is_24_7) and bar_delta < pd.Timedelta(days=1) and (end_ts - cached_end) <= max_boundary_gap:
        covers_end = not _has_open_fx_bars(cached_end + bar_delta, end_ts, bar_delta)
    else:
        covers_end = False

    return covers_start and covers_end


def load_historical_data(
    symbol: str,
    start_utc: datetime,
    end_utc: datetime,
    timeframe: str = "1h",
    use_cache: bool = True,
    allow_synthetic: bool = False,
    cache_dir: Optional[Path] = None,
    dual_side: bool = True,
    chunk_days: Optional[int] = None,
    sleep_sec: float = 0.2,
) -> pd.DataFrame:
    """
    Load historical UTC-indexed OHLCV (and BID+ASK when dual_side=True) bars.

    Raises:
        ValueError: if datetimes are naive, start_utc >= end_utc, or symbol/timeframe invalid.
        RuntimeError: if fetch fails and allow_synthetic=False (never silently synthesizes).
    """
    start_dt = ensure_utc_datetime(start_utc, strict_tz=True)
    end_dt = ensure_utc_datetime(end_utc, strict_tz=True)
    if start_dt >= end_dt:
        raise ValueError(f"start_utc ({start_dt.isoformat()}) must be < end_utc ({end_dt.isoformat()})")

    tf_key = timeframe.lower().strip()
    if tf_key not in TIMEFRAME_MAP:
        raise ValueError(f"Unsupported timeframe '{timeframe}'. Allowed: {list(TIMEFRAME_MAP.keys())}")
    _, _, bar_delta, _ = TIMEFRAME_MAP[tf_key]
    resolve_dukascopy_instrument(symbol)

    resolved_cache_dir = Path(cache_dir) if cache_dir is not None else (get_config().data_dir / "historical")

    if use_cache:
        cached_path = _find_cached_dataset(resolved_cache_dir, symbol, tf_key)
        if cached_path is not None:
            try:
                cached_df = read_cached_dataframe(cached_path)
                if not cached_df.empty:
                    if _cache_covers_requested_range(
                        cached_start=cached_df.index.min(),
                        cached_end=cached_df.index.max(),
                        start_ts=pd.Timestamp(start_dt),
                        end_ts=pd.Timestamp(end_dt),
                        bar_delta=bar_delta,
                        symbol=symbol,
                    ):
                        sliced = cached_df.loc[(cached_df.index >= start_dt) & (cached_df.index <= end_dt)]
                        if not sliced.empty:
                            if _sliced_has_unexpected_gap(sliced, bar_delta=bar_delta, symbol=symbol):
                                logger.warning(
                                    "Cached dataset %s contains an unexpected internal gap for %s [%s..%s]; treating as cache miss.",
                                    cached_path,
                                    symbol,
                                    start_dt.isoformat(),
                                    end_dt.isoformat(),
                                )
                            else:
                                validated = validate_ohlcv_dataframe(sliced, require_dual_side=dual_side)
                                validated.attrs["is_synthetic"] = False
                                validated.attrs["cache_path"] = str(cached_path)
                                return validated
            except Exception as exc:
                logger.warning("Failed reading cached dataset %s: %s", cached_path, exc)

    try:
        df = fetch_dukascopy_v1_chunked(
            symbol=symbol,
            start_utc=start_dt,
            end_utc=end_dt,
            timeframe=tf_key,
            dual_side=dual_side,
            chunk_days=chunk_days,
            sleep_sec=sleep_sec,
        )
        df.attrs["is_synthetic"] = False
        if use_cache and not df.empty:
            existing_path = _find_cached_dataset(resolved_cache_dir, symbol, tf_key)
            if existing_path is not None:
                target_path = existing_path
                should_write = True
                to_cache = df
                try:
                    existing_df = read_cached_dataframe(existing_path)
                    if not existing_df.empty:
                        existing_dual = all(c in existing_df.columns for c in DUAL_SIDE_COLUMNS)
                        new_dual = all(c in df.columns for c in DUAL_SIDE_COLUMNS)
                        if existing_dual and not new_dual:
                            should_write = False
                        elif _ranges_are_contiguous(existing_df, df, bar_delta=bar_delta, symbol=symbol):
                            merged_df = pd.concat([existing_df, df], axis=0).sort_index()
                            merged_df = merged_df[~merged_df.index.duplicated(keep="last")]
                            to_cache = validate_ohlcv_dataframe(merged_df, require_dual_side=dual_side)
                        else:
                            if _has_meta_sidecar(existing_path, symbol, tf_key) or len(existing_df) > len(df):
                                logger.warning(
                                    "Non-contiguous fetch for %s [%s..%s] cannot merge with existing cache %s; preserving existing cache.",
                                    symbol,
                                    start_dt.isoformat(),
                                    end_dt.isoformat(),
                                    existing_path,
                                )
                                should_write = False
                            else:
                                logger.warning(
                                    "Non-contiguous fetch for %s [%s..%s] cannot merge with smaller cache %s; replacing cache atomically.",
                                    symbol,
                                    start_dt.isoformat(),
                                    end_dt.isoformat(),
                                    existing_path,
                                )
                                to_cache = df
                except Exception as merge_exc:
                    logger.warning(
                        "Failed merging existing cache %s (%s); replacing with fresh fetch.",
                        existing_path,
                        merge_exc,
                    )
                    to_cache = df
                if should_write:
                    write_cached_dataframe_atomic(to_cache, target_path)
                    df.attrs["cache_path"] = str(target_path)
            else:
                safe_sym = symbol.upper().replace("/", "_").replace("-", "_")
                ext = "parquet" if has_parquet_engine() else "csv.gz"
                target_path = resolved_cache_dir / f"{safe_sym}_{tf_key}.{ext}"
                write_cached_dataframe_atomic(df, target_path)
                df.attrs["cache_path"] = str(target_path)
        return df
    except Exception as exc:
        if not allow_synthetic:
            raise RuntimeError(
                f"Failed to load real historical data for {symbol} [{start_dt.isoformat()}..{end_dt.isoformat()}] "
                f"with allow_synthetic=False: {exc}"
            ) from exc
        logger.warning("Generating explicit synthetic fallback for %s (allow_synthetic=True): %s", symbol, exc)
        return _generate_synthetic_ohlcv(symbol=symbol, start_dt=start_dt, end_dt=end_dt, timeframe=tf_key)
