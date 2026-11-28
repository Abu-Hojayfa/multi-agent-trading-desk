"""
Kronos Candlestick Foundation Model Forecaster.
Samples autoregressive candlestick paths per candidate ticker using prefix-shared
KV-cached decoding, deterministic seeding, gap-aware calendar timestamps,
atomic disk path caching, and enriched volatility/cost telemetry.
"""

from __future__ import annotations

import hashlib
import json
import os
import sys
import threading
import time
import uuid
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F

# Ensure vendor/Kronos is in python path
VENDOR_KRONOS = Path(__file__).resolve().parent.parent.parent / "vendor" / "Kronos"
if str(VENDOR_KRONOS) not in sys.path:
    sys.path.insert(0, str(VENDOR_KRONOS))

from config.settings import KronosConfig, get_config
from model.kronos import (
    Kronos,
    KronosPredictor,
    KronosTokenizer,
    calc_time_stamps,
    sample_from_logits,
)
from modules.backtester.data_loader import (
    generate_future_market_timestamps,
    infer_bar_timedelta,
)


_FORECAST_WRITE_LOCK = threading.Lock()


@dataclass
class ForecastConsensus:
    ticker: str
    last_close: float
    consensus_direction: str  # "BULLISH", "BEARISH", or "NEUTRAL"
    consensus_score: float  # Percentage of paths agreeing (e.g., 0.78 for 78%)
    bullish_paths: int
    bearish_paths: int
    total_paths: int
    passes_filter: bool  # True if consensus >= threshold (default 70%)
    expected_return_pct: float  # Mean return across all paths
    median_return_pct: float  # Median return across all paths
    p10_price: float  # 10th percentile price (support/downside bound)
    p50_price: float  # 50th percentile price (median target)
    p90_price: float  # 90th percentile price (upside bound)
    suggested_entry: float
    suggested_stop_loss: float
    suggested_tp1: float
    suggested_tp2: float
    suggested_tp3: float
    median_path: pd.DataFrame
    all_paths: np.ndarray  # Shape: (sample_count, pred_len, 4)
    # Enriched M1 telemetry fields with safe backwards-compatible defaults
    atr_14: float = 0.0
    volatility_pct: float = 0.0
    path_snr: float = 0.0
    intra_min_low_p10: float = 0.0
    intra_max_high_p90: float = 0.0
    stop_distance_pct: float = 0.0
    estimated_cost_pct: float = 0.0
    net_expected_return_pct: float = 0.0
    seed: Optional[int] = None
    # Canonical PROJECT.md interface fields (trailing defaults preserve legacy positional construction)
    timestamp: str = ""
    sample_count: Optional[int] = None
    pred_len: Optional[int] = None
    bullish_count: Optional[int] = None
    bearish_count: Optional[int] = None
    mean_path: List[float] = field(default_factory=list)
    p10_path: List[float] = field(default_factory=list)
    p50_path: List[float] = field(default_factory=list)
    p90_path: List[float] = field(default_factory=list)

    def __post_init__(self) -> None:
        if self.sample_count is None:
            self.sample_count = int(self.total_paths)
        if self.bullish_count is None:
            self.bullish_count = int(self.bullish_paths)
        if self.bearish_count is None:
            self.bearish_count = int(self.bearish_paths)
        if self.pred_len is None:
            if isinstance(self.all_paths, np.ndarray) and self.all_paths.ndim >= 2:
                self.pred_len = int(self.all_paths.shape[1])
            elif isinstance(self.median_path, pd.DataFrame) and not self.median_path.empty:
                self.pred_len = int(len(self.median_path))
            else:
                self.pred_len = 0
        if (
            isinstance(self.all_paths, np.ndarray)
            and self.all_paths.ndim == 3
            and self.all_paths.shape[0] > 0
            and self.all_paths.shape[1] > 0
            and self.all_paths.shape[2] >= 4
        ):
            closes = self.all_paths[:, :, 3]
            if not self.mean_path:
                self.mean_path = np.mean(closes, axis=0).astype(float).tolist()
            if not self.p10_path:
                self.p10_path = np.percentile(closes, 10, axis=0).astype(float).tolist()
            if not self.p50_path:
                self.p50_path = np.percentile(closes, 50, axis=0).astype(float).tolist()
            if not self.p90_path:
                self.p90_path = np.percentile(closes, 90, axis=0).astype(float).tolist()


def _default_spread_pct_for_ticker(ticker: str) -> float:
    sym = ticker.upper()
    if "XAU" in sym or "GLD" in sym:
        return 0.03
    if "BTC" in sym or "ETH" in sym:
        return 0.10
    if any(fx in sym for fx in ("EUR", "GBP", "JPY", "CHF", "AUD", "NZD", "CAD")):
        return 0.015
    return 0.02


class KronosPathForecaster:
    """Forecasting engine powered by Kronos foundation model."""

    _model = None
    _tokenizer = None
    _predictor = None

    def __init__(self, config: Optional[KronosConfig] = None):
        cfg = get_config()
        self.config = config or cfg.kronos
        self.device = "cuda:0" if torch.cuda.is_available() else "cpu"
        self.model = None
        self.tokenizer = None
        self.predictor = None

    def load_model(self):
        """Lazy load Kronos Base model and tokenizer from Hugging Face in eval() mode."""
        if KronosPathForecaster._model is None:
            print(f"[02:00 Forecaster] Loading Kronos weights: {self.config.model_name} on {self.device}...")
            tokenizer = KronosTokenizer.from_pretrained(
                self.config.tokenizer_name,
                token=self.config.hf_token,
            )
            model = Kronos.from_pretrained(
                self.config.model_name,
                token=self.config.hf_token,
            )
            tokenizer.eval()
            model.eval()
            KronosPathForecaster._tokenizer = tokenizer
            KronosPathForecaster._model = model
            KronosPathForecaster._predictor = KronosPredictor(
                model=model,
                tokenizer=tokenizer,
                device=self.device,
                max_context=512,
            )
            print(f"[Forecaster] Kronos Foundation Model ready on {self.device}.")

        self.model = KronosPathForecaster._model
        self.tokenizer = KronosPathForecaster._tokenizer
        self.predictor = KronosPathForecaster._predictor

        if self.tokenizer is not None:
            self.tokenizer.eval()
        if self.model is not None:
            self.model.eval()

    def _resolve_cache_dir(self) -> Path:
        configured = getattr(self.config, "cache_dir", None)
        if configured:
            return Path(configured)
        return get_config().data_dir / "historical" / "kronos_cache"

    def _build_cache_path(
        self,
        ticker: str,
        last_ts: pd.Timestamp,
        lookback: int,
        pred_len: int,
        sample_count: int,
        effective_seed: Optional[int],
        content_digest: Optional[str] = None,
    ) -> Path:
        last_ts_utc = pd.Timestamp(last_ts)
        if last_ts_utc.tzinfo is None:
            last_ts_utc = last_ts_utc.tz_localize("UTC")
        else:
            last_ts_utc = last_ts_utc.tz_convert("UTC")

        payload = {
            "ticker": str(ticker).upper(),
            "last_ts": last_ts_utc.isoformat(),
            "lookback": int(lookback),
            "lookback_bars": int(self.config.lookback_bars),
            "pred_len": int(pred_len),
            "sample_count": int(sample_count),
            "temperature": float(self.config.temperature),
            "top_p": float(self.config.top_p),
            "model_name": str(self.config.model_name),
            "tokenizer_name": str(getattr(self.config, "tokenizer_name", "NeoQuasar/Kronos-Tokenizer-base")),
            "seed": int(effective_seed) if effective_seed is not None else None,
            "content_digest": content_digest,
        }
        key_hash = hashlib.sha256(
            json.dumps(payload, sort_keys=True).encode("utf-8")
        ).hexdigest()[:24]
        safe_ticker = str(ticker).upper().replace("/", "_").replace("-", "_")
        ts_slug = last_ts_utc.strftime("%Y%m%dT%H%M%SZ")
        return self._resolve_cache_dir() / f"{safe_ticker}_{ts_slug}_{key_hash}.npy"

    def _save_paths_atomic(self, cache_path: Path, all_paths: np.ndarray) -> None:
        cache_path.parent.mkdir(parents=True, exist_ok=True)
        # Keep .npy suffix on tmp file so np.save does not append an extra ".npy"
        tmp_path = cache_path.with_name(
            f".{cache_path.stem}.tmp.{os.getpid()}.{threading.get_ident()}.{uuid.uuid4().hex[:8]}.npy"
        )
        try:
            np.save(tmp_path, all_paths.astype(np.float64), allow_pickle=False)
            with _FORECAST_WRITE_LOCK:
                last_perm_err: Optional[PermissionError] = None
                for attempt in range(5):
                    try:
                        os.replace(tmp_path, cache_path)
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

    def run_100_paths(
        self,
        ticker: str,
        history_df: Optional[pd.DataFrame] = None,
        sample_count: Optional[int] = None,
        pred_len: Optional[int] = None,
        seed: Optional[int] = None,
        use_cache: bool = True,
        *,
        df: Optional[pd.DataFrame] = None,
        use_kv_cache: Optional[bool] = None,
    ) -> ForecastConsensus:
        """
        Sample Monte Carlo paths for a ticker's candlestick sequence.
        Evaluates terminal close prices to compute directional consensus and telemetry.
        """
        input_df = history_df if history_df is not None else df
        if input_df is None or len(input_df) < 2:
            raise ValueError("Input DataFrame must contain at least 2 bars.")

        sample_count = int(sample_count if sample_count is not None else self.config.sample_count)
        pred_len = int(pred_len if pred_len is not None else self.config.pred_len)
        if sample_count <= 0:
            raise ValueError(f"sample_count must be >= 1, got {sample_count}")
        if pred_len <= 0:
            raise ValueError(f"pred_len must be >= 1, got {pred_len}")

        effective_seed: Optional[int] = seed if seed is not None else getattr(self.config, "seed", None)
        if effective_seed is not None:
            effective_seed = int(effective_seed)

        work_df = input_df.copy()

        # Ensure required columns & finiteness
        for col in ["open", "high", "low", "close"]:
            if col not in work_df.columns:
                raise ValueError(f"Missing required price column: {col}")
            work_df[col] = pd.to_numeric(work_df[col], errors="raise").astype(np.float64)

        ohlc_vals = work_df[["open", "high", "low", "close"]].to_numpy(dtype=np.float64)
        if not np.isfinite(ohlc_vals).all():
            raise ValueError("Input DataFrame contains NaN or non-finite OHLC values.")

        if "volume" not in work_df.columns:
            work_df["volume"] = 1000.0
        else:
            work_df["volume"] = pd.to_numeric(work_df["volume"], errors="raise").astype(np.float64)
            if not np.isfinite(work_df["volume"].to_numpy(dtype=np.float64)).all():
                raise ValueError("Input DataFrame contains NaN or non-finite volume values.")
        if "amount" not in work_df.columns:
            work_df["amount"] = work_df["volume"] * work_df["close"]

        if "timestamps" not in work_df.columns:
            if "timestamp" in work_df.columns:
                work_df["timestamps"] = work_df["timestamp"]
            elif isinstance(work_df.index, pd.DatetimeIndex):
                work_df["timestamps"] = work_df.index
            else:
                work_df["timestamps"] = pd.date_range(
                    end=pd.Timestamp.now(tz="UTC"), periods=len(work_df), freq="5min"
                )

        ts_series = pd.to_datetime(work_df["timestamps"], utc=True)
        if ts_series.isna().any():
            raise ValueError("Input DataFrame contains invalid or NaT timestamps.")
        ts_idx = pd.DatetimeIndex(ts_series)
        if not ts_idx.is_monotonic_increasing:
            raise ValueError("Input DataFrame timestamps must be monotonically increasing.")
        if ts_idx.has_duplicates:
            raise ValueError("Input DataFrame timestamps must not contain duplicate values.")
        work_df["timestamps"] = ts_series

        # Exact lookback windowing (no off-by-one truncation)
        lookback = min(len(work_df), int(self.config.lookback_bars))
        x_df = work_df.iloc[-lookback:].reset_index(drop=True)
        x_timestamp = pd.Series(pd.to_datetime(x_df["timestamps"], utc=True))

        # Content digest across normalized OHLCV window + timestamps to prevent cache poisoning
        price_bytes = np.ascontiguousarray(
            x_df[["open", "high", "low", "close", "volume"]].to_numpy(dtype=np.float64)
        ).tobytes()
        ts_ns_bytes = np.ascontiguousarray(
            pd.DatetimeIndex(x_timestamp).as_unit("ns").asi8
        ).tobytes()
        content_digest = hashlib.sha256(price_bytes + ts_ns_bytes).hexdigest()

        # Calendar-aware future timestamps
        bar_delta = infer_bar_timedelta(x_timestamp)
        skip_hours = tuple(getattr(self.config, "skip_maintenance_hours", (21,)))
        skip_weekends = bool(getattr(self.config, "skip_weekends", True))
        y_index = generate_future_market_timestamps(
            last_ts=pd.Timestamp(x_timestamp.iloc[-1]),
            pred_len=pred_len,
            bar_delta=bar_delta,
            skip_maintenance_hours=skip_hours,
            skip_weekends=skip_weekends,
        )
        y_timestamp = pd.Series(y_index)

        # Deterministic disk cache lookup BEFORE load_model()
        cache_path = self._build_cache_path(
            ticker=ticker,
            last_ts=pd.Timestamp(x_timestamp.iloc[-1]),
            lookback=lookback,
            pred_len=pred_len,
            sample_count=sample_count,
            effective_seed=effective_seed,
            content_digest=content_digest,
        )

        all_paths: Optional[np.ndarray] = None
        if use_cache and cache_path.exists():
            try:
                loaded = np.load(cache_path, allow_pickle=False)
                if (
                    isinstance(loaded, np.ndarray)
                    and loaded.shape == (sample_count, pred_len, 4)
                    and np.isfinite(loaded).all()
                ):
                    all_paths = loaded.astype(np.float64, copy=False)
            except Exception:
                all_paths = None

        if all_paths is None:
            self.load_model()
            if self.model is not None:
                self.model.eval()
            if self.tokenizer is not None:
                self.tokenizer.eval()

            raw_paths = self._sample_paths(
                x_df=x_df,
                x_timestamp=x_timestamp,
                y_timestamp=y_timestamp,
                pred_len=pred_len,
                sample_count=sample_count,
                T=self.config.temperature,
                top_p=self.config.top_p,
                seed=effective_seed,
                use_kv_cache=use_kv_cache,
            )
            all_paths = np.asarray(raw_paths[:, :, :4], dtype=np.float64)
            if use_cache:
                self._save_paths_atomic(cache_path, all_paths)

        last_close = float(x_df["close"].iloc[-1])

        # Terminal close prices of all paths: shape (sample_count,)
        terminal_closes = all_paths[:, -1, 3]
        bullish_count = int(np.sum(terminal_closes > last_close))
        bearish_count = int(np.sum(terminal_closes < last_close))

        if bullish_count >= bearish_count:
            consensus_dir = "BULLISH"
            consensus_score = bullish_count / sample_count
        else:
            consensus_dir = "BEARISH"
            consensus_score = bearish_count / sample_count

        # Returns distribution
        returns_pct = (terminal_closes - last_close) / last_close * 100.0 if last_close > 0 else np.zeros_like(terminal_closes)
        expected_ret = float(np.mean(returns_pct))
        median_ret = float(np.median(returns_pct))

        p10 = float(np.percentile(terminal_closes, 10))
        p50 = float(np.percentile(terminal_closes, 50))
        p90 = float(np.percentile(terminal_closes, 90))

        # Enriched ATR / volatility / SNR / intrabar path extremes
        high_s = x_df["high"].astype(float)
        low_s = x_df["low"].astype(float)
        prev_close = x_df["close"].astype(float).shift(1)
        tr = np.maximum(
            high_s - low_s,
            np.maximum(
                (high_s - prev_close).abs().fillna(0.0),
                (low_s - prev_close).abs().fillna(0.0),
            ),
        )
        atr_14 = float(tr.tail(min(14, len(tr))).mean()) if len(tr) > 0 else 0.0
        volatility_pct = float((atr_14 / last_close) * 100.0) if last_close > 0 else 0.0

        eps = max(last_close * 1e-8, 1e-12)
        path_snr = float(abs(p50 - last_close) / max(abs(p90 - p10), eps))

        path_min_lows = np.min(all_paths[:, :, 2], axis=1)
        path_max_highs = np.max(all_paths[:, :, 1], axis=1)
        intra_min_low_p10 = float(np.percentile(path_min_lows, 10))
        intra_max_high_p90 = float(np.percentile(path_max_highs, 90))

        # Suggested Bracket levels
        entry = last_close
        use_atr_stop_bounds = bool(getattr(self.config, "use_atr_stop_bounds", True))
        if use_atr_stop_bounds and atr_14 > 0.0:
            min_mult = float(getattr(self.config, "min_atr_stop_mult", getattr(self.config, "min_stop_atr_mult", 1.0)))
            max_mult = float(getattr(self.config, "max_stop_atr_mult", 3.0))
            if consensus_dir == "BULLISH":
                raw_dist = max(0.0, entry - intra_min_low_p10)
                risk_dist = float(np.clip(raw_dist, min_mult * atr_14, max_mult * atr_14))
                stop_loss = entry - risk_dist
                tp1 = entry + risk_dist * 2.0
                tp2 = entry + risk_dist * 3.0
                tp3 = max(p90, entry + risk_dist * 4.0)
            else:
                raw_dist = max(0.0, intra_max_high_p90 - entry)
                risk_dist = float(np.clip(raw_dist, min_mult * atr_14, max_mult * atr_14))
                stop_loss = entry + risk_dist
                tp1 = entry - risk_dist * 2.0
                tp2 = entry - risk_dist * 3.0
                tp3 = min(p10, entry - risk_dist * 4.0)
        else:
            if consensus_dir == "BULLISH":
                stop_loss = p10 if p10 < entry else entry * 0.99
                risk_dist = entry - stop_loss
                tp1 = entry + risk_dist * 2.0
                tp2 = entry + risk_dist * 3.0
                tp3 = max(p90, entry + risk_dist * 4.0)
            else:
                stop_loss = p90 if p90 > entry else entry * 1.01
                risk_dist = stop_loss - entry
                tp1 = entry - risk_dist * 2.0
                tp2 = entry - risk_dist * 3.0
                tp3 = min(p10, entry - risk_dist * 4.0)

        stop_distance_pct = float(abs(entry - stop_loss) / entry * 100.0) if entry > 0 else 0.0

        # Cost & net expected return telemetry
        override_spread_pct = getattr(self.config, "default_estimated_cost_pct", None)
        if override_spread_pct is not None:
            spread_pct = float(override_spread_pct)
        elif "spread" in x_df.columns:
            spread_series = pd.to_numeric(x_df["spread"], errors="coerce").dropna()
            spread_series = spread_series[spread_series >= 0.0]
            if not spread_series.empty and last_close > 0:
                med_spread = float(spread_series.tail(min(14, len(spread_series))).median())
                spread_pct = float(med_spread / last_close * 100.0)
            else:
                spread_pct = _default_spread_pct_for_ticker(ticker)
        else:
            spread_pct = _default_spread_pct_for_ticker(ticker)

        slippage_rt_pct = 2.0 * float(getattr(self.config, "estimated_slippage_bps", 1.0)) / 100.0
        comm_rt_pct = 2.0 * float(getattr(self.config, "estimated_commission_bps", 0.0)) / 100.0
        estimated_cost_pct = float(spread_pct + slippage_rt_pct + comm_rt_pct)

        directional_expected_ret = expected_ret if consensus_dir == "BULLISH" else -expected_ret
        net_expected_return_pct = float(directional_expected_ret - estimated_cost_pct)

        min_path_snr = float(getattr(self.config, "min_path_snr", 0.0))
        min_net_ret = float(getattr(self.config, "min_net_expected_return_pct", -1e9))
        passes_filter = (
            (consensus_score >= self.config.min_consensus_pct)
            and (path_snr >= min_path_snr)
            and (net_expected_return_pct >= min_net_ret)
        )

        # Build median path dataframe indexed by calendar-aware y_timestamp
        median_path_vals = np.median(all_paths, axis=0)
        median_df = pd.DataFrame(
            median_path_vals[:, :4],
            columns=["open", "high", "low", "close"],
            index=pd.DatetimeIndex(y_timestamp, name="timestamp"),
        )

        close_paths = all_paths[:, :, 3]
        mean_path = np.mean(close_paths, axis=0).astype(float).tolist()
        p10_path = np.percentile(close_paths, 10, axis=0).astype(float).tolist()
        p50_path = np.percentile(close_paths, 50, axis=0).astype(float).tolist()
        p90_path = np.percentile(close_paths, 90, axis=0).astype(float).tolist()
        last_ts_iso = pd.Timestamp(x_timestamp.iloc[-1]).isoformat()

        return ForecastConsensus(
            ticker=ticker,
            last_close=last_close,
            consensus_direction=consensus_dir,
            consensus_score=consensus_score,
            bullish_paths=bullish_count,
            bearish_paths=bearish_count,
            total_paths=sample_count,
            passes_filter=passes_filter,
            expected_return_pct=expected_ret,
            median_return_pct=median_ret,
            p10_price=p10,
            p50_price=p50,
            p90_price=p90,
            suggested_entry=entry,
            suggested_stop_loss=stop_loss,
            suggested_tp1=tp1,
            suggested_tp2=tp2,
            suggested_tp3=tp3,
            median_path=median_df,
            all_paths=all_paths,
            atr_14=atr_14,
            volatility_pct=volatility_pct,
            path_snr=path_snr,
            intra_min_low_p10=intra_min_low_p10,
            intra_max_high_p90=intra_max_high_p90,
            stop_distance_pct=stop_distance_pct,
            estimated_cost_pct=estimated_cost_pct,
            net_expected_return_pct=net_expected_return_pct,
            seed=effective_seed,
            timestamp=last_ts_iso,
            sample_count=sample_count,
            pred_len=pred_len,
            bullish_count=bullish_count,
            bearish_count=bearish_count,
            mean_path=mean_path,
            p10_path=p10_path,
            p50_path=p50_path,
            p90_path=p90_path,
        )

    def _sample_paths(
        self,
        x_df: pd.DataFrame,
        x_timestamp: pd.Series,
        y_timestamp: pd.Series,
        pred_len: int,
        sample_count: int,
        T: float = 1.0,
        top_p: float = 0.9,
        seed: Optional[int] = None,
        use_kv_cache: Optional[bool] = None,
    ) -> np.ndarray:
        """Execute autoregressive Monte Carlo sampling returning all individual trajectories."""
        x_time_df = calc_time_stamps(pd.Series(x_timestamp))
        y_time_df = calc_time_stamps(pd.Series(y_timestamp))

        price_cols = ["open", "high", "low", "close"]
        vol_col = "volume"
        amt_vol = "amount"

        x = x_df[price_cols + [vol_col, amt_vol]].values.astype(np.float32)
        x_stamp = x_time_df.values.astype(np.float32)
        y_stamp = y_time_df.values.astype(np.float32)

        x_mean, x_std = np.mean(x, axis=0), np.std(x, axis=0)
        x_norm = (x - x_mean) / (x_std + 1e-5)
        x_norm = np.clip(x_norm, -self.predictor.clip, self.predictor.clip)

        x_tensor = torch.from_numpy(np.array([x_norm]).astype(np.float32)).to(self.device)
        x_stamp_tensor = torch.from_numpy(np.array([x_stamp]).astype(np.float32)).to(self.device)
        y_stamp_tensor = torch.from_numpy(np.array([y_stamp]).astype(np.float32)).to(self.device)

        resolved_kv_cache = bool(
            getattr(self.config, "use_kv_cache", True) if use_kv_cache is None else use_kv_cache
        )

        def _invoke() -> np.ndarray:
            return self._raw_autoregressive_sample(
                tokenizer=self.tokenizer,
                model=self.model,
                x=x_tensor,
                x_stamp=x_stamp_tensor,
                y_stamp=y_stamp_tensor,
                max_context=self.predictor.max_context,
                pred_len=pred_len,
                clip=self.predictor.clip,
                T=T,
                top_k=0,
                top_p=top_p,
                sample_count=sample_count,
                use_kv_cache=resolved_kv_cache,
            )

        if seed is not None:
            devices: List[Any] = [] if self.device == "cpu" else [self.device]
            with torch.random.fork_rng(devices=devices):
                torch.manual_seed(int(seed))
                if torch.cuda.is_available() and self.device != "cpu":
                    torch.cuda.manual_seed_all(int(seed))
                paths = _invoke()
        else:
            paths = _invoke()

        real_paths = paths * (x_std + 1e-5) + x_mean
        return real_paths

    def _raw_autoregressive_sample(
        self,
        tokenizer,
        model,
        x,
        x_stamp,
        y_stamp,
        max_context,
        pred_len,
        clip,
        T,
        top_k,
        top_p,
        sample_count,
        use_kv_cache: bool = True,
        return_debug: bool = False,
        forced_tokens: Optional[Tuple[torch.Tensor, torch.Tensor]] = None,
    ) -> Any:
        """
        Autoregressive sampling loop returning (sample_count, pred_len, num_features).
        Uses prefix-shared KV-cached decoding when prefix_len + pred_len - 1 <= max_context
        and model is in eval() mode; falls back cleanly to uncached sliding-window decoding otherwise.
        """
        initial_seq_len = x.shape[1]
        prefix_len = min(initial_seq_len, max_context)
        can_kv_cache = (
            bool(use_kv_cache)
            and (not model.training)
            and (not tokenizer.training)
            and (prefix_len + pred_len - 1 <= max_context)
        )

        if can_kv_cache:
            return self._raw_autoregressive_sample_kv_cached(
                tokenizer=tokenizer,
                model=model,
                x=x,
                x_stamp=x_stamp,
                y_stamp=y_stamp,
                max_context=max_context,
                pred_len=pred_len,
                T=T,
                top_k=top_k,
                top_p=top_p,
                sample_count=sample_count,
                return_debug=return_debug,
                forced_tokens=forced_tokens,
            )

        return self._raw_autoregressive_sample_uncached(
            tokenizer=tokenizer,
            model=model,
            x=x,
            x_stamp=x_stamp,
            y_stamp=y_stamp,
            max_context=max_context,
            pred_len=pred_len,
            T=T,
            top_k=top_k,
            top_p=top_p,
            sample_count=sample_count,
            return_debug=return_debug,
            forced_tokens=forced_tokens,
        )

    def _raw_autoregressive_sample_kv_cached(
        self,
        tokenizer,
        model,
        x,
        x_stamp,
        y_stamp,
        max_context,
        pred_len,
        T,
        top_k,
        top_p,
        sample_count,
        return_debug: bool = False,
        forced_tokens: Optional[Tuple[torch.Tensor, torch.Tensor]] = None,
    ) -> Any:
        """Prefix-shared KV-cached autoregressive decoding (mathematically equivalent to uncached)."""
        device = x.device
        with torch.no_grad():
            # Encode historical context ONCE at batch=1
            x_token = tokenizer.encode(x, half=True)
            initial_seq_len = x.shape[1]
            prefix_len = min(initial_seq_len, max_context)
            total_seq_len = initial_seq_len + pred_len

            s1_prefix = x_token[0][:, -prefix_len:]
            s2_prefix = x_token[1][:, -prefix_len:]
            stamp_prefix = x_stamp[:, -prefix_len:, :]

            n_layers = len(model.transformer)
            n_heads = model.n_heads
            head_dim = model.d_model // n_heads
            max_total_len = prefix_len + pred_len - 1

            # Precompute RoPE tables up to max_total_len using each layer's inv_freq
            # (All layers share identical head_dim; compute per-layer or cache distinct inv_freq)
            inv_freq = model.transformer[0].self_attn.rotary.inv_freq
            t_pos = torch.arange(max_total_len, device=device).type_as(inv_freq)
            freqs = torch.einsum("i,j->ij", t_pos, inv_freq)
            emb = torch.cat((freqs, freqs), dim=-1).to(device)
            cos_table = emb.cos()[None, None, :, :]
            sin_table = emb.sin()[None, None, :, :]

            k_caches = [
                torch.empty((sample_count, n_heads, max_total_len, head_dim), dtype=torch.float32, device=device)
                for _ in range(n_layers)
            ]
            v_caches = [
                torch.empty((sample_count, n_heads, max_total_len, head_dim), dtype=torch.float32, device=device)
                for _ in range(n_layers)
            ]
            ctx_buf = torch.empty((sample_count, prefix_len + pred_len, model.d_model), dtype=torch.float32, device=device)

            # 1. Prefill at batch=1 across the shared historical prefix
            x_in = model.embedding([s1_prefix, s2_prefix]) + model.time_emb(stamp_prefix)
            x_in = model.token_drop(x_in)

            for li, layer in enumerate(model.transformer):
                residual = x_in
                h = layer.norm1(x_in)
                attn = layer.self_attn
                q = attn.q_proj(h).view(1, prefix_len, n_heads, head_dim).transpose(1, 2)
                k = attn.k_proj(h).view(1, prefix_len, n_heads, head_dim).transpose(1, 2)
                v = attn.v_proj(h).view(1, prefix_len, n_heads, head_dim).transpose(1, 2)
                q, k = attn.rotary(q, k)

                k_caches[li][:, :, :prefix_len, :] = k.expand(sample_count, -1, -1, -1)
                v_caches[li][:, :, :prefix_len, :] = v.expand(sample_count, -1, -1, -1)

                attn_out = F.scaled_dot_product_attention(
                    q, k, v, attn_mask=None, dropout_p=0.0, is_causal=True
                )
                attn_out = attn_out.transpose(1, 2).contiguous().view(1, prefix_len, model.d_model)
                x_in = residual + attn.resid_dropout(attn.out_proj(attn_out))
                x_in = x_in + layer.ffn(layer.norm2(x_in))

            ctx_pre = model.norm(x_in)  # [1, prefix_len, d_model]
            ctx_buf[:, :prefix_len, :] = ctx_pre.expand(sample_count, -1, -1)

            generated_pre = torch.empty((sample_count, pred_len), dtype=torch.long, device=device)
            generated_post = torch.empty((sample_count, pred_len), dtype=torch.long, device=device)
            s1_logits_steps: List[torch.Tensor] = []
            s2_logits_steps: List[torch.Tensor] = []

            sample_pre = None
            sample_post = None

            # 2. Incremental decode loop
            for i in range(pred_len):
                if i == 0:
                    s1_logits = model.head(ctx_pre[:, -1, :]).expand(sample_count, -1)
                else:
                    pos = prefix_len + i - 1
                    stamp_step = y_stamp[:, i - 1 : i, :].expand(sample_count, -1, -1)
                    x_step = model.embedding([sample_pre, sample_post]) + model.time_emb(stamp_step)
                    x_step = model.token_drop(x_step)

                    cos_p = cos_table[:, :, pos : pos + 1, :]
                    sin_p = sin_table[:, :, pos : pos + 1, :]

                    for li, layer in enumerate(model.transformer):
                        residual = x_step
                        h = layer.norm1(x_step)
                        attn = layer.self_attn
                        q = attn.q_proj(h).view(sample_count, 1, n_heads, head_dim).transpose(1, 2)
                        k = attn.k_proj(h).view(sample_count, 1, n_heads, head_dim).transpose(1, 2)
                        v = attn.v_proj(h).view(sample_count, 1, n_heads, head_dim).transpose(1, 2)

                        q = (q * cos_p) + (attn.rotary._rotate_half(q) * sin_p)
                        k = (k * cos_p) + (attn.rotary._rotate_half(k) * sin_p)

                        k_caches[li][:, :, pos : pos + 1, :] = k
                        v_caches[li][:, :, pos : pos + 1, :] = v

                        # is_causal MUST be False for single-query (q_len=1) incremental attention
                        attn_out = F.scaled_dot_product_attention(
                            q,
                            k_caches[li][:, :, : pos + 1, :],
                            v_caches[li][:, :, : pos + 1, :],
                            attn_mask=None,
                            dropout_p=0.0,
                            is_causal=False,
                        )
                        attn_out = attn_out.transpose(1, 2).contiguous().view(sample_count, 1, model.d_model)
                        x_step = residual + attn.resid_dropout(attn.out_proj(attn_out))
                        x_step = x_step + layer.ffn(layer.norm2(x_step))

                    ctx_step = model.norm(x_step)
                    ctx_buf[:, pos : pos + 1, :] = ctx_step
                    s1_logits = model.head(ctx_step[:, 0, :])

                if return_debug:
                    s1_logits_steps.append(s1_logits.detach().clone())

                if forced_tokens is not None:
                    sample_pre = forced_tokens[0][:, i : i + 1].to(device=device, dtype=torch.long)
                else:
                    sample_pre = sample_from_logits(
                        s1_logits, temperature=T, top_k=top_k, top_p=top_p, sample_logits=True
                    )

                # Dependency-aware s2 cross-attention over full context window
                cur_len = prefix_len + i
                ctx_win = ctx_buf[:, :cur_len, :]
                sibling_embed = model.embedding.emb_s1(sample_pre)
                attn_out_s2 = model.dep_layer.cross_attn(
                    query=sibling_embed, key=ctx_win, value=ctx_win, key_padding_mask=None
                )
                s2_logits = model.head.cond_forward(
                    model.dep_layer.norm(ctx_win[:, -1:, :] + attn_out_s2)
                ).squeeze(1)

                if return_debug:
                    s2_logits_steps.append(s2_logits.detach().clone())

                if forced_tokens is not None:
                    sample_post = forced_tokens[1][:, i : i + 1].to(device=device, dtype=torch.long)
                else:
                    sample_post = sample_from_logits(
                        s2_logits, temperature=T, top_k=top_k, top_p=top_p, sample_logits=True
                    )

                generated_pre[:, i] = sample_pre.squeeze(-1)
                generated_post[:, i] = sample_post.squeeze(-1)

            # Decode generated tokens back to feature space
            s1_hist = x_token[0].expand(sample_count, -1)
            s2_hist = x_token[1].expand(sample_count, -1)
            full_pre = torch.cat([s1_hist, generated_pre], dim=1)
            full_post = torch.cat([s2_hist, generated_post], dim=1)

            context_start = max(0, total_seq_len - max_context)
            input_tokens = [
                full_pre[:, context_start:total_seq_len].contiguous(),
                full_post[:, context_start:total_seq_len].contiguous(),
            ]
            z = tokenizer.decode(input_tokens, half=True)
            z = z.reshape(-1, sample_count, z.size(1), z.size(2))
            preds = z.cpu().numpy()
            out_paths = preds[0, :, -pred_len:, :]

        if return_debug:
            return out_paths, {
                "s1_logits": torch.stack(s1_logits_steps, dim=1),
                "s2_logits": torch.stack(s2_logits_steps, dim=1),
                "generated_pre": generated_pre.detach().clone(),
                "generated_post": generated_post.detach().clone(),
            }
        return out_paths

    def _raw_autoregressive_sample_uncached(
        self,
        tokenizer,
        model,
        x,
        x_stamp,
        y_stamp,
        max_context,
        pred_len,
        T,
        top_k,
        top_p,
        sample_count,
        return_debug: bool = False,
        forced_tokens: Optional[Tuple[torch.Tensor, torch.Tensor]] = None,
    ) -> Any:
        """Uncached full-recomputation autoregressive loop (fallback for sliding window eviction)."""
        with torch.no_grad():
            x_token_b1 = tokenizer.encode(x, half=True)
            initial_seq_len = x.shape[1]
            total_seq_len = initial_seq_len + pred_len

            full_stamp = torch.cat([x_stamp, y_stamp], dim=1).repeat_interleave(sample_count, dim=0)

            pre_buffer = torch.empty((x.shape[0] * sample_count, max_context), dtype=torch.long, device=self.device)
            post_buffer = torch.empty((x.shape[0] * sample_count, max_context), dtype=torch.long, device=self.device)

            x_token = [token.repeat_interleave(sample_count, dim=0) for token in x_token_b1]

            if initial_seq_len <= max_context:
                pre_buffer[:, :initial_seq_len] = x_token[0]
                post_buffer[:, :initial_seq_len] = x_token[1]
            else:
                pre_buffer[:, :] = x_token[0][:, -max_context:]
                post_buffer[:, :] = x_token[1][:, -max_context:]

            generated_pre = torch.empty((x.shape[0] * sample_count, pred_len), dtype=torch.long, device=self.device)
            generated_post = torch.empty((x.shape[0] * sample_count, pred_len), dtype=torch.long, device=self.device)
            s1_logits_steps: List[torch.Tensor] = []
            s2_logits_steps: List[torch.Tensor] = []

            for i in range(pred_len):
                current_seq_len = initial_seq_len + i
                window_len = min(current_seq_len, max_context)

                if current_seq_len <= max_context:
                    input_tokens = [
                        pre_buffer[:, :window_len],
                        post_buffer[:, :window_len],
                    ]
                else:
                    input_tokens = [pre_buffer, post_buffer]

                context_end = current_seq_len
                context_start = max(0, context_end - max_context)
                current_stamp = full_stamp[:, context_start:context_end, :].contiguous()

                s1_logits, context = model.decode_s1(input_tokens[0], input_tokens[1], current_stamp)
                s1_logits = s1_logits[:, -1, :]
                if return_debug:
                    s1_logits_steps.append(s1_logits.detach().clone())

                if forced_tokens is not None:
                    sample_pre = forced_tokens[0][:, i : i + 1].to(device=self.device, dtype=torch.long)
                else:
                    sample_pre = sample_from_logits(
                        s1_logits, temperature=T, top_k=top_k, top_p=top_p, sample_logits=True
                    )

                s2_logits = model.decode_s2(context, sample_pre)
                s2_logits = s2_logits[:, -1, :]
                if return_debug:
                    s2_logits_steps.append(s2_logits.detach().clone())

                if forced_tokens is not None:
                    sample_post = forced_tokens[1][:, i : i + 1].to(device=self.device, dtype=torch.long)
                else:
                    sample_post = sample_from_logits(
                        s2_logits, temperature=T, top_k=top_k, top_p=top_p, sample_logits=True
                    )

                generated_pre[:, i] = sample_pre.squeeze(-1)
                generated_post[:, i] = sample_post.squeeze(-1)

                if current_seq_len < max_context:
                    pre_buffer[:, current_seq_len] = sample_pre.squeeze(-1)
                    post_buffer[:, current_seq_len] = sample_post.squeeze(-1)
                else:
                    pre_buffer.copy_(torch.roll(pre_buffer, shifts=-1, dims=1))
                    post_buffer.copy_(torch.roll(post_buffer, shifts=-1, dims=1))
                    pre_buffer[:, -1] = sample_pre.squeeze(-1)
                    post_buffer[:, -1] = sample_post.squeeze(-1)

            full_pre = torch.cat([x_token[0], generated_pre], dim=1)
            full_post = torch.cat([x_token[1], generated_post], dim=1)

            context_start = max(0, total_seq_len - max_context)
            input_tokens = [
                full_pre[:, context_start:total_seq_len].contiguous(),
                full_post[:, context_start:total_seq_len].contiguous(),
            ]
            z = tokenizer.decode(input_tokens, half=True)
            z = z.reshape(-1, sample_count, z.size(1), z.size(2))
            preds = z.cpu().numpy()
            out_paths = preds[0, :, -pred_len:, :]

        if return_debug:
            return out_paths, {
                "s1_logits": torch.stack(s1_logits_steps, dim=1),
                "s2_logits": torch.stack(s2_logits_steps, dim=1),
                "generated_pre": generated_pre.detach().clone(),
                "generated_post": generated_post.detach().clone(),
            }
        return out_paths
