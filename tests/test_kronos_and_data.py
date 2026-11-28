"""
Comprehensive 100% offline unit tests for Milestone M1:
- Kronos KV-cache logit/path equivalence & sliding-window fallback
- Deterministic seeding & exact lookback windowing
- Gap-aware calendar timestamp inference & generation
- Deterministic disk path caching & key isolation
- Enriched ForecastConsensus telemetry & legacy backwards compatibility
- Dukascopy V1 BID+ASK data loader, UTC enforcement, alignment & validation
"""

from __future__ import annotations

import os
import sys
import tempfile
import threading
import unittest
from datetime import datetime, timedelta, timezone
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pandas as pd
import torch

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

VENDOR_KRONOS = ROOT / "vendor" / "Kronos"
if str(VENDOR_KRONOS) not in sys.path:
    sys.path.insert(0, str(VENDOR_KRONOS))

from config.settings import KronosConfig
from dukascopy_python import Candle, OfferSide, TimeUnit
from model.kronos import Kronos, KronosPredictor, KronosTokenizer
from modules.backtester.data_loader import (
    ensure_utc_datetime,
    fetch_dukascopy_v1_chunked,
    generate_future_market_timestamps,
    infer_bar_timedelta,
    load_historical_data,
    merge_bid_ask_dataframes,
    read_cached_dataframe,
    resolve_dukascopy_instrument,
    validate_ohlcv_dataframe,
    write_cached_dataframe_atomic,
)
from modules.kronos_engine.forecaster import ForecastConsensus, KronosPathForecaster


def _make_market_df(
    n_bars: int = 40,
    end_utc: str = "2026-08-03 20:00:00+00:00",
    bar_delta: pd.Timedelta = pd.Timedelta(hours=1),
    with_spread: bool = True,
    base_price: float = 2400.0,
) -> pd.DataFrame:
    """Create a realistic UTC-indexed OHLCV DataFrame respecting 21:00 UTC rollover & weekends."""
    ts_list = []
    cur = pd.Timestamp(end_utc)
    if cur.tzinfo is None:
        cur = cur.tz_localize("UTC")
    else:
        cur = cur.tz_convert("UTC")

    while len(ts_list) < n_bars:
        wd = cur.day_of_week
        hr = cur.hour
        if not (wd == 5 or (wd == 4 and hr >= 21) or (wd == 6 and hr < 22) or hr == 21):
            ts_list.append(cur)
        cur = cur - bar_delta

    idx = pd.DatetimeIndex(reversed(ts_list), tz="UTC", name="timestamp")
    rng = np.random.default_rng(101)
    rets = rng.normal(0.0002, 0.0015, size=n_bars)
    closes = base_price * np.exp(np.cumsum(rets))
    opens = np.roll(closes, 1)
    opens[0] = base_price
    wicks = np.abs(rng.normal(0.0005, 0.0004, size=n_bars)) * closes
    highs = np.maximum(opens, closes) + wicks
    lows = np.maximum(1e-4, np.minimum(opens, closes) - wicks)
    vols = rng.uniform(500.0, 2000.0, size=n_bars)

    data = {
        "open": opens,
        "high": highs,
        "low": lows,
        "close": closes,
        "volume": vols,
    }
    if with_spread:
        data["spread"] = np.full(n_bars, base_price * 0.0002)
    return pd.DataFrame(data, index=idx)


def _make_candles_from_timestamps(
    timestamps: pd.DatetimeIndex,
    base_price: float = 2400.0,
    spread: float = 0.4,
    is_ask: bool = False,
) -> list[Candle]:
    candles = []
    shift = spread if is_ask else 0.0
    for i, ts in enumerate(timestamps):
        px = base_price + 0.25 * np.sin(i * 0.2) + shift
        candles.append(
            Candle(
                timestamp=ts.to_pydatetime(),
                open=round(px, 5),
                high=round(px + 0.6, 5),
                low=round(px - 0.5, 5),
                close=round(px + 0.1, 5),
                volume=100.0 + i,
                time_unit=TimeUnit.HOUR,
                interval=1,
            )
        )
    return candles


class TestKronosAndData(unittest.TestCase):
    tiny_tok: KronosTokenizer
    tiny_model: Kronos
    tiny_pred: KronosPredictor

    @classmethod
    def setUpClass(cls) -> None:
        torch.manual_seed(777)
        cls.tiny_tok = KronosTokenizer(
            d_in=6,
            d_model=32,
            n_heads=4,
            ff_dim=64,
            n_enc_layers=2,
            n_dec_layers=2,
            ffn_dropout_p=0.0,
            attn_dropout_p=0.0,
            resid_dropout_p=0.0,
            s1_bits=4,
            s2_bits=4,
            beta=0.05,
            gamma0=1.0,
            gamma=1.0,
            zeta=0.05,
            group_size=4,
        ).eval()
        cls.tiny_model = Kronos(
            s1_bits=4,
            s2_bits=4,
            n_layers=2,
            d_model=32,
            n_heads=4,
            ff_dim=64,
            ffn_dropout_p=0.0,
            attn_dropout_p=0.0,
            resid_dropout_p=0.0,
            token_dropout_p=0.0,
            learn_te=True,
        ).eval()
        cls.tiny_pred = KronosPredictor(
            model=cls.tiny_model,
            tokenizer=cls.tiny_tok,
            device="cpu",
            max_context=64,
            clip=5.0,
        )

    def _make_offline_forecaster(
        self,
        cache_dir: Path | None = None,
        lookback_bars: int = 32,
        pred_len: int = 8,
        sample_count: int = 6,
    ) -> KronosPathForecaster:
        cfg = KronosConfig(
            lookback_bars=lookback_bars,
            pred_len=pred_len,
            sample_count=sample_count,
            temperature=1.0,
            top_p=0.9,
        )
        if cache_dir is not None:
            if hasattr(cfg, "forecast_cache_dir"):
                cfg.forecast_cache_dir = Path(cache_dir)
            else:
                cfg.cache_dir = str(cache_dir)
        forecaster = KronosPathForecaster(config=cfg)
        forecaster.model = self.tiny_model
        forecaster.tokenizer = self.tiny_tok
        forecaster.predictor = self.tiny_pred
        forecaster.load_model = lambda: None  # type: ignore[method-assign]
        return forecaster

    def test_kv_cache_logit_and_path_equivalence(self) -> None:
        forecaster = self._make_offline_forecaster()
        torch.manual_seed(99)

        # Case 1: seq_len=24, pred_len=8, max_context=64 (KV-cache active: 24 + 8 - 1 <= 64)
        sample_count, pred_len, seq_len, max_context = 6, 8, 24, 64
        x = torch.randn(1, seq_len, 6)
        x_stamp = torch.zeros(1, seq_len, 5)
        x_stamp[:, :, 1] = torch.arange(seq_len) % 24
        x_stamp[:, :, 3] = 3
        x_stamp[:, :, 4] = 8
        y_stamp = torch.zeros(1, pred_len, 5)
        y_stamp[:, :, 1] = (torch.arange(pred_len) + seq_len) % 24
        y_stamp[:, :, 3] = 4
        y_stamp[:, :, 4] = 8

        # Conditioned forced-token logit equivalence across every step
        forced_pre = torch.randint(0, 16, (sample_count, pred_len))
        forced_post = torch.randint(0, 16, (sample_count, pred_len))

        paths_kv, dbg_kv = forecaster._raw_autoregressive_sample(
            tokenizer=self.tiny_tok,
            model=self.tiny_model,
            x=x,
            x_stamp=x_stamp,
            y_stamp=y_stamp,
            max_context=max_context,
            pred_len=pred_len,
            clip=5.0,
            T=1.0,
            top_k=0,
            top_p=0.9,
            sample_count=sample_count,
            use_kv_cache=True,
            return_debug=True,
            forced_tokens=(forced_pre, forced_post),
        )
        paths_uncached, dbg_uncached = forecaster._raw_autoregressive_sample(
            tokenizer=self.tiny_tok,
            model=self.tiny_model,
            x=x,
            x_stamp=x_stamp,
            y_stamp=y_stamp,
            max_context=max_context,
            pred_len=pred_len,
            clip=5.0,
            T=1.0,
            top_k=0,
            top_p=0.9,
            sample_count=sample_count,
            use_kv_cache=False,
            return_debug=True,
            forced_tokens=(forced_pre, forced_post),
        )

        self.assertTrue(
            torch.allclose(dbg_kv["s1_logits"], dbg_uncached["s1_logits"], atol=1e-4, rtol=1e-4),
            f"s1_logits max diff={(dbg_kv['s1_logits'] - dbg_uncached['s1_logits']).abs().max().item()}",
        )
        self.assertTrue(
            torch.allclose(dbg_kv["s2_logits"], dbg_uncached["s2_logits"], atol=1e-4, rtol=1e-4),
            f"s2_logits max diff={(dbg_kv['s2_logits'] - dbg_uncached['s2_logits']).abs().max().item()}",
        )
        self.assertTrue(np.allclose(paths_kv, paths_uncached, atol=1e-5, rtol=1e-5))

        # Seeded stochastic rollout parity
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(1234)
            roll_kv, roll_dbg_kv = forecaster._raw_autoregressive_sample(
                tokenizer=self.tiny_tok,
                model=self.tiny_model,
                x=x,
                x_stamp=x_stamp,
                y_stamp=y_stamp,
                max_context=max_context,
                pred_len=pred_len,
                clip=5.0,
                T=1.0,
                top_k=0,
                top_p=0.9,
                sample_count=sample_count,
                use_kv_cache=True,
                return_debug=True,
            )
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(1234)
            roll_uc, roll_dbg_uc = forecaster._raw_autoregressive_sample(
                tokenizer=self.tiny_tok,
                model=self.tiny_model,
                x=x,
                x_stamp=x_stamp,
                y_stamp=y_stamp,
                max_context=max_context,
                pred_len=pred_len,
                clip=5.0,
                T=1.0,
                top_k=0,
                top_p=0.9,
                sample_count=sample_count,
                use_kv_cache=False,
                return_debug=True,
            )
        self.assertTrue(torch.equal(roll_dbg_kv["generated_pre"], roll_dbg_uc["generated_pre"]))
        self.assertTrue(torch.equal(roll_dbg_kv["generated_post"], roll_dbg_uc["generated_post"]))
        self.assertTrue(np.allclose(roll_kv, roll_uc, atol=1e-5, rtol=1e-5))

        # Case 2: Sliding window fallback when seq_len + pred_len - 1 > max_context (60 + 8 - 1 = 67 > 64)
        seq_long = 60
        x_long = torch.randn(1, seq_long, 6)
        x_stamp_long = torch.zeros(1, seq_long, 5)
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(1234)
            sw_auto = forecaster._raw_autoregressive_sample(
                tokenizer=self.tiny_tok,
                model=self.tiny_model,
                x=x_long,
                x_stamp=x_stamp_long,
                y_stamp=y_stamp,
                max_context=max_context,
                pred_len=pred_len,
                clip=5.0,
                T=1.0,
                top_k=0,
                top_p=0.9,
                sample_count=sample_count,
                use_kv_cache=True,
            )
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(1234)
            sw_uc = forecaster._raw_autoregressive_sample(
                tokenizer=self.tiny_tok,
                model=self.tiny_model,
                x=x_long,
                x_stamp=x_stamp_long,
                y_stamp=y_stamp,
                max_context=max_context,
                pred_len=pred_len,
                clip=5.0,
                T=1.0,
                top_k=0,
                top_p=0.9,
                sample_count=sample_count,
                use_kv_cache=False,
            )
        self.assertTrue(np.array_equal(sw_auto, sw_uc))

    def test_deterministic_seeding_reproducibility(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            forecaster = self._make_offline_forecaster(cache_dir=Path(tmpdir))
            df = _make_market_df(n_bars=40)

            f1 = forecaster.run_100_paths("XAUUSD", df=df, sample_count=6, pred_len=8, seed=42, use_cache=False)
            f2 = forecaster.run_100_paths("XAUUSD", df=df, sample_count=6, pred_len=8, seed=42, use_cache=False)
            f3 = forecaster.run_100_paths("XAUUSD", df=df, sample_count=6, pred_len=8, seed=43, use_cache=False)

            self.assertEqual(f1.seed, 42)
            self.assertTrue(np.array_equal(f1.all_paths, f2.all_paths))
            self.assertEqual(f1.consensus_score, f2.consensus_score)
            self.assertEqual(f1.suggested_stop_loss, f2.suggested_stop_loss)
            self.assertFalse(np.array_equal(f1.all_paths, f3.all_paths))

    def test_exact_lookback_windowing_no_off_by_one(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            forecaster = self._make_offline_forecaster(cache_dir=Path(tmpdir), lookback_bars=32)
            captured_lengths: list[int] = []
            captured_first_closes: list[float] = []
            captured_last_closes: list[float] = []

            orig_sample = forecaster._sample_paths

            def spy_sample_paths(x_df, *args, **kwargs):
                captured_lengths.append(len(x_df))
                captured_first_closes.append(float(x_df["close"].iloc[0]))
                captured_last_closes.append(float(x_df["close"].iloc[-1]))
                return orig_sample(x_df, *args, **kwargs)

            forecaster._sample_paths = spy_sample_paths  # type: ignore[method-assign]

            df_exact = _make_market_df(n_bars=32)
            forecaster.run_100_paths("XAUUSD", df=df_exact, sample_count=4, pred_len=4, seed=1, use_cache=False)
            self.assertEqual(captured_lengths[-1], 32)
            self.assertEqual(captured_first_closes[-1], float(df_exact["close"].iloc[0]))
            self.assertEqual(captured_last_closes[-1], float(df_exact["close"].iloc[-1]))

            df_longer = _make_market_df(n_bars=50)
            forecaster.run_100_paths("XAUUSD", df=df_longer, sample_count=4, pred_len=4, seed=2, use_cache=False)
            self.assertEqual(captured_lengths[-1], 32)
            self.assertEqual(captured_first_closes[-1], float(df_longer["close"].iloc[-32]))
            self.assertEqual(captured_last_closes[-1], float(df_longer["close"].iloc[-1]))

    def test_gap_aware_y_timestamp_generation(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            forecaster = self._make_offline_forecaster(cache_dir=Path(tmpdir))
            cases = [
                "2026-08-03 20:00:00+00:00",  # Mon before 2h rollover (21:00 UTC skipped)
                "2026-08-07 20:00:00+00:00",  # Fri before 50h weekend closure
                "2026-08-09 22:00:00+00:00",  # Sun immediately after 50h weekend gap
            ]
            for end_ts in cases:
                with self.subTest(end_ts=end_ts):
                    df = _make_market_df(n_bars=36, end_utc=end_ts)
                    fc = forecaster.run_100_paths("XAUUSD", df=df, sample_count=4, pred_len=6, seed=10, use_cache=False)
                    y_idx = fc.median_path.index
                    self.assertEqual(len(y_idx), 6)
                    self.assertEqual(str(y_idx.tz), "UTC")
                    self.assertNotIn(21, set(y_idx.hour))
                    self.assertNotIn(5, set(y_idx.dayofweek))  # No Saturdays
                    for ts in y_idx:
                        if ts.dayofweek == 6:
                            self.assertGreaterEqual(ts.hour, 22)
                        if ts.dayofweek == 4:
                            self.assertLess(ts.hour, 21)

                    # For Sun 22:00 UTC case, first future bar must be Sun 23:00 UTC (1h, not 50h!)
                    if end_ts.startswith("2026-08-09"):
                        self.assertEqual(y_idx[0], pd.Timestamp("2026-08-09 23:00:00+00:00"))
                    # For Fri 20:00 UTC case, first future bar must be Sun 22:00 UTC
                    if end_ts.startswith("2026-08-07"):
                        self.assertEqual(y_idx[0], pd.Timestamp("2026-08-09 22:00:00+00:00"))
                    # For Mon 20:00 UTC case, first future bar must be Mon 22:00 UTC
                    if end_ts.startswith("2026-08-03"):
                        self.assertEqual(y_idx[0], pd.Timestamp("2026-08-03 22:00:00+00:00"))

    def test_disk_path_cache_hit_miss_and_key_isolation(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            cache_dir = Path(tmpdir)
            forecaster = self._make_offline_forecaster(cache_dir=cache_dir, lookback_bars=32, pred_len=6, sample_count=5)
            df = _make_market_df(n_bars=40)

            sample_calls = 0
            orig_sample = forecaster._sample_paths

            def spy_sample(*args, **kwargs):
                nonlocal sample_calls
                sample_calls += 1
                return orig_sample(*args, **kwargs)

            forecaster._sample_paths = spy_sample  # type: ignore[method-assign]

            # Miss -> writes disk cache
            fc1 = forecaster.run_100_paths("XAUUSD", df=df, sample_count=5, pred_len=6, seed=7, use_cache=True)
            self.assertEqual(sample_calls, 1)
            self.assertEqual(len(list(cache_dir.glob("*.npy"))), 1)

            # Hit on fresh forecaster where load_model would explode if invoked
            hit_forecaster = self._make_offline_forecaster(cache_dir=cache_dir, lookback_bars=32, pred_len=6, sample_count=5)

            def fail_load():
                raise AssertionError("load_model() must be skipped on disk cache hit")

            hit_forecaster.load_model = fail_load  # type: ignore[method-assign]
            fc_hit = hit_forecaster.run_100_paths("XAUUSD", df=df, sample_count=5, pred_len=6, seed=7, use_cache=True)
            self.assertTrue(np.array_equal(fc1.all_paths, fc_hit.all_paths))

            # Identical call on spy forecaster does not increment sample_calls
            forecaster.run_100_paths("XAUUSD", df=df, sample_count=5, pred_len=6, seed=7, use_cache=True)
            self.assertEqual(sample_calls, 1)

            # Key isolation checks: every key dimension triggers a miss
            expected_calls = 1
            # 1) ticker
            forecaster.run_100_paths("EURUSD", df=df, sample_count=5, pred_len=6, seed=7, use_cache=True)
            expected_calls += 1
            self.assertEqual(sample_calls, expected_calls)
            # 2) last_ts
            df_shifted = _make_market_df(n_bars=40, end_utc="2026-08-04 20:00:00+00:00")
            forecaster.run_100_paths("XAUUSD", df=df_shifted, sample_count=5, pred_len=6, seed=7, use_cache=True)
            expected_calls += 1
            self.assertEqual(sample_calls, expected_calls)
            # 3) lookback_bars
            forecaster.config.lookback_bars = 24
            forecaster.run_100_paths("XAUUSD", df=df, sample_count=5, pred_len=6, seed=7, use_cache=True)
            expected_calls += 1
            self.assertEqual(sample_calls, expected_calls)
            forecaster.config.lookback_bars = 32
            # 4) pred_len
            forecaster.run_100_paths("XAUUSD", df=df, sample_count=5, pred_len=8, seed=7, use_cache=True)
            expected_calls += 1
            self.assertEqual(sample_calls, expected_calls)
            # 5) sample_count
            forecaster.run_100_paths("XAUUSD", df=df, sample_count=7, pred_len=6, seed=7, use_cache=True)
            expected_calls += 1
            self.assertEqual(sample_calls, expected_calls)
            # 6) temperature
            forecaster.config.temperature = 0.8
            forecaster.run_100_paths("XAUUSD", df=df, sample_count=5, pred_len=6, seed=7, use_cache=True)
            expected_calls += 1
            self.assertEqual(sample_calls, expected_calls)
            forecaster.config.temperature = 1.0
            # 7) top_p
            forecaster.config.top_p = 0.85
            forecaster.run_100_paths("XAUUSD", df=df, sample_count=5, pred_len=6, seed=7, use_cache=True)
            expected_calls += 1
            self.assertEqual(sample_calls, expected_calls)
            forecaster.config.top_p = 0.9
            # 8) model_name
            forecaster.config.model_name = "NeoQuasar/Kronos-mini"
            forecaster.run_100_paths("XAUUSD", df=df, sample_count=5, pred_len=6, seed=7, use_cache=True)
            expected_calls += 1
            self.assertEqual(sample_calls, expected_calls)
            forecaster.config.model_name = "NeoQuasar/Kronos-base"
            # 9) seed
            forecaster.run_100_paths("XAUUSD", df=df, sample_count=5, pred_len=6, seed=8, use_cache=True)
            expected_calls += 1
            self.assertEqual(sample_calls, expected_calls)

    def test_forecast_consensus_telemetry_and_backwards_compat(self) -> None:
        # Legacy ForecastConsensus construction with only the original 20 fields
        legacy_fc = ForecastConsensus(
            ticker="EURUSD",
            last_close=1.085,
            consensus_direction="BULLISH",
            consensus_score=0.80,
            bullish_paths=80,
            bearish_paths=20,
            total_paths=100,
            passes_filter=True,
            expected_return_pct=0.4,
            median_return_pct=0.35,
            p10_price=1.081,
            p50_price=1.089,
            p90_price=1.094,
            suggested_entry=1.085,
            suggested_stop_loss=1.081,
            suggested_tp1=1.093,
            suggested_tp2=1.097,
            suggested_tp3=1.101,
            median_path=pd.DataFrame(),
            all_paths=np.zeros((10, 4, 4)),
        )
        self.assertEqual(legacy_fc.atr_14, 0.0)
        self.assertIsNone(legacy_fc.seed)

        # Live forecaster run with default KronosConfig() (no optional telemetry attributes)
        with tempfile.TemporaryDirectory() as tmpdir:
            legacy_cfg = KronosConfig()
            legacy_cfg.lookback_bars = 32
            forecaster = KronosPathForecaster(config=legacy_cfg)
            forecaster.model = self.tiny_model
            forecaster.tokenizer = self.tiny_tok
            forecaster.predictor = self.tiny_pred
            forecaster.load_model = lambda: None  # type: ignore[method-assign]

            df = _make_market_df(n_bars=40, with_spread=True)
            # Direct cache_dir via patch only if needed; here test use_cache=False so no cache write
            fc = forecaster.run_100_paths("XAUUSD", df=df, sample_count=6, pred_len=6, seed=55, use_cache=False)

            self.assertEqual(fc.all_paths.shape, (6, 6, 4))
            self.assertGreater(fc.atr_14, 0.0)
            self.assertGreater(fc.volatility_pct, 0.0)
            self.assertGreaterEqual(fc.path_snr, 0.0)
            self.assertLessEqual(fc.intra_min_low_p10, fc.intra_max_high_p90)
            self.assertGreater(fc.stop_distance_pct, 0.0)
            self.assertGreater(fc.estimated_cost_pct, 0.0)
            self.assertTrue(np.isfinite(fc.net_expected_return_pct))
            self.assertEqual(fc.seed, 55)

    def test_utc_datetime_enforcement(self) -> None:
        with self.assertRaises(ValueError):
            ensure_utc_datetime(datetime(2024, 3, 1, 12, 0))
        with self.assertRaises(ValueError):
            ensure_utc_datetime("2024-03-01 12:00:00")
        with self.assertRaises(ValueError):
            ensure_utc_datetime(pd.Timestamp("2024-03-01 12:00:00"))

        plus_six = timezone(timedelta(hours=6))
        converted = ensure_utc_datetime(datetime(2024, 3, 1, 6, 0, tzinfo=plus_six))
        self.assertEqual(converted, datetime(2024, 3, 1, 0, 0, tzinfo=timezone.utc))

        # load_historical_data rejects naive bounds and returns UTC DatetimeIndex
        with self.assertRaises(ValueError):
            load_historical_data("XAUUSD", datetime(2024, 3, 1), datetime(2024, 3, 5, tzinfo=timezone.utc), use_cache=False)

        with patch("modules.backtester.data_loader.dukascopy_python.fetch_candles", side_effect=ConnectionError("offline")), \
                patch("modules.backtester.data_loader.time.sleep"):
            df = load_historical_data(
                "XAUUSD",
                datetime(2024, 3, 1, 0, 0, tzinfo=timezone.utc),
                datetime(2024, 3, 3, 0, 0, tzinfo=timezone.utc),
                use_cache=False,
                allow_synthetic=True,
            )
            self.assertEqual(str(df.index.tz), "UTC")
            self.assertTrue(df.index.is_monotonic_increasing)
            self.assertEqual(df.index.name, "timestamp")

    def test_allow_synthetic_false_raises_runtime_error(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            start = datetime(2024, 3, 1, 0, 0, tzinfo=timezone.utc)
            end = datetime(2024, 3, 5, 0, 0, tzinfo=timezone.utc)

            with patch("modules.backtester.data_loader.dukascopy_python.fetch_candles", side_effect=ConnectionError("network down")), \
                    patch("modules.backtester.data_loader.time.sleep"):
                with self.assertRaises(RuntimeError):
                    load_historical_data(
                        "XAUUSD", start, end, use_cache=False, allow_synthetic=False, cache_dir=Path(tmpdir)
                    )

                synth_df = load_historical_data(
                    "XAUUSD", start, end, use_cache=False, allow_synthetic=True, cache_dir=Path(tmpdir)
                )
                self.assertTrue(synth_df.attrs.get("is_synthetic") is True)
                self.assertEqual(list(Path(tmpdir).iterdir()), [])

            with patch("modules.backtester.data_loader.dukascopy_python.fetch_candles", return_value=[]), \
                    patch("modules.backtester.data_loader.time.sleep"):
                with self.assertRaises(RuntimeError):
                    load_historical_data(
                        "XAUUSD", start, end, use_cache=False, allow_synthetic=False, cache_dir=Path(tmpdir)
                    )

    def test_bid_ask_alignment_and_validation(self) -> None:
        ts_bid = pd.date_range("2024-03-04 00:00:00+00:00", periods=30, freq="1h", tz="UTC")
        ts_ask = ts_bid.delete(10)  # 1 missing bar (~3.3% < 5% tolerance)

        bid_candles = _make_candles_from_timestamps(ts_bid, base_price=2100.0, spread=0.5, is_ask=False)
        ask_candles = _make_candles_from_timestamps(ts_ask, base_price=2100.0, spread=0.5, is_ask=True)

        def mock_fetch(instrument, interval, time_unit, offer_side, start, end, version=1, create_session=None):
            self.assertEqual(version, 1)
            return bid_candles if offer_side == OfferSide.BID else ask_candles

        with patch("modules.backtester.data_loader.dukascopy_python.fetch_candles", side_effect=mock_fetch):
            df = load_historical_data(
                "XAUUSD",
                datetime(2024, 3, 4, 0, 0, tzinfo=timezone.utc),
                datetime(2024, 3, 5, 12, 0, tzinfo=timezone.utc),
                use_cache=False,
                allow_synthetic=False,
            )

        self.assertEqual(len(df), 29)
        self.assertFalse(df.isna().any().any())
        self.assertTrue(np.allclose(df["spread"], df["ask_close"] - df["bid_close"]))
        self.assertTrue(np.allclose(df["close"], 0.5 * (df["bid_close"] + df["ask_close"])))

        # Validation failure subtests
        with self.subTest("nan_rejection"):
            bad = df.copy()
            bad.iloc[0, bad.columns.get_loc("close")] = np.nan
            with self.assertRaises(ValueError):
                validate_ohlcv_dataframe(bad)

        with self.subTest("zero_or_negative_price"):
            bad = df.copy()
            bad.iloc[0, bad.columns.get_loc("close")] = 0.0
            with self.assertRaises(ValueError):
                validate_ohlcv_dataframe(bad)

        with self.subTest("high_below_open_close"):
            bad = df.copy()
            bad.iloc[0, bad.columns.get_loc("high")] = bad.iloc[0]["close"] - 1.0
            with self.assertRaises(ValueError):
                validate_ohlcv_dataframe(bad)

        with self.subTest("low_above_open_close"):
            bad = df.copy()
            bad.iloc[0, bad.columns.get_loc("low")] = bad.iloc[0]["close"] + 1.0
            with self.assertRaises(ValueError):
                validate_ohlcv_dataframe(bad)

        with self.subTest("non_monotonic_and_duplicate"):
            bad = pd.concat([df.iloc[:5], df.iloc[4:5]])
            with self.assertRaises(ValueError):
                validate_ohlcv_dataframe(bad)

        with self.subTest("crossed_quote"):
            bad = df.copy()
            bad.iloc[0, bad.columns.get_loc("ask_close")] = bad.iloc[0]["bid_close"] - 0.1
            with self.assertRaises(ValueError):
                validate_ohlcv_dataframe(bad, require_dual_side=True)

        with self.subTest("unpaired_ratio_exceeds_5pct"):
            bid_raw = pd.DataFrame(
                {"open": 100.0, "high": 101.0, "low": 99.0, "close": 100.5, "volume": 10.0},
                index=ts_bid[:10],
            )
            ask_raw = pd.DataFrame(
                {"open": 100.2, "high": 101.2, "low": 99.2, "close": 100.7, "volume": 10.0},
                index=ts_bid[:8],  # 20% unpaired
            )
            with self.assertRaises(RuntimeError):
                merge_bid_ask_dataframes(bid_raw, ask_raw, max_unpaired_ratio=0.05)

    def test_calendar_helpers_infer_and_generate(self) -> None:
        # 1h series with 2h rollover and 50h weekend gap
        df_1h = _make_market_df(n_bars=80, end_utc="2026-08-10 10:00:00+00:00", bar_delta=pd.Timedelta(hours=1))
        self.assertEqual(infer_bar_timedelta(df_1h.index), pd.Timedelta(hours=1))

        # 15m series with gaps
        df_15m = _make_market_df(n_bars=120, end_utc="2026-08-10 10:00:00+00:00", bar_delta=pd.Timedelta(minutes=15))
        self.assertEqual(infer_bar_timedelta(df_15m.index), pd.Timedelta(minutes=15))

        # 3-bar edge case [t, t+1h, t+51h]
        edge_idx = pd.DatetimeIndex(
            [
                "2026-08-07 19:00:00+00:00",
                "2026-08-07 20:00:00+00:00",
                "2026-08-09 22:00:00+00:00",
            ],
            tz="UTC",
        )
        self.assertEqual(infer_bar_timedelta(edge_idx), pd.Timedelta(hours=1))

        # Rollover skip on Mon 20:00 UTC -> 22:00, 23:00
        mon_fut = generate_future_market_timestamps(
            pd.Timestamp("2026-08-03 20:00:00+00:00"), pred_len=2, bar_delta=pd.Timedelta(hours=1)
        )
        self.assertEqual(
            list(mon_fut),
            [
                pd.Timestamp("2026-08-03 22:00:00+00:00"),
                pd.Timestamp("2026-08-03 23:00:00+00:00"),
            ],
        )

        # Weekend skip Fri 20:00 UTC -> Sun 22:00, 23:00
        fri_fut = generate_future_market_timestamps(
            pd.Timestamp("2026-08-07 20:00:00+00:00"), pred_len=2, bar_delta=pd.Timedelta(hours=1)
        )
        self.assertEqual(
            list(fri_fut),
            [
                pd.Timestamp("2026-08-09 22:00:00+00:00"),
                pd.Timestamp("2026-08-09 23:00:00+00:00"),
            ],
        )

        # 15m rollover skip 20:45 -> 22:00
        m15_fut = generate_future_market_timestamps(
            pd.Timestamp("2026-08-03 20:45:00+00:00"), pred_len=2, bar_delta=pd.Timedelta(minutes=15)
        )
        self.assertEqual(
            list(m15_fut),
            [
                pd.Timestamp("2026-08-03 22:00:00+00:00"),
                pd.Timestamp("2026-08-03 22:15:00+00:00"),
            ],
        )

        # 24/7 crypto mode (no weekend or maintenance skip)
        crypto_fut = generate_future_market_timestamps(
            pd.Timestamp("2026-08-07 20:00:00+00:00"),
            pred_len=3,
            bar_delta=pd.Timedelta(hours=1),
            skip_maintenance_hours=(),
            skip_weekends=False,
        )
        self.assertEqual(
            list(crypto_fut),
            [
                pd.Timestamp("2026-08-07 21:00:00+00:00"),
                pd.Timestamp("2026-08-07 22:00:00+00:00"),
                pd.Timestamp("2026-08-07 23:00:00+00:00"),
            ],
        )

    def test_symbol_resolution_and_v1_usage(self) -> None:
        self.assertEqual(resolve_dukascopy_instrument("XAUUSD"), "XAU-USD")
        self.assertEqual(resolve_dukascopy_instrument("EURUSD"), "EUR-USD")
        self.assertEqual(resolve_dukascopy_instrument("USDJPY"), "USD-JPY")
        self.assertEqual(resolve_dukascopy_instrument("SPY"), "USA500.IDX-USD")
        self.assertEqual(resolve_dukascopy_instrument("USA500"), "USA500.IDX-USD")
        self.assertEqual(resolve_dukascopy_instrument("SPY_ETF"), "SPY.US-USD")
        self.assertEqual(resolve_dukascopy_instrument("USATECH"), "USATECH.IDX-USD")
        with self.assertRaises(ValueError):
            resolve_dukascopy_instrument("INVALID_TICKER_XYZ")

        seen_calls: list[dict] = []

        def mock_chunk_fetch(instrument, interval, time_unit, offer_side, start, end, version=None, create_session=None):
            seen_calls.append(
                {
                    "instrument": instrument,
                    "interval": interval,
                    "time_unit": time_unit,
                    "offer_side": offer_side,
                    "start": start,
                    "end": end,
                    "version": version,
                    "create_session": create_session,
                }
            )
            # Generate hourly bars covering [start, end) with overlap at boundary to verify dedup
            rng = pd.date_range(start=start, end=end, freq="1h", tz="UTC")
            return _make_candles_from_timestamps(
                rng,
                base_price=1.0850,
                spread=0.0002,
                is_ask=(offer_side == OfferSide.ASK),
            )

        start = datetime(2024, 1, 1, 0, 0, tzinfo=timezone.utc)
        end = datetime(2024, 3, 6, 0, 0, tzinfo=timezone.utc)  # 65 days -> 3 chunks with chunk_days=30

        with patch("modules.backtester.data_loader.dukascopy_python.fetch_candles", side_effect=mock_chunk_fetch):
            df = fetch_dukascopy_v1_chunked(
                symbol="EURUSD",
                start_utc=start,
                end_utc=end,
                timeframe="1h",
                dual_side=True,
                chunk_days=30,
                sleep_sec=0.0,
            )

        # 3 chunks * 2 sides = 6 calls
        self.assertEqual(len(seen_calls), 6)
        self.assertTrue(all(c["version"] == 1 for c in seen_calls))
        self.assertTrue(all(c["instrument"] == "EUR-USD" for c in seen_calls))
        self.assertTrue(all(c["time_unit"] == TimeUnit.HOUR for c in seen_calls))
        self.assertTrue(all(callable(c["create_session"]) for c in seen_calls))
        # Verify deduplicated monotonic continuous index across chunk boundaries
        self.assertTrue(df.index.is_monotonic_increasing)
        self.assertFalse(df.index.has_duplicates)
        self.assertEqual(df.index.min(), pd.Timestamp(start))
        self.assertEqual(df.index.max(), pd.Timestamp(end))

    def test_canonical_history_df_signature_and_consensus_fields(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            forecaster = self._make_offline_forecaster(cache_dir=Path(tmpdir), lookback_bars=32)
            df = _make_market_df(n_bars=40)

            fc = forecaster.run_100_paths(
                ticker="XAUUSD",
                history_df=df,
                sample_count=6,
                pred_len=5,
                seed=77,
                use_cache=False,
            )
            self.assertEqual(fc.timestamp, pd.Timestamp(df.index[-1]).isoformat())
            self.assertEqual(fc.sample_count, 6)
            self.assertEqual(fc.pred_len, 5)
            self.assertEqual(fc.bullish_count, fc.bullish_paths)
            self.assertEqual(fc.bearish_count, fc.bearish_paths)
            self.assertEqual(len(fc.mean_path), 5)
            self.assertEqual(len(fc.p10_path), 5)
            self.assertEqual(len(fc.p50_path), 5)
            self.assertEqual(len(fc.p90_path), 5)

            # Backwards-compatible df= keyword caller matches bit-for-bit with same seed
            fc_legacy = forecaster.run_100_paths(
                "XAUUSD",
                df=df,
                sample_count=6,
                pred_len=5,
                seed=77,
                use_cache=False,
            )
            self.assertTrue(np.array_equal(fc.all_paths, fc_legacy.all_paths))

    def test_forecaster_input_boundary_rejections(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            forecaster = self._make_offline_forecaster(cache_dir=Path(tmpdir))

            with self.subTest("n_bars_1_rejected"):
                df_1 = _make_market_df(n_bars=2).iloc[:1].copy()
                with self.assertRaises(ValueError):
                    forecaster.run_100_paths("XAUUSD", history_df=df_1, sample_count=4, pred_len=4, use_cache=False)

            with self.subTest("nan_ohlc_rejected"):
                df_nan = _make_market_df(n_bars=10)
                df_nan.iloc[3, df_nan.columns.get_loc("close")] = np.nan
                with self.assertRaises(ValueError):
                    forecaster.run_100_paths("XAUUSD", history_df=df_nan, sample_count=4, pred_len=4, use_cache=False)

            with self.subTest("inf_ohlc_rejected"):
                df_inf = _make_market_df(n_bars=10)
                df_inf.iloc[2, df_inf.columns.get_loc("high")] = np.inf
                with self.assertRaises(ValueError):
                    forecaster.run_100_paths("XAUUSD", history_df=df_inf, sample_count=4, pred_len=4, use_cache=False)

            with self.subTest("descending_timestamps_rejected"):
                df_desc = _make_market_df(n_bars=10).iloc[::-1].copy()
                with self.assertRaises(ValueError):
                    forecaster.run_100_paths("XAUUSD", history_df=df_desc, sample_count=4, pred_len=4, use_cache=False)

            with self.subTest("duplicate_timestamps_rejected"):
                df_base = _make_market_df(n_bars=10)
                df_dup = pd.concat([df_base.iloc[:5], df_base.iloc[4:5], df_base.iloc[5:]])
                with self.assertRaises(ValueError):
                    forecaster.run_100_paths("XAUUSD", history_df=df_dup, sample_count=4, pred_len=4, use_cache=False)

    def test_forecaster_cache_content_digest_and_tokenizer_isolation(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            forecaster = self._make_offline_forecaster(cache_dir=Path(tmpdir), lookback_bars=32, pred_len=4, sample_count=4)
            df_a = _make_market_df(n_bars=40, base_price=2400.0)
            df_b = _make_market_df(n_bars=40, base_price=5000.0)

            sample_calls = 0
            orig_sample = forecaster._sample_paths

            def spy_sample(*args, **kwargs):
                nonlocal sample_calls
                sample_calls += 1
                return orig_sample(*args, **kwargs)

            forecaster._sample_paths = spy_sample  # type: ignore[method-assign]

            fc_a = forecaster.run_100_paths("XAUUSD", history_df=df_a, sample_count=4, pred_len=4, seed=11, use_cache=True)
            fc_b = forecaster.run_100_paths("XAUUSD", history_df=df_b, sample_count=4, pred_len=4, seed=11, use_cache=True)
            self.assertEqual(sample_calls, 2)
            self.assertGreater(fc_b.p50_price, 4000.0)
            self.assertLess(fc_a.p50_price, 3000.0)

            # Distinct tokenizer_name must also miss cache
            forecaster.config.tokenizer_name = "NeoQuasar/Kronos-Tokenizer-alt"
            forecaster.run_100_paths("XAUUSD", history_df=df_a, sample_count=4, pred_len=4, seed=11, use_cache=True)
            self.assertEqual(sample_calls, 3)

    def test_atr_stop_bounds_default_and_min_atr_stop_mult(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            forecaster = self._make_offline_forecaster(cache_dir=Path(tmpdir), lookback_bars=32)
            forecaster.config.min_atr_stop_mult = 1.5
            df = _make_market_df(n_bars=40, base_price=2400.0)
            last_close = float(df["close"].iloc[-1])

            # Force all simulated paths above last_close (p10 >= entry)
            arr = np.full((6, 4, 6), last_close + 2.0, dtype=np.float32)
            arr[:, :, 1] = last_close + 3.0
            arr[:, :, 2] = last_close + 1.0
            forecaster._sample_paths = lambda *a, **kw: arr  # type: ignore[method-assign]

            fc = forecaster.run_100_paths("XAUUSD", history_df=df, sample_count=6, pred_len=4, seed=1, use_cache=False)
            self.assertGreater(fc.atr_14, 0.0)
            self.assertAlmostEqual(fc.suggested_entry - fc.suggested_stop_loss, 1.5 * fc.atr_14, places=6)

    def test_load_historical_data_cache_write_merge_and_partial_miss(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            cache_dir = Path(tmpdir)
            ts_full = pd.date_range("2026-08-03 00:00:00+00:00", periods=72, freq="1h", tz="UTC")
            bid_all = _make_candles_from_timestamps(ts_full, base_price=2400.0, spread=0.3, is_ask=False)
            ask_all = _make_candles_from_timestamps(ts_full, base_price=2400.0, spread=0.3, is_ask=True)

            calls = {"n": 0}

            def mock_fetch(instrument, interval, time_unit, offer_side, start, end, version=1, create_session=None):
                calls["n"] += 1
                candles = ask_all if offer_side == OfferSide.ASK else bid_all
                return [c for c in candles if start <= c.timestamp <= end]

            s1 = datetime(2026, 8, 3, 0, 0, tzinfo=timezone.utc)
            e1 = datetime(2026, 8, 3, 10, 0, tzinfo=timezone.utc)

            with patch("modules.backtester.data_loader.dukascopy_python.fetch_candles", side_effect=mock_fetch):
                first = load_historical_data(
                    "XAUUSD", s1, e1, timeframe="1h", use_cache=True, allow_synthetic=False, cache_dir=cache_dir
                )
            self.assertEqual(calls["n"], 2)
            self.assertTrue((cache_dir / "XAUUSD_1h.csv.gz").exists())

            # Warm cache hit must make 0 network calls
            with patch("modules.backtester.data_loader.dukascopy_python.fetch_candles", side_effect=AssertionError("must not fetch")):
                hit = load_historical_data(
                    "XAUUSD", s1, e1, timeframe="1h", use_cache=True, allow_synthetic=False, cache_dir=cache_dir
                )
            pd.testing.assert_frame_equal(first, hit)

            # Requesting mid-week extension up to 2026-08-05 23:00Z must NOT false-hit the 2026-08-03 10:00Z cache
            e2 = datetime(2026, 8, 5, 23, 0, tzinfo=timezone.utc)
            s2_fetch = datetime(2026, 8, 3, 6, 0, tzinfo=timezone.utc)
            with patch("modules.backtester.data_loader.dukascopy_python.fetch_candles", side_effect=mock_fetch):
                extended = load_historical_data(
                    "XAUUSD", s2_fetch, e2, timeframe="1h", use_cache=True, allow_synthetic=False, cache_dir=cache_dir
                )
            self.assertEqual(calls["n"], 4)
            self.assertEqual(extended.index.max(), pd.Timestamp(e2))

            # Merged cache must retain earlier 2026-08-03 bars without clobbering
            with patch("modules.backtester.data_loader.dukascopy_python.fetch_candles", side_effect=AssertionError("must not fetch")):
                merged_slice = load_historical_data(
                    "XAUUSD", s1, e1, timeframe="1h", use_cache=True, allow_synthetic=False, cache_dir=cache_dir
                )
                full_merged = load_historical_data(
                    "XAUUSD", s1, e2, timeframe="1h", use_cache=True, allow_synthetic=False, cache_dir=cache_dir
                )
            self.assertEqual(merged_slice.index.min(), pd.Timestamp(s1))
            self.assertEqual(full_merged.index.min(), pd.Timestamp(s1))
            self.assertEqual(full_merged.index.max(), pd.Timestamp(e2))
            self.assertEqual(len(full_merged), 72)

    def test_raw_dukascopy_ooo_and_duplicate_rejection(self) -> None:
        t0 = datetime(2026, 8, 3, 0, 0, tzinfo=timezone.utc)
        ooo_candles = _make_candles_from_timestamps(
            pd.DatetimeIndex([t0, t0 + timedelta(hours=2), t0 + timedelta(hours=1)], tz="UTC")
        )
        with patch("modules.backtester.data_loader.dukascopy_python.fetch_candles", return_value=ooo_candles):
            with self.assertRaises((ValueError, RuntimeError)):
                load_historical_data(
                    "XAUUSD", t0, t0 + timedelta(hours=3), use_cache=False, allow_synthetic=False
                )

        dup_candles = _make_candles_from_timestamps(
            pd.DatetimeIndex([t0, t0 + timedelta(hours=1), t0 + timedelta(hours=1)], tz="UTC")
        )
        with patch("modules.backtester.data_loader.dukascopy_python.fetch_candles", return_value=dup_candles):
            with self.assertRaises((ValueError, RuntimeError)):
                load_historical_data(
                    "XAUUSD", t0, t0 + timedelta(hours=2), use_cache=False, allow_synthetic=False
                )

    def test_calendar_1d_at_21utc_and_short_multigap_infer(self) -> None:
        daily = generate_future_market_timestamps(
            last_ts=pd.Timestamp("2026-08-03 21:00:00+00:00"),
            pred_len=5,
            bar_delta=pd.Timedelta(days=1),
            skip_maintenance_hours=(21,),
            skip_weekends=True,
        )
        self.assertEqual(len(daily), 5)
        self.assertNotIn(5, set(daily.day_of_week))

        # 8-bar multi-gap window: 3x 1h (<50%), 1x 2h, 1x 21h, 1x 50h, 1x 72h -> should still infer 1h
        idx_short = pd.DatetimeIndex(
            [
                "2026-08-03 18:00:00+00:00",
                "2026-08-03 19:00:00+00:00",
                "2026-08-03 20:00:00+00:00",
                "2026-08-03 22:00:00+00:00",  # 2h rollover
                "2026-08-04 19:00:00+00:00",  # 21h gap
                "2026-08-04 20:00:00+00:00",  # 1h
                "2026-08-06 22:00:00+00:00",  # 50h gap
                "2026-08-09 22:00:00+00:00",  # 72h gap
            ],
            tz="UTC",
        )
        self.assertEqual(infer_bar_timedelta(idx_short), pd.Timedelta(hours=1))

    def test_noncontiguous_cache_merge_gap_prevented(self) -> None:
        """Reproduces P2.2b: non-contiguous cached loads must never poison wider range queries."""
        with tempfile.TemporaryDirectory() as tmpdir:
            cache_dir = Path(tmpdir)
            full_idx = pd.DatetimeIndex(
                [
                    ts
                    for ts in pd.date_range("2026-08-03 00:00:00+00:00", "2026-08-06 23:00:00+00:00", freq="1h", tz="UTC")
                    if ts.hour != 21
                ]
            )
            self.assertEqual(len(full_idx), 92)
            bid_all = _make_candles_from_timestamps(full_idx, base_price=2400.0, spread=0.3, is_ask=False)
            ask_all = _make_candles_from_timestamps(full_idx, base_price=2400.0, spread=0.3, is_ask=True)

            calls = {"n": 0}

            def mock_fetch(instrument, interval, time_unit, offer_side, start, end, version=1, create_session=None):
                calls["n"] += 1
                candles = ask_all if offer_side == OfferSide.ASK else bid_all
                return [c for c in candles if start <= c.timestamp < end]

            s1 = datetime(2026, 8, 3, 0, 0, tzinfo=timezone.utc)
            e1 = datetime(2026, 8, 4, 0, 0, tzinfo=timezone.utc)
            s2 = datetime(2026, 8, 6, 0, 0, tzinfo=timezone.utc)
            e2 = datetime(2026, 8, 7, 0, 0, tzinfo=timezone.utc)

            with patch("modules.backtester.data_loader.dukascopy_python.fetch_candles", side_effect=mock_fetch):
                df1 = load_historical_data("XAUUSD", s1, e1, timeframe="1h", use_cache=True, allow_synthetic=False, cache_dir=cache_dir)
                df2 = load_historical_data("XAUUSD", s2, e2, timeframe="1h", use_cache=True, allow_synthetic=False, cache_dir=cache_dir)
                self.assertEqual(len(df1), 23)
                self.assertEqual(len(df2), 23)

                df_full = load_historical_data("XAUUSD", s1, e2, timeframe="1h", use_cache=True, allow_synthetic=False, cache_dir=cache_dir)

            self.assertEqual(len(df_full), 92)
            self.assertEqual(calls["n"], 6)

            # Defense-in-depth: even a pre-existing holey cache file on disk must miss and re-fetch
            holey_df = pd.concat([df1, df2], axis=0)
            cache_path = cache_dir / "XAUUSD_1h.csv.gz"
            write_cached_dataframe_atomic(holey_df, cache_path)
            with patch("modules.backtester.data_loader.dukascopy_python.fetch_candles", side_effect=mock_fetch):
                repaired = load_historical_data("XAUUSD", s1, e2, timeframe="1h", use_cache=True, allow_synthetic=False, cache_dir=cache_dir)
            self.assertEqual(len(repaired), 92)
            self.assertEqual(calls["n"], 8)

            # Existing .meta.json / larger cache preservation on non-contiguous smaller fetch
            (cache_dir / "XAUUSD_1h.meta.json").write_text('{"status": "OK"}', encoding="utf-8")
            future_s = datetime(2026, 8, 12, 0, 0, tzinfo=timezone.utc)
            future_e = datetime(2026, 8, 13, 0, 0, tzinfo=timezone.utc)
            fut_idx = pd.DatetimeIndex(
                [ts for ts in pd.date_range("2026-08-12 00:00:00+00:00", "2026-08-12 23:00:00+00:00", freq="1h", tz="UTC") if ts.hour != 21]
            )
            fut_bid = _make_candles_from_timestamps(fut_idx, base_price=2410.0, spread=0.3, is_ask=False)
            fut_ask = _make_candles_from_timestamps(fut_idx, base_price=2410.0, spread=0.3, is_ask=True)

            def mock_fut(instrument, interval, time_unit, offer_side, start, end, version=1, create_session=None):
                return fut_ask if offer_side == OfferSide.ASK else fut_bid

            with patch("modules.backtester.data_loader.dukascopy_python.fetch_candles", side_effect=mock_fut):
                load_historical_data("XAUUSD", future_s, future_e, timeframe="1h", use_cache=True, allow_synthetic=False, cache_dir=cache_dir)
            preserved = read_cached_dataframe(cache_path)
            self.assertEqual(len(preserved), 92)

    def test_five_year_cached_datasets_hit_without_network(self) -> None:
        """All four real 5Y cached datasets load cleanly (including Dec holidays) with 0 network calls."""
        expected_counts = {
            "XAUUSD": 30000,
            "EURUSD": 31634,
            "USDJPY": 31633,
            "USA500": 29912,
        }
        hist_dir = ROOT / "data" / "historical"
        if not all((hist_dir / f"{sym}_1h.csv.gz").exists() for sym in expected_counts):
            self.skipTest("5Y historical datasets not present in workspace")

        s_full = datetime(2021, 11, 1, 0, 0, tzinfo=timezone.utc)
        e_full = datetime(2026, 11, 26, 0, 0, tzinfo=timezone.utc)
        s_hol = datetime(2024, 12, 20, 0, 0, tzinfo=timezone.utc)
        e_hol = datetime(2026, 1, 5, 0, 0, tzinfo=timezone.utc)

        with patch("modules.backtester.data_loader.dukascopy_python.fetch_candles", side_effect=AssertionError("must not fetch")):
            for sym, expected_rows in expected_counts.items():
                with self.subTest(symbol=sym):
                    df = load_historical_data(
                        sym, s_full, e_full, timeframe="1h", use_cache=True, allow_synthetic=False
                    )
                    self.assertEqual(len(df), expected_rows)
                    self.assertFalse(df.attrs.get("is_synthetic", True))
                    hol = load_historical_data(
                        sym, s_hol, e_hol, timeframe="1h", use_cache=True, allow_synthetic=False
                    )
                    self.assertGreater(len(hol), 1000)

    def test_concurrent_atomic_cache_writes_no_permission_error(self) -> None:
        """Concurrent same-key atomic writes on Windows must succeed without PermissionError."""
        with tempfile.TemporaryDirectory() as tmpdir:
            cache_dir = Path(tmpdir)
            forecaster = self._make_offline_forecaster(cache_dir=cache_dir)
            target_npy = cache_dir / "concurrent_test.npy"
            arr = np.zeros((4, 4, 4), dtype=np.float64)
            errors: list[Exception] = []

            def worker() -> None:
                try:
                    for _ in range(5):
                        forecaster._save_paths_atomic(target_npy, arr)
                except Exception as exc:
                    errors.append(exc)

            threads = [threading.Thread(target=worker) for _ in range(4)]
            for t in threads:
                t.start()
            for t in threads:
                t.join()
            self.assertEqual(errors, [])
            self.assertTrue(target_npy.exists())


if __name__ == "__main__":
    unittest.main()
