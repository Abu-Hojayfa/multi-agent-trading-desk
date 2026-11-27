"""
Kronos Candlestick Foundation Model Forecaster.
Samples 100 autoregressive candlestick paths per candidate ticker,
computes directional path agreement/consensus, and discards uncertain/choppy tickers.
"""

import sys
from pathlib import Path
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple
import numpy as np
import pandas as pd
import torch

# Ensure vendor/Kronos is in python path
VENDOR_KRONOS = Path(__file__).resolve().parent.parent.parent / "vendor" / "Kronos"
if str(VENDOR_KRONOS) not in sys.path:
    sys.path.insert(0, str(VENDOR_KRONOS))

from model.kronos import Kronos, KronosTokenizer, KronosPredictor, sample_from_logits, calc_time_stamps
from config.settings import KronosConfig, get_config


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
    all_paths: np.ndarray  # Shape: (sample_count, pred_len, num_features)


class KronosPathForecaster:
    """Forecasting engine powered by Kronos foundation model."""

    _model = None
    _tokenizer = None
    _predictor = None

    def __init__(self, config: Optional[KronosConfig] = None):
        cfg = get_config()
        self.config = config or cfg.kronos
        self.device = "cuda:0" if torch.cuda.is_available() else "cpu"

    def load_model(self):
        """Lazy load Kronos Base model and tokenizer from Hugging Face."""
        if KronosPathForecaster._model is None:
            print(f"[02:00 Forecaster] Loading Kronos weights: {self.config.model_name} on {self.device}...")
            tokenizer = KronosTokenizer.from_pretrained(
                self.config.tokenizer_name,
                token=self.config.hf_token
            )
            model = Kronos.from_pretrained(
                self.config.model_name,
                token=self.config.hf_token
            )
            KronosPathForecaster._tokenizer = tokenizer
            KronosPathForecaster._model = model
            KronosPathForecaster._predictor = KronosPredictor(
                model=model,
                tokenizer=tokenizer,
                device=self.device,
                max_context=512
            )
            print(f"[Forecaster] Kronos Foundation Model ready on {self.device}.")

        self.model = KronosPathForecaster._model
        self.tokenizer = KronosPathForecaster._tokenizer
        self.predictor = KronosPathForecaster._predictor

    def run_100_paths(
        self,
        ticker: str,
        df: pd.DataFrame,
        sample_count: int = 100,
        pred_len: int = 60
    ) -> ForecastConsensus:
        """
        Sample 100 Monte Carlo paths for a ticker's candlestick sequence.
        Evaluates terminal close prices to compute directional consensus.
        """
        self.load_model()
        df = df.copy()

        # Ensure required columns
        for col in ['open', 'high', 'low', 'close']:
            if col not in df.columns:
                raise ValueError(f"Missing required price column: {col}")

        if 'volume' not in df.columns:
            df['volume'] = 1000.0
        if 'amount' not in df.columns:
            df['amount'] = df['volume'] * df['close']

        if 'timestamps' not in df.columns:
            if isinstance(df.index, pd.DatetimeIndex):
                df['timestamps'] = df.index
            else:
                df['timestamps'] = pd.date_range(end=pd.Timestamp.now(), periods=len(df), freq='5min')

        # Limit to lookback bars
        lookback = min(len(df) - 1, self.config.lookback_bars)
        x_df = df.iloc[-lookback:].reset_index(drop=True)
        x_timestamp = pd.Series(x_df['timestamps'])
        last_time = x_timestamp.iloc[-1]
        freq = (x_timestamp.iloc[-1] - x_timestamp.iloc[-2]) if len(x_timestamp) > 1 else pd.Timedelta(minutes=5)
        y_timestamp = pd.Series(pd.date_range(start=last_time + freq, periods=pred_len, freq=freq))

        # Run custom multi-path generation
        all_paths = self._sample_paths(
            x_df=x_df,
            x_timestamp=x_timestamp,
            y_timestamp=y_timestamp,
            pred_len=pred_len,
            sample_count=sample_count,
            T=self.config.temperature,
            top_p=self.config.top_p
        )

        last_close = float(x_df['close'].iloc[-1])

        # Terminal close prices of all paths: shape (sample_count,)
        # Col index 3 corresponds to 'close'
        terminal_closes = all_paths[:, -1, 3]

        bullish_count = int(np.sum(terminal_closes > last_close))
        bearish_count = int(np.sum(terminal_closes < last_close))

        if bullish_count >= bearish_count:
            consensus_dir = "BULLISH"
            consensus_score = bullish_count / sample_count
        else:
            consensus_dir = "BEARISH"
            consensus_score = bearish_count / sample_count

        passes_filter = consensus_score >= self.config.min_consensus_pct

        # Returns distribution
        returns_pct = (terminal_closes - last_close) / last_close * 100.0
        expected_ret = float(np.mean(returns_pct))
        median_ret = float(np.median(returns_pct))

        p10 = float(np.percentile(terminal_closes, 10))
        p50 = float(np.percentile(terminal_closes, 50))
        p90 = float(np.percentile(terminal_closes, 90))

        # Suggested Bracket levels based on quantiles & consensus (enforcing minimum 2.0 R:R)
        entry = last_close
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

        # Build median path dataframe
        median_path_vals = np.median(all_paths, axis=0)
        median_df = pd.DataFrame(
            median_path_vals[:, :4],
            columns=['open', 'high', 'low', 'close'],
            index=y_timestamp
        )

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
            all_paths=all_paths
        )

    def _sample_paths(
        self,
        x_df: pd.DataFrame,
        x_timestamp: pd.Series,
        y_timestamp: pd.Series,
        pred_len: int,
        sample_count: int,
        T: float = 1.0,
        top_p: float = 0.9
    ) -> np.ndarray:
        """Execute autoregressive Monte Carlo sampling returning all individual trajectories."""
        x_time_df = calc_time_stamps(pd.Series(x_timestamp))
        y_time_df = calc_time_stamps(pd.Series(y_timestamp))

        price_cols = ['open', 'high', 'low', 'close']
        vol_col = 'volume'
        amt_vol = 'amount'

        x = x_df[price_cols + [vol_col, amt_vol]].values.astype(np.float32)
        x_stamp = x_time_df.values.astype(np.float32)
        y_stamp = y_time_df.values.astype(np.float32)

        x_mean, x_std = np.mean(x, axis=0), np.std(x, axis=0)
        x_norm = (x - x_mean) / (x_std + 1e-5)
        x_norm = np.clip(x_norm, -self.predictor.clip, self.predictor.clip)

        # Batch tensor setup
        x_tensor = torch.from_numpy(np.array([x_norm]).astype(np.float32)).to(self.device)
        x_stamp_tensor = torch.from_numpy(np.array([x_stamp]).astype(np.float32)).to(self.device)
        y_stamp_tensor = torch.from_numpy(np.array([y_stamp]).astype(np.float32)).to(self.device)

        # Multi-path inference
        paths = self._raw_autoregressive_sample(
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
            sample_count=sample_count
        )

        # De-normalize paths back to real price space
        # paths: (sample_count, pred_len, num_features)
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
        sample_count
    ) -> np.ndarray:
        """Inference loop returning all unaggregated sample paths."""
        x_token = tokenizer.encode(x, half=True)
        initial_seq_len = x.shape[1]
        total_seq_len = initial_seq_len + pred_len

        full_stamp = torch.cat([x_stamp, y_stamp], dim=1)
        full_stamp = full_stamp.repeat_interleave(sample_count, dim=0)

        pre_buffer = torch.empty((x.shape[0] * sample_count, max_context), dtype=torch.long, device=self.device)
        post_buffer = torch.empty((x.shape[0] * sample_count, max_context), dtype=torch.long, device=self.device)

        x_token = [token.repeat_interleave(sample_count, dim=0) for token in x_token]

        if initial_seq_len <= max_context:
            pre_buffer[:, :initial_seq_len] = x_token[0]
            post_buffer[:, :initial_seq_len] = x_token[1]
        else:
            pre_buffer[:, :] = x_token[0][:, -max_context:]
            post_buffer[:, :] = x_token[1][:, -max_context:]

        generated_pre = torch.empty((x.shape[0] * sample_count, pred_len), dtype=torch.long, device=self.device)
        generated_post = torch.empty((x.shape[0] * sample_count, pred_len), dtype=torch.long, device=self.device)

        with torch.no_grad():
            for i in range(pred_len):
                if (i + 1) % 5 == 0 or (i + 1) == pred_len:
                    print(f"        [Kronos Step {i+1}/{pred_len}] Generating autoregressive paths...", flush=True)
                current_seq_len = initial_seq_len + i
                window_len = min(current_seq_len, max_context)

                if current_seq_len <= max_context:
                    input_tokens = [
                        pre_buffer[:, :window_len],
                        post_buffer[:, :window_len]
                    ]
                else:
                    input_tokens = [pre_buffer, post_buffer]

                context_end = current_seq_len
                context_start = max(0, context_end - max_context)
                current_stamp = full_stamp[:, context_start:context_end, :].contiguous()

                s1_logits, context = model.decode_s1(input_tokens[0], input_tokens[1], current_stamp)
                s1_logits = s1_logits[:, -1, :]
                sample_pre = sample_from_logits(s1_logits, temperature=T, top_k=top_k, top_p=top_p, sample_logits=True)

                s2_logits = model.decode_s2(context, sample_pre)
                s2_logits = s2_logits[:, -1, :]
                sample_post = sample_from_logits(s2_logits, temperature=T, top_k=top_k, top_p=top_p, sample_logits=True)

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
                full_post[:, context_start:total_seq_len].contiguous()
            ]
            z = tokenizer.decode(input_tokens, half=True)
            z = z.reshape(-1, sample_count, z.size(1), z.size(2))
            preds = z.cpu().numpy()  # (batch_size, sample_count, seq_len, num_features)

        # Return only the future pred_len steps for the first batch item
        # Shape: (sample_count, pred_len, num_features)
        return preds[0, :, -pred_len:, :]
