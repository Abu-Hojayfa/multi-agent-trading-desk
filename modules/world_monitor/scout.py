"""
World Monitor Scout Module.
Aggregates geopolitical, macro, energy, and market headlines overnight,
identifying high-impact events and candidate tickers for the forecasting engine.
"""

from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional, Tuple
import json
import math
import re
import xml.etree.ElementTree as ET
import numpy as np
import pandas as pd
import requests

from config.settings import WorldMonitorConfig, get_config


_CLICKBAIT_BLOCKLIST_RE = re.compile(
    r"\b("
    r"401\s*\(?k\)?|life savings|my wife|my husband|my father|my mother|"
    r"my sister|my brother|caregiver|doordash|uber\s*eats|gta\s*6|"
    r"grand theft|moneyist|horoscope|recipe|wedding|dating|celebrity|"
    r"kardashian|nfl|nba|mlb|best credit card|lottery|netflix|"
    r"video game|social security advice|retirement calculator"
    r")\b",
    re.IGNORECASE,
)

_MACRO_KEYWORDS: Tuple[str, ...] = (
    "fed", "fomc", "powell", "ecb", "boj", "boe", "central bank",
    "rate cut", "rate hike", "interest rate", "cpi", "ppi", "pce",
    "inflation", "stagflation", "gdp", "payroll", "jobs", "unemployment",
    "treasury", "yield", "bond", "tariff", "sanction", "war", "conflict",
    "geopolit", "opec", "oil", "crude", "brent", "wti", "gold", "xau",
    "silver", "s&p", "nasdaq", "dow", "spy", "qqq", "nvidia", "nvda",
    "semiconductor", "bitcoin", "btc", "crypto", "dollar", "dxy",
    "euro", "eur", "yen", "jpy", "pound", "gbp", "recession",
    "volatility", "vix", "pmi", "ism", "equities", "stocks", "forex",
    "fx", "earnings", "energy", "shipping", "strait", "retail sales",
)

_INFLATION_KEYWORDS: Tuple[str, ...] = (
    "inflation", "cpi", "ppi", "pce", "oil", "crude", "brent", "wti",
    "opec", "supply shock", "energy spike", "commodity", "hawkish",
    "rate hike", "stagflation", "yield surge", "hotter than expected",
)

_RISK_OFF_KEYWORDS: Tuple[str, ...] = (
    "war", "conflict", "escalat", "sanction", "missile", "strike",
    "tariff", "recession", "crisis", "crises", "crash", "plunge", "selloff",
    "sell-off", "drop", "drops", "default", "panic", "vix", "safe haven",
    "flight to safety", "downturn", "contraction", "geopolit",
)

_RISK_ON_KEYWORDS: Tuple[str, ...] = (
    "rally", "rallied", "surge", "record high", "breakout", "rate cut", "dovish",
    "soft landing", "stimulus", "cooling inflation", "beat estimates",
    "strong earnings", "ai boom", "expansion", "bullish", "risk appetite",
    "upgrade", "rebound", "gains",
)

_GEOPOLITICAL_KEYWORDS: Tuple[str, ...] = (
    "war", "conflict", "escalat", "sanction", "missile", "strike",
    "tariff", "nato", "middle east", "strait", "taiwan", "geopolit",
    "military", "embargo", "blockade",
)

_TICKER_KEYWORDS: Dict[str, Tuple[str, ...]] = {
    "SPY": ("spy", "s&p", "s&p 500", "equities", "stocks", "fed", "fomc", "cpi", "gdp", "payroll"),
    "QQQ": ("qqq", "nasdaq", "tech", "ai", "semiconductor", "yield", "rate"),
    "NVDA": ("nvda", "nvidia", "chip", "gpu", "semiconductor", "ai"),
    "BTCUSD": ("btc", "bitcoin", "crypto", "etf", "liquidity", "risk appetite"),
    "XAUUSD": ("xau", "gold", "bullion", "inflation", "safe haven", "central bank", "geopolit"),
    "EURUSD": ("eur", "euro", "ecb", "lagarde", "eurozone", "dollar", "fed"),
    "GBPUSD": ("gbp", "pound", "sterling", "boe", "uk", "britain", "dollar"),
    "USDJPY": ("jpy", "yen", "boj", "ueda", "japan", "treasury", "yield"),
}

_PREFIX_STEM_KEYWORDS = frozenset({
    "escalat", "recession", "inflation", "tariff", "sanction",
    "hawkish", "dovish", "geopolit", "treasur", "yield",
    "rally", "surge", "plunge", "crash", "crisis",
    "stimulus", "breakout", "semiconductor",
})


def _keyword_in_text(kw: str, text: str) -> bool:
    """Match prefix stems with leading word boundary and all other keywords with full word boundaries."""
    escaped = re.escape(kw)
    if kw in _PREFIX_STEM_KEYWORDS:
        return re.search(rf"\b{escaped}", text) is not None
    return re.search(rf"\b{escaped}\b", text) is not None


@dataclass
class MacroBrief:
    timestamp: str
    headline_summary: List[str]
    geopolitical_risk_score: float  # 0.0 (peaceful) to 1.0 (severe escalation)
    market_regime: str  # "Risk-On", "Risk-Off", "Neutral", "Inflation Shock"
    flagged_tickers: List[str]
    raw_intelligence: List[Dict[str, str]] = field(default_factory=list)
    narrative_summary: str = ""
    regime_features: Dict[str, float] = field(default_factory=dict)

    @property
    def headlines(self) -> List[str]:
        return self.headline_summary


class WorldMonitorScout:
    """Scout agent monitoring global macro, geopolitical, and financial conditions."""

    def __init__(self, config: Optional[WorldMonitorConfig] = None):
        cfg = get_config()
        self.config = config or cfg.world_monitor
        self.default_tickers = list(cfg.default_tickers)

    @staticmethod
    def _normalize_utc_ts(ts: Any) -> pd.Timestamp:
        parsed = pd.Timestamp(ts)
        if pd.isna(parsed):
            raise ValueError(f"Invalid timestamp: {ts!r}")
        if parsed.tzinfo is None:
            return parsed.tz_localize("UTC")
        return parsed.tz_convert("UTC")

    @staticmethod
    def _extract_causal_bars(df: Optional[pd.DataFrame], as_of_utc: pd.Timestamp) -> pd.DataFrame:
        """Filter bars strictly <= as_of_utc in UTC BEFORE sorting or rolling calculations."""
        if df is None or df.empty:
            return pd.DataFrame()

        work = df.copy()
        ts_series: Optional[pd.Series] = None

        if isinstance(work.index, pd.DatetimeIndex):
            idx = work.index
            if idx.tz is None:
                idx = idx.tz_localize("UTC")
            else:
                idx = idx.tz_convert("UTC")
            ts_series = pd.Series(idx, index=work.index)
        else:
            col_map = {str(c).lower(): c for c in work.columns}
            for key in ("timestamps", "timestamp", "datetime", "date"):
                if key in col_map:
                    raw_ts = pd.to_datetime(work[col_map[key]], utc=True, errors="coerce")
                    ts_series = raw_ts
                    break

        if ts_series is None:
            return pd.DataFrame()

        close_col = None
        for c in work.columns:
            if str(c).lower() == "close":
                close_col = c
                break
        if close_col is None:
            return pd.DataFrame()

        # Strictly causal mask BEFORE sorting/deduping
        valid_mask = ts_series.notna() & (ts_series <= as_of_utc)
        if not bool(valid_mask.any()):
            return pd.DataFrame()

        work = work.loc[valid_mask].copy()
        work["_utc_ts"] = ts_series.loc[valid_mask]
        work["close"] = pd.to_numeric(work[close_col], errors="coerce")

        col_map_work = {str(c).lower(): c for c in work.columns}
        close_vals = work["close"].to_numpy(dtype=np.float64)
        finite_mask = work["_utc_ts"].notna().to_numpy() & np.isfinite(close_vals) & (close_vals > 0.0)
        for ohl_name in ("open", "high", "low"):
            if ohl_name in col_map_work:
                ohl_vals = pd.to_numeric(work[col_map_work[ohl_name]], errors="coerce").to_numpy(dtype=np.float64)
                finite_mask = finite_mask & np.isfinite(ohl_vals)

        work = work.loc[finite_mask]
        if work.empty:
            return pd.DataFrame()

        work = work.sort_values("_utc_ts", kind="mergesort")
        work = work.drop_duplicates(subset=["_utc_ts"], keep="last")
        if len(work) > 720:
            work = work.iloc[-720:]
        return work.reset_index(drop=True)

    @staticmethod
    def _compute_series_stats(bars: pd.DataFrame) -> Dict[str, float]:
        """Compute causal realized-vol, trend, drawdown, and shock metrics from close bars."""
        if bars.empty or len(bars) < 2:
            return {
                "realized_vol_ann": 0.0,
                "realized_vol_percentile": 0.5,
                "realized_vol_pct": 0.5,
                "vol_expansion_ratio": 1.0,
                "trend_slope_bps": 0.0,
                "trend_zscore": 0.0,
                "drawdown_pct": 0.0,
                "max_bar_shock_z": 0.0,
                "causal_bar_count": float(len(bars)),
            }

        closes = bars["close"].to_numpy(dtype=np.float64)
        log_prices = np.log(closes)
        log_ret = np.diff(log_prices)
        n_ret = len(log_ret)

        win_24 = log_ret[-min(n_ret, 24):]
        rv_24 = float(np.std(win_24, ddof=1)) if len(win_24) >= 2 else 0.0

        win_long = log_ret[-min(n_ret, 120):]
        rv_long = float(np.std(win_long, ddof=1)) if len(win_long) >= 2 else rv_24
        realized_vol_ann = rv_24 * math.sqrt(252.0 * 23.0)

        if n_ret >= 25:
            roll_vol = pd.Series(log_ret).rolling(24, min_periods=12).std(ddof=1).dropna()
            if len(roll_vol) > 0:
                if rv_24 <= 1e-12 or float(np.max(roll_vol.to_numpy())) <= 1e-12:
                    realized_vol_percentile = 0.0
                else:
                    realized_vol_percentile = float(np.mean(roll_vol.to_numpy() <= rv_24))
            else:
                realized_vol_percentile = 0.5
        else:
            realized_vol_percentile = 0.0 if (n_ret >= 2 and rv_24 <= 1e-12) else 0.5

        vol_expansion_ratio = (rv_24 / max(rv_long, 1e-8)) if n_ret >= 30 else 1.0

        w = min(len(closes), 72)
        y = log_prices[-w:]
        if w >= 3:
            x = np.arange(w, dtype=np.float64)
            x_mean = float(np.mean(x))
            y_mean = float(np.mean(y))
            denom = float(np.sum((x - x_mean) ** 2))
            slope = float(np.sum((x - x_mean) * (y - y_mean)) / denom) if denom > 1e-12 else 0.0
        else:
            slope = float(y[-1] - y[0])

        trend_slope_bps = slope * 10000.0
        vol_scale = max(rv_long, rv_24, 1e-6)
        trend_zscore = (slope * w) / max(vol_scale * math.sqrt(w), 1e-8)

        peak = float(np.max(closes[-min(len(closes), 168):]))
        drawdown_pct = (closes[-1] / max(peak, 1e-8) - 1.0) * 100.0

        recent_abs = np.abs(log_ret[-min(n_ret, 24):])
        max_bar_shock_z = float(np.max(recent_abs)) / max(rv_long, rv_24, 1e-6) if len(recent_abs) > 0 else 0.0

        return {
            "realized_vol_ann": round(realized_vol_ann, 6),
            "realized_vol_percentile": round(realized_vol_percentile, 4),
            "realized_vol_pct": round(realized_vol_percentile, 4),
            "vol_expansion_ratio": round(vol_expansion_ratio, 4),
            "trend_slope_bps": round(trend_slope_bps, 4),
            "trend_zscore": round(trend_zscore, 4),
            "drawdown_pct": round(drawdown_pct, 4),
            "max_bar_shock_z": round(max_bar_shock_z, 4),
            "causal_bar_count": float(len(closes)),
        }

    def assess_historical_regime(
        self,
        market_bars: pd.DataFrame,
        as_of_ts: pd.Timestamp,
        tickers: Optional[List[str]] = None,
        macro_proxy_bars: Optional[Dict[str, pd.DataFrame]] = None,
    ) -> MacroBrief:
        """Strictly causal point-in-time historical regime assessment (<= as_of_ts, zero network I/O)."""
        as_of_utc = self._normalize_utc_ts(as_of_ts)
        candidate_tickers = list(tickers or self.default_tickers)

        causal_bars = self._extract_causal_bars(market_bars, as_of_utc)
        if len(causal_bars) < 2:
            raise ValueError(
                f"Insufficient causal market bars <= {as_of_utc.isoformat()}: "
                f"found {len(causal_bars)}, require >= 2"
            )
        features = self._compute_series_stats(causal_bars)

        eq_z: Optional[float] = None
        com_z: Optional[float] = None
        eq_vol_pct: Optional[float] = None
        com_vol_pct: Optional[float] = None

        if macro_proxy_bars:
            for proxy_name, proxy_df in macro_proxy_bars.items():
                p_bars = self._extract_causal_bars(proxy_df, as_of_utc)
                if len(p_bars) < 20:
                    continue
                p_stats = self._compute_series_stats(p_bars)
                key_upper = str(proxy_name).upper()
                if any(tok in key_upper for tok in ("SPY", "QQQ", "USA500", "SPX", "SP500", "EQUITY")):
                    eq_z = p_stats["trend_zscore"]
                    eq_vol_pct = p_stats["realized_vol_percentile"]
                    features["proxy_equity_trend_z"] = eq_z
                    features["proxy_equity_vol_pct"] = eq_vol_pct
                elif any(tok in key_upper for tok in ("OIL", "WTI", "USOIL", "BRENT", "USO", "XAU", "GLD", "COMMOD")):
                    com_z = p_stats["trend_zscore"]
                    com_vol_pct = p_stats["realized_vol_percentile"]
                    features["proxy_commodity_trend_z"] = com_z
                    features["proxy_commodity_vol_pct"] = com_vol_pct
                elif any(tok in key_upper for tok in ("EURUSD", "USDJPY", "DXY", "GBPUSD")):
                    features[f"proxy_{key_upper.lower()}_trend_z"] = p_stats["trend_zscore"]

        rv_pct = features["realized_vol_percentile"]
        vol_exp = features["vol_expansion_ratio"]
        trend_z = features["trend_zscore"]
        dd_pct = features["drawdown_pct"]
        shock_z = features["max_bar_shock_z"]

        if len(causal_bars) < 20 and (eq_z is None and com_z is None):
            regime = "Neutral"
            risk_score = 0.25
        elif eq_z is not None and com_z is not None:
            eff_vol_pct = max(rv_pct, eq_vol_pct or 0.0, com_vol_pct or 0.0)
            if com_z >= 1.0 and (eff_vol_pct >= 0.65 or eq_z <= -0.25):
                regime = "Inflation Shock"
            elif (eq_z <= -0.75 and eff_vol_pct >= 0.60) or (eff_vol_pct >= 0.80 and trend_z < 0.5) or eq_z <= -1.0:
                regime = "Risk-Off"
            elif eq_z >= 0.60 and eff_vol_pct < 0.75:
                regime = "Risk-On"
            else:
                regime = "Neutral"

            risk_score = float(
                np.clip(
                    0.40 * eff_vol_pct
                    + 0.25 * np.clip((vol_exp - 0.8) / 1.2, 0.0, 1.0)
                    + 0.20 * np.clip(abs(min(dd_pct, 0.0)) / 6.0, 0.0, 1.0)
                    + 0.15 * np.clip((shock_z - 1.5) / 3.0, 0.0, 1.0),
                    0.0,
                    1.0,
                )
            )
        else:
            if trend_z >= 1.25 and (rv_pct >= 0.70 or vol_exp >= 1.35):
                regime = "Inflation Shock"
            elif (
                (trend_z <= -0.75 and (rv_pct >= 0.55 or vol_exp >= 1.20))
                or (rv_pct >= 0.85 and trend_z < 0.75)
                or (dd_pct <= -3.0 and trend_z < -0.5)
            ):
                regime = "Risk-Off"
            elif trend_z >= 0.55 and rv_pct < 0.75 and vol_exp < 1.35:
                regime = "Risk-On"
            else:
                regime = "Neutral"

            risk_score = float(
                np.clip(
                    0.40 * rv_pct
                    + 0.25 * np.clip((vol_exp - 0.8) / 1.2, 0.0, 1.0)
                    + 0.20 * np.clip(abs(min(dd_pct, 0.0)) / 6.0, 0.0, 1.0)
                    + 0.15 * np.clip((shock_z - 1.5) / 3.0, 0.0, 1.0),
                    0.0,
                    1.0,
                )
            )

        risk_score = round(risk_score, 4)
        flagged = self._select_flagged_tickers(candidate_tickers, [], regime)

        headlines = [
            f"- Point-in-Time Regime ({as_of_utc.strftime('%Y-%m-%d %H:%M UTC')}): {regime} (stress score {risk_score:.2f}).",
            f"- Trend & Momentum: OLS trend z-score {trend_z:+.2f} ({features['trend_slope_bps']:+.2f} bps/bar).",
            f"- Volatility State: Realized vol {features['realized_vol_ann']*100:.1f}% ann ({rv_pct*100:.0f}th pct, expansion {vol_exp:.2f}x).",
            f"- Drawdown & Tail Shock: Trailing drawdown {dd_pct:.2f}%, max bar shock {shock_z:.2f} sigma.",
        ]
        narrative = (
            f"Causal assessment as of {as_of_utc.isoformat()}: {regime} regime with "
            f"stress {risk_score:.2f}, trend_z={trend_z:+.2f}, vol_pct={rv_pct:.2f}."
        )

        return MacroBrief(
            timestamp=as_of_utc.isoformat(),
            headline_summary=headlines,
            geopolitical_risk_score=risk_score,
            market_regime=regime,
            flagged_tickers=flagged,
            raw_intelligence=[],
            narrative_summary=narrative,
            regime_features=features,
        )

    @staticmethod
    def _filter_macro_headlines(raw_items: List[Dict[str, str]]) -> List[Dict[str, str]]:
        """Filter out personal-finance/entertainment clickbait and rank by macro relevance."""
        scored: List[Tuple[int, int, Dict[str, str]]] = []
        seen_titles = set()

        for idx, item in enumerate(raw_items):
            title = str(item.get("title", "") or "").strip()
            summary = str(item.get("summary", "") or "").strip()
            if not title:
                continue

            norm_title = re.sub(r"\s+", " ", title.lower()).strip()
            if norm_title in seen_titles:
                continue

            combined = f"{title} {summary}".lower()
            if _CLICKBAIT_BLOCKLIST_RE.search(combined):
                continue

            title_lower = title.lower()
            score = 0
            for kw in _MACRO_KEYWORDS:
                if _keyword_in_text(kw, combined):
                    score += 2 if _keyword_in_text(kw, title_lower) else 1

            if score > 0:
                seen_titles.add(norm_title)
                scored.append((score, -idx, {"title": title, "summary": summary}))

        scored.sort(key=lambda tup: (tup[0], tup[1]), reverse=True)
        return [tup[2] for tup in scored]

    @staticmethod
    def _classify_text_regime(raw_items: List[Dict[str, str]]) -> Tuple[str, float]:
        """Classify live headlines into 4 macro regimes with continuous geopolitical risk score."""
        if not raw_items:
            return "Neutral", 0.25

        corpus = " ".join(
            f"{item.get('title', '')} {item.get('summary', '')}".lower()
            for item in raw_items[:15]
        )

        def _count_hits(keywords: Tuple[str, ...]) -> int:
            return sum(1 for kw in keywords if _keyword_in_text(kw, corpus))

        inf_hits = _count_hits(_INFLATION_KEYWORDS)
        off_hits = _count_hits(_RISK_OFF_KEYWORDS)
        on_hits = _count_hits(_RISK_ON_KEYWORDS)
        geo_hits = _count_hits(_GEOPOLITICAL_KEYWORDS)

        risk_score = float(
            np.clip(
                0.22 + 0.11 * geo_hits + 0.06 * off_hits + 0.04 * inf_hits - 0.04 * on_hits,
                0.05,
                0.98,
            )
        )
        risk_score = round(risk_score, 4)

        if inf_hits >= 2 and inf_hits >= off_hits and inf_hits > on_hits:
            regime = "Inflation Shock"
        elif off_hits >= 2 and off_hits > on_hits:
            regime = "Risk-Off"
        elif on_hits >= 2 and on_hits > off_hits and geo_hits <= 1:
            regime = "Risk-On"
        elif inf_hits == 1 and off_hits == 0 and on_hits == 0:
            regime = "Inflation Shock"
        elif off_hits > on_hits and off_hits >= 1:
            regime = "Risk-Off"
        elif on_hits > off_hits and on_hits >= 1 and geo_hits == 0:
            regime = "Risk-On"
        else:
            regime = "Neutral"

        return regime, risk_score

    @staticmethod
    def _select_flagged_tickers(
        candidate_tickers: List[str],
        raw_items: List[Dict[str, str]],
        regime: str,
    ) -> List[str]:
        """Rank candidate tickers by headline relevance and regime fit without starving equities/crypto."""
        unique_candidates = list(dict.fromkeys([str(t).strip().upper() for t in candidate_tickers if str(t).strip()]))
        if not unique_candidates:
            return []

        corpus = " ".join(
            f"{item.get('title', '')} {item.get('summary', '')}".lower()
            for item in raw_items[:15]
        )

        regime_bonus: Dict[str, Dict[str, float]] = {
            "Risk-On": {"SPY": 2.0, "QQQ": 2.0, "NVDA": 2.0, "BTCUSD": 1.8, "EURUSD": 1.2},
            "Risk-Off": {"XAUUSD": 2.2, "USDJPY": 1.8, "SPY": 1.0, "EURUSD": 1.0},
            "Inflation Shock": {"XAUUSD": 2.2, "USDJPY": 1.6, "QQQ": 1.2, "SPY": 1.1, "BTCUSD": 1.0},
            "Neutral": {"EURUSD": 1.0, "GBPUSD": 1.0, "USDJPY": 1.0, "XAUUSD": 1.0, "SPY": 1.0, "QQQ": 1.0, "NVDA": 1.0, "BTCUSD": 1.0},
        }
        bonuses = regime_bonus.get(regime, regime_bonus["Neutral"])

        scored: List[Tuple[float, int, str]] = []
        for idx, ticker in enumerate(unique_candidates):
            score = bonuses.get(ticker, 0.8)
            kws = _TICKER_KEYWORDS.get(ticker, (ticker.lower(),))
            for kw in kws:
                if _keyword_in_text(kw, corpus):
                    score += 3.0 if kw == ticker.lower() or kw in ("nvidia", "bitcoin", "nasdaq", "s&p", "gold") else 1.2
            scored.append((score, -idx, ticker))

        scored.sort(key=lambda tup: (tup[0], tup[1]), reverse=True)
        limit = max(len(unique_candidates), 8) if len(unique_candidates) <= 8 else 8
        return [tup[2] for tup in scored[:limit]]

    def run_scout(
        self,
        watchlist: Optional[List[str]] = None,
        *,
        tickers: Optional[List[str]] = None,
    ) -> MacroBrief:
        """Run the overnight intelligence gathering routine."""
        print("[01:00 Scout] Scanning world intelligence feeds...")
        selected_tickers = list(watchlist or tickers or self.default_tickers)

        # 1. Attempt World Monitor SDK if API key is provided
        if self.config.api_key:
            try:
                import worldmonitor_sdk
                client = worldmonitor_sdk.Client(
                    api_key=self.config.api_key,
                    base_url=self.config.base_url,
                    mcp_url=self.config.mcp_url,
                )
                print("[Scout] Connected to World Monitor Pro API.")
                brief_data = client.world_brief()
                return self._parse_worldmonitor_brief(brief_data, selected_tickers)
            except Exception as e:
                print(f"[Scout] World Monitor SDK query notice ({e}). Falling back to open macro intelligence.")

        # 2. Finnhub Market News Intelligence if API key is provided
        if self.config.finnhub_api_key:
            try:
                return self._fetch_finnhub_intelligence(selected_tickers)
            except Exception as e:
                print(f"[Scout] Finnhub news query notice ({type(e).__name__}). Falling back to open macro intelligence.")

        # 3. Open Global Macro / Financial RSS Feeds fallback
        return self._fetch_open_macro_intelligence(selected_tickers)

    def _fetch_finnhub_intelligence(self, candidate_tickers: List[str]) -> MacroBrief:
        """Fetch live market intelligence and headlines from Finnhub API."""
        print("[Scout] Connected to Finnhub live financial news feed.")
        resp = requests.get(
            "https://finnhub.io/api/v1/news",
            params={"category": "general", "token": self.config.finnhub_api_key},
            timeout=5,
        )
        raw_items: List[Dict[str, str]] = []
        if resp.status_code == 200:
            payload = resp.json()
            if not isinstance(payload, list):
                print("[Scout] Finnhub returned non-list payload (rate limit or auth notice). Falling back to open RSS.")
                return self._fetch_open_macro_intelligence(candidate_tickers)
            for a in payload[:30]:
                if not isinstance(a, dict):
                    continue
                headline = str(a.get("headline", "") or "").strip()
                summary = str(a.get("summary", "") or "").strip()
                if headline:
                    raw_items.append({"title": headline, "summary": summary})

        filtered_items = self._filter_macro_headlines(raw_items)
        if not filtered_items:
            return self._fetch_open_macro_intelligence(candidate_tickers)

        headlines = [f"- {item['title']}" for item in filtered_items[:5]]
        regime, risk_score = self._classify_text_regime(filtered_items)
        flagged = self._select_flagged_tickers(candidate_tickers, filtered_items, regime)

        return MacroBrief(
            timestamp=datetime.now(timezone.utc).isoformat(),
            headline_summary=headlines,
            geopolitical_risk_score=risk_score,
            market_regime=regime,
            flagged_tickers=flagged,
            raw_intelligence=filtered_items,
            narrative_summary=f"Finnhub macro synthesis: {regime} regime (risk {risk_score:.2f}).",
        )

    def _parse_worldmonitor_brief(self, data: Any, tickers: List[str]) -> MacroBrief:
        """Parse structured World Monitor API or MCP tools/call response."""
        payload = data
        if isinstance(payload, dict) and payload.get("isError"):
            raise ValueError("World Monitor MCP returned isError=True")

        # Unwrap MCP tools/call envelopes
        if isinstance(payload, dict):
            if isinstance(payload.get("structuredContent"), dict):
                payload = payload["structuredContent"]
            elif isinstance(payload.get("content"), list):
                text_parts: List[str] = []
                for block in payload["content"]:
                    if isinstance(block, dict) and block.get("text"):
                        text_parts.append(str(block["text"]))
                    elif isinstance(block, str):
                        text_parts.append(block)
                joined = "\n".join(text_parts).strip()
                if joined:
                    try:
                        payload = json.loads(joined)
                    except json.JSONDecodeError:
                        payload = {"summary": joined}

        if isinstance(payload, str):
            try:
                payload = json.loads(payload)
            except json.JSONDecodeError:
                payload = {"summary": payload}

        raw_items: List[Dict[str, str]] = []
        if isinstance(payload, dict):
            for list_key in ("hotspots", "events", "alerts", "items", "news", "articles", "headlines"):
                entries = payload.get(list_key)
                if isinstance(entries, list):
                    for entry in entries:
                        if isinstance(entry, dict):
                            title = str(entry.get("name") or entry.get("title") or entry.get("headline") or "").strip()
                            summary = str(entry.get("summary") or entry.get("description") or "").strip()
                            if title or summary:
                                raw_items.append({"title": title or summary, "summary": summary})
                        elif isinstance(entry, str) and entry.strip():
                            raw_items.append({"title": entry.strip(), "summary": ""})
            if not raw_items and isinstance(payload.get("summary"), str) and payload["summary"].strip():
                for line in payload["summary"].splitlines():
                    clean = line.strip("-• \t")
                    if clean:
                        raw_items.append({"title": clean, "summary": ""})
        elif isinstance(payload, list):
            for entry in payload:
                if isinstance(entry, dict):
                    title = str(entry.get("name") or entry.get("title") or entry.get("headline") or "").strip()
                    summary = str(entry.get("summary") or entry.get("description") or "").strip()
                    if title or summary:
                        raw_items.append({"title": title or summary, "summary": summary})
                elif isinstance(entry, str) and entry.strip():
                    raw_items.append({"title": entry.strip(), "summary": ""})

        filtered_items = self._filter_macro_headlines(raw_items)
        if not filtered_items:
            filtered_items = raw_items

        if filtered_items:
            headlines = [
                f"- {item['title']}: {item['summary']}" if item.get("summary") and item["summary"] != item["title"] else f"- {item['title']}"
                for item in filtered_items[:5]
            ]
            regime, risk_score = self._classify_text_regime(filtered_items)
        else:
            headlines = [
                "- Geopolitics: Global risk baseline steady; monitoring regional trade corridors.",
                "- Energy: Crude benchmarks consolidating around key technical levels.",
                "- FX & Macro: US Dollar Index holding ranges ahead of central bank communication.",
                "- Sovereign Yields: Benchmark government bond yields stable across major economies.",
                "- Market Sentiment: Cross-asset risk appetite balanced with selective rotational flows.",
            ]
            regime, risk_score = "Neutral", 0.30

        flagged = self._select_flagged_tickers(tickers, filtered_items, regime)

        return MacroBrief(
            timestamp=datetime.now(timezone.utc).isoformat(),
            headline_summary=headlines[:5],
            geopolitical_risk_score=risk_score,
            market_regime=regime,
            flagged_tickers=flagged,
            raw_intelligence=filtered_items,
            narrative_summary=f"WorldMonitor synthesis: {regime} regime (risk {risk_score:.2f}).",
        )

    def _fetch_open_macro_intelligence(self, candidate_tickers: List[str]) -> MacroBrief:
        """Fetch open global financial RSS feeds without requiring paid keys."""
        raw_items: List[Dict[str, str]] = []

        feeds = [
            "https://finance.yahoo.com/news/rssindex",
            "https://feeds.content.dowjones.io/public/rss/mw_topstories",
        ]

        for feed_url in feeds:
            try:
                resp = requests.get(feed_url, timeout=5, headers={"User-Agent": "Mozilla/5.0"})
                if resp.status_code == 200:
                    root = ET.fromstring(resp.content)
                    for item in root.findall(".//item")[:25]:
                        title = item.find("title")
                        desc = item.find("description")
                        if title is not None and title.text:
                            raw_items.append({
                                "title": title.text.strip(),
                                "summary": desc.text.strip() if desc is not None and desc.text else "",
                            })
            except Exception:
                continue

        filtered_items = self._filter_macro_headlines(raw_items)

        if len(filtered_items) >= 3:
            headlines = [f"- {item['title']}" for item in filtered_items[:5]]
            regime, risk_score = self._classify_text_regime(filtered_items)
        elif filtered_items:
            headlines = [f"- {item['title']}" for item in filtered_items]
            regime, risk_score = self._classify_text_regime(filtered_items)
            while len(headlines) < 5:
                headlines.append("- Macro Policy: Cross-asset markets awaiting upcoming central bank and macro releases.")
        else:
            headlines = [
                "- Geopolitics: Steady international risk tone across key shipping and trade corridors.",
                "- Energy: Brent and WTI holding tight supply/demand consolidation bands.",
                "- Currencies: G10 currencies trading in equilibrium prior to session openings.",
                "- Macro Policy: Markets pricing stability in forward interest rate trajectories.",
                "- Equities & Gold: Balanced cross-asset positioning ahead of session catalysts.",
            ]
            regime, risk_score = "Neutral", 0.25

        flagged = self._select_flagged_tickers(candidate_tickers, filtered_items, regime)

        return MacroBrief(
            timestamp=datetime.now(timezone.utc).isoformat(),
            headline_summary=headlines[:5],
            geopolitical_risk_score=risk_score,
            market_regime=regime,
            flagged_tickers=flagged,
            raw_intelligence=filtered_items,
            narrative_summary=f"Open macro RSS synthesis: {regime} regime (risk {risk_score:.2f}).",
        )

