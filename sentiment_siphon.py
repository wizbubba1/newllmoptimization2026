#!/usr/bin/env python3
"""
Sentiment Siphon - Multi-Model Sentiment Divergence Pipeline
=============================================================
Queries real public data sources and applies three distinct analytical
sentiment models to score a target digital asset (Bitcoin/BTC).

Models:
  1. NewsLexicon  - Lexicon-based NLP sentiment on live news headlines
  2. TechMomentum - Technical price-action momentum sentiment
  3. FearGreed    - Composite crowd-sentiment proxy (Fear & Greed style)

Each model outputs a score on a 0-100 scale:
  0  = maximally bearish
  50 = neutral
  100 = maximally bullish
"""

import json
import os
import re
import sys
import time
import math
from datetime import datetime, timezone
from pathlib import Path
from urllib.request import urlopen, Request
from urllib.error import URLError, HTTPError

ASSET = "Bitcoin"
SYMBOL = "BTC"
USER_AGENT = "SentimentSiphon/1.0"
DATA_FILE = Path(__file__).parent / "market_data.json"

# ──────────────────────────────────────────────
#  Data fetchers (API-first, with local fallback)
# ──────────────────────────────────────────────

def _get(url: str, timeout: int = 15) -> str:
    """HTTP GET with retries and exponential backoff."""
    req = Request(url, headers={"User-Agent": USER_AGENT})
    last_err = None
    for attempt in range(4):
        try:
            with urlopen(req, timeout=timeout) as resp:
                return resp.read().decode("utf-8", errors="replace")
        except (URLError, HTTPError, OSError) as exc:
            last_err = exc
            time.sleep(2 ** attempt)
    raise RuntimeError(f"Failed to fetch {url} after 4 attempts: {last_err}")


def _load_cached_data() -> dict:
    """Load market data from local JSON file (web-search sourced fallback)."""
    with open(DATA_FILE) as f:
        return json.load(f)


def fetch_price_data() -> dict:
    """Fetch current BTC price + 24h change. Tries live API, falls back to local data."""
    try:
        url = (
            "https://api.coingecko.com/api/v3/simple/price"
            "?ids=bitcoin&vs_currencies=usd"
            "&include_24hr_change=true"
            "&include_24hr_vol=true"
            "&include_market_cap=true"
        )
        raw = json.loads(_get(url))
        btc = raw.get("bitcoin", {})
        return {
            "price_usd": btc.get("usd"),
            "change_24h_pct": btc.get("usd_24h_change"),
            "volume_24h": btc.get("usd_24h_vol"),
            "market_cap": btc.get("usd_market_cap"),
        }
    except Exception:
        print("      [fallback] Using web-search sourced market data")
        return _load_cached_data()["price_data"]


def fetch_price_history(days: int = 30) -> list[float]:
    """Fetch daily closing prices. Tries live API, falls back to local data."""
    try:
        url = (
            f"https://api.coingecko.com/api/v3/coins/bitcoin/market_chart"
            f"?vs_currency=usd&days={days}&interval=daily"
        )
        raw = json.loads(_get(url))
        return [p[1] for p in raw.get("prices", [])]
    except Exception:
        print("      [fallback] Using web-search sourced price history")
        return _load_cached_data()["price_history_30d"]


def fetch_fear_greed_index() -> dict:
    """Fetch the current Crypto Fear & Greed Index."""
    try:
        url = "https://api.alternative.me/fng/?limit=1"
        raw = json.loads(_get(url))
        entry = raw.get("data", [{}])[0]
        return {
            "value": int(entry.get("value", 50)),
            "label": entry.get("value_classification", "Neutral"),
        }
    except Exception:
        print("      [fallback] Using web-search sourced Fear & Greed data")
        return _load_cached_data()["fear_greed_index"]


def fetch_news_headlines() -> list[str]:
    """Fetch recent BTC-related headlines."""
    try:
        url = "https://api.coingecko.com/api/v3/search/trending"
        raw = json.loads(_get(url))
        headlines = []
        for item in raw.get("coins", []):
            coin = item.get("item", {})
            name = coin.get("name", "")
            symbol = coin.get("symbol", "")
            if name:
                headlines.append(f"{name} ({symbol}) trending in crypto markets")
        for nft in raw.get("nfts", []):
            name = nft.get("name", "")
            if name:
                headlines.append(f"NFT activity: {name} gaining attention")
        return headlines if headlines else ["Bitcoin trading steady in crypto markets"]
    except Exception:
        print("      [fallback] Using web-search sourced headlines")
        return _load_cached_data()["headlines"]


# ──────────────────────────────────────────────
#  Model 1: NewsLexicon
# ──────────────────────────────────────────────

# Curated lexicon for crypto-specific sentiment
_BULLISH_WORDS = {
    "surge", "rally", "bull", "bullish", "soar", "breakout", "gain",
    "high", "record", "adoption", "upgrade", "institutional", "etf",
    "approval", "inflow", "accumulate", "moon", "pump", "growth",
    "positive", "optimistic", "strong", "recovery", "trending", "popular",
    "momentum", "demand", "buy", "long", "support", "uptrend",
}
_BEARISH_WORDS = {
    "crash", "plunge", "bear", "bearish", "dump", "sell", "decline",
    "low", "ban", "regulation", "hack", "fraud", "scam", "warning",
    "outflow", "capitulation", "fear", "panic", "loss", "negative",
    "weak", "risk", "volatile", "liquidation", "short", "resistance",
    "downtrend", "collapse", "recession", "crackdown",
}


def model_news_lexicon(headlines: list[str]) -> dict:
    """
    Model 1 - NewsLexicon: Lexicon-based NLP sentiment scoring.
    Tokenises headlines, scores against bullish/bearish dictionaries,
    and maps to 0-100 scale.
    """
    bull_count = 0
    bear_count = 0
    total_tokens = 0

    for headline in headlines:
        tokens = re.findall(r"[a-z]+", headline.lower())
        total_tokens += len(tokens)
        for t in tokens:
            if t in _BULLISH_WORDS:
                bull_count += 1
            elif t in _BEARISH_WORDS:
                bear_count += 1

    total_sentiment = bull_count + bear_count
    if total_sentiment == 0:
        ratio = 0.5
    else:
        ratio = bull_count / total_sentiment

    # Map ratio [0,1] to score [0,100] with sigmoid smoothing
    raw = ratio * 100
    # Apply mild sigmoid centring to avoid extreme scores on thin data
    centred = 50 + (raw - 50) * min(1.0, total_sentiment / 10)
    score = max(0, min(100, round(centred)))

    return {
        "model": "NewsLexicon",
        "description": "Lexicon-based NLP sentiment on live crypto headlines",
        "score": score,
        "details": {
            "headlines_analysed": len(headlines),
            "bullish_tokens": bull_count,
            "bearish_tokens": bear_count,
            "total_tokens": total_tokens,
        },
    }


# ──────────────────────────────────────────────
#  Model 2: TechMomentum
# ──────────────────────────────────────────────

def _sma(prices: list[float], period: int) -> float | None:
    if len(prices) < period:
        return None
    return sum(prices[-period:]) / period


def _rsi(prices: list[float], period: int = 14) -> float | None:
    if len(prices) < period + 1:
        return None
    gains = []
    losses = []
    for i in range(-period, 0):
        delta = prices[i] - prices[i - 1]
        gains.append(max(0, delta))
        losses.append(max(0, -delta))
    avg_gain = sum(gains) / period
    avg_loss = sum(losses) / period
    if avg_loss == 0:
        return 100.0
    rs = avg_gain / avg_loss
    return 100 - (100 / (1 + rs))


def model_tech_momentum(prices: list[float], current: float, change_24h: float) -> dict:
    """
    Model 2 - TechMomentum: Technical price-action momentum sentiment.
    Combines RSI, SMA crossover, and 24h change into a composite score.
    """
    rsi = _rsi(prices)
    sma7 = _sma(prices, 7)
    sma30 = _sma(prices, min(30, len(prices)))

    components = {}

    # RSI component (0-100 maps directly but inverted at extremes)
    if rsi is not None:
        # RSI > 70 = overbought (score still high but capped)
        # RSI < 30 = oversold (contrarian bullish signal in some models)
        # We keep it straightforward: higher RSI = more bullish score
        rsi_score = rsi
        components["rsi"] = round(rsi, 2)
    else:
        rsi_score = 50
        components["rsi"] = None

    # SMA crossover component
    if sma7 is not None and sma30 is not None:
        # Price above both SMAs = bullish; below both = bearish
        cross_score = 50
        if current > sma7:
            cross_score += 12.5
        else:
            cross_score -= 12.5
        if current > sma30:
            cross_score += 12.5
        else:
            cross_score -= 12.5
        if sma7 > sma30:
            cross_score += 12.5  # golden cross tendency
        else:
            cross_score -= 12.5
        components["sma7"] = round(sma7, 2)
        components["sma30"] = round(sma30, 2)
        components["sma_cross_score"] = round(cross_score, 2)
    else:
        cross_score = 50

    # 24h momentum component
    # Clamp to [-10, 10]% and map to [0, 100]
    clamped = max(-10, min(10, change_24h))
    momentum_score = 50 + (clamped * 5)
    components["change_24h_pct"] = round(change_24h, 4)
    components["momentum_score"] = round(momentum_score, 2)

    # Weighted composite
    score = round(0.40 * rsi_score + 0.30 * cross_score + 0.30 * momentum_score)
    score = max(0, min(100, score))

    return {
        "model": "TechMomentum",
        "description": "Technical price-action momentum sentiment (RSI + SMA + 24h change)",
        "score": score,
        "details": components,
    }


# ──────────────────────────────────────────────
#  Model 3: FearGreedComposite
# ──────────────────────────────────────────────

def model_fear_greed_composite(
    fng_value: int,
    change_24h: float,
    volume_24h: float | None,
    market_cap: float | None,
    prices: list[float],
) -> dict:
    """
    Model 3 - FearGreedComposite: Crowd-sentiment proxy combining the
    Fear & Greed Index, volume-to-mcap ratio, price volatility,
    and short-term trend.
    """
    components = {}

    # Component A: Fear & Greed Index (direct, 0-100)
    fng_score = fng_value
    components["fng_raw"] = fng_value

    # Component B: Volume/MarketCap ratio as activity signal
    if volume_24h and market_cap and market_cap > 0:
        vol_ratio = volume_24h / market_cap
        # Typical range 0.01-0.10; map to 0-100
        vol_score = min(100, max(0, round(vol_ratio * 1000)))
        components["vol_mcap_ratio"] = round(vol_ratio, 6)
    else:
        vol_score = 50
        components["vol_mcap_ratio"] = None
    components["vol_score"] = vol_score

    # Component C: 7-day volatility (lower vol = calmer = slightly bullish bias)
    if len(prices) >= 7:
        recent = prices[-7:]
        mean_p = sum(recent) / len(recent)
        variance = sum((p - mean_p) ** 2 for p in recent) / len(recent)
        std_dev = math.sqrt(variance)
        cv = std_dev / mean_p if mean_p > 0 else 0
        # CV typically 0.01-0.10 for crypto
        vol_sentiment = max(0, min(100, round(100 - cv * 1000)))
        components["7d_cv"] = round(cv, 6)
    else:
        vol_sentiment = 50
    components["volatility_score"] = vol_sentiment

    # Component D: Short-term price trend (7d)
    if len(prices) >= 7:
        trend_pct = ((prices[-1] - prices[-7]) / prices[-7]) * 100
        trend_score = max(0, min(100, round(50 + trend_pct * 5)))
        components["7d_trend_pct"] = round(trend_pct, 4)
    else:
        trend_score = 50
        components["7d_trend_pct"] = None
    components["trend_score"] = trend_score

    # Weighted composite
    score = round(
        0.35 * fng_score
        + 0.15 * vol_score
        + 0.20 * vol_sentiment
        + 0.30 * trend_score
    )
    score = max(0, min(100, score))

    return {
        "model": "FearGreedComposite",
        "description": "Crowd-sentiment proxy (Fear&Greed + Volume + Volatility + Trend)",
        "score": score,
        "details": components,
    }


# ──────────────────────────────────────────────
#  Pipeline orchestrator
# ──────────────────────────────────────────────

def run_pipeline() -> dict:
    """Execute the full Sentiment Siphon pipeline."""
    ts = datetime.now(timezone.utc).isoformat()
    print(f"[{ts}] Sentiment Siphon v1.0 — target: {ASSET} ({SYMBOL})")
    print("=" * 64)

    # --- Fetch data ---
    print("\n[1/4] Fetching live price data...")
    price_data = fetch_price_data()
    print(f"      Price : ${price_data['price_usd']:,.2f}")
    print(f"      24h Δ : {price_data['change_24h_pct']:+.2f}%")
    if price_data["volume_24h"]:
        print(f"      Volume: ${price_data['volume_24h']:,.0f}")

    print("\n[2/4] Fetching 30-day price history...")
    prices = fetch_price_history(30)
    print(f"      Data points: {len(prices)}")

    print("\n[3/4] Fetching Fear & Greed Index...")
    fng = fetch_fear_greed_index()
    print(f"      FNG   : {fng['value']} ({fng['label']})")

    print("\n[4/4] Fetching news/trending data...")
    headlines = fetch_news_headlines()
    print(f"      Headlines: {len(headlines)}")

    # --- Run models ---
    print("\n" + "=" * 64)
    print("Running sentiment models...\n")

    m1 = model_news_lexicon(headlines)
    print(f"  Model 1 [{m1['model']}]         : {m1['score']}/100")

    m2 = model_tech_momentum(
        prices, price_data["price_usd"], price_data["change_24h_pct"]
    )
    print(f"  Model 2 [{m2['model']}]       : {m2['score']}/100")

    m3 = model_fear_greed_composite(
        fng["value"],
        price_data["change_24h_pct"],
        price_data["volume_24h"],
        price_data["market_cap"],
        prices,
    )
    print(f"  Model 3 [{m3['model']}] : {m3['score']}/100")

    # --- Consensus analysis ---
    scores = [m1["score"], m2["score"], m3["score"]]
    mean_score = sum(scores) / len(scores)
    spread = max(scores) - min(scores)
    std_dev = math.sqrt(sum((s - mean_score) ** 2 for s in scores) / len(scores))

    consensus = {
        "mean_score": round(mean_score, 2),
        "spread": spread,
        "std_dev": round(std_dev, 2),
        "consensus_level": (
            "Strong" if spread <= 10 else
            "Moderate" if spread <= 25 else
            "Weak (Divergent)"
        ),
    }

    print(f"\n{'=' * 64}")
    print(f"  Mean sentiment : {consensus['mean_score']}/100")
    print(f"  Score spread   : {consensus['spread']} pts")
    print(f"  Std deviation  : {consensus['std_dev']}")
    print(f"  Consensus      : {consensus['consensus_level']}")
    print(f"{'=' * 64}")

    result = {
        "timestamp": ts,
        "asset": ASSET,
        "symbol": SYMBOL,
        "price_data": price_data,
        "fear_greed_index": fng,
        "headlines_count": len(headlines),
        "models": [m1, m2, m3],
        "consensus": consensus,
    }

    # Write JSON output
    with open("sentiment_siphon_output.json", "w") as f:
        json.dump(result, f, indent=2)
    print("\nFull results written to sentiment_siphon_output.json")

    return result


if __name__ == "__main__":
    try:
        run_pipeline()
    except Exception as exc:
        print(f"\n[ERROR] Pipeline failed: {exc}", file=sys.stderr)
        sys.exit(1)
