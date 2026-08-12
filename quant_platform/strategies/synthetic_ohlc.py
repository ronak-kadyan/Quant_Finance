"""
synthetic_ohlc.py
==================
Generates synthetic OHLCV data with deliberately engineered regime segments
(trending, ranging, breakout) so the discretionary strategy engine's
sub-strategies can each be exercised and verified against known conditions,
rather than testing blind against a pure random walk.
"""

from __future__ import annotations

import numpy as np
import pandas as pd


def generate_regime_ohlcv(seed: int = 42) -> pd.DataFrame:
    """
    Builds ~400 bars split into four labeled segments:
      1. Uptrend (steady drift + pullbacks)      -> exercises Trend Following
      2. Range-bound / choppy (mean-reverting)     -> exercises Mean Reversion
      3. Tight consolidation then a sharp breakout -> exercises Breakout Trading
      4. Downtrend (steady decline + rallies)      -> exercises Trend Following (short side)

    Returns a DataFrame indexed by date with columns: open, high, low, close, volume.
    """
    rng = np.random.default_rng(seed)
    dates = pd.bdate_range("2024-01-01", periods=400)

    closes = []
    price = 100.0

    # --- Segment 1: Uptrend with pullbacks (100 bars) ---
    for i in range(100):
        drift = 0.35
        noise = rng.normal(0, 0.9)
        # inject periodic pullbacks every ~15 bars
        if i % 15 in (5, 6, 7):
            noise -= 1.2
        price += drift + noise
        closes.append(price)

    # --- Segment 2: Range-bound / choppy (100 bars), oscillating around a level ---
    # Low-amplitude, high-noise oscillation so no short window shows a clean
    # sustained direction (which would otherwise falsely read as a trend).
    center = closes[-1]
    for i in range(100):
        price = center + 2.5 * np.sin(i / 9) + rng.normal(0, 2.2)
        closes.append(price)

    # --- Segment 3: Tight consolidation (60 bars) then sharp breakout (40 bars) ---
    consolidation_center = closes[-1]
    for i in range(60):
        price = consolidation_center + rng.normal(0, 0.4)
        closes.append(price)
    breakout_start = closes[-1]
    for i in range(40):
        price = breakout_start + i * 1.1 + rng.normal(0, 0.6)
        closes.append(price)

    # --- Segment 4: Downtrend with rallies (100 bars) ---
    for i in range(100):
        drift = -0.35
        noise = rng.normal(0, 0.9)
        if i % 15 in (5, 6, 7):
            noise += 1.2
        price += drift + noise
        closes.append(price)

    closes = np.array(closes)
    n = len(closes)

    # Synthesize open/high/low around each close with realistic small ranges,
    # and occasionally exaggerate wicks to produce genuine pin-bar/engulfing shapes.
    opens = np.empty(n)
    highs = np.empty(n)
    lows = np.empty(n)
    opens[0] = closes[0]
    for i in range(n):
        prev_close = closes[i - 1] if i > 0 else closes[0]
        opens[i] = prev_close + rng.normal(0, 0.3)
        body_hi, body_lo = max(opens[i], closes[i]), min(opens[i], closes[i])
        wick = abs(rng.normal(0.6, 0.5))
        # occasionally produce a long-wick pin-bar-like candle
        if rng.random() < 0.08:
            wick += rng.uniform(1.5, 3.0)
        highs[i] = body_hi + abs(rng.normal(0.3, 0.3)) + (wick if rng.random() < 0.5 else 0)
        lows[i] = body_lo - abs(rng.normal(0.3, 0.3)) - (wick if rng.random() >= 0.5 else 0)

    volume = rng.integers(1_000_000, 5_000_000, size=n).astype(float)
    # Bump volume during the breakout segment (bars 260-300) to simulate real
    # institutional-backed breakouts vs a low-volume fakeout elsewhere.
    volume[260:300] *= rng.uniform(2.0, 3.5, size=40)

    df = pd.DataFrame({
        "open": opens, "high": highs, "low": lows, "close": closes, "volume": volume,
    }, index=dates)

    # Regime label column purely for validation/plotting -- not used by the engine itself.
    regime = (["uptrend"] * 100) + (["range"] * 100) + (["consolidation"] * 60) + (["breakout"] * 40) + (["downtrend"] * 100)
    df["true_regime"] = regime

    return df