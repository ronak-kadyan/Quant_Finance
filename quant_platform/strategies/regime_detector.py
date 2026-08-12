"""
regime_detector.py
===================
Classifies each bar's market regime -- the mechanical part of what a
discretionary trader eyeballs on a chart before picking which strategy
from the table applies. Uses:

  - ADX (Average Directional Index): trend strength. High ADX + directional
    +DI/-DI spread -> trending (up or down). Low ADX -> non-trending.
  - Bollinger Band width (normalized): a tight band signals consolidation
    (low volatility, coiling for a breakout); a wide, non-trending band
    signals a choppy range.

This is a mechanical approximation of "Best Market Condition" in the
strategy table -- it doesn't replace a trader's judgment, but gives a
reproducible starting point.
"""

from __future__ import annotations

import numpy as np
import pandas as pd


def compute_adx(df: pd.DataFrame, period: int = 14) -> pd.DataFrame:
    """Returns a DataFrame with columns: adx, plus_di, minus_di."""
    high, low, close = df["high"], df["low"], df["close"]

    up_move = high.diff()
    down_move = -low.diff()
    plus_dm = np.where((up_move > down_move) & (up_move > 0), up_move, 0.0)
    minus_dm = np.where((down_move > up_move) & (down_move > 0), down_move, 0.0)

    tr = pd.concat([
        high - low,
        (high - close.shift()).abs(),
        (low - close.shift()).abs(),
    ], axis=1).max(axis=1)

    atr = tr.ewm(alpha=1 / period, min_periods=period, adjust=False).mean()
    plus_di = 100 * pd.Series(plus_dm, index=df.index).ewm(alpha=1 / period, min_periods=period, adjust=False).mean() / atr
    minus_di = 100 * pd.Series(minus_dm, index=df.index).ewm(alpha=1 / period, min_periods=period, adjust=False).mean() / atr

    dx = 100 * (plus_di - minus_di).abs() / (plus_di + minus_di).replace(0, np.nan)
    adx = dx.ewm(alpha=1 / period, min_periods=period, adjust=False).mean()

    return pd.DataFrame({"adx": adx, "plus_di": plus_di, "minus_di": minus_di, "atr": atr})


def classify_regime(
    df: pd.DataFrame,
    adx_trend_threshold: float = 22.0,
    bb_period: int = 20,
    bb_consolidation_pctile: float = 0.25,
) -> pd.DataFrame:
    """
    Returns a DataFrame aligned to df.index with columns:
        adx, plus_di, minus_di, atr, bb_width, regime
    regime in {"uptrend", "downtrend", "range", "consolidation"}
    """
    adx_df = compute_adx(df)

    sma = df["close"].rolling(bb_period).mean()
    std = df["close"].rolling(bb_period).std()
    bb_width = ((sma + 2 * std) - (sma - 2 * std)) / sma  # normalized band width
    bb_width_pctile = bb_width.rolling(100, min_periods=20).apply(
        lambda x: (x.rank(pct=True).iloc[-1]) if len(x.dropna()) > 0 else np.nan, raw=False
    )

    regime = []
    for i in range(len(df)):
        adx = adx_df["adx"].iloc[i]
        plus_di = adx_df["plus_di"].iloc[i]
        minus_di = adx_df["minus_di"].iloc[i]
        bbw_pct = bb_width_pctile.iloc[i]

        if pd.isna(adx):
            regime.append("unknown")
        elif adx >= adx_trend_threshold and plus_di > minus_di:
            regime.append("uptrend")
        elif adx >= adx_trend_threshold and minus_di > plus_di:
            regime.append("downtrend")
        elif not pd.isna(bbw_pct) and bbw_pct <= bb_consolidation_pctile:
            regime.append("consolidation")
        else:
            regime.append("range")

    result = adx_df.copy()
    result["bb_width"] = bb_width
    result["regime"] = regime
    return result