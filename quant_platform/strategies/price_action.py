"""
price_action.py
================
Detects the two candlestick patterns named explicitly in the strategy
table: pin bars and engulfing bars. Used as confirmation signals for
Trend Following entries (pullback reversal) and as the core trigger for
the standalone Price Action strategy.
"""

from __future__ import annotations

import pandas as pd


def detect_pin_bar(df: pd.DataFrame, wick_body_ratio: float = 2.0) -> pd.DataFrame:
    """
    A pin bar has a small body and a long wick on one side, signaling
    rejection of that price extreme.
    Returns columns: is_bullish_pin, is_bearish_pin
    """
    body = (df["close"] - df["open"]).abs()
    upper_wick = df["high"] - df[["open", "close"]].max(axis=1)
    lower_wick = df[["open", "close"]].min(axis=1) - df["low"]
    total_range = (df["high"] - df["low"]).replace(0, 1e-9)

    is_bullish_pin = (
        (lower_wick >= wick_body_ratio * body.replace(0, 1e-9))
        & (lower_wick / total_range > 0.55)
        & (upper_wick < body + 1e-9)
    )
    is_bearish_pin = (
        (upper_wick >= wick_body_ratio * body.replace(0, 1e-9))
        & (upper_wick / total_range > 0.55)
        & (lower_wick < body + 1e-9)
    )

    return pd.DataFrame({"is_bullish_pin": is_bullish_pin, "is_bearish_pin": is_bearish_pin})


def detect_engulfing(df: pd.DataFrame) -> pd.DataFrame:
    """
    A bullish engulfing bar's body fully engulfs the prior (bearish) bar's
    body, signaling a potential reversal up; bearish engulfing is the mirror.
    Returns columns: is_bullish_engulfing, is_bearish_engulfing
    """
    prev_open = df["open"].shift(1)
    prev_close = df["close"].shift(1)

    prev_bearish = prev_close < prev_open
    prev_bullish = prev_close > prev_open
    curr_bullish = df["close"] > df["open"]
    curr_bearish = df["close"] < df["open"]

    is_bullish_engulfing = (
        prev_bearish & curr_bullish
        & (df["open"] <= prev_close) & (df["close"] >= prev_open)
    )
    is_bearish_engulfing = (
        prev_bullish & curr_bearish
        & (df["open"] >= prev_close) & (df["close"] <= prev_open)
    )

    return pd.DataFrame({
        "is_bullish_engulfing": is_bullish_engulfing.fillna(False),
        "is_bearish_engulfing": is_bearish_engulfing.fillna(False),
    })


def annotate_price_action(df: pd.DataFrame) -> pd.DataFrame:
    """Convenience: returns all four pattern columns joined together."""
    pins = detect_pin_bar(df)
    engulfing = detect_engulfing(df)
    return pd.concat([pins, engulfing], axis=1)