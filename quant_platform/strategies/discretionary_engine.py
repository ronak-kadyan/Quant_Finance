"""
discretionary_engine.py
========================
Mechanizes the parts of the discretionary strategy table that CAN be
mechanized:

  - Trend Following: buy pullbacks in an uptrend, sell rallies in a downtrend,
    confirmed by a bullish/bearish price-action pattern (the "is this a
    healthy pullback or a reversal" judgment call is approximated by
    requiring the pattern confirmation + regime still intact).
  - Mean Reversion: fade extreme moves in a ranging market (z-score vs the
    rolling mean), confirmed by a reversal price-action pattern.
  - Breakout Trading: enter on a break of a consolidation range's high/low,
    filtered by a volume threshold to distinguish a real breakout from a
    likely fakeout (the "institutional volume vs retail trap" judgment).

What this deliberately does NOT do (and can't, honestly):
  - Event-Driven trading (needs a live news/earnings feed, out of scope here).
  - The "Contextual Veto Power" pillar -- deciding a setup is too dangerous
    given today's specific context is fundamentally a human judgment call.
    This engine will flag conditions (e.g. ADX flattening, regime="unknown")
    but does not simulate reading a macro calendar.
  - Meticulous journaling of *emotional state* -- the engine logs a
    mechanical "reason" string per signal, which is a starting point for a
    real trading journal, not a replacement for one.

Dynamic Risk Management: stop-loss distance and position size both scale
with current ATR (volatility), rather than using a fixed stop percentage.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from quant_platform.strategies.regime_detector import classify_regime
from quant_platform.strategies.price_action import annotate_price_action


def generate_discretionary_signals(
    df: pd.DataFrame,
    breakout_lookback: int = 20,
    breakout_volume_mult: float = 1.5,
    mean_reversion_zscore: float = 2.0,
    mean_reversion_lookback: int = 20,
    atr_stop_mult: float = 1.5,
    risk_per_trade: float = 0.01,
    account_equity: float = 100_000.0,
) -> pd.DataFrame:
    """
    df: OHLCV DataFrame (columns open, high, low, close, volume), indexed by date.

    Returns df joined with:
        regime, adx, atr, is_bullish_pin, is_bearish_pin,
        is_bullish_engulfing, is_bearish_engulfing,
        signal ("BUY" | "SELL" | "HOLD"),
        reason (str -- the mechanical justification, journal-starter),
        stop_loss (price level, NaN if signal == "HOLD"),
        position_size (shares, ATR-risk-sized, NaN if signal == "HOLD"),
        strategy_used (str, which row of the table fired)
    """
    regime_df = classify_regime(df)
    pa_df = annotate_price_action(df)
    out = pd.concat([df, regime_df, pa_df], axis=1)

    # Mean-reversion z-score vs rolling mean
    roll_mean = df["close"].rolling(mean_reversion_lookback).mean()
    roll_std = df["close"].rolling(mean_reversion_lookback).std()
    out["zscore"] = (df["close"] - roll_mean) / roll_std.replace(0, np.nan)

    # Breakout reference levels (prior N-bar high/low, EXCLUDING current bar)
    out["breakout_high"] = df["high"].shift(1).rolling(breakout_lookback).max()
    out["breakout_low"] = df["low"].shift(1).rolling(breakout_lookback).min()
    out["avg_volume"] = df["volume"].rolling(breakout_lookback).mean()
    # Use the PRIOR bar's regime for the breakout gate: the breakout candle
    # itself often flips the regime detector to "uptrend"/"downtrend" the
    # instant it fires (since ADX reacts immediately to the sharp move), so
    # gating on the current bar's regime would make a real breakout
    # invisible to its own entry condition. What matters is whether price
    # was consolidating going INTO this bar.
    out["was_consolidating"] = out["regime"].shift(1).isin(["consolidation", "range"])

    signals, reasons, stops, sizes, strategies_used = [], [], [], [], []

    for i in range(len(out)):
        row = out.iloc[i]
        signal, reason, stop, size, strat = "HOLD", "No qualifying setup.", np.nan, np.nan, ""

        if pd.isna(row["atr"]) or row["atr"] == 0:
            signals.append(signal); reasons.append("Insufficient history for ATR."); stops.append(stop); sizes.append(size); strategies_used.append(strat)
            continue

        # --- Breakout Trading: checked FIRST. A confirmed breakout is a more
        # specific, rarer setup than a same-direction trend continuation, and
        # by the time price actually clears the range, ADX has often already
        # flipped this bar's own regime to "uptrend"/"downtrend" -- so if
        # Trend Following were checked first it would silently steal these
        # bars. Gating on `was_consolidating` (the PRIOR bar's regime) avoids
        # that ordering trap.
        if row["was_consolidating"] and not pd.isna(row["breakout_high"]):
            volume_confirmed = row["volume"] >= breakout_volume_mult * row["avg_volume"] if not pd.isna(row["avg_volume"]) else False
            if row["close"] > row["breakout_high"] and volume_confirmed:
                signal = "BUY"
                reason = (f"Breakout above {breakout_lookback}-bar high ({row['breakout_high']:.2f}) "
                          f"on {row['volume']/row['avg_volume']:.1f}x avg volume -- treated as institutional, not a fakeout.")
                strat = "Breakout Trading"
                stop = row["breakout_high"] - atr_stop_mult * row["atr"] * 0.5  # tighter stop just under the breakout level
            elif row["close"] < row["breakout_low"] and volume_confirmed:
                signal = "SELL"
                reason = (f"Breakdown below {breakout_lookback}-bar low ({row['breakout_low']:.2f}) "
                          f"on {row['volume']/row['avg_volume']:.1f}x avg volume -- treated as institutional, not a fakeout.")
                strat = "Breakout Trading"
                stop = row["breakout_low"] + atr_stop_mult * row["atr"] * 0.5
            elif (row["close"] > row["breakout_high"] or row["close"] < row["breakout_low"]) and not volume_confirmed:
                reason = "Price broke the range but volume did not confirm -- likely fakeout, staying flat (contextual veto)."

        # --- Trend Following: buy pullback in uptrend / sell rally in downtrend ---
        if signal == "HOLD" and row["regime"] == "uptrend" and (row["is_bullish_pin"] or row["is_bullish_engulfing"]):
            signal = "BUY"
            pattern = "bullish pin bar" if row["is_bullish_pin"] else "bullish engulfing bar"
            reason = f"Uptrend intact (ADX={row['adx']:.1f}, +DI>-DI); pullback confirmed by {pattern}."
            strat = "Trend Following"
            stop = row["close"] - atr_stop_mult * row["atr"]

        elif signal == "HOLD" and row["regime"] == "downtrend" and (row["is_bearish_pin"] or row["is_bearish_engulfing"]):
            signal = "SELL"
            pattern = "bearish pin bar" if row["is_bearish_pin"] else "bearish engulfing bar"
            reason = f"Downtrend intact (ADX={row['adx']:.1f}, -DI>+DI); rally confirmed by {pattern}."
            strat = "Trend Following"
            stop = row["close"] + atr_stop_mult * row["atr"]

        # --- Mean Reversion: fade extremes in a ranging market ---
        # The reversal pattern often confirms a bar or two after the extreme
        # print itself forms, not necessarily on the exact same bar -- so we
        # look for an extreme z-score in the last 2 bars, confirmed by a
        # reversal pattern on the current bar.
        elif signal == "HOLD" and row["regime"] == "range":
            recent_zscores = out["zscore"].iloc[max(0, i - 2):i + 1]
            recent_min, recent_max = recent_zscores.min(), recent_zscores.max()
            if recent_min <= -mean_reversion_zscore and (row["is_bullish_pin"] or row["is_bullish_engulfing"]):
                signal = "BUY"
                pattern = "bullish pin bar" if row["is_bullish_pin"] else "bullish engulfing bar"
                reason = f"Ranging market, price reached {recent_min:.2f} std below mean recently; fading oversold extreme, confirmed by {pattern}."
                strat = "Mean Reversion"
                stop = row["close"] - atr_stop_mult * row["atr"]
            elif recent_max >= mean_reversion_zscore and (row["is_bearish_pin"] or row["is_bearish_engulfing"]):
                signal = "SELL"
                pattern = "bearish pin bar" if row["is_bearish_pin"] else "bearish engulfing bar"
                reason = f"Ranging market, price reached {recent_max:.2f} std above mean recently; fading overbought extreme, confirmed by {pattern}."
                strat = "Mean Reversion"
                stop = row["close"] + atr_stop_mult * row["atr"]

        # Dynamic position sizing: risk a fixed fraction of equity, sized inversely to stop distance (ATR-based).
        if signal in ("BUY", "SELL") and not pd.isna(stop):
            stop_distance = abs(row["close"] - stop)
            if stop_distance > 0:
                size = (account_equity * risk_per_trade) / stop_distance

        signals.append(signal); reasons.append(reason); stops.append(stop); sizes.append(size); strategies_used.append(strat)

    out["signal"] = signals
    out["reason"] = reasons
    out["stop_loss"] = stops
    out["position_size"] = sizes
    out["strategy_used"] = strategies_used
    return out