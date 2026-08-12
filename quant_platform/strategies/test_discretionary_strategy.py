"""
test_discretionary_strategy.py
================================
Runs the discretionary strategy engine on price data and shows exactly
where it would buy/sell and why. Two data modes:

  --mode synthetic (default) : engineered trend/range/consolidation/breakout
                                 segments, so you can see each sub-strategy
                                 (Trend Following, Mean Reversion, Breakout
                                 Trading) fire under its intended conditions.
  --mode real --ticker AAPL   : real OHLCV via yfinance (falls back to
                                 synthetic if the fetch fails).

Outputs:
  - A printed "trading journal": every BUY/SELL signal with the regime,
    the mechanical reason, stop-loss, and ATR-sized position.
  - A simple single-position backtest (enters on signal, exits on an
    opposite signal or a stop-loss hit) with a naive PnL summary --
    NOT a substitute for the full Implementer/Backtrader pipeline; this is
    a fast sanity check for the signal logic itself.
  - A chart (PNG) with regime-shaded backgrounds and buy/sell markers,
    saved to quant_platform/data/test_outputs/.

Usage:
    python -m quant_platform.tests.test_discretionary_strategy
    python -m quant_platform.tests.test_discretionary_strategy --mode real --ticker AAPL
"""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

from quant_platform.strategies.synthetic_ohlc import generate_regime_ohlcv
from quant_platform.strategies.discretionary_engine import generate_discretionary_signals

OUTPUT_DIR = Path(__file__).resolve().parent.parent / "data" / "test_outputs"

REGIME_COLORS = {
    "uptrend": "#d4f7dc", "downtrend": "#fcdcdc",
    "range": "#fff6d4", "consolidation": "#dce8fc", "unknown": "#f0f0f0",
}


def load_real_ohlcv(ticker: str, lookback_days: int = 500) -> pd.DataFrame | None:
    try:
        import yfinance as yf
        start = (pd.Timestamp.today() - pd.Timedelta(days=lookback_days)).strftime("%Y-%m-%d")
        raw = yf.download(ticker, start=start, auto_adjust=True, progress=False)
        if raw.empty:
            return None
        raw.columns = [c.lower() if isinstance(c, str) else c[0].lower() for c in raw.columns]
        return raw[["open", "high", "low", "close", "volume"]].dropna()
    except Exception as exc:
        print(f"[test] Real data fetch failed ({exc}); falling back to synthetic.")
        return None


def print_journal(signals_df: pd.DataFrame) -> None:
    trades = signals_df[signals_df["signal"] != "HOLD"]
    print(f"\n{'='*100}\nTRADING JOURNAL -- {len(trades)} signal(s)\n{'='*100}")
    for date, row in trades.iterrows():
        print(f"\n[{date.date()}] {row['signal']}  (strategy: {row['strategy_used']}, regime: {row['regime']})")
        print(f"  Price: {row['close']:.2f}  Stop: {row['stop_loss']:.2f}  Size: {row['position_size']:.1f} shares")
        print(f"  Reason: {row['reason']}")

    vetoes = signals_df[signals_df["reason"].str.contains("fakeout", case=False, na=False)]
    if len(vetoes) > 0:
        print(f"\n{'-'*100}\nCONTEXTUAL VETOES -- {len(vetoes)} setup(s) flagged and skipped\n{'-'*100}")
        for date, row in vetoes.iterrows():
            print(f"[{date.date()}] {row['reason']}")


def simple_backtest(signals_df: pd.DataFrame, starting_equity: float = 100_000.0) -> dict:
    """
    Minimal single-position simulator: enters on BUY/SELL, exits on an
    opposite signal or when price crosses the stop-loss. This is a fast
    sanity check on signal quality, not the full Backtrader Implementer.
    """
    equity = starting_equity
    position = None  # {"side": "LONG"/"SHORT", "entry_price": ..., "stop": ..., "size": ...}
    trade_log = []

    for date, row in signals_df.iterrows():
        price = row["close"]

        if position is not None:
            hit_stop = (
                (position["side"] == "LONG" and row["low"] <= position["stop"]) or
                (position["side"] == "SHORT" and row["high"] >= position["stop"])
            )
            opposite_signal = (
                (position["side"] == "LONG" and row["signal"] == "SELL") or
                (position["side"] == "SHORT" and row["signal"] == "BUY")
            )
            if hit_stop or opposite_signal:
                exit_price = position["stop"] if hit_stop else price
                pnl = (exit_price - position["entry_price"]) * position["size"] * (1 if position["side"] == "LONG" else -1)
                equity += pnl
                trade_log.append({
                    "entry_date": position["entry_date"], "exit_date": date,
                    "side": position["side"], "entry_price": position["entry_price"],
                    "exit_price": exit_price, "pnl": pnl, "exit_reason": "stop_loss" if hit_stop else "opposite_signal",
                })
                position = None

        if position is None and row["signal"] in ("BUY", "SELL") and not pd.isna(row["position_size"]):
            position = {
                "side": "LONG" if row["signal"] == "BUY" else "SHORT",
                "entry_price": price, "stop": row["stop_loss"], "size": row["position_size"],
                "entry_date": date,
            }

    trades_df = pd.DataFrame(trade_log)
    summary = {
        "starting_equity": starting_equity,
        "ending_equity": equity,
        "total_pnl": equity - starting_equity,
        "n_trades": len(trades_df),
        "win_rate": float((trades_df["pnl"] > 0).mean()) if len(trades_df) > 0 else None,
    }
    return {"summary": summary, "trades": trades_df}


def plot_signals(signals_df: pd.DataFrame, output_path: Path) -> None:
    fig, ax = plt.subplots(figsize=(16, 7))

    # Shade regime background
    regimes = signals_df["regime"]
    seg_start = signals_df.index[0]
    current_regime = regimes.iloc[0]
    for i in range(1, len(signals_df)):
        if regimes.iloc[i] != current_regime or i == len(signals_df) - 1:
            seg_end = signals_df.index[i]
            ax.axvspan(seg_start, seg_end, color=REGIME_COLORS.get(current_regime, "#f0f0f0"), alpha=0.5, zorder=0)
            seg_start = signals_df.index[i]
            current_regime = regimes.iloc[i]

    ax.plot(signals_df.index, signals_df["close"], color="black", linewidth=1, label="Close", zorder=2)

    buys = signals_df[signals_df["signal"] == "BUY"]
    sells = signals_df[signals_df["signal"] == "SELL"]
    ax.scatter(buys.index, buys["close"], marker="^", color="green", s=90, label="BUY", zorder=3)
    ax.scatter(sells.index, sells["close"], marker="v", color="red", s=90, label="SELL", zorder=3)

    from matplotlib.patches import Patch
    regime_handles = [Patch(facecolor=c, alpha=0.5, label=r) for r, c in REGIME_COLORS.items() if r != "unknown"]
    ax.legend(handles=ax.get_legend_handles_labels()[0] + regime_handles, loc="upper left", fontsize=9)

    ax.set_title("Discretionary Strategy Engine -- Signals by Regime")
    ax.set_ylabel("Price")
    fig.tight_layout()

    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=120)
    plt.close(fig)
    print(f"\nChart saved to: {output_path}")


def main():
    parser = argparse.ArgumentParser(description="Test the discretionary strategy engine")
    parser.add_argument("--mode", choices=["synthetic", "real"], default="synthetic")
    parser.add_argument("--ticker", type=str, default="AAPL")
    args = parser.parse_args()

    if args.mode == "real":
        df = load_real_ohlcv(args.ticker)
        if df is None:
            df = generate_regime_ohlcv()
    else:
        df = generate_regime_ohlcv()

    signals_df = generate_discretionary_signals(df)

    print_journal(signals_df)

    result = simple_backtest(signals_df)
    print(f"\n{'='*100}\nBACKTEST SUMMARY (naive single-position sim -- sanity check only)\n{'='*100}")
    for k, v in result["summary"].items():
        print(f"  {k}: {v}")

    strat_counts = signals_df[signals_df["signal"] != "HOLD"]["strategy_used"].value_counts()
    print(f"\nSignals fired by strategy:\n{strat_counts.to_string()}")

    if "true_regime" in signals_df.columns:
        match_rate = (signals_df["regime"] == signals_df["true_regime"]).mean()
        # "range" vs the engineered "range"/"consolidation" labels won't align perfectly by design
        # (ADX/BB-based detection is an approximation of the true segment boundaries).
        print(f"\nRegime detector agreement with engineered ground truth: {match_rate:.1%}")

    plot_signals(signals_df, OUTPUT_DIR / "discretionary_test.png")

    trades_csv = OUTPUT_DIR / "trade_log.csv"
    result["trades"].to_csv(trades_csv, index=False)
    print(f"Trade log saved to: {trades_csv}")


if __name__ == "__main__":
    main()