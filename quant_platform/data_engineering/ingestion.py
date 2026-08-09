"""
ingestion.py
============
Phase 2 of the blueprint: the data ingestion layer. Combines yfinance (fast,
no API key, good for prototyping) with an optional OpenBB Platform path
(institutional-scale, ~100 data providers) behind a single interface, so
downstream modules (Proposer, Risk Constructor, Implementer) never care
which provider actually supplied the data.

Design goals:
  - Point-in-time correctness: use adjusted close (splits/dividends baked in)
    so backtests don't see phantom jumps from corporate actions.
  - No look-ahead: only ever return data up to (and including) `end_date`.
  - A single DataFrame contract downstream: index=dates, columns=tickers,
    values=adjusted close. This is exactly what proposer/risk_constructor/
    implementer already expect, so swapping this in requires no other
    code changes.
"""

from __future__ import annotations

import pandas as pd


def fetch_price_data_yfinance(
    tickers: list[str],
    start_date: str,
    end_date: str | None = None,
    interval: str = "1d",
) -> pd.DataFrame:
    """
    Rapid-prototyping path. Returns adjusted close prices, columns=tickers.

    Requires: pip install yfinance
    """
    import yfinance as yf

    raw = yf.download(
        tickers=tickers,
        start=start_date,
        end=end_date,
        interval=interval,
        auto_adjust=True,   # adjusted close folded into "Close" -- handles splits/dividends
        progress=False,
        group_by="ticker",
    )

    if len(tickers) == 1:
        # yfinance returns a flat frame for a single ticker
        prices = raw[["Close"]].rename(columns={"Close": tickers[0]})
    else:
        prices = pd.DataFrame({t: raw[t]["Close"] for t in tickers if t in raw.columns.levels[0]})

    prices = prices.sort_index().dropna(how="all")
    return prices


def fetch_price_data_openbb(
    tickers: list[str],
    start_date: str,
    end_date: str | None = None,
    provider: str = "yfinance",
) -> pd.DataFrame:
    """
    Institutional-scale path via the OpenBB Platform, which routes through
    ~100 data providers (Alpha Vantage, Polygon, etc.) behind one interface.
    `provider` lets you swap data vendors without touching calling code.

    Requires: pip install openbb, and a configured API key for non-free
    providers (see https://docs.openbb.co for provider credential setup).
    """
    from openbb import obb

    frames = {}
    for ticker in tickers:
        result = obb.equity.price.historical(
            symbol=ticker,
            start_date=start_date,
            end_date=end_date,
            provider=provider,
        )
        df = result.to_df()
        frames[ticker] = df["close"]

    prices = pd.DataFrame(frames).sort_index().dropna(how="all")
    return prices


def fetch_price_data(
    tickers: list[str],
    start_date: str,
    end_date: str | None = None,
    source: str = "yfinance",
    **kwargs,
) -> pd.DataFrame:
    """
    Single entry point downstream modules should call.
    source: "yfinance" (default, no API key) | "openbb" (institutional-scale)
    """
    if source == "yfinance":
        return fetch_price_data_yfinance(tickers, start_date, end_date, **kwargs)
    elif source == "openbb":
        return fetch_price_data_openbb(tickers, start_date, end_date, **kwargs)
    else:
        raise ValueError(f"Unknown data source: {source}")


def validate_price_data(prices: pd.DataFrame, max_missing_frac: float = 0.05) -> pd.DataFrame:
    """
    Basic data-quality gate before handing data to the Proposer:
      - drops tickers with excessive missing data (stale listings, bad symbols)
      - forward-fills small gaps (holidays/mismatched calendars across exchanges)
      - raises if the resulting frame is empty
    """
    missing_frac = prices.isna().mean()
    keep = missing_frac[missing_frac <= max_missing_frac].index
    dropped = set(prices.columns) - set(keep)
    if dropped:
        print(f"[data validation] Dropping tickers with >{max_missing_frac:.0%} missing data: {sorted(dropped)}")

    cleaned = prices[keep].ffill().dropna(how="any")
    if cleaned.empty:
        raise ValueError("No usable price data remained after validation -- check tickers/date range.")
    return cleaned
