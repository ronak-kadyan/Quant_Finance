"""
train_models.py
================
The actual "training" step, decoupled from the Proposer's per-run
inference path. Run this periodically (e.g. weekly/monthly, or whenever
enough new data has accumulated) to:

  1. Engineer features per ticker.
  2. Run a small purged-CV hyperparameter search.
  3. Fit a final model on all available history using the best params.
  4. Persist the model + metadata to the model registry (versioned).
  5. Log the training run to W&B (config, CV leaderboard, feature importance).

The Proposer's `ml_models.predict_from_registry` then just loads the
latest saved model and predicts -- no retraining on every pipeline run.

Usage:
    python -m quant_platform.training.train_models
    python -m quant_platform.training.train_models --tickers AAPL,MSFT --horizon 5
"""

from __future__ import annotations

import argparse

import pandas as pd

from quant_platform.proposer.ml_models import engineer_features
from quant_platform.training.hyperparameter_search import search_best_params
from quant_platform.training.model_registry import save_model
from quant_platform.common.wandb_logger import track_experiment
from quant_platform.data_engineering.ingestion import fetch_price_data, validate_price_data

FEATURE_COLS = ["mom_5", "mom_21", "mom_63", "vol_21", "rsi_14"]


@track_experiment(stage="training", dataset_version="2026-08-01")
def train_ticker(
    ticker: str,
    prices: pd.Series,
    horizon: int = 5,
    n_splits: int = 5,
) -> dict:
    """Trains, tunes, and persists a model for a single ticker."""
    import xgboost as xgb # pyright: ignore[reportMissingImports]

    feats = engineer_features(prices, horizon=horizon)
    if len(feats) < n_splits * 20:
        return {
            "metrics": {"status": "skipped", "reason": "insufficient_history", "n_rows": len(feats)},
            "artifacts": {},
        }

    X = feats[FEATURE_COLS]
    y = feats["label_fwd_return"]

    search_result = search_best_params(X, y, horizon=horizon, n_splits=n_splits)
    best_params = search_result["best"]["params"]
    best_rmse = search_result["best"]["rmse_mean"]

    final_model = xgb.XGBRegressor(
        **best_params, subsample=0.8, colsample_bytree=0.8, reg_lambda=1.0, verbosity=0,
    )
    final_model.fit(X, y)

    metadata = {
        "horizon": horizon,
        "n_splits": n_splits,
        "best_params": best_params,
        "cv_rmse_mean": best_rmse,
        "n_training_rows": len(X),
        "feature_cols": FEATURE_COLS,
        "feature_importance": dict(zip(FEATURE_COLS, final_model.feature_importances_.astype(float))),
        "leaderboard": search_result["leaderboard"],
    }
    version = save_model(ticker, final_model, metadata)

    return {
        "metrics": {
            "status": "trained",
            "cv_rmse_mean": best_rmse,
            "n_training_rows": len(X),
            "version": version,
        },
        "artifacts": {},
        "metadata": metadata,
        "version": version,
    }


def train_all(
    tickers: list[str],
    lookback_days: int = 1000,
    horizon: int = 5,
    data_source: str = "yfinance",
) -> dict[str, dict]:
    start_date = (pd.Timestamp.today() - pd.Timedelta(days=int(lookback_days * 1.6))).strftime("%Y-%m-%d")
    try:
        raw = fetch_price_data(tickers, start_date=start_date, source=data_source)
        price_data = validate_price_data(raw)
        print(f"Loaded {len(price_data)} rows x {len(price_data.columns)} tickers from '{data_source}'.")
    except Exception as exc:
        print(f"[training] data fetch failed ({exc}); using synthetic data instead.")
        from quant_platform.pipeline import _synthetic_price_data
        price_data = _synthetic_price_data(tickers, n_days=lookback_days)

    results = {}
    for ticker in price_data.columns:
        print(f"Training {ticker}...")
        result = train_ticker(ticker=ticker, prices=price_data[ticker], horizon=horizon)
        results[ticker] = result
        status = result["metrics"].get("status")
        if status == "trained":
            print(f"  -> {ticker}: CV RMSE={result['metrics']['cv_rmse_mean']:.5f}, "
                  f"version={result['metrics']['version']}")
        else:
            print(f"  -> {ticker}: skipped ({result['metrics'].get('reason')})")
    return results


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train and persist per-ticker XGBoost signal models")
    parser.add_argument("--tickers", type=str, default="AAPL,MSFT,GOOGL,AMZN,META")
    parser.add_argument("--horizon", type=int, default=5)
    parser.add_argument("--lookback-days", type=int, default=1000)
    parser.add_argument("--data-source", type=str, default="yfinance")
    args = parser.parse_args()

    tickers = [t.strip().upper() for t in args.tickers.split(",") if t.strip()]
    train_all(tickers, lookback_days=args.lookback_days, horizon=args.horizon, data_source=args.data_source)