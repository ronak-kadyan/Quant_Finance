"""
ml_models.py
============
Phase 3: the real alpha-generation model behind the Proposer, replacing the
toy momentum+shrinkage baseline. Engineers a small feature set per ticker,
trains a gradient-boosted model (XGBoost) to predict forward returns, and
validates it with purged/embargoed K-Fold CV to avoid the leakage that
plain K-Fold CV would introduce on overlapping, serially-correlated labels.

Kept deliberately swappable: LightGBM/CatBoost/Ridge would slot in at the
same interface (`train_and_predict`) without touching proposer.py.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.metrics import mean_squared_error

from quant_platform.common.purged_kfold import PurgedKFold


def engineer_features(prices: pd.Series, horizon: int = 5) -> pd.DataFrame:
    """
    Builds a small, interpretable feature set for a single ticker's price
    series: multi-window momentum, volatility, and a crude RSI-style
    overbought/oversold indicator. Label is the forward `horizon`-bar return.
    """
    returns = prices.pct_change()

    feats = pd.DataFrame(index=prices.index)
    feats["mom_5"] = returns.rolling(5).mean()
    feats["mom_21"] = returns.rolling(21).mean()
    feats["mom_63"] = returns.rolling(63).mean()
    feats["vol_21"] = returns.rolling(21).std()

    gains = returns.clip(lower=0).rolling(14).mean()
    losses = (-returns.clip(upper=0)).rolling(14).mean()
    rs = gains / losses.replace(0, np.nan)
    feats["rsi_14"] = 100 - (100 / (1 + rs))

    feats["label_fwd_return"] = prices.pct_change(horizon).shift(-horizon)

    return feats.dropna()


def train_and_predict(
    price_data: pd.DataFrame,
    horizon: int = 5,
    n_splits: int = 5,
    embargo_frac: float = 0.01,
) -> dict:
    """
    Trains one XGBoost regressor per ticker to predict `horizon`-bar forward
    returns, validated via PurgedKFold, then predicts the latest signal for
    each ticker using a model fit on the full available history.

    Returns:
        {
          "signals": {ticker: predicted_forward_return},
          "cv_metrics": {ticker: {"rmse_mean": ..., "n_folds": ...}},
          "feature_importance": {ticker: {feature: importance}},
        }
    """
    import xgboost as xgb # pyright: ignore[reportMissingImports]

    signals: dict[str, float] = {}
    cv_metrics: dict[str, dict] = {}
    feature_importance: dict[str, dict] = {}

    feature_cols = ["mom_5", "mom_21", "mom_63", "vol_21", "rsi_14"]

    for ticker in price_data.columns:
        feats = engineer_features(price_data[ticker], horizon=horizon)
        if len(feats) < n_splits * 20:
            # not enough history for meaningful CV -- skip ML, leave signal at 0
            signals[ticker] = 0.0
            cv_metrics[ticker] = {"rmse_mean": None, "n_folds": 0, "note": "insufficient history"}
            continue

        X = feats[feature_cols]
        y = feats["label_fwd_return"]

        cv = PurgedKFold(n_splits=n_splits, label_horizon=horizon, embargo_frac=embargo_frac)
        fold_rmses = []
        for train_idx, test_idx in cv.split(X):
            X_train, X_test = X.iloc[train_idx], X.iloc[test_idx]
            y_train, y_test = y.iloc[train_idx], y.iloc[test_idx]

            model = xgb.XGBRegressor(
                n_estimators=100, max_depth=3, learning_rate=0.05,
                subsample=0.8, colsample_bytree=0.8, reg_lambda=1.0,
                verbosity=0,
            )
            model.fit(X_train, y_train)
            preds = model.predict(X_test)
            fold_rmses.append(float(np.sqrt(mean_squared_error(y_test, preds))))

        cv_metrics[ticker] = {"rmse_mean": float(np.mean(fold_rmses)), "n_folds": len(fold_rmses)}

        # Final model fit on all available history for the live prediction.
        final_model = xgb.XGBRegressor(
            n_estimators=100, max_depth=3, learning_rate=0.05,
            subsample=0.8, colsample_bytree=0.8, reg_lambda=1.0,
            verbosity=0,
        )
        final_model.fit(X, y)

        latest_features = X.iloc[[-1]]
        signals[ticker] = float(final_model.predict(latest_features)[0])
        feature_importance[ticker] = dict(zip(feature_cols, final_model.feature_importances_.astype(float)))

    return {
        "signals": signals,
        "cv_metrics": cv_metrics,
        "feature_importance": feature_importance,
    }


def predict_from_registry(price_data: pd.DataFrame, horizon: int = 5) -> dict:
    """
    Fast inference path: loads each ticker's latest trained model from the
    model registry (see training/train_models.py) instead of retraining
    from scratch. Falls back to training on-the-fly for any ticker with no
    saved model yet, so this never blocks a pipeline run.

    Returns the same shape as train_and_predict().
    """
    from quant_platform.training.model_registry import load_model

    signals: dict[str, float] = {}
    cv_metrics: dict[str, dict] = {}
    feature_importance: dict[str, dict] = {}
    feature_cols = ["mom_5", "mom_21", "mom_63", "vol_21", "rsi_14"]

    untrained_tickers = []
    for ticker in price_data.columns:
        loaded = load_model(ticker)
        if loaded is None:
            untrained_tickers.append(ticker)
            continue

        model, metadata = loaded
        feats = engineer_features(price_data[ticker], horizon=horizon)
        if feats.empty:
            signals[ticker] = 0.0
            cv_metrics[ticker] = {"rmse_mean": None, "n_folds": 0, "note": "insufficient recent history"}
            continue

        latest_features = feats[feature_cols].iloc[[-1]]
        signals[ticker] = float(model.predict(latest_features)[0])
        cv_metrics[ticker] = {
            "rmse_mean": metadata.get("cv_rmse_mean"),
            "n_folds": metadata.get("n_splits"),
            "model_version": metadata.get("version"),
        }
        feature_importance[ticker] = metadata.get("feature_importance", {})

    if untrained_tickers:
        # No saved model yet for these -- train on-the-fly this one time so
        # the pipeline still produces a full signal vector.
        fallback = train_and_predict(price_data[untrained_tickers], horizon=horizon)
        signals.update(fallback["signals"])
        cv_metrics.update(fallback["cv_metrics"])
        feature_importance.update(fallback["feature_importance"])
        print(f"[ml_models] No saved model for {untrained_tickers}; trained on-the-fly. "
              f"Run `python -m quant_platform.training.train_models` to persist models for faster future runs.")

    return {
        "signals": signals,
        "cv_metrics": cv_metrics,
        "feature_importance": feature_importance,
    }