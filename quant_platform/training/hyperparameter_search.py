"""
hyperparameter_search.py
=========================
Small grid search over XGBoost hyperparameters, validated with the SAME
PurgedKFold splitter used for final CV metrics. This matters: tuning
hyperparameters against a leaky CV scheme would silently pick parameters
that overfit to look-ahead information, defeating the purpose of using
PurgedKFold at all downstream.

Kept intentionally small (a handful of combos) rather than a full random/
Bayesian search -- this is meant to be fast enough to run per-ticker on
every training pass, not a separate multi-hour job.
"""

from __future__ import annotations

import itertools

import numpy as np
import pandas as pd
from sklearn.metrics import mean_squared_error

from quant_platform.common.purged_kfold import PurgedKFold

PARAM_GRID = {
    "n_estimators": [50, 100],
    "max_depth": [2, 3, 4],
    "learning_rate": [0.03, 0.05, 0.1],
}


def search_best_params(
    X: pd.DataFrame,
    y: pd.Series,
    horizon: int = 5,
    n_splits: int = 5,
    embargo_frac: float = 0.01,
) -> dict:
    """
    Returns the hyperparameter combo with the lowest mean purged-CV RMSE,
    plus the full leaderboard for transparency/logging.
    """
    import xgboost as xgb # pyright: ignore[reportMissingImports]

    cv = PurgedKFold(n_splits=n_splits, label_horizon=horizon, embargo_frac=embargo_frac)
    # Cache splits once -- reused across every hyperparameter combo.
    splits = list(cv.split(X))

    combos = [
        dict(zip(PARAM_GRID.keys(), values))
        for values in itertools.product(*PARAM_GRID.values())
    ]

    leaderboard = []
    for params in combos:
        fold_rmses = []
        for train_idx, test_idx in splits:
            X_train, X_test = X.iloc[train_idx], X.iloc[test_idx]
            y_train, y_test = y.iloc[train_idx], y.iloc[test_idx]

            model = xgb.XGBRegressor(
                **params, subsample=0.8, colsample_bytree=0.8, reg_lambda=1.0, verbosity=0,
            )
            model.fit(X_train, y_train)
            preds = model.predict(X_test)
            fold_rmses.append(float(np.sqrt(mean_squared_error(y_test, preds))))

        leaderboard.append({"params": params, "rmse_mean": float(np.mean(fold_rmses)), "rmse_std": float(np.std(fold_rmses))})

    leaderboard.sort(key=lambda r: r["rmse_mean"])
    return {"best": leaderboard[0], "leaderboard": leaderboard}