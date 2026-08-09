"""
Proposer module
================
Role: ingest raw data, engineer features, generate predictive signals --
independent of any capital allocation constraints.

Communicates ONLY through the research-log DB (common/research_log_db.py):
  writes -> stage="proposer"   payload: {signals, metrics, artifacts}
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from quant_platform.common.research_log_db import write_stage_output
from quant_platform.common.wandb_logger import track_experiment, log_alpha_dynamics
from quant_platform.rag.retriever import query as rag_query, format_context
from quant_platform.proposer.ml_models import train_and_predict, predict_from_registry


def retrieve_strategy_context(query_text: str, k: int = 3) -> str:
    """
    Pulls relevant prior art from the strategy_docs RAG collection (Quantpedia
    writeups, arXiv abstracts, etc.) so a researcher/LLM can sanity-check a
    proposed feature against known anomalies before wiring it into the model.
    Returns "" if the RAG store isn't reachable/seeded -- never blocks signal generation.
    """
    try:
        docs = rag_query(query_text, collection="strategy_docs", k=k)
        return format_context(docs)
    except Exception:
        return ""


@track_experiment(stage="proposer", dataset_version="2026-08-01")
def generate_signals(
    run_id: str,
    price_data: pd.DataFrame,
    lookback: int = 252,
    model: str = "xgboost",
    horizon: int = 5,
) -> dict:
    """
    price_data: DataFrame indexed by date, columns = tickers, values = close prices.
    Returns and logs a dict of predictive signals (expected return proxy)
    per ticker, plus the metrics/artifacts wandb should log.

    model:
      "xgboost"        -- Phase 3 real model: trains a fresh per-ticker XGBoost
        regressor every run, validated via purged & embargoed K-Fold CV.
      "xgboost_cached" -- loads models persisted by
        `python -m quant_platform.training.train_models` for fast inference;
        trains on-the-fly only for tickers with no saved model yet.
      "ridge"           -- lightweight momentum+shrinkage baseline, useful as a
        fast sanity-check baseline or when there's too little history for ML.
    """
    cv_metrics: dict = {}
    feature_importance: dict = {}

    if model in ("xgboost", "xgboost_cached"):
        try:
            ml_result = (
                predict_from_registry(price_data, horizon=horizon)
                if model == "xgboost_cached"
                else train_and_predict(price_data, horizon=horizon)
            )
            signal = pd.Series(ml_result["signals"])
            cv_metrics = ml_result["cv_metrics"]
            feature_importance = ml_result["feature_importance"]
        except Exception as exc:
            print(f"[proposer] {model} path failed ({exc}); falling back to ridge baseline.")
            signal, model = _ridge_baseline_signal(price_data, lookback), "ridge_fallback"
    else:
        signal = _ridge_baseline_signal(price_data, lookback)

    # Ground the signal against known academic/open-source anomalies (Phase 8)
    rag_context = retrieve_strategy_context(
        f"{model} signal using {lookback}-day lookback momentum-style feature"
    )

    payload = {
        "signals": signal.to_dict(),
        "as_of": str(price_data.index[-1]),
        "model": model,
        "lookback": lookback,
        "horizon": horizon,
        "rag_context": rag_context,
        "cv_metrics": cv_metrics,
        "feature_importance": feature_importance,
    }
    write_stage_output(run_id, stage="proposer", payload=payload)

    # Mini-Goal 5: track signal-health dynamics, not just final PnL.
    avg_rmse = np.mean([m["rmse_mean"] for m in cv_metrics.values() if m.get("rmse_mean") is not None]) \
        if cv_metrics else None
    avg_feature_importance = (
        pd.DataFrame(feature_importance).mean(axis=1).to_dict() if feature_importance else None
    )
    try:
        log_alpha_dynamics(
            run=None,
            step=0,
            ic=float(-avg_rmse) if avg_rmse is not None else None,  # lower RMSE ~ better signal quality
            feature_importance=avg_feature_importance,
        )
    except Exception:
        pass  # never let dashboard logging block signal generation

    return {
        "metrics": {
            "n_tickers": len(signal),
            "mean_signal": float(signal.mean()),
            "signal_dispersion": float(signal.std()),
            "avg_cv_rmse": float(avg_rmse) if avg_rmse is not None else None,
        },
        "artifacts": {},
        "payload": payload,
    }


def _ridge_baseline_signal(price_data: pd.DataFrame, lookback: int) -> pd.Series:
    """Simple momentum + shrinkage baseline (fast, no ML deps required)."""
    returns = price_data.pct_change().dropna()
    momentum = returns.rolling(lookback, min_periods=lookback // 2).mean().iloc[-1]
    shrinkage = 0.3
    signal = (1 - shrinkage) * momentum + shrinkage * momentum.mean()
    return signal.fillna(0.0)