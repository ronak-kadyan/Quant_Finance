"""
Risk and Portfolio Constructor module
======================================
Role: take raw Proposer signals and translate them into target portfolio
weights by optimizing for a specific risk metric (Mean-Variance via
PyPortfolioOpt, or Hierarchical Risk Parity via Riskfolio-Lib).

Reads  <- stage="proposer"
Writes -> stage="risk"   payload: {weights, method, metrics}
"""

from __future__ import annotations

import pandas as pd

from quant_platform.common.research_log_db import (
    read_latest_stage_output,
    write_stage_output,
)
from quant_platform.common.wandb_logger import track_experiment


@track_experiment(stage="risk", dataset_version="2026-08-01")
def construct_portfolio(
    run_id: str,
    price_data: pd.DataFrame,
    method: str = "hrp",
) -> dict:
    """
    method: "mvo" -> PyPortfolioOpt max-Sharpe mean-variance optimization
            "hrp" -> Riskfolio-Lib Hierarchical Risk Parity
    """
    proposer_output = read_latest_stage_output(run_id, "proposer")
    if proposer_output is None:
        raise RuntimeError("No Proposer output found for this run_id -- run the Proposer first.")

    signals = pd.Series(proposer_output["signals"])
    returns = price_data.pct_change().dropna()

    if method == "mvo":
        weights = _mean_variance_optimize(returns, signals)
    elif method == "hrp":
        weights = _hierarchical_risk_parity(returns)
    else:
        raise ValueError(f"Unknown method: {method}")

    payload = {"weights": weights.to_dict(), "method": method}
    write_stage_output(run_id, stage="risk", payload=payload)

    return {
        "metrics": {
            "n_positions": int((weights.abs() > 1e-6).sum()),
            "max_weight": float(weights.max()),
            "method": method,
        },
        "artifacts": {},
        "payload": payload,
    }


def _mean_variance_optimize(returns: pd.DataFrame, signals: pd.Series) -> pd.Series:
    """PyPortfolioOpt EfficientFrontier max_sharpe, with L2 regularization."""
    from pypfopt import EfficientFrontier, risk_models
    from pypfopt import objective_functions
    mu = signals.reindex(returns.columns).fillna(0.0)
    S = risk_models.sample_cov(returns, returns_data=True)
    ef = EfficientFrontier(mu, S)
    ef.add_objective(objective_functions.L2_reg, gamma=0.1)
    ef.max_sharpe()
    weights = pd.Series(ef.clean_weights())
    return weights


def _hierarchical_risk_parity(returns: pd.DataFrame) -> pd.Series:
    """Riskfolio-Lib HCPortfolio HRP allocation."""
    import riskfolio as rp
    port = rp.HCPortfolio(returns=returns)
    weights = port.optimization(
        model="HRP",
        codependence="pearson",
        rm="MV",
        rf=0,
        linkage="single",
    )
    return weights["weights"] if "weights" in weights else weights.squeeze()
