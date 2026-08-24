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
    """
    PyPortfolioOpt EfficientFrontier max_sharpe, with L2 regularization.

    `signals` is the Proposer's raw horizon-period return prediction (e.g.
    ~0.1-1% over a 3-10 day horizon), not an annualized expected return --
    so it must not be compared against PyPortfolioOpt's default 2%
    *annual* risk_free_rate, which would make max_sharpe() infeasible for
    almost any realistic signal magnitude (this previously crashed the
    pipeline outright whenever every asset's raw signal fell below 0.02).
    Comparing against a 0% floor instead keeps the "which assets look best
    on a relative basis" ranking that max_sharpe needs, without requiring
    the signal to be on an annualized scale.

    If the signal is negative/flat everywhere (e.g. no genuine edge found),
    max_sharpe has nothing to optimize for and can still fail -- fall back
    to min_volatility so the Risk Constructor always returns a valid
    (if conservative) portfolio rather than raising.
    """
    from pypfopt import EfficientFrontier, risk_models
    from pypfopt import objective_functions
    from pypfopt.exceptions import OptimizationError

    mu = signals.reindex(returns.columns).fillna(0.0)
    S = risk_models.sample_cov(returns, returns_data=True)

    ef = EfficientFrontier(mu, S)
    ef.add_objective(objective_functions.L2_reg, gamma=0.1)
    try:
        # max_sharpe raises ValueError up front if no asset's expected return
        # exceeds risk_free_rate (common when the signal has no genuine edge,
        # e.g. every mu <= 0), and OptimizationError if the solver itself
        # can't find a feasible point -- both mean "there's nothing to
        # optimize for," so fall back to min_volatility rather than crash.
        ef.max_sharpe(risk_free_rate=0.0)
    except (OptimizationError, ValueError):
        ef = EfficientFrontier(mu, S)
        ef.add_objective(objective_functions.L2_reg, gamma=0.1)
        ef.min_volatility()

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
