"""
Critic module
=============
Role: apply rigorous statistical tests (Probabilistic Sharpe Ratio,
Deflated Sharpe Ratio, Minimum Track Record Length) to determine whether
performance reflects genuine skill or backtest overfitting / selection
bias (Phase 7).

Reads  <- stage="implementer" (returns), and counts prior trials for
          this strategy family via read_all_stage_outputs(stage="critic")
Writes -> stage="critic"   payload: {psr, dsr, min_trl, passed}
"""

from __future__ import annotations

from math import sqrt

import numpy as np
import pandas as pd
from scipy.stats import norm, skew, kurtosis

from quant_platform.common.research_log_db import (
    read_latest_stage_output,
    read_stage_outputs_across_runs,
    write_stage_output,
)
from quant_platform.common.wandb_logger import track_experiment

CONFIDENCE_THRESHOLD = 0.95


def _probabilistic_sharpe_ratio(sr_hat: float, sr_star: float, n: int, gamma3: float, gamma4: float) -> float:
    denom = sqrt(max(1 - gamma3 * sr_hat + ((gamma4 - 1) / 4) * sr_hat ** 2, 1e-12))
    z = ((sr_hat - sr_star) * sqrt(n - 1)) / denom
    return float(norm.cdf(z))


def _expected_max_sharpe_under_null(n_trials: int, variance_trials: float) -> float:
    """
    Approximation of E[max SR | no skill] across N independent trials, per
    Lopez de Prado's DSR framework (uses the Euler-Mascheroni constant).
    """
    if n_trials <= 1:
        return 0.0
    euler_gamma = 0.5772156649
    return float(
        sqrt(variance_trials)
        * (
            (1 - euler_gamma) * norm.ppf(1 - 1 / n_trials)
            + euler_gamma * norm.ppf(1 - 1 / (n_trials * np.e))
        )
    )


def _min_track_record_length(sr_hat: float, sr_star: float, gamma3: float, gamma4: float,
                              confidence: float = CONFIDENCE_THRESHOLD) -> float:
    z = norm.ppf(confidence)
    numerator = 1 - gamma3 * sr_hat + ((gamma4 - 1) / 4) * sr_hat ** 2
    denom = (sr_hat - sr_star) ** 2
    return float(1 + (z ** 2) * numerator / max(denom, 1e-12))


@track_experiment(stage="critic", dataset_version="2026-08-01")
def falsify(run_id: str, strategy_family: str, benchmark_sr: float = 0.0) -> dict:
    impl_output = read_latest_stage_output(run_id, "implementer")
    if impl_output is None:
        raise RuntimeError("No Implementer output found -- run the backtest first.")

    returns = pd.Series(impl_output["daily_returns"])
    n = len(returns)
    ann_factor = sqrt(252)
    sr_hat = float(returns.mean() / returns.std() * ann_factor) if returns.std() > 0 else 0.0
    gamma3 = float(skew(returns))
    gamma4 = float(kurtosis(returns, fisher=False))  # non-excess kurtosis

    psr = _probabilistic_sharpe_ratio(sr_hat, benchmark_sr, n, gamma3, gamma4)

    # Count how many prior trials have been run for this strategy family,
    # to correctly deflate the Sharpe ratio for multiple-testing bias.
    prior_critic_runs = [
        r for r in read_stage_outputs_across_runs("critic")
        if r.get("strategy_family") == strategy_family
    ]
    n_trials = len(prior_critic_runs) + 1
    trial_srs = [r["sr_hat"] for r in prior_critic_runs] + [sr_hat]
    variance_trials = float(np.var(trial_srs)) if len(trial_srs) > 1 else 1.0

    sr0 = _expected_max_sharpe_under_null(n_trials, variance_trials)
    dsr = _probabilistic_sharpe_ratio(sr_hat, sr0, n, gamma3, gamma4)
    min_trl_days = _min_track_record_length(sr_hat, benchmark_sr, gamma3, gamma4)

    passed = dsr >= CONFIDENCE_THRESHOLD and n >= min_trl_days

    payload = {
        "strategy_family": strategy_family,
        "sr_hat": sr_hat,
        "psr": psr,
        "dsr": dsr,
        "n_trials": n_trials,
        "min_trl_days": min_trl_days,
        "track_record_days": n,
        "passed": passed,
    }
    write_stage_output(run_id, stage="critic", payload=payload)

    return {
        "metrics": {k: v for k, v in payload.items() if isinstance(v, (int, float, bool))},
        "artifacts": {},
        "payload": payload,
    }
