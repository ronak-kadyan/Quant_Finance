"""
Evaluator module
=================
Role: generate comprehensive performance analytics and HTML tear sheets
from the Implementer's simulated daily returns (Phase 7).

Reads  <- stage="implementer"
Writes -> stage="evaluator"   payload: {metrics summary, tearsheet_path}
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import quantstats as qs

from quant_platform.common.research_log_db import (
    read_latest_stage_output,
    write_stage_output,
)
from quant_platform.common.wandb_logger import track_experiment

TEARSHEET_DIR = Path(__file__).resolve().parent.parent / "data" / "tearsheets"


@track_experiment(stage="evaluator", dataset_version="2026-08-01")
def evaluate(run_id: str, benchmark_returns: pd.Series | None = None) -> dict:
    impl_output = read_latest_stage_output(run_id, "implementer")
    if impl_output is None:
        raise RuntimeError("No Implementer output found -- run the backtest first.")

    returns = pd.Series(impl_output["daily_returns"])
    returns.index = pd.to_datetime(returns.index)

    TEARSHEET_DIR.mkdir(parents=True, exist_ok=True)
    tearsheet_path = TEARSHEET_DIR / f"{run_id}.html"

    qs.reports.html(
        returns,
        benchmark=benchmark_returns,
        output=str(tearsheet_path),
        title=f"Strategy Tear Sheet - run {run_id[:8]}",
    )

    summary = {
        "sharpe": float(np.ravel(qs.stats.sharpe(returns))[0]),
        "sortino": float(np.ravel(qs.stats.sortino(returns))[0]),
        "max_drawdown": float(np.ravel(qs.stats.max_drawdown(returns))[0]),
        "cagr": float(np.ravel(qs.stats.cagr(returns))[0]),
        "volatility": float(np.ravel(qs.stats.volatility(returns))[0]),
    }

    payload = {"summary": summary, "tearsheet_path": str(tearsheet_path)}
    write_stage_output(run_id, stage="evaluator", payload=payload)

    return {
        "metrics": summary,
        "artifacts": {"tearsheet": str(tearsheet_path)},
        "payload": payload,
    }
