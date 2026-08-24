"""
pipeline.py
===========
Orchestrates one full research-lifecycle pass across the five isolated
modules, using the research-log database as the sole communication channel
(Mini-Goal 2) and W&B as the system of record (Mini-Goal 3-5).

Run:
    python -m quant_platform.pipeline
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from quant_platform.common.research_log_db import init_db, create_run
from quant_platform.common.wandb_logger import init_wandb_workspace
from quant_platform.proposer.proposer import generate_signals
from quant_platform.risk_constructor.risk_constructor import construct_portfolio
from quant_platform.implementer.implementer import run_backtest
from quant_platform.evaluator.evaluator import evaluate
from quant_platform.critic.critic import falsify
from quant_platform.rag.ingest_research_log import ingest_run
from quant_platform.data_engineering.ingestion import fetch_price_data, validate_price_data


def _synthetic_price_data(tickers: list[str], n_days: int = 750, seed: int = 7, drift_scale: float = 1.0) -> pd.DataFrame:
    """
    Fallback data generator, used if real ingestion fails (e.g. no network),
    or on request (e.g. by dsr_sweep's --weak-signal mode) to produce a
    near-null-hypothesis price series. drift_scale=0.0 gives a pure random
    walk with no genuine edge for a signal to find -- useful for testing
    that the Critic actually rejects overfit "skill" found by chance.
    """
    rng = np.random.default_rng(seed)
    dates = pd.bdate_range(end=pd.Timestamp.today(), periods=n_days)
    drift = rng.normal(0.0003, 0.0002, size=len(tickers)) * drift_scale
    prices = {}
    for t, mu in zip(tickers, drift):
        shocks = rng.normal(mu, 0.015, size=n_days)
        prices[t] = 100 * np.exp(np.cumsum(shocks))
    return pd.DataFrame(prices, index=dates)


def _load_price_data(tickers: list[str], lookback_days: int = 750, source: str = "yfinance") -> pd.DataFrame:
    """
    Phase 2: real ingestion via yfinance/OpenBB, with a synthetic-data
    fallback so the pipeline stays runnable offline or if a provider hiccups.
    """
    start_date = (pd.Timestamp.today() - pd.Timedelta(days=int(lookback_days * 1.6))).strftime("%Y-%m-%d")
    try:
        raw = fetch_price_data(tickers, start_date=start_date, source=source)
        cleaned = validate_price_data(raw)
        print(f"Loaded {len(cleaned)} rows x {len(cleaned.columns)} tickers from '{source}'.")
        return cleaned
    except Exception as exc:
        print(f"[data ingestion] '{source}' fetch failed ({exc}); falling back to synthetic data.")
        return _synthetic_price_data(tickers)


def run_pipeline(
    strategy_family: str = "momentum_baseline",
    use_wandb: bool = False,
    tickers: list[str] | None = None,
    data_source: str = "yfinance",
    model: str = "xgboost",
    risk_method: str = "hrp",
    lookback: int = 252,
    horizon: int = 5,
    use_synthetic: bool = False,
    synthetic_seed: int = 7,
    synthetic_drift_scale: float = 1.0,
) -> str:
    init_db()
    if use_wandb:
        init_wandb_workspace()

    run_id = create_run(description=f"Pipeline run for {strategy_family}", tags=[strategy_family])
    print(f"Started run_id={run_id}")

    tickers = tickers or ["AAPL", "MSFT", "GOOGL", "AMZN", "META"]
    if use_synthetic:
        price_data = _synthetic_price_data(tickers, seed=synthetic_seed, drift_scale=synthetic_drift_scale)
    else:
        price_data = _load_price_data(tickers, source=data_source)

    generate_signals(run_id=run_id, price_data=price_data, model=model, lookback=lookback, horizon=horizon)
    construct_portfolio(run_id=run_id, price_data=price_data, method=risk_method)
    run_backtest(run_id=run_id, price_data=price_data)
    evaluate(run_id=run_id)
    critic_result = falsify(run_id=run_id, strategy_family=strategy_family)

    verdict = "PASSED" if critic_result["payload"]["passed"] else "REJECTED"
    print(f"Critic verdict: {verdict} (DSR={critic_result['payload']['dsr']:.3f})")

    try:
        ingest_run(run_id, description=f"Pipeline run for {strategy_family}", tags=strategy_family)
        print("Indexed this run into the research_history RAG collection.")
    except Exception as exc:
        print(f"RAG indexing skipped (vector store unreachable): {exc}")

    return run_id


if __name__ == "__main__":
    run_pipeline()
