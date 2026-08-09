"""
wandb_logger.py
================
Weights & Biases integration layer (Mini-Goals 3, 4, 5).

- init_wandb_workspace(): sets up the central system-of-record project/workspace.
- @track_experiment: decorator that wraps ANY backtest / training callable so
  every run automatically logs config, dataset version, code reference,
  hyperparameters, and intermediate artifacts -- with zero boilerplate in the
  module code itself.
- log_alpha_dynamics(): pushes underlying signal-health metrics (alpha decay,
  feature-importance drift) rather than just final PnL, so strategy lineage
  is traceable months later.

This module is intentionally the ONLY place that imports `wandb`, so modules
never need to know about the tracking backend directly.
"""

from __future__ import annotations

import functools
import inspect
import os
import subprocess
import time
from pathlib import Path
from typing import Any, Callable, Optional

try:
    import wandb
except ImportError:  # keep the platform usable even before `pip install wandb`
    wandb = None

PROJECT_NAME = "quant-alpha-factory"


def _git_commit_hash() -> str:
    """Capture the exact code reference so a run can be reproduced later."""
    try:
        return subprocess.check_output(
            ["git", "rev-parse", "HEAD"], stderr=subprocess.DEVNULL
        ).decode().strip()
    except Exception:
        return "no-git-repo"


def _wandb_configured() -> bool:
    """True if an API key is available (env var or prior `wandb login`)."""
    if os.environ.get("WANDB_API_KEY"):
        return True
    try:
        return wandb.api.api_key is not None
    except Exception:
        return False


def init_wandb_workspace(entity: Optional[str] = None) -> None:
    """
    Call once at platform startup. Creates/confirms the W&B project that acts
    as the single system of record for all experiments, replacing scattered
    spreadsheets and local folders.
    """
    if wandb is None:
        raise RuntimeError("Install wandb first: pip install wandb --break-system-packages")
    wandb.login()  # picks up WANDB_API_KEY from env if already authenticated
    print(f"W&B workspace ready -> project='{PROJECT_NAME}'"
          + (f", entity='{entity}'" if entity else ""))


def track_experiment(
    stage: str,
    dataset_version: str = "unknown",
    tags: Optional[list[str]] = None,
):
    """
    Decorator: wrap any Proposer/Risk/Implementer/Evaluator/Critic function
    that performs a backtest or model-training loop. Automatically logs:
      - full config (the function's kwargs, treated as hyperparameters)
      - dataset_version tag (so retrains against new data are distinguishable)
      - git commit hash (code lineage)
      - wall-clock runtime
      - whatever dict of metrics/artifacts the wrapped function returns

    Usage:
        @track_experiment(stage="proposer", dataset_version="2026-08-01")
        def generate_signals(run_id, lookback=252, model="xgboost"):
            ...
            return {"metrics": {...}, "artifacts": {...}}
    """
    def decorator(func: Callable):
        @functools.wraps(func)
        def wrapper(*args, **kwargs):
            if wandb is None:
                # Tracking is optional -- never block the research pipeline.
                return func(*args, **kwargs)

            bound = inspect.signature(func).bind_partial(*args, **kwargs)
            bound.apply_defaults()
            config = {k: v for k, v in bound.arguments.items() if k != "run_id"}

            try:
                run = wandb.init(
                    project=PROJECT_NAME,
                    job_type=stage,
                    tags=(tags or []) + [stage],
                    config={
                        **config,
                        "dataset_version": dataset_version,
                        "git_commit": _git_commit_hash(),
                        "function": func.__qualname__,
                    },
                    reinit=True,
                    mode="online" if _wandb_configured() else "disabled",
                )
            except Exception as exc:
                # Not logged in, no network, quota issue, etc. -- log once and
                # continue the pipeline untracked rather than crash a backtest.
                print(f"[wandb] Tracking disabled for this run ({exc}); continuing without it.")
                return func(*args, **kwargs)

            start = time.time()
            try:
                result = func(*args, **kwargs)
            except Exception as exc:
                wandb.log({"status": "failed", "error": str(exc)})
                run.finish(exit_code=1)
                raise

            elapsed = time.time() - start
            metrics = (result or {}).get("metrics", {}) if isinstance(result, dict) else {}
            wandb.log({**metrics, "runtime_sec": elapsed, "status": "success"})

            # Log any intermediate artifacts (model weights, tear sheets, etc.)
            artifacts = (result or {}).get("artifacts", {}) if isinstance(result, dict) else {}
            for name, path in artifacts.items():
                p = Path(path)
                if p.exists():
                    art = wandb.Artifact(name=name, type=stage)
                    art.add_file(str(p))
                    run.log_artifact(art)

            run.finish()
            return result
        return wrapper
    return decorator


def log_alpha_dynamics(
    run,
    step: int,
    alpha_decay: Optional[float] = None,
    feature_importance: Optional[dict[str, float]] = None,
    ic: Optional[float] = None,
):
    """
    Mini-Goal 5: log underlying signal-health dynamics rather than only
    final PnL, so you can trace WHY a strategy behaved a certain way.

    - alpha_decay: rate at which the signal's predictive power fades with
      forecast horizon (e.g. information coefficient half-life in days).
    - feature_importance: dict of feature -> importance, logged every `step`
      so drift over time/retrains is visible as a W&B line chart.
    - ic: information coefficient (rank correlation of signal vs forward
      returns) for this step/period.
    """
    if wandb is None:
        return
    payload = {"step": step}
    if alpha_decay is not None:
        payload["alpha_decay_halflife"] = alpha_decay
    if ic is not None:
        payload["information_coefficient"] = ic
    if feature_importance is not None:
        for feat, imp in feature_importance.items():
            payload[f"feature_importance/{feat}"] = imp
    (run or wandb).log(payload)
