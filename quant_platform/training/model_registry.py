"""
model_registry.py
==================
Persists trained per-ticker models to disk with versioning, so the Proposer
can load a previously-trained model for fast inference instead of
retraining from scratch on every pipeline run. Training (expensive, done
periodically) and inference (cheap, done every run) are decoupled.

Layout on disk:
    quant_platform/data/models/<ticker>/<version>/model.joblib
    quant_platform/data/models/<ticker>/<version>/metadata.json
    quant_platform/data/models/<ticker>/latest.json   -> points at the current version
"""

from __future__ import annotations

import json
import datetime as dt
from pathlib import Path
from typing import Any, Optional

import joblib

MODELS_DIR = Path(__file__).resolve().parent.parent / "data" / "models"


def save_model(ticker: str, model: Any, metadata: dict[str, Any]) -> str:
    """
    Saves a trained model + metadata under a new timestamped version, and
    updates `latest.json` to point at it. Returns the version string.
    """
    version = dt.datetime.utcnow().strftime("%Y%m%dT%H%M%S")
    version_dir = MODELS_DIR / ticker / version
    version_dir.mkdir(parents=True, exist_ok=True)

    joblib.dump(model, version_dir / "model.joblib")

    metadata = {**metadata, "ticker": ticker, "version": version, "saved_at": dt.datetime.utcnow().isoformat()}
    (version_dir / "metadata.json").write_text(json.dumps(metadata, indent=2, default=str))

    latest_pointer = MODELS_DIR / ticker / "latest.json"
    latest_pointer.write_text(json.dumps({"version": version}))

    return version


def load_model(ticker: str, version: Optional[str] = None) -> Optional[tuple[Any, dict]]:
    """
    Loads a model + its metadata. If `version` is None, loads the latest
    version for that ticker. Returns None if no model has been trained yet.
    """
    ticker_dir = MODELS_DIR / ticker
    if version is None:
        pointer_file = ticker_dir / "latest.json"
        if not pointer_file.exists():
            return None
        version = json.loads(pointer_file.read_text())["version"]

    version_dir = ticker_dir / version
    model_path = version_dir / "model.joblib"
    meta_path = version_dir / "metadata.json"
    if not model_path.exists():
        return None

    model = joblib.load(model_path)
    metadata = json.loads(meta_path.read_text()) if meta_path.exists() else {}
    return model, metadata


def list_versions(ticker: str) -> list[dict]:
    """List all trained versions for a ticker, newest first, with metadata."""
    ticker_dir = MODELS_DIR / ticker
    if not ticker_dir.exists():
        return []
    versions = []
    for version_dir in sorted(ticker_dir.iterdir(), reverse=True):
        if not version_dir.is_dir():
            continue
        meta_path = version_dir / "metadata.json"
        if meta_path.exists():
            versions.append(json.loads(meta_path.read_text()))
    return versions


def list_trained_tickers() -> list[str]:
    if not MODELS_DIR.exists():
        return []
    return sorted([p.name for p in MODELS_DIR.iterdir() if p.is_dir()])