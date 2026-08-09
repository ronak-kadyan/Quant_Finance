"""
ingest_research_log.py
========================
Turns each pipeline run's Proposer/Risk/Evaluator/Critic outputs, already
stored in the research-log SQLite DB, into a human-readable summary
document and indexes it into the "research_history" Chroma collection.

This lets you later ask things like "what strategies had a DSR above 0.9"
or "have we tried HRP allocation on a momentum signal before" and get
grounded answers pulled from your own experiment history, rather than
relying on memory or hunting through W&B by hand.

Usage:
    python -m quant_platform.rag.ingest_research_log            # index all runs
    python -m quant_platform.rag.ingest_research_log --run-id <run_id>
"""

from __future__ import annotations

import argparse
import sqlite3

from quant_platform.common.research_log_db import (
    DB_PATH,
    read_latest_stage_output,
    init_db,
)
from quant_platform.rag.vector_store import get_or_create_collection

COLLECTION_NAME = "research_history"


def _all_run_ids() -> list[str]:
    init_db()
    conn = sqlite3.connect(DB_PATH)
    try:
        rows = conn.execute("SELECT run_id, description, tags FROM runs ORDER BY created_at").fetchall()
    finally:
        conn.close()
    return rows


def _summarize_run(run_id: str, description: str, tags: str) -> str | None:
    proposer = read_latest_stage_output(run_id, "proposer")
    risk = read_latest_stage_output(run_id, "risk")
    evaluator = read_latest_stage_output(run_id, "evaluator")
    critic = read_latest_stage_output(run_id, "critic")

    if not any([proposer, risk, evaluator, critic]):
        return None  # nothing logged yet for this run

    lines = [f"Run {run_id} — {description} (tags: {tags})"]
    if proposer:
        lines.append(
            f"Proposer: model={proposer.get('model')}, lookback={proposer.get('lookback')}, "
            f"as_of={proposer.get('as_of')}, n_signals={len(proposer.get('signals', {}))}"
        )
    if risk:
        lines.append(
            f"Risk Constructor: method={risk.get('method')}, "
            f"n_positions_weighted={len(risk.get('weights', {}))}"
        )
    if evaluator:
        s = evaluator.get("summary", {})
        lines.append(
            "Evaluator: "
            f"sharpe={s.get('sharpe'):.3f}, sortino={s.get('sortino'):.3f}, "
            f"cagr={s.get('cagr'):.3f}, max_drawdown={s.get('max_drawdown'):.3f}"
            if s else "Evaluator: (no summary)"
        )
    if critic:
        lines.append(
            f"Critic: strategy_family={critic.get('strategy_family')}, "
            f"psr={critic.get('psr'):.3f}, dsr={critic.get('dsr'):.3f}, "
            f"n_trials={critic.get('n_trials')}, passed={critic.get('passed')}"
        )
    return "\n".join(lines)


def ingest_run(run_id: str, description: str = "", tags: str = "") -> bool:
    summary = _summarize_run(run_id, description, tags)
    if summary is None:
        return False
    collection = get_or_create_collection(COLLECTION_NAME)
    collection.upsert(
        ids=[run_id],
        documents=[summary],
        metadatas=[{"run_id": run_id, "description": description, "tags": tags}],
    )
    return True


def ingest_all_runs() -> int:
    count = 0
    for run_id, description, tags in _all_run_ids():
        if ingest_run(run_id, description or "", tags or ""):
            count += 1
    return count


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Index the research-log DB into the RAG store")
    parser.add_argument("--run-id", type=str, default=None)
    args = parser.parse_args()

    if args.run_id:
        ok = ingest_run(args.run_id)
        print(f"Indexed run {args.run_id}: {'ok' if ok else 'no stage outputs found'}")
    else:
        n = ingest_all_runs()
        print(f"Indexed {n} runs into collection '{COLLECTION_NAME}'")
