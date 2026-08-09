"""
research_log_db.py
===================
The structured "research-log database" that lets the Proposer, Risk/Portfolio
Constructor, Implementer, Evaluator, and Critic modules communicate WITHOUT
sharing memory directly.

Design goals (per Mini-Goal 2):
- Every module reads its inputs from this DB and writes its outputs back to it.
- Each row is tagged with a `run_id` so an entire pipeline pass is traceable.
- Isolation: a module never imports another module's internals -- it only
  ever touches this DB interface.
- Reproducibility: every write is timestamped and stores a JSON blob so the
  exact shape of the data is always recoverable later.

For a real institutional deployment you'd swap SQLite for Postgres /
TimescaleDB, but the interface below is storage-agnostic -- only
`_get_connection` would need to change.
"""

from __future__ import annotations

import json
import sqlite3
import uuid
import datetime as dt
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Iterable, Optional

DB_PATH = Path(__file__).resolve().parent.parent / "data" / "research_log.db"

_SCHEMA = """
CREATE TABLE IF NOT EXISTS runs (
    run_id      TEXT PRIMARY KEY,
    created_at  TEXT NOT NULL,
    description TEXT,
    tags        TEXT
);

-- Generic "stage output" table used by every module. `stage` identifies
-- which module produced the row (proposer / risk / implementer / evaluator
-- / critic), `payload` is a JSON-serialized dict of that stage's output.
CREATE TABLE IF NOT EXISTS stage_outputs (
    id          INTEGER PRIMARY KEY AUTOINCREMENT,
    run_id      TEXT NOT NULL,
    stage       TEXT NOT NULL,
    created_at  TEXT NOT NULL,
    payload     TEXT NOT NULL,
    FOREIGN KEY (run_id) REFERENCES runs (run_id)
);

CREATE INDEX IF NOT EXISTS idx_stage_outputs_run_stage
    ON stage_outputs (run_id, stage);
"""


def _get_connection() -> sqlite3.Connection:
    DB_PATH.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(DB_PATH, timeout=30)
    conn.execute("PRAGMA journal_mode=WAL;")  # allow concurrent module writes
    return conn


def init_db() -> None:
    with _get_connection() as conn:
        conn.executescript(_SCHEMA)


@contextmanager
def _cursor():
    conn = _get_connection()
    try:
        yield conn.cursor()
        conn.commit()
    finally:
        conn.close()


# --------------------------------------------------------------------------
# Run management
# --------------------------------------------------------------------------
def create_run(description: str = "", tags: Optional[Iterable[str]] = None) -> str:
    """Start a new, uniquely identified pipeline run and return its run_id."""
    run_id = str(uuid.uuid4())
    with _cursor() as cur:
        cur.execute(
            "INSERT INTO runs (run_id, created_at, description, tags) VALUES (?,?,?,?)",
            (run_id, dt.datetime.utcnow().isoformat(), description, json.dumps(list(tags or []))),
        )
    return run_id


# --------------------------------------------------------------------------
# Generic write / read used by all five modules
# --------------------------------------------------------------------------
def write_stage_output(run_id: str, stage: str, payload: dict[str, Any]) -> int:
    """
    Every module calls this instead of returning data directly to another
    module in-process. `payload` must be JSON-serializable.
    """
    with _cursor() as cur:
        cur.execute(
            "INSERT INTO stage_outputs (run_id, stage, created_at, payload) VALUES (?,?,?,?)",
            (run_id, stage, dt.datetime.utcnow().isoformat(), json.dumps(payload, default=str)),
        )
        return cur.lastrowid


def read_latest_stage_output(run_id: str, stage: str) -> Optional[dict[str, Any]]:
    """The standard way a downstream module pulls an upstream module's output."""
    with _cursor() as cur:
        cur.execute(
            """SELECT payload FROM stage_outputs
               WHERE run_id=? AND stage=?
               ORDER BY id DESC LIMIT 1""",
            (run_id, stage),
        )
        row = cur.fetchone()
    return json.loads(row[0]) if row else None


def read_all_stage_outputs(run_id: str, stage: str) -> list[dict[str, Any]]:
    with _cursor() as cur:
        cur.execute(
            "SELECT payload FROM stage_outputs WHERE run_id=? AND stage=? ORDER BY id ASC",
            (run_id, stage),
        )
        rows = cur.fetchall()
    return [json.loads(r[0]) for r in rows]


def read_stage_outputs_across_runs(stage: str) -> list[dict[str, Any]]:
    """
    Unlike read_all_stage_outputs (scoped to one run_id), this pulls a
    stage's outputs across EVERY run -- needed by the Critic module to count
    total trials for a given strategy family when computing the Deflated
    Sharpe Ratio (multiple-testing correction spans the whole research
    history, not just one pipeline pass).
    """
    with _cursor() as cur:
        cur.execute(
            "SELECT payload FROM stage_outputs WHERE stage=? ORDER BY id ASC",
            (stage,),
        )
        rows = cur.fetchall()
    return [json.loads(r[0]) for r in rows]


if __name__ == "__main__":
    init_db()
    print(f"Initialized research-log database at {DB_PATH}")
