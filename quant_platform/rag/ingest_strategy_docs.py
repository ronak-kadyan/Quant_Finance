"""
ingest_strategy_docs.py
========================
Ingests academic / open-source strategy documents (Quantpedia writeups,
arXiv abstracts, GitHub repo READMEs -- Phase 8 of the blueprint) into the
"strategy_docs" Chroma collection, so the Proposer and researchers can
retrieve relevant prior art when engineering new features or validating
that a signal isn't just a rediscovery of a known anomaly.

Usage:
    python -m quant_platform.rag.ingest_strategy_docs
    python -m quant_platform.rag.ingest_strategy_docs --path /path/to/more_docs.json
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from quant_platform.rag.vector_store import get_or_create_collection

COLLECTION_NAME = "strategy_docs"
DEFAULT_SEED_FILE = Path(__file__).resolve().parent / "sample_docs" / "strategy_library.json"


def ingest_json_file(path: Path) -> int:
    """
    Expects a JSON list of {id, title, source, asset_class, text} dicts,
    matching rag/sample_docs/strategy_library.json.
    """
    docs = json.loads(path.read_text())
    collection = get_or_create_collection(COLLECTION_NAME)

    collection.upsert(
        ids=[d["id"] for d in docs],
        documents=[d["text"] for d in docs],
        metadatas=[
            {"title": d["title"], "source": d["source"], "asset_class": d["asset_class"]}
            for d in docs
        ],
    )
    return len(docs)


def ingest_text(doc_id: str, title: str, source: str, asset_class: str, text: str) -> None:
    """Programmatic single-document ingest, e.g. from a scraped arXiv abstract."""
    collection = get_or_create_collection(COLLECTION_NAME)
    collection.upsert(
        ids=[doc_id],
        documents=[text],
        metadatas=[{"title": title, "source": source, "asset_class": asset_class}],
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Ingest strategy docs into the RAG store")
    parser.add_argument("--path", type=Path, default=DEFAULT_SEED_FILE)
    args = parser.parse_args()

    n = ingest_json_file(args.path)
    print(f"Ingested {n} strategy documents from {args.path} into collection '{COLLECTION_NAME}'")
