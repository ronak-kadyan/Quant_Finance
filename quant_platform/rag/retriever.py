"""
retriever.py
============
Unified query interface over the two RAG collections:
  - "strategy_docs"      : academic / open-source strategy write-ups (Phase 8)
  - "research_history"   : summaries of this platform's own past pipeline runs

This is the single function other modules (e.g. the Proposer, or a CLI /
notebook) should call -- they never touch ChromaDB directly.
"""

from __future__ import annotations

from dataclasses import dataclass

from quant_platform.rag.vector_store import get_or_create_collection


@dataclass
class RetrievedDoc:
    id: str
    text: str
    metadata: dict
    distance: float


def query(
    text: str,
    collection: str = "strategy_docs",
    k: int = 5,
    where: dict | None = None,
) -> list[RetrievedDoc]:
    """
    collection: "strategy_docs" | "research_history"
    where: optional Chroma metadata filter, e.g. {"asset_class": "equities"}
    """
    col = get_or_create_collection(collection)
    result = col.query(query_texts=[text], n_results=k, where=where)

    docs: list[RetrievedDoc] = []
    ids = result.get("ids", [[]])[0]
    texts = result.get("documents", [[]])[0]
    metas = result.get("metadatas", [[]])[0]
    dists = result.get("distances", [[]])[0]
    for i, t, m, d in zip(ids, texts, metas, dists):
        docs.append(RetrievedDoc(id=i, text=t, metadata=m, distance=d))
    return docs


def query_both(text: str, k: int = 3) -> dict[str, list[RetrievedDoc]]:
    """Convenience helper: search strategy docs AND past-run history at once."""
    return {
        "strategy_docs": query(text, collection="strategy_docs", k=k),
        "research_history": query(text, collection="research_history", k=k),
    }


def format_context(docs: list[RetrievedDoc]) -> str:
    """Render retrieved docs as a compact context block, e.g. for a prompt."""
    blocks = []
    for d in docs:
        title = d.metadata.get("title") or d.metadata.get("run_id") or d.id
        blocks.append(f"[{title}] (dist={d.distance:.3f})\n{d.text}")
    return "\n\n".join(blocks)


if __name__ == "__main__":
    import sys
    q = " ".join(sys.argv[1:]) or "momentum strategy with volatility scaling"
    results = query_both(q)
    for coll, docs in results.items():
        print(f"\n=== {coll} ===")
        print(format_context(docs) or "(no results / collection empty)")
