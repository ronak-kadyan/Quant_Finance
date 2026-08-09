"""
vector_store.py
================
Thin wrapper around ChromaDB + a local (offline) sentence-transformers
embedding model. Every RAG ingestor/retriever goes through this module so
the embedding model and Chroma connection details live in exactly one
place.

Connects to the `chroma` service defined in docker-compose.yml by default
(host "chroma", port 8000). Falls back to an embedded, on-disk Chroma
client if CHROMA_HOST isn't reachable -- handy for running outside Docker.
"""

from __future__ import annotations

import os
import socket
from functools import lru_cache
from pathlib import Path

CHROMA_HOST = os.environ.get("CHROMA_HOST", "chroma")
CHROMA_PORT = int(os.environ.get("CHROMA_PORT", "8000"))
LOCAL_PERSIST_DIR = Path(__file__).resolve().parent.parent / "data" / "chroma"

EMBEDDING_MODEL_NAME = "all-MiniLM-L6-v2"  # small, fast, fully local


def _huggingface_reachable(timeout: float = 1.5) -> bool:
    """
    Fast connectivity probe. If huggingface.co isn't reachable, we force
    HF_HUB_OFFLINE before importing sentence-transformers so it fails fast
    using any locally cached model instead of retrying with backoff for
    a minute or more (the default behavior when offline).
    """
    try:
        socket.create_connection(("huggingface.co", 443), timeout=timeout).close()
        return True
    except OSError:
        return False


if not _huggingface_reachable():
    os.environ.setdefault("HF_HUB_OFFLINE", "1")
    os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")

import chromadb
from chromadb.utils import embedding_functions


@lru_cache(maxsize=1)
def get_embedding_function():
    """Local sentence-transformers embedder -- no API key, no network call
    once the model is cached locally (see Dockerfile, which pre-downloads it
    at build time)."""
    return embedding_functions.SentenceTransformerEmbeddingFunction(
        model_name=EMBEDDING_MODEL_NAME
    )


@lru_cache(maxsize=1)
def get_client() -> chromadb.api.ClientAPI:
    try:
        client = chromadb.HttpClient(host=CHROMA_HOST, port=CHROMA_PORT)
        client.heartbeat()  # raises if unreachable
        return client
    except Exception:
        LOCAL_PERSIST_DIR.mkdir(parents=True, exist_ok=True)
        return chromadb.PersistentClient(path=str(LOCAL_PERSIST_DIR))


def get_or_create_collection(name: str):
    return get_client().get_or_create_collection(
        name=name,
        embedding_function=get_embedding_function(),
        metadata={"hnsw:space": "cosine"},
    )