"""Reciprocal Rank Fusion (RRF) combining dense and BM25 retrieval results."""

from collections.abc import Sequence
from pathlib import Path
from typing import Any, TypedDict

from courselens.ingestion.indexer import (
    DEFAULT_COLLECTION_NAME,
    DEFAULT_MODEL_NAME,
    DEFAULT_PERSIST_DIR,
)
from courselens.retrieval.bm25 import BM25Result, retrieve_bm25
from courselens.retrieval.dense import RetrievalResult, retrieve_dense


class HybridResult(TypedDict):
    """A ranked hybrid retrieval result fused via Reciprocal Rank Fusion."""

    chunk_id: str
    text: str
    source: str
    section_id: str | None
    start_page: int
    end_page: int
    rrf_score: float
    dense_rank: int | None
    bm25_rank: int | None


def reciprocal_rank_fusion(
    dense_results: Sequence[RetrievalResult],
    bm25_results: Sequence[BM25Result],
    rrf_k: int = 60,
    top_k: int | None = None,
) -> list[HybridResult]:
    """Fuse ranked dense and BM25 result lists using Reciprocal Rank Fusion.

    For each unique ``chunk_id``, sums ``1 / (rrf_k + rank)`` across the lists
    where it appears (using 1-based ranks).

    Args:
        dense_results: Ranked results from dense retrieval.
        bm25_results: Ranked results from BM25 retrieval.
        rrf_k: RRF smoothing constant (must be > 0, default 60).
        top_k: Optional maximum number of fused results to return.

    Returns:
        Fused results sorted by descending ``rrf_score``, then ascending ``chunk_id``.

    Raises:
        ValueError: If ``rrf_k <= 0`` or ``top_k <= 0``.
    """
    if rrf_k <= 0:
        raise ValueError("rrf_k must be a positive integer.")
    if top_k is not None and top_k <= 0:
        raise ValueError("top_k must be a positive integer.")

    fused: dict[str, HybridResult] = {}

    for rank, item in enumerate(dense_results, start=1):
        chunk_id = item["chunk_id"]
        entry = fused.get(chunk_id)
        if entry is None:
            entry = {
                "chunk_id": chunk_id,
                "text": item["text"],
                "source": item["source"],
                "section_id": item["section_id"],
                "start_page": item["start_page"],
                "end_page": item["end_page"],
                "rrf_score": 0.0,
                "dense_rank": None,
                "bm25_rank": None,
            }
            fused[chunk_id] = entry
        if entry["dense_rank"] is None:
            entry["dense_rank"] = rank
            entry["rrf_score"] += 1.0 / (rrf_k + rank)

    for rank, item in enumerate(bm25_results, start=1):
        chunk_id = item["chunk_id"]
        entry = fused.get(chunk_id)
        if entry is None:
            entry = {
                "chunk_id": chunk_id,
                "text": item["text"],
                "source": item["source"],
                "section_id": item["section_id"],
                "start_page": item["start_page"],
                "end_page": item["end_page"],
                "rrf_score": 0.0,
                "dense_rank": None,
                "bm25_rank": None,
            }
            fused[chunk_id] = entry
        if entry["bm25_rank"] is None:
            entry["bm25_rank"] = rank
            entry["rrf_score"] += 1.0 / (rrf_k + rank)

    ranked = sorted(
        fused.values(),
        key=lambda item: (-item["rrf_score"], item["chunk_id"]),
    )
    if top_k is not None:
        return ranked[:top_k]
    return ranked


def retrieve_hybrid(
    query: str,
    top_k: int = 5,
    candidate_k: int = 20,
    rrf_k: int = 60,
    persist_directory: str | Path = DEFAULT_PERSIST_DIR,
    collection_name: str = DEFAULT_COLLECTION_NAME,
    source: str | None = None,
    model_name: str = DEFAULT_MODEL_NAME,
    embedding_model: Any | None = None,
    rebuild_bm25: bool = False,
) -> list[HybridResult]:
    """Retrieve and fuse top-k chunks using dense and BM25 retrieval via RRF.

    Args:
        query: Non-empty search query string.
        top_k: Maximum number of fused results to return (must be > 0).
        candidate_k: Number of candidates to fetch from each retriever (must be > 0).
        rrf_k: RRF smoothing constant (must be > 0, default 60).
        persist_directory: Path to the persistent ChromaDB directory.
        collection_name: Name of the existing ChromaDB collection.
        source: Optional source filename filter.
        model_name: Sentence Transformers model name for dense retrieval.
        embedding_model: Optional pre-instantiated embedding model.
        rebuild_bm25: If True, force rebuilding the in-memory BM25 index.

    Returns:
        Top-k ``HybridResult`` records sorted by descending ``rrf_score``,
        then ascending ``chunk_id``.

    Raises:
        ValueError: If parameters are invalid or collection is missing/empty.
        FileNotFoundError: If ``persist_directory`` does not exist.
    """
    if not query or not query.strip():
        raise ValueError("query must not be empty.")
    if top_k <= 0:
        raise ValueError("top_k must be a positive integer.")
    if candidate_k <= 0:
        raise ValueError("candidate_k must be a positive integer.")
    if rrf_k <= 0:
        raise ValueError("rrf_k must be a positive integer.")
    if source is not None and not source.strip():
        raise ValueError("source filter must not be empty.")

    dense_results = retrieve_dense(
        query=query,
        top_k=candidate_k,
        persist_directory=persist_directory,
        collection_name=collection_name,
        source=source,
        model_name=model_name,
        embedding_model=embedding_model,
    )
    bm25_results = retrieve_bm25(
        query=query,
        top_k=candidate_k,
        persist_directory=persist_directory,
        collection_name=collection_name,
        source=source,
        rebuild=rebuild_bm25,
    )
    return reciprocal_rank_fusion(
        dense_results=dense_results,
        bm25_results=bm25_results,
        rrf_k=rrf_k,
        top_k=top_k,
    )
