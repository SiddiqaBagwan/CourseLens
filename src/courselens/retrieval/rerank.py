"""Cross-encoder reranking over hybrid retrieval candidates."""

from functools import lru_cache
from pathlib import Path
from typing import Any, TypedDict

from sentence_transformers import CrossEncoder

from courselens.ingestion.indexer import (
    DEFAULT_COLLECTION_NAME,
    DEFAULT_MODEL_NAME,
    DEFAULT_PERSIST_DIR,
)
from courselens.retrieval.filtering import (
    is_pure_question_bank_chunk,
    should_exclude_question_bank,
)
from courselens.retrieval.rrf import retrieve_hybrid

DEFAULT_RERANKER_MODEL = "cross-encoder/ms-marco-MiniLM-L-6-v2"


class RerankedResult(TypedDict):
    """A retrieval result reranked by a cross-encoder."""

    chunk_id: str
    text: str
    source: str
    section_id: str | None
    start_page: int
    end_page: int
    rrf_score: float
    dense_rank: int | None
    bm25_rank: int | None
    hybrid_rank: int
    rerank_score: float


@lru_cache(maxsize=4)
def _get_cached_cross_encoder(model_name: str) -> CrossEncoder:
    """Load and cache a CrossEncoder model across queries."""
    return CrossEncoder(model_name)


def _to_score_list(raw_scores: Any) -> list[float]:
    """Convert CrossEncoder predict output into a list of floats."""
    if hasattr(raw_scores, "tolist"):
        raw_scores = raw_scores.tolist()
    return [float(score) for score in raw_scores]


def retrieve_reranked(
    query: str,
    top_k: int = 5,
    candidate_k: int = 20,
    rrf_k: int = 60,
    persist_directory: str | Path = DEFAULT_PERSIST_DIR,
    collection_name: str = DEFAULT_COLLECTION_NAME,
    source: str | None = None,
    embedding_model_name: str = DEFAULT_MODEL_NAME,
    reranker_model_name: str = DEFAULT_RERANKER_MODEL,
    embedding_model: Any | None = None,
    reranker_model: Any | None = None,
    rebuild_bm25: bool = False,
    exclude_question_bank: bool | None = None,
) -> list[RerankedResult]:
    """Retrieve hybrid candidates and rerank them with a cross-encoder.

    Args:
        query: Non-empty search query string.
        top_k: Maximum number of reranked results to return (1 <= top_k <= candidate_k).
        candidate_k: Number of hybrid candidates to retrieve before reranking.
        rrf_k: RRF smoothing constant passed to ``retrieve_hybrid``.
        persist_directory: Path to the persistent ChromaDB directory.
        collection_name: Name of the existing ChromaDB collection.
        source: Optional source filename filter.
        embedding_model_name: Sentence Transformers model name for dense retrieval.
        reranker_model_name: CrossEncoder model name (default
            ``cross-encoder/ms-marco-MiniLM-L-6-v2``).
        embedding_model: Optional pre-instantiated embedding model.
        reranker_model: Optional pre-instantiated cross-encoder with ``predict``.
        rebuild_bm25: If True, force rebuilding the in-memory BM25 index.

    Returns:
        Top-k ``RerankedResult`` records sorted by descending ``rerank_score``,
        then ascending ``chunk_id``.

    Raises:
        ValueError: If parameters are invalid (including ``top_k > candidate_k``)
            or the target collection is missing or empty.
        FileNotFoundError: If ``persist_directory`` does not exist.
    """
    if not query or not query.strip():
        raise ValueError("query must not be empty.")
    if top_k <= 0:
        raise ValueError("top_k must be a positive integer.")
    if candidate_k <= 0:
        raise ValueError("candidate_k must be a positive integer.")
    if top_k > candidate_k:
        raise ValueError("top_k must be less than or equal to candidate_k.")
    if rrf_k <= 0:
        raise ValueError("rrf_k must be a positive integer.")
    if source is not None and not source.strip():
        raise ValueError("source filter must not be empty.")

    candidates = retrieve_hybrid(
        query=query,
        top_k=candidate_k,
        candidate_k=candidate_k,
        rrf_k=rrf_k,
        persist_directory=persist_directory,
        collection_name=collection_name,
        source=source,
        model_name=embedding_model_name,
        embedding_model=embedding_model,
        rebuild_bm25=rebuild_bm25,
    )
    if not candidates:
        return []

    model = (
        reranker_model
        if reranker_model is not None
        else _get_cached_cross_encoder(reranker_model_name)
    )
    pairs = [(query, candidate["text"]) for candidate in candidates]
    scores = _to_score_list(model.predict(pairs))

    reranked: list[RerankedResult] = []
    for hybrid_rank, (candidate, score) in enumerate(
        zip(candidates, scores, strict=True), start=1
    ):
        reranked.append(
            {
                "chunk_id": candidate["chunk_id"],
                "text": candidate["text"],
                "source": candidate["source"],
                "section_id": candidate["section_id"],
                "start_page": candidate["start_page"],
                "end_page": candidate["end_page"],
                "rrf_score": candidate["rrf_score"],
                "dense_rank": candidate["dense_rank"],
                "bm25_rank": candidate["bm25_rank"],
                "hybrid_rank": hybrid_rank,
                "rerank_score": score,
            }
        )

    reranked.sort(key=lambda item: (-item["rerank_score"], item["chunk_id"]))
    apply_filter = (
        should_exclude_question_bank(query)
        if exclude_question_bank is None
        else exclude_question_bank
    )
    if apply_filter:
        reranked = [
            item
            for item in reranked
            if not is_pure_question_bank_chunk(item["text"], item)
        ]
    return reranked[:top_k]
