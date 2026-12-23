"""Dense vector retrieval against a persistent ChromaDB index."""

from functools import lru_cache
from pathlib import Path
from typing import Any, TypedDict

import chromadb
from sentence_transformers import SentenceTransformer

from courselens.ingestion.indexer import (
    DEFAULT_COLLECTION_NAME,
    DEFAULT_MODEL_NAME,
    DEFAULT_PERSIST_DIR,
    _resolve_local_files_only,
)


class RetrievalResult(TypedDict):
    """A ranked retrieval result from ChromaDB."""

    chunk_id: str
    text: str
    source: str
    section_id: str | None
    start_page: int
    end_page: int
    distance: float


@lru_cache(maxsize=4)
def _get_cached_model(
    model_name: str, local_files_only: bool = False
) -> SentenceTransformer:
    """Load and cache a SentenceTransformer model (downloads if not cached)."""
    return SentenceTransformer(model_name, local_files_only=local_files_only)


def _to_query_embedding(raw_embedding: Any) -> list[float]:
    """Convert a single-query model encode output into a flat list of floats."""
    if hasattr(raw_embedding, "tolist"):
        raw_embedding = raw_embedding.tolist()
    if raw_embedding and isinstance(raw_embedding[0], (list, tuple)):
        raw_embedding = raw_embedding[0]
    return [float(val) for val in raw_embedding]


def retrieve_dense(
    query: str,
    top_k: int = 5,
    persist_directory: str | Path = DEFAULT_PERSIST_DIR,
    collection_name: str = DEFAULT_COLLECTION_NAME,
    source: str | None = None,
    model_name: str = DEFAULT_MODEL_NAME,
    embedding_model: Any | None = None,
    local_files_only: bool | None = None,
) -> list[RetrievalResult]:
    """Retrieve the top-k most similar chunks from a persistent ChromaDB collection.

    Args:
        query: Non-empty search query string.
        top_k: Maximum number of ranked results to return (must be > 0).
        persist_directory: Path to the persistent ChromaDB directory.
        collection_name: Name of the existing ChromaDB collection.
        source: Optional source filename filter.
        model_name: Sentence Transformers model name (must match indexing model).
        embedding_model: Optional pre-instantiated model with an ``encode`` method.

    Returns:
        Ranked list of ``RetrievalResult`` dictionaries ordered by ascending distance.

    Raises:
        ValueError: If ``query`` is empty, ``top_k <= 0``, ``source`` is blank,
            or the target collection is missing or empty.
        FileNotFoundError: If ``persist_directory`` does not exist.
    """
    if not query or not query.strip():
        raise ValueError("query must not be empty.")
    if top_k <= 0:
        raise ValueError("top_k must be a positive integer.")
    if source is not None and not source.strip():
        raise ValueError("source filter must not be empty.")

    persist_path = Path(persist_directory)
    if not persist_path.exists():
        raise FileNotFoundError(f"ChromaDB directory not found: {persist_path}")

    client = chromadb.PersistentClient(path=str(persist_path))
    try:
        collection = client.get_collection(name=collection_name)
    except Exception as exc:
        raise ValueError(
            f"Collection '{collection_name}' does not exist in {persist_path}."
        ) from exc

    total_count = collection.count()
    if total_count == 0:
        raise ValueError(f"Collection '{collection_name}' is empty.")

    where_filter: dict[str, str] | None = None
    if source is not None:
        where_filter = {"source": source}
        matching_ids = collection.get(where=where_filter, include=[])["ids"]
        if not matching_ids:
            return []
        n_results = min(top_k, len(matching_ids))
    else:
        n_results = min(top_k, total_count)

    offline_only = _resolve_local_files_only(local_files_only)
    model = (
        embedding_model
        if embedding_model is not None
        else _get_cached_model(model_name, local_files_only=offline_only)
    )
    raw_emb = model.encode([query], show_progress_bar=False)
    query_embedding = _to_query_embedding(raw_emb)

    response = collection.query(
        query_embeddings=[query_embedding],
        n_results=n_results,
        where=where_filter,
        include=["documents", "metadatas", "distances"],
    )

    chunk_ids = response["ids"][0] if response.get("ids") else []
    documents = response["documents"][0] if response.get("documents") else []
    metadatas = response["metadatas"][0] if response.get("metadatas") else []
    distances = response["distances"][0] if response.get("distances") else []

    results: list[RetrievalResult] = []
    for chunk_id, doc_text, meta, dist in zip(
        chunk_ids, documents, metadatas, distances, strict=True
    ):
        raw_section = meta.get("section_id", "")
        results.append(
            {
                "chunk_id": str(chunk_id),
                "text": doc_text,
                "source": str(meta["source"]),
                "section_id": str(raw_section) if raw_section else None,
                "start_page": int(meta["start_page"]),
                "end_page": int(meta["end_page"]),
                "distance": float(dist),
            }
        )
    return results
