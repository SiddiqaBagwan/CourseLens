"""BM25 keyword retrieval over an existing persistent ChromaDB collection.

Note on index lifecycle:
    The BM25 index is built in memory from all documents stored in the target
    ChromaDB collection and cached by ``(persist_directory, collection_name)``.
    Because ChromaDB mutations do not automatically invalidate this in-memory
    cache, callers must pass ``rebuild=True`` or call ``clear_bm25_cache()``
    after chunks are added, updated, or removed from the collection.
"""

import re
from dataclasses import dataclass
from pathlib import Path
from typing import TypedDict

import chromadb
from rank_bm25 import BM25Okapi

from courselens.ingestion.indexer import DEFAULT_COLLECTION_NAME, DEFAULT_PERSIST_DIR

_TOKEN_RE = re.compile(r"[a-z0-9]+(?:[._+][a-z0-9]+)*")


class BM25Result(TypedDict):
    """A ranked BM25 retrieval result."""

    chunk_id: str
    text: str
    source: str
    section_id: str | None
    start_page: int
    end_page: int
    score: float


@dataclass
class _BM25IndexEntry:
    bm25: BM25Okapi
    chunk_ids: list[str]
    documents: list[str]
    metadatas: list[dict[str, str | int]]
    token_sets: list[set[str]]


_BM25_CACHE: dict[tuple[str, str], _BM25IndexEntry] = {}


def tokenize(text: str) -> list[str]:
    """Tokenize text consistently for both BM25 indexing and querying."""
    return _TOKEN_RE.findall(text.lower())


def clear_bm25_cache() -> None:
    """Clear all cached in-memory BM25 indexes.

    Call this after chunks are added to or removed from ChromaDB.
    """
    _BM25_CACHE.clear()


def _load_bm25_index(
    persist_path: Path,
    collection_name: str,
    rebuild: bool,
) -> _BM25IndexEntry:
    cache_key = (str(persist_path.resolve()), collection_name)
    if not rebuild and cache_key in _BM25_CACHE:
        return _BM25_CACHE[cache_key]

    client = chromadb.PersistentClient(path=str(persist_path))
    try:
        collection = client.get_collection(name=collection_name)
    except Exception as exc:
        raise ValueError(
            f"Collection '{collection_name}' does not exist in {persist_path}."
        ) from exc

    if collection.count() == 0:
        raise ValueError(f"Collection '{collection_name}' is empty.")

    stored = collection.get(include=["documents", "metadatas"])
    chunk_ids = list(stored.get("ids") or [])
    documents = list(stored.get("documents") or [])
    metadatas = list(stored.get("metadatas") or [])

    tokenized_corpus = [tokenize(doc) for doc in documents]
    entry = _BM25IndexEntry(
        bm25=BM25Okapi(tokenized_corpus),
        chunk_ids=chunk_ids,
        documents=documents,
        metadatas=metadatas,
        token_sets=[set(tokens) for tokens in tokenized_corpus],
    )
    _BM25_CACHE[cache_key] = entry
    return entry


def retrieve_bm25(
    query: str,
    top_k: int = 5,
    persist_directory: str | Path = DEFAULT_PERSIST_DIR,
    collection_name: str = DEFAULT_COLLECTION_NAME,
    source: str | None = None,
    rebuild: bool = False,
) -> list[BM25Result]:
    """Retrieve the top-k chunks matching *query* using BM25 over ChromaDB text.

    The in-memory BM25 index is built from stored ChromaDB chunks on first use
    and cached. Pass ``rebuild=True`` (or call ``clear_bm25_cache()``) whenever
    chunks are added to or removed from the underlying ChromaDB collection.

    Args:
        query: Non-empty search query string.
        top_k: Maximum number of ranked results to return (must be > 0).
        persist_directory: Path to the persistent ChromaDB directory.
        collection_name: Name of the existing ChromaDB collection.
        source: Optional source filename filter.
        rebuild: If True, force rebuilding the in-memory BM25 index.

    Returns:
        Ranked list of ``BM25Result`` dictionaries ordered by descending BM25 score.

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

    entry = _load_bm25_index(persist_path, collection_name, rebuild)

    query_tokens = tokenize(query)
    if not query_tokens:
        return []

    query_token_set = set(query_tokens)
    scores = entry.bm25.get_scores(query_tokens)

    matched_indices: list[int] = []
    allow_non_positive = len(entry.documents) <= 2
    for idx, score in enumerate(scores):
        if source is not None and str(entry.metadatas[idx]["source"]) != source:
            continue
        if (entry.token_sets[idx] & query_token_set) and (
            score > 0.0 or allow_non_positive
        ):
            matched_indices.append(idx)

    if not matched_indices:
        return []

    matched_indices.sort(key=lambda idx: float(scores[idx]), reverse=True)

    results: list[BM25Result] = []
    for idx in matched_indices[:top_k]:
        meta = entry.metadatas[idx]
        raw_section = meta.get("section_id", "")
        results.append(
            {
                "chunk_id": entry.chunk_ids[idx],
                "text": entry.documents[idx],
                "source": str(meta["source"]),
                "section_id": str(raw_section) if raw_section else None,
                "start_page": int(meta["start_page"]),
                "end_page": int(meta["end_page"]),
                "score": float(scores[idx]),
            }
        )
    return results
