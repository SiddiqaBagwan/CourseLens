"""Embedding generation and persistent ChromaDB indexing for CourseLens."""

import hashlib
import os
from collections import Counter
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any

import chromadb
from sentence_transformers import SentenceTransformer

from courselens.ingestion.chunker import Chunk

DEFAULT_MODEL_NAME = "all-MiniLM-L6-v2"
DEFAULT_COLLECTION_NAME = "courselens"
DEFAULT_PERSIST_DIR = Path("data/chroma")


def _build_chunk_id(chunk: Chunk, occurrence: int = 0) -> str:
    """Generate a deterministic ID for a chunk."""
    section = chunk["section_id"] or ""
    payload = (
        f"{chunk['source']}|{section}|{chunk['start_page']}|{chunk['end_page']}|"
        f"{occurrence}|{chunk['text']}"
    )
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()[:32]


def _to_embedding_lists(raw_embeddings: Any) -> list[list[float]]:
    """Convert model encode output to a list of float lists."""
    if hasattr(raw_embeddings, "tolist"):
        raw_embeddings = raw_embeddings.tolist()
    return [[float(val) for val in row] for row in raw_embeddings]


def _resolve_local_files_only(local_files_only: bool | None) -> bool:
    if local_files_only is not None:
        return local_files_only
    return os.environ.get("COURSELENS_LOCAL_MODELS_ONLY", "").strip().lower() in {
        "1",
        "true",
        "yes",
    }


def index_chunks(
    chunks: Sequence[Chunk],
    persist_directory: str | Path = DEFAULT_PERSIST_DIR,
    collection_name: str = DEFAULT_COLLECTION_NAME,
    model_name: str = DEFAULT_MODEL_NAME,
    batch_size: int = 32,
    embedding_model: Any | None = None,
    on_progress: Callable[[int, int], None] | None = None,
    local_files_only: bool | None = None,
) -> int:
    """Generate embeddings for *chunks* in batches and upsert them into ChromaDB.

    Args:
        chunks: Ordered sequence of ``Chunk`` records to index.
        persist_directory: Directory for persistent ChromaDB storage.
        collection_name: Target ChromaDB collection name.
        model_name: Sentence Transformers model name (default ``all-MiniLM-L6-v2``).
        batch_size: Number of chunks to embed and upsert per batch.
        embedding_model: Optional pre-instantiated model with an ``encode`` method.

    Returns:
        Number of chunks indexed.

    Raises:
        ValueError: If ``batch_size`` is not positive.
    """
    if batch_size <= 0:
        raise ValueError("batch_size must be a positive integer.")

    if not chunks:
        return 0

    persist_path = Path(persist_directory)
    persist_path.mkdir(parents=True, exist_ok=True)

    offline_only = _resolve_local_files_only(local_files_only)
    model = (
        embedding_model
        if embedding_model is not None
        else SentenceTransformer(model_name, local_files_only=offline_only)
    )
    client = chromadb.PersistentClient(path=str(persist_path))
    collection = client.get_or_create_collection(name=collection_name)

    seen_counts: Counter[tuple[str, str, int, int, str]] = Counter()
    total_indexed = 0

    for start in range(0, len(chunks), batch_size):
        batch = chunks[start : start + batch_size]
        batch_ids: list[str] = []
        batch_texts: list[str] = []
        batch_metadatas: list[dict[str, str | int]] = []

        for chunk in batch:
            section_value = chunk["section_id"] if chunk["section_id"] is not None else ""
            dedup_key = (
                chunk["source"],
                section_value,
                chunk["start_page"],
                chunk["end_page"],
                chunk["text"],
            )
            occurrence = seen_counts[dedup_key]
            seen_counts[dedup_key] += 1

            batch_ids.append(_build_chunk_id(chunk, occurrence=occurrence))
            batch_texts.append(chunk["text"])
            batch_metadatas.append(
                {
                    "source": chunk["source"],
                    "section_id": section_value,
                    "start_page": chunk["start_page"],
                    "end_page": chunk["end_page"],
                }
            )

        raw_embeddings = model.encode(
            batch_texts,
            batch_size=batch_size,
            show_progress_bar=False,
        )
        batch_embeddings = _to_embedding_lists(raw_embeddings)

        collection.upsert(
            ids=batch_ids,
            documents=batch_texts,
            embeddings=batch_embeddings,
            metadatas=batch_metadatas,
        )
        total_indexed += len(batch)
        if on_progress is not None:
            on_progress(total_indexed, len(chunks))

    return total_indexed
