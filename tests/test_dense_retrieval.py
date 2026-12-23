"""Tests for dense retrieval against ChromaDB."""

from pathlib import Path

import chromadb
import pytest

from courselens.ingestion.chunker import Chunk
from courselens.ingestion.indexer import index_chunks
from courselens.retrieval.dense import retrieve_dense


class _KeywordEmbeddingModel:
    """Deterministic 384-d mock embedding model oriented along topic axes."""

    def encode(
        self, texts: list[str], batch_size: int = 32, show_progress_bar: bool = False
    ) -> list[list[float]]:
        vectors: list[list[float]] = []
        for text in texts:
            lower = text.lower()
            vec = [0.0] * 384
            if "gradient" in lower:
                vec[0] = 1.0
            if "tree" in lower:
                vec[1] = 1.0
            if "bayes" in lower:
                vec[2] = 1.0
            if vec[0] == 0.0 and vec[1] == 0.0 and vec[2] == 0.0:
                vec[3] = 1.0
            vectors.append(vec)
        return vectors


def _seed_collection(persist_dir: Path, collection_name: str = "test_col") -> _KeywordEmbeddingModel:
    model = _KeywordEmbeddingModel()
    chunks: list[Chunk] = [
        {
            "text": "2.1 Gradient Descent\nOptimizes loss iteratively.",
            "source": "ml_notes.pdf",
            "section_id": "2.1",
            "start_page": 10,
            "end_page": 11,
        },
        {
            "text": "3.1 Decision Trees\nSplits features recursively.",
            "source": "ml_notes.pdf",
            "section_id": "3.1",
            "start_page": 20,
            "end_page": 21,
        },
        {
            "text": "Naive Bayes classifier uses Bayes theorem.",
            "source": "stats_notes.pdf",
            "section_id": None,
            "start_page": 5,
            "end_page": 5,
        },
    ]
    index_chunks(
        chunks,
        persist_directory=persist_dir,
        collection_name=collection_name,
        embedding_model=model,
    )
    return model


def test_retrieve_dense_ranks_by_similarity_and_respects_top_k(tmp_path: Path) -> None:
    persist_dir = tmp_path / "chroma"
    model = _seed_collection(persist_dir)

    results = retrieve_dense(
        "gradient",
        top_k=2,
        persist_directory=persist_dir,
        collection_name="test_col",
        embedding_model=model,
    )

    assert len(results) == 2
    assert results[0]["section_id"] == "2.1"
    assert results[0]["source"] == "ml_notes.pdf"
    assert results[0]["start_page"] == 10
    assert results[0]["end_page"] == 11
    assert results[0]["distance"] <= results[1]["distance"]


def test_retrieve_dense_filters_by_source_and_handles_missing_section_id(
    tmp_path: Path,
) -> None:
    persist_dir = tmp_path / "chroma"
    model = _seed_collection(persist_dir)

    results = retrieve_dense(
        "bayes",
        top_k=5,
        persist_directory=persist_dir,
        collection_name="test_col",
        source="stats_notes.pdf",
        embedding_model=model,
    )

    assert len(results) == 1
    assert results[0]["source"] == "stats_notes.pdf"
    assert results[0]["section_id"] is None
    assert results[0]["start_page"] == 5
    assert results[0]["end_page"] == 5


def test_retrieve_dense_validates_empty_query_and_invalid_top_k(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="query"):
        retrieve_dense("   ", persist_directory=tmp_path)

    with pytest.raises(ValueError, match="top_k"):
        retrieve_dense("gradient", top_k=0, persist_directory=tmp_path)


def test_retrieve_dense_raises_for_missing_or_empty_collection(tmp_path: Path) -> None:
    missing_dir = tmp_path / "no_such_dir"
    with pytest.raises(FileNotFoundError, match="ChromaDB directory not found"):
        retrieve_dense("gradient", persist_directory=missing_dir)

    empty_dir = tmp_path / "empty_chroma"
    client = chromadb.PersistentClient(path=str(empty_dir))
    client.create_collection(name="empty_col")

    with pytest.raises(ValueError, match="does not exist"):
        retrieve_dense(
            "gradient",
            persist_directory=empty_dir,
            collection_name="nonexistent_col",
        )

    # Confirm missing collection was not created silently.
    existing_names = [c.name for c in client.list_collections()]
    assert "nonexistent_col" not in existing_names

    with pytest.raises(ValueError, match="empty"):
        retrieve_dense(
            "gradient",
            persist_directory=empty_dir,
            collection_name="empty_col",
        )
