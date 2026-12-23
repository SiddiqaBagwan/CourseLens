"""Tests for BM25 keyword retrieval over ChromaDB."""

from pathlib import Path

import chromadb
import pytest

from courselens.ingestion.chunker import Chunk
from courselens.ingestion.indexer import index_chunks
from courselens.retrieval.bm25 import clear_bm25_cache, retrieve_bm25


class _DummyEmbeddingModel:
    """Minimal 384-d mock embedding model for seeding ChromaDB."""

    def encode(
        self, texts: list[str], batch_size: int = 32, show_progress_bar: bool = False
    ) -> list[list[float]]:
        return [[0.1] * 384 for _ in texts]


def _seed_collection(persist_dir: Path, collection_name: str = "bm25_test") -> None:
    chunks: list[Chunk] = [
        {
            "text": "2.1 Gradient Descent\nGradient descent updates weights iteratively.",
            "source": "ml_notes.pdf",
            "section_id": "2.1",
            "start_page": 10,
            "end_page": 11,
        },
        {
            "text": "3.1 Decision Trees\nDecision trees use Gini impurity and entropy.",
            "source": "ml_notes.pdf",
            "section_id": "3.1",
            "start_page": 20,
            "end_page": 21,
        },
        {
            "text": "L1/L2 regularization prevents overfitting in linear models.",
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
        embedding_model=_DummyEmbeddingModel(),
    )


@pytest.fixture(autouse=True)
def _reset_cache() -> None:
    clear_bm25_cache()


def test_retrieve_bm25_ranks_matching_chunks_and_respects_top_k(tmp_path: Path) -> None:
    persist_dir = tmp_path / "chroma"
    _seed_collection(persist_dir)

    results = retrieve_bm25(
        "gradient descent weights",
        top_k=1,
        persist_directory=persist_dir,
        collection_name="bm25_test",
    )

    assert len(results) == 1
    assert results[0]["chunk_id"]
    assert results[0]["section_id"] == "2.1"
    assert results[0]["source"] == "ml_notes.pdf"
    assert results[0]["start_page"] == 10
    assert results[0]["end_page"] == 11
    assert results[0]["score"] > 0.0


def test_retrieve_bm25_filters_by_source_and_handles_punctuation_case(
    tmp_path: Path,
) -> None:
    persist_dir = tmp_path / "chroma"
    _seed_collection(persist_dir)

    results = retrieve_bm25(
        "L1/L2 Regularization!",
        top_k=5,
        persist_directory=persist_dir,
        collection_name="bm25_test",
        source="stats_notes.pdf",
    )

    assert len(results) == 1
    assert results[0]["source"] == "stats_notes.pdf"
    assert results[0]["section_id"] is None
    assert results[0]["start_page"] == 5
    assert results[0]["end_page"] == 5


def test_retrieve_bm25_returns_empty_when_no_terms_match(tmp_path: Path) -> None:
    persist_dir = tmp_path / "chroma"
    _seed_collection(persist_dir)

    assert (
        retrieve_bm25(
            "quantum entanglement",
            top_k=5,
            persist_directory=persist_dir,
            collection_name="bm25_test",
        )
        == []
    )
    assert (
        retrieve_bm25(
            "???",
            top_k=5,
            persist_directory=persist_dir,
            collection_name="bm25_test",
        )
        == []
    )


def test_retrieve_bm25_validates_invalid_inputs(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="query"):
        retrieve_bm25("   ", persist_directory=tmp_path)

    with pytest.raises(ValueError, match="top_k"):
        retrieve_bm25("gradient", top_k=0, persist_directory=tmp_path)

    with pytest.raises(ValueError, match="source"):
        retrieve_bm25("gradient", source="   ", persist_directory=tmp_path)


def test_retrieve_bm25_raises_for_missing_or_empty_collection(tmp_path: Path) -> None:
    missing_dir = tmp_path / "no_such_dir"
    with pytest.raises(FileNotFoundError, match="ChromaDB directory not found"):
        retrieve_bm25("gradient", persist_directory=missing_dir)

    empty_dir = tmp_path / "empty_chroma"
    client = chromadb.PersistentClient(path=str(empty_dir))
    client.create_collection(name="empty_col")

    with pytest.raises(ValueError, match="does not exist"):
        retrieve_bm25(
            "gradient",
            persist_directory=empty_dir,
            collection_name="nonexistent_col",
        )

    assert "nonexistent_col" not in [c.name for c in client.list_collections()]

    with pytest.raises(ValueError, match="empty"):
        retrieve_bm25(
            "gradient",
            persist_directory=empty_dir,
            collection_name="empty_col",
        )
