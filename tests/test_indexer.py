"""Tests for embedding generation and persistent ChromaDB indexing."""

from pathlib import Path

import chromadb
import pytest

from courselens.ingestion.chunker import Chunk
from courselens.ingestion.indexer import index_chunks


class _FakeEmbeddingModel:
    """Deterministic 384-dimensional mock embedding model."""

    def __init__(self, dim: int = 384) -> None:
        self.dim = dim
        self.batch_calls: list[list[str]] = []

    def encode(
        self, texts: list[str], batch_size: int = 32, show_progress_bar: bool = False
    ) -> list[list[float]]:
        self.batch_calls.append(list(texts))
        return [[float((idx + 1) * 0.01)] * self.dim for idx, _ in enumerate(texts)]


def _sample_chunks() -> list[Chunk]:
    return [
        {
            "text": "2.1 Linear Regression\nModels a linear relationship.",
            "source": "notes.pdf",
            "section_id": "2.1",
            "start_page": 5,
            "end_page": 6,
        },
        {
            "text": "Unheaded introductory text.",
            "source": "notes.pdf",
            "section_id": None,
            "start_page": 1,
            "end_page": 1,
        },
    ]


def test_index_chunks_persists_text_embeddings_and_metadata(tmp_path: Path) -> None:
    persist_dir = tmp_path / "chroma_db"
    chunks = _sample_chunks()
    fake_model = _FakeEmbeddingModel()

    indexed = index_chunks(
        chunks,
        persist_directory=persist_dir,
        collection_name="test_collection",
        embedding_model=fake_model,
    )

    assert indexed == 2

    # Reopen persistent collection to verify durability on disk.
    reopened_client = chromadb.PersistentClient(path=str(persist_dir))
    collection = reopened_client.get_collection(name="test_collection")
    assert collection.count() == 2

    stored = collection.get(include=["documents", "metadatas", "embeddings"])
    assert set(stored["documents"]) == {chunks[0]["text"], chunks[1]["text"]}
    assert all(len(emb) == 384 for emb in stored["embeddings"])

    by_doc = dict(zip(stored["documents"], stored["metadatas"], strict=True))
    assert by_doc[chunks[0]["text"]] == {
        "source": "notes.pdf",
        "section_id": "2.1",
        "start_page": 5,
        "end_page": 6,
    }
    assert by_doc[chunks[1]["text"]] == {
        "source": "notes.pdf",
        "section_id": "",
        "start_page": 1,
        "end_page": 1,
    }


def test_reindexing_same_chunks_does_not_create_duplicates(tmp_path: Path) -> None:
    persist_dir = tmp_path / "chroma_db"
    chunks = _sample_chunks()
    fake_model = _FakeEmbeddingModel()

    first_count = index_chunks(
        chunks,
        persist_directory=persist_dir,
        collection_name="dedup_collection",
        embedding_model=fake_model,
    )
    second_count = index_chunks(
        chunks,
        persist_directory=persist_dir,
        collection_name="dedup_collection",
        embedding_model=fake_model,
    )

    assert first_count == 2
    assert second_count == 2

    client = chromadb.PersistentClient(path=str(persist_dir))
    collection = client.get_collection(name="dedup_collection")
    assert collection.count() == 2


def test_index_chunks_batches_and_handles_empty_input(tmp_path: Path) -> None:
    persist_dir = tmp_path / "chroma_db"
    fake_model = _FakeEmbeddingModel()

    assert index_chunks([], persist_directory=persist_dir, embedding_model=fake_model) == 0
    assert fake_model.batch_calls == []

    chunks: list[Chunk] = [
        {
            "text": f"Chunk {i}",
            "source": "notes.pdf",
            "section_id": f"1.{i}",
            "start_page": i,
            "end_page": i,
        }
        for i in range(1, 6)
    ]

    indexed = index_chunks(
        chunks,
        persist_directory=persist_dir,
        collection_name="batch_collection",
        batch_size=2,
        embedding_model=fake_model,
    )

    assert indexed == 5
    assert [len(call) for call in fake_model.batch_calls] == [2, 2, 1]


def test_index_chunks_invalid_batch_size_raises_value_error(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="positive"):
        index_chunks(_sample_chunks(), persist_directory=tmp_path, batch_size=0)
