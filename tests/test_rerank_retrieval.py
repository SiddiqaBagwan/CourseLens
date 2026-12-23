"""Tests for cross-encoder reranking over hybrid retrieval."""

from pathlib import Path

import pytest

from courselens.ingestion.chunker import Chunk
from courselens.ingestion.indexer import index_chunks
from courselens.retrieval.bm25 import clear_bm25_cache
from courselens.retrieval.rerank import retrieve_reranked
from courselens.retrieval.rrf import HybridResult


class _FakeEmbeddingModel:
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
            if vec[0] == 0.0 and vec[1] == 0.0:
                vec[2] = 1.0
            vectors.append(vec)
        return vectors


class _FakeCrossEncoder:
    def __init__(self, score_map: dict[str, float]) -> None:
        self._score_map = score_map
        self.calls: list[list[tuple[str, str]]] = []

    def predict(self, pairs: list[tuple[str, str]]) -> list[float]:
        self.calls.append(list(pairs))
        scores: list[float] = []
        for _, doc_text in pairs:
            matched = 0.0
            for key, val in self._score_map.items():
                if key in doc_text:
                    matched = val
                    break
            scores.append(matched)
        return scores


@pytest.fixture(autouse=True)
def _reset_bm25_cache() -> None:
    clear_bm25_cache()


def test_reranking_changes_order_and_preserves_metadata_and_ranks(
    tmp_path: Path,
) -> None:
    persist_dir = tmp_path / "chroma"
    emb_model = _FakeEmbeddingModel()
    chunks: list[Chunk] = [
        {
            "text": "2.1 Gradient Descent\nFirst hybrid chunk.",
            "source": "ml_notes.pdf",
            "section_id": "2.1",
            "start_page": 10,
            "end_page": 11,
        },
        {
            "text": "2.2 Stochastic Gradient\nExact answer chunk.",
            "source": "ml_notes.pdf",
            "section_id": "2.2",
            "start_page": 12,
            "end_page": 13,
        },
        {
            "text": "3.1 Decision Trees\nUnrelated tree topic.",
            "source": "ml_notes.pdf",
            "section_id": "3.1",
            "start_page": 20,
            "end_page": 21,
        },
    ]
    index_chunks(
        chunks,
        persist_directory=persist_dir,
        collection_name="rerank_test",
        embedding_model=emb_model,
    )

    # Give the second chunk a much higher cross-encoder score to invert hybrid order.
    reranker = _FakeCrossEncoder(
        {
            "First hybrid chunk": 1.2,
            "Exact answer chunk": 9.5,
            "Unrelated tree topic": 0.1,
        }
    )

    results = retrieve_reranked(
        "gradient descent",
        top_k=2,
        candidate_k=3,
        persist_directory=persist_dir,
        collection_name="rerank_test",
        embedding_model=emb_model,
        reranker_model=reranker,
    )

    assert len(results) == 2
    assert results[0]["section_id"] == "2.2"
    assert results[0]["rerank_score"] == 9.5
    assert results[0]["hybrid_rank"] in (1, 2)
    assert results[0]["source"] == "ml_notes.pdf"
    assert results[0]["start_page"] == 12
    assert results[0]["end_page"] == 13
    assert results[0]["rrf_score"] > 0.0
    assert results[0]["dense_rank"] is not None
    assert results[1]["rerank_score"] == 1.2


def test_rerank_deterministic_ties_and_top_k(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    fake_candidates: list[HybridResult] = [
        {
            "chunk_id": "chunk_b",
            "text": "text b",
            "source": "notes.pdf",
            "section_id": "1.2",
            "start_page": 2,
            "end_page": 2,
            "rrf_score": 0.03,
            "dense_rank": 1,
            "bm25_rank": 1,
        },
        {
            "chunk_id": "chunk_a",
            "text": "text a",
            "source": "notes.pdf",
            "section_id": "1.1",
            "start_page": 1,
            "end_page": 1,
            "rrf_score": 0.02,
            "dense_rank": 2,
            "bm25_rank": 2,
        },
        {
            "chunk_id": "chunk_c",
            "text": "text c",
            "source": "notes.pdf",
            "section_id": "1.3",
            "start_page": 3,
            "end_page": 3,
            "rrf_score": 0.01,
            "dense_rank": 3,
            "bm25_rank": None,
        },
    ]
    monkeypatch.setattr(
        "courselens.retrieval.rerank.retrieve_hybrid",
        lambda **kwargs: fake_candidates,
    )

    # Identical scores for chunk_b and chunk_a -> tie broken by ascending chunk_id.
    reranker = _FakeCrossEncoder({"text b": 5.0, "text a": 5.0, "text c": 1.0})

    results = retrieve_reranked(
        "query",
        top_k=2,
        candidate_k=5,
        reranker_model=reranker,
    )

    assert [r["chunk_id"] for r in results] == ["chunk_a", "chunk_b"]
    assert results[0]["hybrid_rank"] == 2
    assert results[1]["hybrid_rank"] == 1


def test_rerank_empty_candidates_and_invalid_inputs(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    monkeypatch.setattr(
        "courselens.retrieval.rerank.retrieve_hybrid",
        lambda **kwargs: [],
    )
    reranker = _FakeCrossEncoder({})

    assert (
        retrieve_reranked(
            "query",
            top_k=3,
            candidate_k=10,
            persist_directory=tmp_path,
            reranker_model=reranker,
        )
        == []
    )
    assert reranker.calls == []

    with pytest.raises(ValueError, match="query"):
        retrieve_reranked("  ", persist_directory=tmp_path)

    with pytest.raises(ValueError, match="top_k"):
        retrieve_reranked("query", top_k=0, candidate_k=5, persist_directory=tmp_path)

    with pytest.raises(ValueError, match="candidate_k"):
        retrieve_reranked("query", top_k=1, candidate_k=0, persist_directory=tmp_path)

    with pytest.raises(ValueError, match="less than or equal"):
        retrieve_reranked("query", top_k=6, candidate_k=5, persist_directory=tmp_path)

    with pytest.raises(ValueError, match="source"):
        retrieve_reranked("query", source="   ", persist_directory=tmp_path)


def test_rerank_passes_source_filter_to_hybrid_retrieval(
    tmp_path: Path,
) -> None:
    persist_dir = tmp_path / "chroma"
    emb_model = _FakeEmbeddingModel()
    chunks: list[Chunk] = [
        {
            "text": "2.1 Gradient Descent\nIn ML notes.",
            "source": "ml_notes.pdf",
            "section_id": "2.1",
            "start_page": 10,
            "end_page": 11,
        },
        {
            "text": "Gradient methods in stats notes.",
            "source": "stats_notes.pdf",
            "section_id": None,
            "start_page": 4,
            "end_page": 4,
        },
    ]
    index_chunks(
        chunks,
        persist_directory=persist_dir,
        collection_name="rerank_source_test",
        embedding_model=emb_model,
    )
    reranker = _FakeCrossEncoder({"In ML notes": 9.0, "stats notes": 2.0})

    results = retrieve_reranked(
        "gradient",
        top_k=5,
        candidate_k=10,
        persist_directory=persist_dir,
        collection_name="rerank_source_test",
        source="stats_notes.pdf",
        embedding_model=emb_model,
        reranker_model=reranker,
    )

    assert len(results) == 1
    assert results[0]["source"] == "stats_notes.pdf"
    assert results[0]["section_id"] is None
    assert results[0]["rerank_score"] == 2.0
