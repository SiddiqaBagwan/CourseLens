"""Tests for Reciprocal Rank Fusion (RRF) hybrid retrieval."""

from pathlib import Path

import pytest

from courselens.ingestion.chunker import Chunk
from courselens.ingestion.indexer import index_chunks
from courselens.retrieval.bm25 import BM25Result, clear_bm25_cache
from courselens.retrieval.dense import RetrievalResult
from courselens.retrieval.rrf import reciprocal_rank_fusion, retrieve_hybrid


def _dense_item(chunk_id: str, text: str = "chunk", distance: float = 0.1) -> RetrievalResult:
    return {
        "chunk_id": chunk_id,
        "text": text,
        "source": "notes.pdf",
        "section_id": "1.1",
        "start_page": 1,
        "end_page": 2,
        "distance": distance,
    }


def _bm25_item(chunk_id: str, text: str = "chunk", score: float = 1.0) -> BM25Result:
    return {
        "chunk_id": chunk_id,
        "text": text,
        "source": "notes.pdf",
        "section_id": "1.1",
        "start_page": 1,
        "end_page": 2,
        "score": score,
    }


class _KeywordEmbeddingModel:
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


@pytest.fixture(autouse=True)
def _reset_bm25_cache() -> None:
    clear_bm25_cache()


def test_rrf_scores_chunk_in_both_lists_and_single_list() -> None:
    dense = [_dense_item("c1", "shared"), _dense_item("c2", "dense only")]
    bm25 = [_bm25_item("c3", "bm25 only"), _bm25_item("c1", "shared")]

    results = reciprocal_rank_fusion(dense, bm25, rrf_k=60)

    assert [r["chunk_id"] for r in results] == ["c1", "c3", "c2"]

    # c1: dense_rank=1, bm25_rank=2 -> 1/61 + 1/62
    assert results[0]["dense_rank"] == 1
    assert results[0]["bm25_rank"] == 2
    assert results[0]["rrf_score"] == pytest.approx((1 / 61) + (1 / 62))

    # c3: dense_rank=None, bm25_rank=1 -> 1/61
    assert results[1]["dense_rank"] is None
    assert results[1]["bm25_rank"] == 1
    assert results[1]["rrf_score"] == pytest.approx(1 / 61)

    # c2: dense_rank=2, bm25_rank=None -> 1/62
    assert results[2]["dense_rank"] == 2
    assert results[2]["bm25_rank"] is None
    assert results[2]["rrf_score"] == pytest.approx(1 / 62)


def test_rrf_exact_ranking_and_deterministic_ties() -> None:
    # b_chunk at dense rank 1 -> 1/61; a_chunk at bm25 rank 1 -> 1/61 (exact tie).
    dense = [_dense_item("b_chunk"), _dense_item("c_chunk")]
    bm25 = [_bm25_item("a_chunk"), _bm25_item("d_chunk")]

    results = reciprocal_rank_fusion(dense, bm25, rrf_k=60)

    assert [r["chunk_id"] for r in results] == [
        "a_chunk",
        "b_chunk",
        "c_chunk",
        "d_chunk",
    ]
    assert results[0]["rrf_score"] == pytest.approx(1 / 61)
    assert results[1]["rrf_score"] == pytest.approx(1 / 61)


def test_rrf_empty_lists_top_k_and_invalid_params() -> None:
    assert reciprocal_rank_fusion([], [], rrf_k=60) == []

    dense = [_dense_item("c1"), _dense_item("c2")]
    limited = reciprocal_rank_fusion(dense, [], rrf_k=60, top_k=1)
    assert len(limited) == 1
    assert limited[0]["chunk_id"] == "c1"

    with pytest.raises(ValueError, match="rrf_k"):
        reciprocal_rank_fusion(dense, [], rrf_k=0)

    with pytest.raises(ValueError, match="top_k"):
        reciprocal_rank_fusion(dense, [], rrf_k=60, top_k=0)


def test_retrieve_hybrid_supports_source_filter_and_validates_inputs(
    tmp_path: Path,
) -> None:
    persist_dir = tmp_path / "chroma"
    model = _KeywordEmbeddingModel()
    chunks: list[Chunk] = [
        {
            "text": "2.1 Gradient Descent\nGradient descent minimizes loss.",
            "source": "ml_notes.pdf",
            "section_id": "2.1",
            "start_page": 10,
            "end_page": 11,
        },
        {
            "text": "Gradient methods in statistics.",
            "source": "stats_notes.pdf",
            "section_id": None,
            "start_page": 4,
            "end_page": 4,
        },
    ]
    index_chunks(
        chunks,
        persist_directory=persist_dir,
        collection_name="hybrid_test",
        embedding_model=model,
    )

    results = retrieve_hybrid(
        "gradient",
        top_k=5,
        candidate_k=10,
        rrf_k=60,
        persist_directory=persist_dir,
        collection_name="hybrid_test",
        source="stats_notes.pdf",
        embedding_model=model,
    )

    assert len(results) == 1
    assert results[0]["source"] == "stats_notes.pdf"
    assert results[0]["section_id"] is None
    assert results[0]["dense_rank"] == 1
    assert results[0]["bm25_rank"] == 1

    with pytest.raises(ValueError, match="query"):
        retrieve_hybrid("  ", persist_directory=persist_dir, collection_name="hybrid_test")

    with pytest.raises(ValueError, match="candidate_k"):
        retrieve_hybrid(
            "gradient",
            candidate_k=0,
            persist_directory=persist_dir,
            collection_name="hybrid_test",
        )

    with pytest.raises(ValueError, match="does not exist"):
        retrieve_hybrid(
            "gradient",
            persist_directory=persist_dir,
            collection_name="missing_collection",
            embedding_model=model,
        )
