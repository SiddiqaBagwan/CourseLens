"""Tests for grounded answer generation with LangChain."""

from pathlib import Path
from typing import Any

import pytest

from courselens.generation.answer import (
    DEFAULT_GEMINI_MODEL,
    _resolve_default_chat_model,
    generate_grounded_answer,
)
from courselens.retrieval.rerank import RerankedResult


class _FakeAIMessage:
    def __init__(self, content: str) -> None:
        self.content = content


class _FakeChatModel:
    def __init__(self, response_text: str) -> None:
        self.response_text = response_text
        self.calls: list[Any] = []

    def invoke(self, messages: Any) -> _FakeAIMessage:
        self.calls.append(messages)
        return _FakeAIMessage(self.response_text)


def _fake_reranked_results() -> list[RerankedResult]:
    return [
        {
            "chunk_id": "chunk_1",
            "text": "2.1 Gradient Descent\nUpdates parameters opposite the gradient.",
            "source": "ml_notes.pdf",
            "section_id": "2.1",
            "start_page": 10,
            "end_page": 11,
            "rrf_score": 0.032,
            "dense_rank": 1,
            "bm25_rank": 1,
            "hybrid_rank": 1,
            "rerank_score": 8.5,
        },
        {
            "chunk_id": "chunk_2",
            "text": "Learning rate controls step size.",
            "source": "stats_notes.pdf",
            "section_id": None,
            "start_page": 4,
            "end_page": 4,
            "rrf_score": 0.020,
            "dense_rank": 2,
            "bm25_rank": None,
            "hybrid_rank": 2,
            "rerank_score": 6.1,
        },
    ]


def test_generation_maps_citations_to_chunks_and_preserves_metadata(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    captured_kwargs: dict[str, Any] = {}

    def _fake_retrieve_reranked(**kwargs: Any) -> list[RerankedResult]:
        captured_kwargs.update(kwargs)
        return _fake_reranked_results()

    monkeypatch.setattr(
        "courselens.generation.answer.retrieve_reranked",
        _fake_retrieve_reranked,
    )
    fake_llm = _FakeChatModel(
        "Gradient descent updates parameters [1] using a learning rate [2]."
    )

    result = generate_grounded_answer(
        "How does gradient descent work?",
        top_k=2,
        candidate_k=10,
        persist_directory="custom/chroma",
        collection_name="custom_col",
        source="ml_notes.pdf",
        chat_model=fake_llm,
    )

    assert captured_kwargs["source"] == "ml_notes.pdf"
    assert captured_kwargs["collection_name"] == "custom_col"
    assert captured_kwargs["persist_directory"] == "custom/chroma"
    assert len(fake_llm.calls) == 1

    assert result["insufficient_evidence"] is False
    assert result["cited_labels"] == ["[1]", "[2]"]
    assert result["invalid_citations"] == []
    assert result["citations"] == [
        {
            "label": "[1]",
            "chunk_id": "chunk_1",
            "source": "ml_notes.pdf",
            "section_id": "2.1",
            "start_page": 10,
            "end_page": 11,
        },
        {
            "label": "[2]",
            "chunk_id": "chunk_2",
            "source": "stats_notes.pdf",
            "section_id": None,
            "start_page": 4,
            "end_page": 4,
        },
    ]


def test_generation_flags_unknown_citation_labels(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(
        "courselens.generation.answer.retrieve_reranked",
        lambda **kwargs: _fake_reranked_results()[:1],
    )
    fake_llm = _FakeChatModel("Supported claim [1] and unsupported claim [99].")

    result = generate_grounded_answer("Question?", chat_model=fake_llm)

    assert result["cited_labels"] == ["[1]"]
    assert result["invalid_citations"] == ["[99]"]
    assert [c["chunk_id"] for c in result["citations"]] == ["chunk_1"]


def test_generation_empty_retrieval_skips_model_call(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(
        "courselens.generation.answer.retrieve_reranked",
        lambda **kwargs: [],
    )
    fake_llm = _FakeChatModel("Should not be called")

    result = generate_grounded_answer("Unknown topic?", chat_model=fake_llm)

    assert fake_llm.calls == []
    assert result["insufficient_evidence"] is True
    assert result["citations"] == []
    assert result["invalid_citations"] == []
    assert "insufficient" in result["answer"].lower()


def test_generation_validates_empty_query_and_missing_provider(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    with pytest.raises(ValueError, match="query"):
        generate_grounded_answer("   ")

    monkeypatch.setattr(
        "courselens.generation.answer.retrieve_reranked",
        lambda **kwargs: _fake_reranked_results()[:1],
    )
    for var in ("OPENAI_API_KEY", "GOOGLE_API_KEY", "GEMINI_API_KEY"):
        monkeypatch.delenv(var, raising=False)

    with pytest.raises(RuntimeError, match="No LLM provider is configured"):
        generate_grounded_answer("How does gradient descent work?")


def test_gemini_default_model_and_env_override(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    assert DEFAULT_GEMINI_MODEL == "gemini-3.5-flash-lite"

    monkeypatch.setenv("GEMINI_API_KEY", "test-key")
    monkeypatch.delenv("COURSELENS_GEMINI_MODEL", raising=False)
    default_adapter = _resolve_default_chat_model()
    assert default_adapter._model_name == "gemini-3.5-flash-lite"

    monkeypatch.setenv("COURSELENS_GEMINI_MODEL", "gemini-3.8-flash")
    override_adapter = _resolve_default_chat_model()
    assert override_adapter._model_name == "gemini-3.8-flash"
