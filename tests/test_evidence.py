"""Tests for citation-integrity evidence checks."""

from typing import Any

import pytest

from courselens.generation.answer import generate_grounded_answer
from courselens.generation.evidence import check_answer_evidence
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


def _sample_chunks() -> list[RerankedResult]:
    return [
        {
            "chunk_id": "c1",
            "text": "Gradient descent minimizes loss.",
            "source": "notes.pdf",
            "section_id": "2.1",
            "start_page": 10,
            "end_page": 10,
            "rrf_score": 0.03,
            "dense_rank": 1,
            "bm25_rank": 1,
            "hybrid_rank": 1,
            "rerank_score": 8.0,
        },
        {
            "chunk_id": "c2",
            "text": "Step size is controlled by the learning rate.",
            "source": "notes.pdf",
            "section_id": "2.2",
            "start_page": 11,
            "end_page": 11,
            "rrf_score": 0.02,
            "dense_rank": 2,
            "bm25_rank": None,
            "hybrid_rank": 2,
            "rerank_score": 6.0,
        },
    ]


def test_evidence_check_passes_for_valid_citations() -> None:
    result = check_answer_evidence(
        "Gradient descent minimizes loss [1] using a learning rate [2].",
        _sample_chunks(),
    )

    assert result["passed"] is True
    assert result["reasons"] == []
    assert result["cited_labels"] == ["[1]", "[2]"]
    assert result["invalid_citations"] == []
    assert result["empty_citations"] == []
    assert "citation integrity" in result["note"].lower()


def test_evidence_check_supports_inline_page_citations() -> None:
    result = check_answer_evidence(
        "Gradient descent minimizes loss [p. 10] with a step size [p. 11].",
        _sample_chunks(),
    )

    assert result["passed"] is True
    assert result["cited_labels"] == ["[p. 10]", "[p. 11]"]
    assert result["invalid_citations"] == []

    bad = check_answer_evidence(
        "Out-of-range page claim [p. 99].",
        _sample_chunks(),
    )
    assert bad["passed"] is False
    assert bad["invalid_citations"] == ["[p. 99]"]


def test_evidence_check_flags_missing_citations() -> None:
    result = check_answer_evidence(
        "Gradient descent minimizes loss without citing anything.",
        _sample_chunks(),
    )

    assert result["passed"] is False
    assert result["cited_labels"] == []
    assert any("no citations" in r.lower() for r in result["reasons"])


def test_evidence_check_allows_explicit_insufficient_context_without_citations() -> None:
    abstention = (
        "Based on the provided context, there is no mention of the CAP theorem. "
        "Therefore, the provided context is insufficient to answer your question."
    )
    ok = check_answer_evidence(abstention, _sample_chunks())
    assert ok["passed"] is True
    assert ok["reasons"] == []
    assert ok["cited_labels"] == []

    mixed_claim = (
        "The CAP theorem states consistency and availability trade off. "
        "The provided context is insufficient for details."
    )
    bad = check_answer_evidence(mixed_claim, _sample_chunks())
    assert bad["passed"] is False
    assert any("no citations" in r.lower() for r in bad["reasons"])


def test_evidence_check_flags_unknown_citation_labels() -> None:
    result = check_answer_evidence(
        "Claim [1] and fabricated claim [0] and [99].",
        _sample_chunks(),
    )

    assert result["passed"] is False
    assert result["cited_labels"] == ["[1]"]
    assert result["invalid_citations"] == ["[0]", "[99]"]
    assert len(result["reasons"]) == 2


def test_evidence_check_flags_missing_or_empty_chunks() -> None:
    chunks: list[dict[str, Any] | None] = [
        {"chunk_id": "c1", "text": "   "},
        None,
    ]
    result = check_answer_evidence("Claim [1] and [2].", chunks)

    assert result["passed"] is False
    assert result["cited_labels"] == []
    assert result["empty_citations"] == ["[1]", "[2]"]
    assert len(result["reasons"]) == 2


def test_generate_grounded_answer_marks_failed_evidence_as_unverified(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(
        "courselens.generation.answer.retrieve_reranked",
        lambda **kwargs: _sample_chunks(),
    )
    fake_llm = _FakeChatModel("Uncited answer without brackets.")

    result = generate_grounded_answer("What is gradient descent?", chat_model=fake_llm)

    assert result["insufficient_evidence"] is False
    assert result["verified"] is False
    assert result["evidence_check"]["passed"] is False
    assert result["evidence_check"]["reasons"]


def test_generate_grounded_answer_preserves_empty_retrieval_behavior(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(
        "courselens.generation.answer.retrieve_reranked",
        lambda **kwargs: [],
    )
    fake_llm = _FakeChatModel("Should never be called.")

    result = generate_grounded_answer("Unknown topic?", chat_model=fake_llm)

    assert fake_llm.calls == []
    assert result["insufficient_evidence"] is True
    assert result["verified"] is False
    assert result["evidence_check"]["passed"] is False
    assert "insufficient" in result["answer"].lower()
