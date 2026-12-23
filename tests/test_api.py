"""Tests for CourseLens FastAPI endpoints."""

import sys
from typing import Any

import pytest
from fastapi.testclient import TestClient

from courselens.api.app import app
from courselens.generation.answer import GroundedAnswer

api_module = sys.modules["courselens.api.app"]
client = TestClient(app)


def _sample_grounded_answer(verified: bool = True) -> GroundedAnswer:
    return {
        "answer": "Gradient descent minimizes loss [1].",
        "citations": [
            {
                "label": "[1]",
                "chunk_id": "chunk_1",
                "source": "DS_Course_Notes.pdf",
                "section_id": "2.2",
                "start_page": 35,
                "end_page": 36,
            }
        ],
        "cited_labels": ["[1]"],
        "invalid_citations": [] if verified else ["[99]"],
        "insufficient_evidence": False,
        "verified": verified,
        "evidence_check": {
            "passed": verified,
            "reasons": [] if verified else ["Citation [99] was not supplied in the context."],
            "cited_labels": ["[1]"],
            "invalid_citations": [] if verified else ["[99]"],
            "empty_citations": [],
            "note": "Citation integrity check only; does not verify semantic claim support.",
        },
    }


def test_health_endpoint_returns_ok() -> None:
    response = client.get("/health")

    assert response.status_code == 200
    assert response.json() == {"status": "ok"}


def test_ask_returns_grounded_answer_and_passes_source_and_top_k(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    captured: dict[str, Any] = {}

    def _fake_generate(**kwargs: Any) -> GroundedAnswer:
        captured.update(kwargs)
        return _sample_grounded_answer(verified=True)

    monkeypatch.setattr(api_module, "generate_grounded_answer", _fake_generate)

    response = client.post(
        "/ask",
        json={
            "query": "What is gradient descent?",
            "source": "DS_Course_Notes.pdf",
            "top_k": 3,
        },
    )

    assert response.status_code == 200
    assert captured == {
        "query": "What is gradient descent?",
        "source": "DS_Course_Notes.pdf",
        "top_k": 3,
    }
    body = response.json()
    assert body["answer"] == "Gradient descent minimizes loss [1]."
    assert body["verified"] is True
    assert body["evidence_reasons"] == []
    assert body["invalid_citations"] == []
    assert body["insufficient_evidence"] is False
    assert body["citations"] == [
        {
            "label": "[1]",
            "chunk_id": "chunk_1",
            "source": "DS_Course_Notes.pdf",
            "section_id": "2.2",
            "start_page": 35,
            "end_page": 36,
        }
    ]


def test_ask_validates_query_and_top_k() -> None:
    empty_query = client.post("/ask", json={"query": "   "})
    assert empty_query.status_code == 422

    low_top_k = client.post("/ask", json={"query": "gradient descent", "top_k": 0})
    assert low_top_k.status_code == 422

    high_top_k = client.post("/ask", json={"query": "gradient descent", "top_k": 21})
    assert high_top_k.status_code == 422


def test_ask_returns_503_when_provider_not_configured(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def _raise_missing_provider(**kwargs: Any) -> GroundedAnswer:
        raise RuntimeError(
            "No LLM provider is configured. Set OPENAI_API_KEY or GOOGLE_API_KEY."
        )

    monkeypatch.setattr(
        api_module,
        "generate_grounded_answer",
        _raise_missing_provider,
    )

    response = client.post("/ask", json={"query": "What is gradient descent?"})

    assert response.status_code == 503
    assert response.json() == {"detail": "LLM provider is not configured."}


def test_ask_preserves_failed_evidence_check_as_unverified(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(
        api_module,
        "generate_grounded_answer",
        lambda **kwargs: _sample_grounded_answer(verified=False),
    )

    response = client.post("/ask", json={"query": "What is gradient descent?"})

    assert response.status_code == 200
    body = response.json()
    assert body["verified"] is False
    assert body["invalid_citations"] == ["[99]"]
    assert body["evidence_reasons"] == ["Citation [99] was not supplied in the context."]


def test_ask_preserves_insufficient_evidence_response(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    insufficient: GroundedAnswer = {
        "answer": "Insufficient evidence: no relevant context was found.",
        "citations": [],
        "cited_labels": [],
        "invalid_citations": [],
        "insufficient_evidence": True,
        "verified": False,
        "evidence_check": {
            "passed": False,
            "reasons": ["No context chunks were retrieved."],
            "cited_labels": [],
            "invalid_citations": [],
            "empty_citations": [],
            "note": "Citation integrity check only; does not verify semantic claim support.",
        },
    }
    monkeypatch.setattr(
        api_module,
        "generate_grounded_answer",
        lambda **kwargs: insufficient,
    )

    response = client.post("/ask", json={"query": "Unknown topic?"})

    assert response.status_code == 200
    body = response.json()
    assert body["insufficient_evidence"] is True
    assert body["verified"] is False
    assert body["citations"] == []
    assert body["evidence_reasons"] == ["No context chunks were retrieved."]
