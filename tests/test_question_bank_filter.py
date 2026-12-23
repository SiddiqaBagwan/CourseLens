"""Regression tests for conditional question-bank filtering."""

import pytest

from courselens.retrieval.filtering import (
    detect_query_intent,
    is_pure_question_bank_chunk,
    should_exclude_question_bank,
)
from courselens.retrieval.rerank import retrieve_reranked
from courselens.retrieval.rrf import HybridResult

_PURE_QBANK_HEADER = (
    "Sr. No. Question BTL Marks\n"
    "1 Analyze bubble sort algorithm with space complexity. BTL4 4\n"
    "2 Differentiate between internal and external sorting. BTL2 2\n"
    "3 List comparison based sorting algorithms. BTL1 2"
)

_PURE_QBANK_CONTINUATION = (
    "BTL3 6 4 Evaluate an algorithm to traverse a circular linked list. "
    "BTL2 4 5 Analyze insert operations on singly linked lists. "
    "BTL4 6 6 Evaluate insertion at the end of a doubly circular list. BTL4 6"
)

_OOP_QBANK_HEADER = (
    "Sr. No. Question BTL Marks\n"
    "1 List down types of Polymorphism 1 2\n"
    "2 Explain types of overloading approaches 2 3\n"
    "3 List and explain Rules for Operator Overloading with example 2 4\n"
    "4 Explain binary operator overloading with example 2 3"
)

_OOP_QBANK_CONTINUATION = (
    "S.Y. B. Tech Computer Page No. 158 MMCOE Pune "
    "2 Explain Function Templates with Multiple Parameters 2 4 "
    "3 Explain class template using multiple parameter with example 2 5 "
    "4 Can we specify default value for template argument? 1 2 "
    "5 Write a program for class template 3 6"
)

_ORDINARY_NUMERIC_TEXT = (
    "Array Elements and Indexing:\n"
    "An array stores values at indices 1 2 3 4 5 6.\n"
    "Step 1 Initialize index to 0 and sum to 10.\n"
    "Step 2 Loop from 1 to 20 and add 2 to 4 elements.\n"
    "Step 3 Print values 1 2 3 and exit with code 0."
)

_MIXED_SECTION_CHUNK = (
    "1.10.1 Simple and Fast Transpose of Sparse matrix:\n"
    "A sparse matrix transpose swaps rows and columns.\n"
    + ("Explanation line about fast transpose algorithm.\n" * 10)
    + "Sr. No. Question BTL Marks\n"
    "1 Explain sparse matrix. BTL2 4\n"
    "2 Write fast transpose. BTL3 6\n"
    "3 Compare simple and fast transpose. BTL4 4"
)

_NORMAL_CHUNK = (
    "2.5.1 Bubble Sort Algorithm:\n"
    "Bubble Sort is a simple comparison-based sorting algorithm."
)


class _FixedScoreReranker:
    def __init__(self, scores: dict[str, float]) -> None:
        self._scores = scores

    def predict(self, pairs: list[tuple[str, str]]) -> list[float]:
        return [
            next((v for k, v in self._scores.items() if k in text), 0.0)
            for _, text in pairs
        ]


def _make_candidates() -> list[HybridResult]:
    return [
        {
            "chunk_id": "qbank_1",
            "text": _PURE_QBANK_HEADER,
            "source": "notes.pdf",
            "section_id": "2.6.6",
            "start_page": 52,
            "end_page": 52,
            "rrf_score": 0.03,
            "dense_rank": 1,
            "bm25_rank": 1,
        },
        {
            "chunk_id": "mixed_1",
            "text": _MIXED_SECTION_CHUNK,
            "source": "notes.pdf",
            "section_id": "1.10.1",
            "start_page": 30,
            "end_page": 32,
            "rrf_score": 0.025,
            "dense_rank": 2,
            "bm25_rank": 2,
        },
        {
            "chunk_id": "normal_1",
            "text": _NORMAL_CHUNK,
            "source": "notes.pdf",
            "section_id": "2.5.1",
            "start_page": 41,
            "end_page": 42,
            "rrf_score": 0.02,
            "dense_rank": 3,
            "bm25_rank": 3,
        },
    ]


def test_detect_query_intent_and_should_exclude() -> None:
    assert detect_query_intent("What is bubble sort and its time complexity?") == "explanation"
    assert should_exclude_question_bank("Compare inorder, preorder, and postorder traversals") is True

    assert detect_query_intent("Give me practice exam questions on sorting") == "practice"
    assert detect_query_intent("What practice questions exist on arrays?") == "practice"
    assert should_exclude_question_bank("Practice questions on BST") is False

    # Ambiguous / bare keyword queries must keep question-bank chunks.
    assert detect_query_intent("bubble sort") == "ambiguous"
    assert detect_query_intent("AVL tree") == "ambiguous"
    assert should_exclude_question_bank("bubble sort") is False


def test_is_pure_question_bank_chunk_distinguishes_pure_mixed_and_metadata() -> None:
    assert is_pure_question_bank_chunk(_PURE_QBANK_HEADER) is True
    assert is_pure_question_bank_chunk(_PURE_QBANK_CONTINUATION) is True
    assert is_pure_question_bank_chunk(_OOP_QBANK_HEADER) is True
    assert is_pure_question_bank_chunk(_OOP_QBANK_CONTINUATION) is True
    assert is_pure_question_bank_chunk(_MIXED_SECTION_CHUNK) is False
    assert is_pure_question_bank_chunk(_NORMAL_CHUNK) is False
    assert is_pure_question_bank_chunk(_ORDINARY_NUMERIC_TEXT) is False

    # Reuses metadata['chunk_type'] when present.
    assert is_pure_question_bank_chunk("plain text", {"chunk_type": "question_bank"}) is True
    assert is_pure_question_bank_chunk(_PURE_QBANK_HEADER, {"chunk_type": "content"}) is False


def test_retrieve_reranked_filters_qbank_only_for_explanation_intent(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(
        "courselens.retrieval.rerank.retrieve_hybrid",
        lambda **kwargs: _make_candidates(),
    )
    reranker = _FixedScoreReranker(
        {
            "1 Analyze bubble sort": 10.0,
            "1.10.1 Simple and Fast": 5.0,
            "2.5.1 Bubble Sort": 8.0,
        }
    )

    # Explanation intent: pure question-bank dropped, mixed chunk preserved.
    explanation_results = retrieve_reranked(
        "How does bubble sort work?",
        top_k=2,
        candidate_k=3,
        reranker_model=reranker,
    )
    assert [r["chunk_id"] for r in explanation_results] == ["normal_1", "mixed_1"]

    # Practice intent: question-bank chunk kept and ranked #1.
    practice_results = retrieve_reranked(
        "Give me practice exam questions on bubble sort",
        top_k=2,
        candidate_k=3,
        reranker_model=reranker,
    )
    assert [r["chunk_id"] for r in practice_results] == ["qbank_1", "normal_1"]

    # Ambiguous intent: question-bank chunk kept (fail-safe).
    ambiguous_results = retrieve_reranked(
        "bubble sort",
        top_k=2,
        candidate_k=3,
        reranker_model=reranker,
    )
    assert [r["chunk_id"] for r in ambiguous_results] == ["qbank_1", "normal_1"]
