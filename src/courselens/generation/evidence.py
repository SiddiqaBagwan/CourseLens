"""Lightweight citation-integrity evidence checks for generated answers."""

import re
from collections.abc import Mapping, Sequence
from typing import Any, TypedDict

_CITATION_LABEL_RE = re.compile(r"\[\d+\]")
_INTEGRITY_NOTE = (
    "Citation integrity check only; does not verify semantic claim support."
)


class EvidenceCheckResult(TypedDict):
    """Structured result of checking an answer's citation integrity."""

    passed: bool
    reasons: list[str]
    cited_labels: list[str]
    invalid_citations: list[str]
    empty_citations: list[str]
    note: str


def check_answer_evidence(
    answer: str,
    chunks: Sequence[Mapping[str, Any] | None],
) -> EvidenceCheckResult:
    """Check citation integrity of *answer* against the supplied *chunks*.

    A passing result verifies citation integrity only (every citation maps to a
    non-empty supplied chunk and non-empty answers include at least one valid
    citation), not that every claim in the answer is semantically supported.

    Args:
        answer: Generated answer text to check.
        chunks: Ordered sequence of context chunks supplied to the model,
            corresponding to 1-based labels ``[1]``, ``[2]``, ...

    Returns:
        ``EvidenceCheckResult`` with ``passed`` status and failure ``reasons``.
    """
    reasons: list[str] = []
    cited_labels: list[str] = []
    invalid_citations: list[str] = []
    empty_citations: list[str] = []

    if not answer or not answer.strip():
        reasons.append("Answer is empty.")
        return {
            "passed": False,
            "reasons": reasons,
            "cited_labels": cited_labels,
            "invalid_citations": invalid_citations,
            "empty_citations": empty_citations,
            "note": _INTEGRITY_NOTE,
        }

    seen: set[str] = set()
    raw_labels = _CITATION_LABEL_RE.findall(answer)
    if not raw_labels:
        reasons.append("Non-empty answer contains no citations.")

    for label in raw_labels:
        if label in seen:
            continue
        seen.add(label)

        index = int(label[1:-1])
        if index < 1 or index > len(chunks):
            invalid_citations.append(label)
            reasons.append(f"Citation {label} was not supplied in the context.")
            continue

        chunk = chunks[index - 1]
        if chunk is None or not str(chunk.get("text", "")).strip():
            empty_citations.append(label)
            reasons.append(f"Citation {label} points to a missing or empty chunk.")
            continue

        cited_labels.append(label)

    if not cited_labels and raw_labels and not reasons:
        reasons.append("Answer contains no valid citations.")

    return {
        "passed": len(reasons) == 0,
        "reasons": reasons,
        "cited_labels": cited_labels,
        "invalid_citations": invalid_citations,
        "empty_citations": empty_citations,
        "note": _INTEGRITY_NOTE,
    }
