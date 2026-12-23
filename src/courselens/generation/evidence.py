"""Lightweight citation-integrity evidence checks for generated answers."""

import re
from collections.abc import Mapping, Sequence
from typing import Any, TypedDict

_CITATION_LABEL_RE = re.compile(r"\[\d+\]")
_PAGE_CITATION_RE = re.compile(r"\[pp?\.\s*(\d+)(?:\s*[–-]\s*(\d+))?\]", re.IGNORECASE)
_SENTENCE_SPLIT_RE = re.compile(r"(?<=[.!?])\s+")
_INSUFFICIENT_CONTEXT_RE = re.compile(
    r"(?:"
    r"insufficient\s+(?:evidence|context|information)"
    r"|(?:provided|supplied|given)\s+(?:context|excerpts?|notes?|documents?)\s+"
    r"(?:is\s+insufficient|does\s+not\s+(?:contain|have|provide|mention)|"
    r"do\s+not\s+(?:contain|have|provide|mention))"
    r"|no\s+mention\s+of\b"
    r"|cannot\s+(?:be\s+)?answer(?:ed)?\b.*?\b(?:provided|supplied|given)\s+(?:context|excerpts?)"
    r"|not\s+(?:mentioned|covered|found)\s+in\s+the\s+(?:provided|supplied|given)\s+(?:context|excerpts?)"
    r")",
    re.IGNORECASE,
)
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


def _format_page_label(start_page: int, end_page: int) -> str:
    if start_page == end_page:
        return f"[p. {start_page}]"
    return f"[pp. {start_page}\u2013{end_page}]"


def _is_explicit_insufficient_response(answer: str) -> bool:
    """Return True if *answer* is purely an explicit insufficient-context abstention."""
    sentences = [s.strip() for s in _SENTENCE_SPLIT_RE.split(answer.strip()) if s.strip()]
    if not sentences or len(sentences) > 3:
        return False
    return all(_INSUFFICIENT_CONTEXT_RE.search(sentence) for sentence in sentences)


def check_answer_evidence(
    answer: str,
    chunks: Sequence[Mapping[str, Any] | None],
) -> EvidenceCheckResult:
    """Check citation integrity of *answer* against the supplied *chunks*.

    Supports both chunk-index citations (``[1]``, ``[2]``) and inline page
    citations (``[p. 35]``, ``[pp. 35–36]``). Explicit insufficient-context
    abstentions may pass without citations; answers making factual claims must
    include valid citations.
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

    raw_index_labels = _CITATION_LABEL_RE.findall(answer)
    raw_page_matches = list(_PAGE_CITATION_RE.finditer(answer))

    if not raw_index_labels and not raw_page_matches:
        if not _is_explicit_insufficient_response(answer):
            reasons.append("Non-empty answer contains no citations.")

    seen: set[str] = set()
    for label in raw_index_labels:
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

    for match in raw_page_matches:
        start_p = int(match.group(1))
        end_p = int(match.group(2)) if match.group(2) is not None else start_p
        norm_label = _format_page_label(start_p, end_p)
        if norm_label in seen:
            continue
        seen.add(norm_label)

        matching_chunks = [
            chunk
            for chunk in chunks
            if chunk is not None
            and int(chunk.get("start_page", -1)) <= end_p
            and int(chunk.get("end_page", -1)) >= start_p
        ]
        if not matching_chunks:
            invalid_citations.append(norm_label)
            reasons.append(
                f"Page citation {norm_label} was not supplied in the context."
            )
            continue

        if not any(str(c.get("text", "")).strip() for c in matching_chunks):
            empty_citations.append(norm_label)
            reasons.append(
                f"Page citation {norm_label} points to a missing or empty chunk."
            )
            continue

        cited_labels.append(norm_label)

    if not cited_labels and (raw_index_labels or raw_page_matches) and not reasons:
        reasons.append("Answer contains no valid citations.")

    return {
        "passed": len(reasons) == 0,
        "reasons": reasons,
        "cited_labels": cited_labels,
        "invalid_citations": invalid_citations,
        "empty_citations": empty_citations,
        "note": _INTEGRITY_NOTE,
    }
