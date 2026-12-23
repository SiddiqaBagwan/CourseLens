"""Conditional intent-aware filtering for pure question-bank chunks."""

import re
from collections.abc import Mapping
from typing import Any, Literal

QueryIntent = Literal["explanation", "practice", "ambiguous"]

_BTL_MARKER_RE = re.compile(r"\bBTL\s*[1-6]\b", re.IGNORECASE)
_QBANK_START_HEADER_RE = re.compile(
    r"^\s*(?:sr\.?\s*no\.?\s+)?questions?\s+btl\s+marks\b",
    re.IGNORECASE,
)
_SECTION_HEADING_START_RE = re.compile(r"^\s*\d+(?:\.\d+)+\.?\s+[A-Za-z]")

# Matches numeric-column question-bank row transitions:
# "<BTL 1-6> <Marks 1-20> <Q# 1-50> <CapitalizedWord>"
_NUMERIC_QBANK_TRANSITION_RE = re.compile(
    r"(?:^|\s)[1-6]\s+(?:[1-9]|1[0-9]|20)\s+(?:[1-9]|[1-4]\d|50)\s+[A-Z][a-z]{2,}"
)
# Matches a question-bank row starting with "<Q# 1-50> <CapitalizedWord> ... <BTL 1-6> <Marks 1-20>"
_NUMERIC_QBANK_ROW_RE = re.compile(
    r"\b(?:[1-9]|[1-4]\d|50)\s+[A-Z][a-z]{2,}[^\n]{5,180}?\s+[1-6]\s+(?:[1-9]|1[0-9]|20)(?=\s|$)"
)

_PRACTICE_INTENT_RE = re.compile(
    r"\b("
    r"(?:practice|exam|quiz|test|exercise|assignment|review|sample|mock|university|btl)\s+"
    r"(?:exam\s+)?(?:questions?|problems?|prompts?|exercises?)|"
    r"question\s*bank|"
    r"(?:give|list|show|provide|find)\s+(?:me\s+)?(?:some\s+)?(?:practice\s+|exam\s+|sample\s+)?"
    r"(?:questions?|problems?|exercises?)"
    r")\b",
    re.IGNORECASE,
)

_EXPLANATION_INTENT_RE = re.compile(
    r"\b("
    r"what\s+(?:is|are)|"
    r"how\s+(?:does|do|to)|"
    r"why\b|"
    r"explain|describe|define|compare|difference\s+between|"
    r"algorithm\s+(?:for|to)|"
    r"time\s+(?:and\s+space\s+)?complexity|space\s+complexity|"
    r"properties\s+of|types\s+of|applications\s+of|"
    r"versus|vs\.?"
    r")\b",
    re.IGNORECASE,
)


def detect_query_intent(query: str) -> QueryIntent:
    """Classify a query as ``practice``, ``explanation``, or ``ambiguous``.

    Practice intent is checked first so requests like "What practice questions
    exist on arrays?" keep question-bank chunks searchable. Bare keyword or
    unclear queries return ``ambiguous`` (fail-safe: keep all chunks).
    """
    stripped = (query or "").strip()
    if not stripped:
        return "ambiguous"
    if _PRACTICE_INTENT_RE.search(stripped):
        return "practice"
    if _EXPLANATION_INTENT_RE.search(stripped):
        return "explanation"
    return "ambiguous"


def should_exclude_question_bank(query: str) -> bool:
    """Return True only when *query* is clearly an explanation query."""
    return detect_query_intent(query) == "explanation"


def is_pure_question_bank_chunk(
    text: str,
    metadata: Mapping[str, Any] | None = None,
) -> bool:
    """Return True if a chunk is a confirmed pure question-bank table.

    Reuses ``metadata['chunk_type']`` when present. Otherwise relies on
    structural cues for both explicit ``BTL1``-``BTL6`` tables and numeric
    ``Sr. No. | Question | BTL | Marks`` tables, without hardcoding chunk IDs
    or course names. Mixed chunks that begin with explanatory section headings
    or substantial prose are kept searchable.
    """
    if metadata is not None and "chunk_type" in metadata:
        return str(metadata["chunk_type"]).lower() == "question_bank"

    stripped = (text or "").strip()
    if not stripped:
        return False

    # Mixed chunks that start with a numbered section heading are never filtered.
    if _SECTION_HEADING_START_RE.match(stripped):
        return False

    starts_with_header = bool(_QBANK_START_HEADER_RE.match(stripped))

    # Format 1: Explicit BTL1-BTL6 markers (e.g., "BTL2 4").
    btl_matches = list(_BTL_MARKER_RE.finditer(stripped))
    if len(btl_matches) >= 3 and (starts_with_header or btl_matches[0].start() <= 250):
        return True

    # Format 2: Numeric BTL & Marks columns (e.g., "Sr. No. Question BTL Marks" + rows).
    transitions = list(_NUMERIC_QBANK_TRANSITION_RE.finditer(stripped))
    if starts_with_header and (
        len(transitions) >= 2 or len(_NUMERIC_QBANK_ROW_RE.findall(stripped)) >= 3
    ):
        return True

    if len(transitions) >= 3 and transitions[0].start() <= 250:
        return True

    return False
