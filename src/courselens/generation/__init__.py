"""Response generation module for CourseLens."""

from courselens.generation.answer import (
    Citation,
    GroundedAnswer,
    generate_grounded_answer,
)
from courselens.generation.evidence import EvidenceCheckResult, check_answer_evidence

__all__ = [
    "Citation",
    "EvidenceCheckResult",
    "GroundedAnswer",
    "check_answer_evidence",
    "generate_grounded_answer",
]
