"""FastAPI application for CourseLens."""

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field, field_validator

from courselens.generation.answer import generate_grounded_answer


class AskRequest(BaseModel):
    """Request body for POST /ask."""

    query: str
    source: str | None = None
    top_k: int = Field(default=5, ge=1, le=20)

    @field_validator("query")
    @classmethod
    def _validate_query(cls, value: str) -> str:
        stripped = value.strip()
        if not stripped:
            raise ValueError("query must not be empty.")
        return stripped

    @field_validator("source")
    @classmethod
    def _validate_source(cls, value: str | None) -> str | None:
        if value is None:
            return None
        stripped = value.strip()
        if not stripped:
            raise ValueError("source must not be empty when provided.")
        return stripped


class CitationResponse(BaseModel):
    """Citation metadata returned in POST /ask responses."""

    label: str
    chunk_id: str
    source: str
    section_id: str | None
    start_page: int
    end_page: int


class AskResponse(BaseModel):
    """Response body for POST /ask."""

    answer: str
    citations: list[CitationResponse]
    cited_labels: list[str]
    invalid_citations: list[str]
    insufficient_evidence: bool
    verified: bool
    evidence_reasons: list[str]


def create_app() -> FastAPI:
    """Create and configure the CourseLens FastAPI application."""
    application = FastAPI(title="CourseLens API", version="0.1.0")

    @application.get("/health")
    def health() -> dict[str, str]:
        return {"status": "ok"}

    @application.post("/ask", response_model=AskResponse)
    def ask(payload: AskRequest) -> AskResponse:
        try:
            result = generate_grounded_answer(
                query=payload.query,
                top_k=payload.top_k,
                source=payload.source,
            )
        except RuntimeError as exc:
            message = str(exc).lower()
            if "no llm provider" in message or "api_key" in message:
                raise HTTPException(
                    status_code=503,
                    detail="LLM provider is not configured.",
                ) from None
            raise HTTPException(
                status_code=503,
                detail="Generation service is unavailable.",
            ) from None
        except (FileNotFoundError, ValueError):
            raise HTTPException(
                status_code=503,
                detail="Retrieval index is unavailable.",
            ) from None
        except Exception:
            raise HTTPException(
                status_code=500,
                detail="Internal server error.",
            ) from None

        return AskResponse(
            answer=result["answer"],
            citations=[CitationResponse(**c) for c in result["citations"]],
            cited_labels=result["cited_labels"],
            invalid_citations=result["invalid_citations"],
            insufficient_evidence=result["insufficient_evidence"],
            verified=result["verified"],
            evidence_reasons=result["evidence_check"]["reasons"],
        )

    return application


app = create_app()
