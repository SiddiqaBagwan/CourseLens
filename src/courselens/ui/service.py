"""Backend helpers for the CourseLens Streamlit UI."""

import hashlib
import json
import logging
import os
import re
import uuid
from collections.abc import Callable
from pathlib import Path
from typing import Any, Literal, TypedDict

from courselens.cli import COURSES as BUILTIN_COURSES
from courselens.cli import load_project_env
from courselens.generation.answer import GroundedAnswer, generate_grounded_answer
from courselens.ingestion.chunker import chunk_pages_by_topic
from courselens.ingestion.indexer import index_chunks
from courselens.ingestion.pdf_extractor import extract_pdf_pages
from courselens.retrieval.bm25 import clear_bm25_cache

logger = logging.getLogger(__name__)

CourseStatus = Literal["preparing", "ready", "failed"]

DEFAULT_UPLOAD_ROOT = Path("data/courses")
DEFAULT_REGISTRY_PATH = DEFAULT_UPLOAD_ROOT / "registry.json"


class CourseRecord(TypedDict):
    """Metadata for a course available in the CourseLens UI."""

    id: str
    name: str
    filename: str
    persist_directory: str
    collection_name: str
    status: CourseStatus
    file_hash: str | None
    pdf_path: str | None
    builtin: bool
    error_message: str | None


def slugify_course_name(name: str) -> str:
    """Create a safe filesystem/collection slug from a course name."""
    cleaned = re.sub(r"[^a-z0-9]+", "_", name.strip().lower()).strip("_")
    return cleaned or "course"


def compute_pdf_hash(pdf_bytes: bytes) -> str:
    """Return a short SHA-256 digest for duplicate-upload detection."""
    return hashlib.sha256(pdf_bytes).hexdigest()[:16]


def configure_api_secrets(streamlit_secrets: Any | None = None) -> None:
    """Load API credentials server-side from local ``.env`` or Streamlit secrets.

    Never logs or returns secret values.
    """
    load_project_env()
    if os.environ.get("GEMINI_API_KEY") or os.environ.get("GOOGLE_API_KEY"):
        return
    if streamlit_secrets is None:
        return
    try:
        for key in ("GEMINI_API_KEY", "GOOGLE_API_KEY", "COURSELENS_GEMINI_MODEL"):
            if key in streamlit_secrets and not os.environ.get(key):
                os.environ[key] = str(streamlit_secrets[key])
    except Exception:
        logger.debug("Streamlit secrets not configured; using environment variables.")


def _default_builtin_records(include_missing: bool = False) -> list[CourseRecord]:
    labels = {
        "ds": ("Data Structures", "DS_Course_Notes.pdf"),
        "oop": ("Object-Oriented Programming", "OOP Main Content_Course Notes.pdf"),
    }
    records: list[CourseRecord] = []
    for key, cfg in BUILTIN_COURSES.items():
        display_name, filename = labels.get(key, (cfg["label"], f"{key}.pdf"))
        persist_dir = Path(cfg["persist_directory"])
        if not persist_dir.exists() and not include_missing:
            continue
        status: CourseStatus = "ready" if persist_dir.exists() else "failed"
        records.append(
            {
                "id": key,
                "name": display_name,
                "filename": filename,
                "persist_directory": cfg["persist_directory"],
                "collection_name": cfg["collection_name"],
                "status": status,
                "file_hash": None,
                "pdf_path": None,
                "builtin": True,
                "error_message": (
                    None
                    if status == "ready"
                    else "This course isn't available right now."
                ),
            }
        )
    return records


def get_session_storage_paths(
    session_id: str,
    base_root: str | Path = DEFAULT_UPLOAD_ROOT,
) -> tuple[Path, Path]:
    """Return isolated ``(upload_root, registry_path)`` for a single session."""
    safe_id = re.sub(r"[^a-zA-Z0-9_-]", "", session_id) or uuid.uuid4().hex[:12]
    session_root = Path(base_root) / "sessions" / safe_id
    return session_root, session_root / "registry.json"


def load_course_registry(
    registry_path: str | Path = DEFAULT_REGISTRY_PATH,
    include_missing_builtins: bool = False,
) -> list[CourseRecord]:
    """Load available built-in courses merged with session-scoped uploads."""
    records = _default_builtin_records(include_missing=include_missing_builtins)
    path = Path(registry_path)
    if not path.exists():
        return records

    try:
        raw = json.loads(path.read_text(encoding="utf-8"))
        uploaded = raw.get("courses", []) if isinstance(raw, dict) else []
        for item in uploaded:
            if isinstance(item, dict) and item.get("id") and item.get("name"):
                records.append(
                    {
                        "id": str(item["id"]),
                        "name": str(item["name"]),
                        "filename": str(item.get("filename", "course.pdf")),
                        "persist_directory": str(item["persist_directory"]),
                        "collection_name": str(item["collection_name"]),
                        "status": item.get("status", "failed"),
                        "file_hash": item.get("file_hash"),
                        "pdf_path": item.get("pdf_path"),
                        "builtin": False,
                        "error_message": item.get("error_message"),
                    }
                )
    except Exception:
        logger.exception("Failed to read course registry at %s", path)
    return records


def save_course_registry(
    records: list[CourseRecord],
    registry_path: str | Path = DEFAULT_REGISTRY_PATH,
) -> None:
    """Persist user-uploaded courses to disk (built-in courses are excluded)."""
    path = Path(registry_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    uploaded = [r for r in records if not r["builtin"]]
    path.write_text(json.dumps({"courses": uploaded}, indent=2), encoding="utf-8")


def find_existing_course_by_hash(
    records: list[CourseRecord], file_hash: str
) -> CourseRecord | None:
    """Return an already-ready course matching *file_hash* to prevent re-indexing."""
    for record in records:
        if record.get("file_hash") == file_hash and record["status"] == "ready":
            return record
    return None


def index_uploaded_course(
    course_name: str,
    filename: str,
    pdf_bytes: bytes,
    records: list[CourseRecord],
    upload_root: str | Path = DEFAULT_UPLOAD_ROOT,
    registry_path: str | Path = DEFAULT_REGISTRY_PATH,
    on_stage: Callable[[str], None] | None = None,
    on_progress: Callable[[int, int], None] | None = None,
    embedding_model: Any | None = None,
    retry_course_id: str | None = None,
) -> CourseRecord:
    """Save and index a user-uploaded PDF using the existing CourseLens pipeline.

    Returns the updated ``CourseRecord`` with status ``ready`` or ``failed``.
    Duplicate uploads (same PDF content already marked ``ready``) are reused
    without re-indexing.
    """
    clean_name = course_name.strip()
    if not clean_name:
        raise ValueError("Please enter a course name.")
    if not pdf_bytes:
        raise ValueError("The uploaded PDF file appears to be empty.")

    file_hash = compute_pdf_hash(pdf_bytes)
    if retry_course_id is None:
        existing = find_existing_course_by_hash(records, file_hash)
        if existing is not None:
            return existing

    course_id = retry_course_id or f"{slugify_course_name(clean_name)}_{file_hash[:8]}"
    course_dir = Path(upload_root) / course_id
    course_dir.mkdir(parents=True, exist_ok=True)
    pdf_path = course_dir / Path(filename).name
    chroma_dir = course_dir / "chroma"
    collection_name = f"course_{course_id}"[:63]

    pdf_path.write_bytes(pdf_bytes)

    record: CourseRecord = {
        "id": course_id,
        "name": clean_name,
        "filename": Path(filename).name,
        "persist_directory": str(chroma_dir),
        "collection_name": collection_name,
        "status": "preparing",
        "file_hash": file_hash,
        "pdf_path": str(pdf_path),
        "builtin": False,
        "error_message": None,
    }

    try:
        if on_stage is not None:
            on_stage("Reading your PDF…")
        pages = extract_pdf_pages(pdf_path)

        if on_stage is not None:
            on_stage("Organizing course sections…")
        chunks = chunk_pages_by_topic(pages)
        if not chunks:
            raise ValueError("No readable text was found in this PDF.")

        if on_stage is not None:
            on_stage("Preparing your course for questions…")
        index_chunks(
            chunks,
            persist_directory=chroma_dir,
            collection_name=collection_name,
            embedding_model=embedding_model,
            on_progress=on_progress,
        )
        clear_bm25_cache()

        record["status"] = "ready"
        record["error_message"] = None
    except PermissionError:
        logger.exception("Password-protected PDF uploaded for course '%s'", clean_name)
        record["status"] = "failed"
        record["error_message"] = (
            "This PDF is password-protected. Please upload an unlocked copy and try again."
        )
    except ValueError as exc:
        logger.exception("Invalid PDF uploaded for course '%s'", clean_name)
        msg = str(exc)
        if "no readable text" in msg.lower():
            record["error_message"] = (
                "We couldn't find readable text in this PDF. Try a text-based PDF instead of a scanned image."
            )
        else:
            record["error_message"] = (
                "We couldn't read this PDF. Please make sure it's a valid PDF file and try again."
            )
        record["status"] = "failed"
    except Exception:
        logger.exception("Unexpected error indexing course '%s'", clean_name)
        record["status"] = "failed"
        record["error_message"] = (
            "Something went wrong while preparing your course. Please try again."
        )

    # Replace existing record with same ID or append.
    updated = [r for r in records if r["id"] != record["id"]]
    updated.append(record)
    records[:] = updated
    save_course_registry(records, registry_path=registry_path)
    return record


def ask_course_question(
    course: CourseRecord,
    question: str,
    top_k: int = 5,
    candidate_k: int = 20,
) -> GroundedAnswer:
    """Answer a question grounded in the selected course's existing index."""
    if course["status"] != "ready":
        raise RuntimeError("This course is not ready for questions yet.")
    return generate_grounded_answer(
        query=question,
        top_k=top_k,
        candidate_k=candidate_k,
        persist_directory=course["persist_directory"],
        collection_name=course["collection_name"],
    )


def format_page_badge(start_page: int, end_page: int) -> str:
    """Format a user-friendly page label like ``p. 35`` or ``pp. 35–36``."""
    if start_page == end_page:
        return f"p. {start_page}"
    return f"pp. {start_page}\u2013{end_page}"
