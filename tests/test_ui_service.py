"""Unit tests for CourseLens Streamlit UI backend service helpers."""

from pathlib import Path

import pymupdf
import pytest

from courselens.ui.service import (
    CourseRecord,
    compute_pdf_hash,
    format_page_badge,
    index_uploaded_course,
    load_course_registry,
    slugify_course_name,
)


class _FakeEmbeddingModel:
    def encode(
        self, texts: list[str], batch_size: int = 32, show_progress_bar: bool = False
    ) -> list[list[float]]:
        return [[0.1] * 384 for _ in texts]


def _make_pdf_bytes(text: str) -> bytes:
    doc = pymupdf.open()
    try:
        page = doc.new_page()
        page.insert_text((72, 72), text)
        return doc.tobytes()
    finally:
        doc.close()


def test_slugify_and_page_badge() -> None:
    assert slugify_course_name("Operating Systems 101!") == "operating_systems_101"
    assert format_page_badge(35, 35) == "p. 35"
    assert format_page_badge(35, 36) == "pp. 35\u201336"


def test_index_uploaded_course_reports_progress_and_prevents_duplicates(
    tmp_path: Path,
) -> None:
    upload_root = tmp_path / "courses"
    registry_path = upload_root / "registry.json"
    pdf_bytes = _make_pdf_bytes("1.1 Processes\nA process is a running program.")
    records: list[CourseRecord] = []
    stages: list[str] = []
    progress_calls: list[tuple[int, int]] = []

    record = index_uploaded_course(
        course_name="Operating Systems",
        filename="os_notes.pdf",
        pdf_bytes=pdf_bytes,
        records=records,
        upload_root=upload_root,
        registry_path=registry_path,
        on_stage=stages.append,
        on_progress=lambda d, t: progress_calls.append((d, t)),
        embedding_model=_FakeEmbeddingModel(),
    )

    assert record["status"] == "ready"
    assert record["file_hash"] == compute_pdf_hash(pdf_bytes)
    assert len(stages) == 3
    assert progress_calls and progress_calls[-1][0] == progress_calls[-1][1]

    # Re-uploading identical PDF reuses the ready course without re-indexing.
    stages.clear()
    progress_calls.clear()
    reused = index_uploaded_course(
        course_name="OS Duplicate",
        filename="os_notes_copy.pdf",
        pdf_bytes=pdf_bytes,
        records=records,
        upload_root=upload_root,
        registry_path=registry_path,
        on_stage=stages.append,
        on_progress=lambda d, t: progress_calls.append((d, t)),
        embedding_model=_FakeEmbeddingModel(),
    )
    assert reused["id"] == record["id"]
    assert stages == []
    assert progress_calls == []

    # Persisted registry reloads the uploaded course alongside built-ins.
    loaded = load_course_registry(registry_path=registry_path)
    assert any(r["id"] == record["id"] and r["status"] == "ready" for r in loaded)


def test_index_uploaded_course_handles_invalid_pdf_gracefully(tmp_path: Path) -> None:
    upload_root = tmp_path / "courses"
    registry_path = upload_root / "registry.json"
    records: list[CourseRecord] = []

    record = index_uploaded_course(
        course_name="Broken Course",
        filename="broken.pdf",
        pdf_bytes=b"not a pdf",
        records=records,
        upload_root=upload_root,
        registry_path=registry_path,
        embedding_model=_FakeEmbeddingModel(),
    )

    assert record["status"] == "failed"
    assert record["error_message"] is not None
    assert "traceback" not in record["error_message"].lower()
    assert "pdf" in record["error_message"].lower()
