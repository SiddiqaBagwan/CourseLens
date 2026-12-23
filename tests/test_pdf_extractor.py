"""Tests for PDF text extraction."""

from pathlib import Path

import pymupdf
import pytest

from courselens.ingestion.pdf_extractor import extract_pdf_pages


def _create_pdf(path: Path, page_texts: list[str | None], password: str | None = None) -> Path:
    doc = pymupdf.open()
    try:
        for text in page_texts:
            page = doc.new_page()
            if text is not None:
                page.insert_text((72, 72), text)
        if password is not None:
            doc.save(
                path,
                encryption=pymupdf.PDF_ENCRYPT_AES_256,
                user_pw=password,
                owner_pw=f"{password}_owner",
            )
        else:
            doc.save(path)
    finally:
        doc.close()
    return path


def test_extract_multipage_pdf_preserves_order(tmp_path: Path) -> None:
    pdf_path = _create_pdf(
        tmp_path / "sample.pdf",
        ["First page content", "Second page content", "Third page content"],
    )

    records = extract_pdf_pages(pdf_path)

    assert len(records) == 3
    assert [r["source"] for r in records] == ["sample.pdf", "sample.pdf", "sample.pdf"]
    assert [r["page_number"] for r in records] == [1, 2, 3]
    assert "First page content" in records[0]["text"]
    assert "Second page content" in records[1]["text"]
    assert "Third page content" in records[2]["text"]


def test_extract_pdf_includes_blank_pages_with_empty_text(tmp_path: Path) -> None:
    pdf_path = _create_pdf(
        tmp_path / "with_blank.pdf",
        ["Page one", None, "Page three"],
    )

    records = extract_pdf_pages(pdf_path)

    assert len(records) == 3
    assert [r["page_number"] for r in records] == [1, 2, 3]
    assert "Page one" in records[0]["text"]
    assert records[1]["text"] == ""
    assert "Page three" in records[2]["text"]


def test_extract_missing_pdf_raises_file_not_found(tmp_path: Path) -> None:
    missing_path = tmp_path / "does_not_exist.pdf"

    with pytest.raises(FileNotFoundError, match="PDF file not found"):
        extract_pdf_pages(missing_path)


def test_extract_invalid_pdf_raises_value_error(tmp_path: Path) -> None:
    invalid_path = tmp_path / "corrupt.pdf"
    invalid_path.write_text("not a valid pdf file", encoding="utf-8")

    with pytest.raises(ValueError, match="Invalid or unreadable PDF"):
        extract_pdf_pages(invalid_path)


def test_extract_password_protected_pdf_raises_permission_error(tmp_path: Path) -> None:
    protected_path = _create_pdf(
        tmp_path / "protected.pdf",
        ["Secret text"],
        password="secret",
    )

    with pytest.raises(PermissionError, match="password-protected"):
        extract_pdf_pages(protected_path)


def test_pdf_is_closed_even_when_extraction_fails(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    pdf_path = _create_pdf(tmp_path / "fail_midway.pdf", ["Page one"])
    real_open = pymupdf.open
    closed_flags: list[bool] = []

    class TrackedDocument:
        def __init__(self, inner: pymupdf.Document) -> None:
            self._inner = inner

        @property
        def needs_pass(self) -> bool:
            return self._inner.needs_pass

        def __len__(self) -> int:
            return len(self._inner)

        def __getitem__(self, index: int):
            raise RuntimeError("Simulated page read failure")

        def close(self) -> None:
            closed_flags.append(True)
            self._inner.close()

    monkeypatch.setattr(pymupdf, "open", lambda path: TrackedDocument(real_open(path)))

    with pytest.raises(RuntimeError, match="Simulated page read failure"):
        extract_pdf_pages(pdf_path)

    assert closed_flags == [True]
