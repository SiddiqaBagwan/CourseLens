"""PDF text extraction utilities using PyMuPDF."""

from pathlib import Path
from typing import TypedDict

import pymupdf


class ExtractedPage(TypedDict):
    """Extracted text record for a single PDF page."""

    source: str
    page_number: int
    text: str


def extract_pdf_pages(
    pdf_path: str | Path,
    start_page: int | None = None,
    end_page: int | None = None,
) -> list[ExtractedPage]:
    """Extract text from a local PDF file, one page at a time.

    Args:
        pdf_path: Path to the local PDF file.
        start_page: Optional 1-based inclusive start page number.
        end_page: Optional 1-based inclusive end page number.

    Returns:
        A list of page records with ``source``, ``page_number`` (1-based),
        and ``text`` in page order, including blank pages with empty text.

    Raises:
        FileNotFoundError: If ``pdf_path`` does not exist.
        ValueError: If ``pdf_path`` is not a file, is an invalid/corrupted PDF,
            or the requested page range is invalid.
        PermissionError: If the PDF is password-protected.
    """
    path = Path(pdf_path)
    if not path.exists():
        raise FileNotFoundError(f"PDF file not found: {path}")
    if not path.is_file():
        raise ValueError(f"Path is not a file: {path}")

    doc: pymupdf.Document | None = None
    try:
        try:
            doc = pymupdf.open(path)
        except Exception as exc:
            raise ValueError(f"Invalid or unreadable PDF file: {path}") from exc

        if doc.needs_pass:
            raise PermissionError(
                f"PDF is password-protected and cannot be extracted without a password: {path}"
            )

        total_pages = len(doc)
        first_page = 1 if start_page is None else start_page
        last_page = total_pages if end_page is None else end_page

        if first_page < 1 or last_page < first_page or last_page > total_pages:
            raise ValueError(
                f"Invalid page range {first_page}-{last_page} for PDF with {total_pages} pages."
            )

        source = path.name
        pages: list[ExtractedPage] = []
        for page_number in range(first_page, last_page + 1):
            page = doc[page_number - 1]
            text = page.get_text("text") or ""
            pages.append(
                {
                    "source": source,
                    "page_number": page_number,
                    "text": text,
                }
            )
        return pages
    finally:
        if doc is not None:
            doc.close()
