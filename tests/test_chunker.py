"""Tests for topic-based chunking."""

from pathlib import Path

import pymupdf
import pytest

from courselens.ingestion.chunker import chunk_pages_by_topic
from courselens.ingestion.pdf_extractor import ExtractedPage, extract_pdf_pages


def _page(page_number: int, text: str, source: str = "notes.pdf") -> ExtractedPage:
    return {"source": source, "page_number": page_number, "text": text}


def test_splits_by_section_headings_and_ignores_inline_numbers() -> None:
    pages = [
        _page(
            1,
            "2.1 Linear Models\n"
            "See section 3.1 for comparison. Value 4.1 is used as a threshold.\n"
            "3.1 Decision Trees\n"
            "Trees split data recursively.",
        )
    ]

    chunks = chunk_pages_by_topic(pages, max_chunk_size=1000)

    assert len(chunks) == 2
    assert chunks[0]["section_id"] == "2.1"
    assert chunks[0]["start_page"] == 1
    assert chunks[0]["end_page"] == 1
    assert "3.1 for comparison" in chunks[0]["text"]
    assert "4.1 is used" in chunks[0]["text"]

    assert chunks[1]["section_id"] == "3.1"
    assert chunks[1]["start_page"] == 1
    assert chunks[1]["end_page"] == 1
    assert "Trees split data recursively." in chunks[1]["text"]


def test_keeps_section_together_across_page_boundaries() -> None:
    pages = [
        _page(1, "2.1 Gradient Descent\nFirst part of section on page one."),
        _page(2, "Continuation of section on page two.\n2.2 Next Topic\nStarts on page two."),
    ]

    chunks = chunk_pages_by_topic(pages, max_chunk_size=1000)

    assert len(chunks) == 2
    assert chunks[0]["section_id"] == "2.1"
    assert chunks[0]["start_page"] == 1
    assert chunks[0]["end_page"] == 2
    assert "First part of section on page one." in chunks[0]["text"]
    assert "Continuation of section on page two." in chunks[0]["text"]

    assert chunks[1]["section_id"] == "2.2"
    assert chunks[1]["start_page"] == 2
    assert chunks[1]["end_page"] == 2


def test_splits_oversized_section_at_paragraph_and_sentence_boundaries() -> None:
    pages = [
        _page(
            1,
            "4.1 Deep Learning\n"
            "First sentence is short. Second sentence is also concise.\n\n"
            "Third sentence starts a new paragraph. Fourth sentence finishes it.",
        )
    ]

    chunks = chunk_pages_by_topic(pages, max_chunk_size=75)

    assert len(chunks) >= 2
    assert all(len(c["text"]) <= 75 for c in chunks)
    assert all(c["section_id"] == "4.1" for c in chunks)
    assert all(c["source"] == "notes.pdf" for c in chunks)
    combined = " ".join(c["text"] for c in chunks)
    assert "First sentence is short." in combined
    assert "Fourth sentence finishes it." in combined


def test_skips_blank_pages_and_avoids_empty_chunks() -> None:
    pages = [
        _page(1, "   \n\n  "),
        _page(2, "2.1 Intro\nSome content."),
        _page(3, ""),
        _page(4, "More content in 2.1."),
    ]

    chunks = chunk_pages_by_topic(pages, max_chunk_size=1000)

    assert len(chunks) == 1
    assert chunks[0]["section_id"] == "2.1"
    assert chunks[0]["start_page"] == 2
    assert chunks[0]["end_page"] == 4
    assert all(c["text"].strip() for c in chunks)


def test_no_headings_fallback_splits_by_size() -> None:
    pages = [
        _page(1, "Alpha sentence one. Beta sentence two. Gamma sentence three."),
        _page(2, "Delta sentence four. Epsilon sentence five."),
    ]

    chunks = chunk_pages_by_topic(pages, max_chunk_size=60)

    assert len(chunks) >= 2
    assert all(c["section_id"] is None for c in chunks)
    assert all(len(c["text"]) <= 60 for c in chunks)
    assert chunks[0]["start_page"] == 1
    assert chunks[-1]["end_page"] == 2


def test_invalid_max_chunk_size_raises_value_error() -> None:
    with pytest.raises(ValueError, match="positive"):
        chunk_pages_by_topic([_page(1, "Text")], max_chunk_size=0)


def test_split_oversized_multipage_section_assigns_accurate_page_ranges() -> None:
    pages = [
        _page(
            1,
            "2.1 Optimization\n"
            "First sentence on page one. Second sentence on page one.",
        ),
        _page(
            2,
            "Third sentence on page two. Fourth sentence on page two.",
        ),
        _page(
            3,
            "Fifth sentence on page three. Sixth sentence on page three.",
        ),
    ]

    chunks = chunk_pages_by_topic(pages, max_chunk_size=80)

    assert len(chunks) >= 3
    assert all(c["section_id"] == "2.1" for c in chunks)
    assert chunks[0]["start_page"] == 1
    assert chunks[0]["end_page"] == 1
    assert chunks[-1]["start_page"] == 3
    assert chunks[-1]["end_page"] == 3
    assert any(c["start_page"] == 2 or c["end_page"] == 2 for c in chunks)
    assert not all(c["start_page"] == 1 and c["end_page"] == 3 for c in chunks)


def test_default_full_pdf_pipeline_reaches_final_page_and_preserves_order(
    tmp_path: Path,
) -> None:
    pdf_path = tmp_path / "full_pipeline.pdf"
    doc = pymupdf.open()
    try:
        page_contents = [
            "1.1 Introduction\nOpening page content.",
            "Continuation on page two.",
            "1.2 Methods\nMiddle page content.",
            "1.3 Conclusion\nFinal page content.",
        ]
        for text in page_contents:
            page = doc.new_page()
            page.insert_text((72, 72), text)
        doc.save(pdf_path)
    finally:
        doc.close()

    pages = extract_pdf_pages(pdf_path)
    chunks = chunk_pages_by_topic(pages, max_chunk_size=1500)

    assert [p["page_number"] for p in pages] == [1, 2, 3, 4]
    assert [c["section_id"] for c in chunks] == ["1.1", "1.2", "1.3"]
    assert [(c["start_page"], c["end_page"]) for c in chunks] == [(1, 2), (3, 3), (4, 4)]
    assert chunks[-1]["end_page"] == len(pages)
    assert "Final page content." in chunks[-1]["text"]

