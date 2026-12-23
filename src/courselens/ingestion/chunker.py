"""Topic-based chunking for extracted PDF pages."""

import re
from collections.abc import Sequence
from typing import NamedTuple, TypedDict

from courselens.ingestion.pdf_extractor import ExtractedPage

# Matches section headings like "2.1 Overview" or "3.1.2. Gradient Descent" at line start.
_HEADING_RE = re.compile(
    r"^[ \t]*(?P<section_id>\d+(?:\.\d+)+)\.?[ \t]+(?P<title>[A-Z][^\n]{0,120})[ \t]*$"
)
_PARAGRAPH_SEP_RE = re.compile(r"\n\s*\n")
_SENTENCE_SEP_RE = re.compile(r"(?<=[.!?])\s+")


class Chunk(TypedDict):
    """A text chunk with source and page range metadata."""

    text: str
    source: str
    section_id: str | None
    start_page: int
    end_page: int


class _TextUnit(NamedTuple):
    text: str
    start: int
    end: int


def _is_heading_line(line: str) -> str | None:
    """Return the section ID if *line* looks like a section heading, else None."""
    match = _HEADING_RE.match(line)
    if not match:
        return None
    title = match.group("title").strip()
    # Avoid treating full prose sentences that happen to start with a number as headings.
    if title.endswith(".") and len(title) > 60:
        return None
    return match.group("section_id")


def _split_by_pattern(
    text: str, base_offset: int, sep_re: re.Pattern[str]
) -> list[_TextUnit]:
    """Split *text* by *sep_re*, returning trimmed non-empty units with offsets."""
    units: list[_TextUnit] = []
    pos = 0
    for match in sep_re.finditer(text):
        _append_trimmed_unit(units, text, pos, match.start(), base_offset)
        pos = match.end()
    _append_trimmed_unit(units, text, pos, len(text), base_offset)
    return units


def _append_trimmed_unit(
    units: list[_TextUnit], text: str, start: int, end: int, base_offset: int
) -> None:
    segment = text[start:end]
    stripped = segment.strip()
    if not stripped:
        return
    leading = len(segment) - len(segment.lstrip())
    trailing = len(segment) - len(segment.rstrip())
    units.append(
        _TextUnit(
            text=stripped,
            start=base_offset + start + leading,
            end=base_offset + end - trailing,
        )
    )


def _split_long_sentence(
    sentence: str, base_offset: int, max_chunk_size: int
) -> list[_TextUnit]:
    """Split a single sentence exceeding *max_chunk_size* at word boundaries."""
    word_matches = list(re.finditer(r"\S+", sentence))
    if not word_matches:
        return []

    parts: list[_TextUnit] = []
    current_words: list[str] = []
    current_start: int | None = None
    current_end: int = 0
    current_len = 0

    for match in word_matches:
        word = match.group(0)
        w_start = base_offset + match.start()
        w_end = base_offset + match.end()

        if len(word) > max_chunk_size:
            if current_words and current_start is not None:
                parts.append(_TextUnit(" ".join(current_words), current_start, current_end))
                current_words = []
                current_start = None
                current_len = 0
            for i in range(0, len(word), max_chunk_size):
                piece = word[i : i + max_chunk_size]
                parts.append(_TextUnit(piece, w_start + i, w_start + i + len(piece)))
        elif not current_words:
            current_words = [word]
            current_start = w_start
            current_end = w_end
            current_len = len(word)
        elif current_len + 1 + len(word) <= max_chunk_size:
            current_words.append(word)
            current_end = w_end
            current_len += 1 + len(word)
        else:
            if current_start is not None:
                parts.append(_TextUnit(" ".join(current_words), current_start, current_end))
            current_words = [word]
            current_start = w_start
            current_end = w_end
            current_len = len(word)

    if current_words and current_start is not None:
        parts.append(_TextUnit(" ".join(current_words), current_start, current_end))
    return parts


def _split_oversized_block(text: str, max_chunk_size: int) -> list[_TextUnit]:
    """Split *text* into non-empty units <= *max_chunk_size* with source offsets."""
    if not text.strip():
        return []
    if len(text) <= max_chunk_size:
        return [_TextUnit(text, 0, len(text))]

    units: list[_TextUnit] = []
    for para in _split_by_pattern(text, 0, _PARAGRAPH_SEP_RE):
        if len(para.text) <= max_chunk_size:
            units.append(para)
        else:
            for sent in _split_by_pattern(para.text, para.start, _SENTENCE_SEP_RE):
                if len(sent.text) <= max_chunk_size:
                    units.append(sent)
                else:
                    units.extend(_split_long_sentence(sent.text, sent.start, max_chunk_size))

    grouped: list[_TextUnit] = []
    current_texts: list[str] = []
    current_start: int | None = None
    current_end = 0
    current_len = 0

    for unit in units:
        if not current_texts:
            current_texts = [unit.text]
            current_start = unit.start
            current_end = unit.end
            current_len = len(unit.text)
        elif current_len + 2 + len(unit.text) <= max_chunk_size:
            current_texts.append(unit.text)
            current_end = unit.end
            current_len += 2 + len(unit.text)
        else:
            if current_start is not None:
                grouped.append(_TextUnit("\n\n".join(current_texts), current_start, current_end))
            current_texts = [unit.text]
            current_start = unit.start
            current_end = unit.end
            current_len = len(unit.text)

    if current_texts and current_start is not None:
        grouped.append(_TextUnit("\n\n".join(current_texts), current_start, current_end))
    return grouped


def _build_section_chunks(
    source: str,
    section_id: str | None,
    page_segments: list[tuple[int, str]],
    max_chunk_size: int,
) -> list[Chunk]:
    """Join *page_segments* for one section and split if oversized."""
    non_empty_segments = [(pg, txt.strip()) for pg, txt in page_segments if txt.strip()]
    if not non_empty_segments:
        return []

    spans: list[tuple[int, int, int]] = []
    joined_parts: list[str] = []
    cursor = 0
    for idx, (page_num, txt) in enumerate(non_empty_segments):
        if idx > 0:
            joined_parts.append("\n\n")
            cursor += 2
        start_pos = cursor
        joined_parts.append(txt)
        cursor += len(txt)
        spans.append((start_pos, cursor, page_num))

    full_text = "".join(joined_parts)
    pieces = _split_oversized_block(full_text, max_chunk_size)

    chunks: list[Chunk] = []
    for piece in pieces:
        overlapping_pages = [
            pg for s_start, s_end, pg in spans if s_end > piece.start and s_start < piece.end
        ]
        start_page = overlapping_pages[0] if overlapping_pages else non_empty_segments[0][0]
        end_page = overlapping_pages[-1] if overlapping_pages else non_empty_segments[-1][0]

        chunks.append(
            {
                "text": piece.text,
                "source": source,
                "section_id": section_id,
                "start_page": start_page,
                "end_page": end_page,
            }
        )
    return chunks


def chunk_pages_by_topic(
    pages: Sequence[ExtractedPage],
    max_chunk_size: int = 1500,
) -> list[Chunk]:
    """Chunk extracted PDF pages by section headings, with size-based fallback.

    Args:
        pages: Ordered sequence of extracted page records from ``extract_pdf_pages``.
        max_chunk_size: Maximum character length for a single chunk.

    Returns:
        Ordered list of non-empty ``Chunk`` records.

    Raises:
        ValueError: If ``max_chunk_size`` is not positive.
    """
    if max_chunk_size <= 0:
        raise ValueError("max_chunk_size must be a positive integer.")

    if not pages:
        return []

    sections: list[tuple[str, str | None, list[tuple[int, str]]]] = []
    current_source = pages[0]["source"]
    current_section_id: str | None = None
    current_segments: list[tuple[int, str]] = []

    for page in pages:
        text = page["text"]
        if not text or not text.strip():
            continue

        page_num = page["page_number"]
        source = page["source"]
        buffer_lines: list[str] = []

        for line in text.splitlines():
            heading_id = _is_heading_line(line)
            if heading_id is not None:
                pre_text = "\n".join(buffer_lines).strip()
                if pre_text:
                    current_segments.append((page_num, pre_text))
                if any(txt.strip() for _, txt in current_segments):
                    sections.append((current_source, current_section_id, current_segments))
                current_source = source
                current_section_id = heading_id
                current_segments = []
                buffer_lines = [line]
            else:
                buffer_lines.append(line)

        remaining = "\n".join(buffer_lines).strip()
        if remaining:
            if not current_segments:
                current_source = source
            current_segments.append((page_num, remaining))

    if any(txt.strip() for _, txt in current_segments):
        sections.append((current_source, current_section_id, current_segments))

    chunks: list[Chunk] = []
    for source, section_id, segments in sections:
        chunks.extend(_build_section_chunks(source, section_id, segments, max_chunk_size))
    return chunks
