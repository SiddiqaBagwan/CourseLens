"""Document ingestion module for CourseLens."""

from courselens.ingestion.chunker import Chunk, chunk_pages_by_topic
from courselens.ingestion.indexer import index_chunks
from courselens.ingestion.pdf_extractor import ExtractedPage, extract_pdf_pages

__all__ = [
    "Chunk",
    "ExtractedPage",
    "chunk_pages_by_topic",
    "extract_pdf_pages",
    "index_chunks",
]
