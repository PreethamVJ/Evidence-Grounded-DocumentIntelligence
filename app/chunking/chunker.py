"""Meaningful text chunking that preserves page/sheet source metadata."""

from dataclasses import dataclass
from typing import List, Optional

from app.core.config import CHUNK_OVERLAP, CHUNK_SIZE
from app.core.logging import logger
from app.ingestion.excel import ExcelExtraction, ExcelSheet
from app.ingestion.pdf import PDFExtraction, PDFPage


@dataclass
class Chunk:
    """A text chunk with full source-reference metadata."""

    chunk_id: str
    document_id: str
    text: str
    chunk_index: int
    page_number: Optional[int] = None
    sheet_name: Optional[str] = None
    source_ref: str = ""
    char_count: int = 0


def _split_text(text: str, size: int, overlap: int) -> List[str]:
    """Split text into overlapping chunks of roughly `size` characters."""
    if not text:
        return []
    chunks: List[str] = []
    start = 0
    text_len = len(text)
    while start < text_len:
        end = min(start + size, text_len)
        # Try to end on a sentence/line boundary for readability
        if end < text_len:
            newline = text.rfind("\n", start, end)
            period = text.rfind(". ", start, end)
            boundary = max(newline, period)
            if boundary > start:
                end = boundary + 1
        chunks.append(text[start:end].strip())
        if end >= text_len:
            break
        start = max(start + 1, end - overlap)
    return [c for c in chunks if c]


def chunk_pdf(document_id: str, extraction: PDFExtraction, size: int = CHUNK_SIZE, overlap: int = CHUNK_OVERLAP) -> List[Chunk]:
    """Chunk a PDF extraction page by page, preserving page references."""
    chunks: List[Chunk] = []
    global_index = 0
    for page in extraction.pages:
        page_chunks = _split_text(page.text, size, overlap)
        for i, chunk_text in enumerate(page_chunks):
            chunks.append(
                Chunk(
                    chunk_id=f"{document_id}_p{page.page_number}_c{i}",
                    document_id=document_id,
                    text=chunk_text,
                    chunk_index=global_index,
                    page_number=page.page_number,
                    sheet_name=None,
                    source_ref=page.source_ref,
                    char_count=len(chunk_text),
                )
            )
            global_index += 1
    logger.info("Chunked PDF %s into %d chunks", document_id, len(chunks))
    return chunks


def chunk_excel(document_id: str, extraction: ExcelExtraction, size: int = CHUNK_SIZE, overlap: int = CHUNK_OVERLAP) -> List[Chunk]:
    """Chunk an Excel extraction sheet by sheet, preserving sheet references."""
    chunks: List[Chunk] = []
    global_index = 0
    for sheet in extraction.sheets:
        sheet_chunks = _split_text(sheet.text, size, overlap)
        for i, chunk_text in enumerate(sheet_chunks):
            chunks.append(
                Chunk(
                    chunk_id=f"{document_id}_{sheet.sheet_name}_c{i}",
                    document_id=document_id,
                    text=chunk_text,
                    chunk_index=global_index,
                    page_number=None,
                    sheet_name=sheet.sheet_name,
                    source_ref=sheet.source_ref,
                    char_count=len(chunk_text),
                )
            )
            global_index += 1
    logger.info("Chunked Excel %s into %d chunks", document_id, len(chunks))
    return chunks


def chunk_document(document_id: str, extraction) -> List[Chunk]:
    """Dispatch chunking based on extraction type."""
    if isinstance(extraction, PDFExtraction):
        return chunk_pdf(document_id, extraction)
    if isinstance(extraction, ExcelExtraction):
        return chunk_excel(document_id, extraction)
    raise ValueError(f"Unsupported extraction type: {type(extraction)}")
