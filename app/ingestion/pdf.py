"""PDF text extraction using PyMuPDF (fitz), preserving page metadata."""

from dataclasses import dataclass, field
from pathlib import Path
from typing import List

import fitz  # PyMuPDF

from app.core.logging import logger


@dataclass
class PDFPage:
    """A single PDF page with extracted text and source metadata."""

    page_number: int
    text: str
    source_ref: str
    char_count: int = 0


@dataclass
class PDFExtraction:
    document_id: str
    filename: str
    pages: List[PDFPage] = field(default_factory=list)

    @property
    def page_count(self) -> int:
        return len(self.pages)

    @property
    def full_text(self) -> str:
        return "\n\n".join(p.text for p in self.pages if p.text.strip())


def extract_pdf(document_id: str, file_path: Path, filename: str) -> PDFExtraction:
    """Extract text from every page of a PDF, preserving page numbers.

    Handles malformed/empty documents gracefully (returns empty extraction).
    """
    extraction = PDFExtraction(document_id=document_id, filename=filename)

    try:
        doc = fitz.open(str(file_path))
    except Exception as exc:  # malformed or encrypted PDF
        logger.error("Failed to open PDF %s: %s", filename, exc)
        return extraction

    try:
        for page_index in range(doc.page_count):
            page_number = page_index + 1
            try:
                page = doc[page_index]
                text = page.get_text("text") or ""
            except Exception as exc:  # pragma: no cover - per-page failure
                logger.warning("Failed to extract page %d of %s: %s", page_number, filename, exc)
                text = ""

            source_ref = f"page {page_number}"
            extraction.pages.append(
                PDFPage(
                    page_number=page_number,
                    text=text,
                    source_ref=source_ref,
                    char_count=len(text),
                )
            )
    finally:
        doc.close()

    logger.info(
        "Extracted PDF %s: %d pages, %d total chars",
        filename,
        extraction.page_count,
        len(extraction.full_text),
    )
    return extraction
