"""Tests for Module 1 (ingestion) and Module 2 (extraction)."""

from pathlib import Path

import fitz  # PyMuPDF
from openpyxl import Workbook

from app.core.logging import logger
from app.ingestion.document import ingest_file
from app.ingestion.excel import extract_excel
from app.ingestion.pdf import extract_pdf


def test_ingest_pdf(test_files_dir):
    pdf = test_files_dir / "invoice_alpha.pdf"
    assert pdf.exists()
    doc = ingest_file(pdf, pdf.name)
    assert doc.id
    assert doc.file_path.exists()
    assert doc.file_type.value == "pdf"
    assert doc.size > 0
    logger.info("Ingested PDF: %s (%d bytes)", doc.filename, doc.size)


def test_ingest_xlsx(test_files_dir):
    xlsx = test_files_dir / "invoice_beta.xlsx"
    assert xlsx.exists()
    doc = ingest_file(xlsx, xlsx.name)
    assert doc.file_type.value == "xlsx"
    assert doc.size > 0


def test_ingest_rejects_unsupported_type(tmp_path):
    bad = tmp_path / "notes.txt"
    bad.write_text("hello")
    try:
        ingest_file(bad, bad.name)
        assert False, "Should have raised ValueError"
    except ValueError as exc:
        assert "Unsupported file type" in str(exc)


def test_ingest_rejects_empty_file(tmp_path):
    empty = tmp_path / "empty.pdf"
    empty.write_bytes(b"")
    try:
        ingest_file(empty, empty.name)
        assert False, "Should have raised ValueError"
    except ValueError as exc:
        assert "empty" in str(exc).lower()


def test_ingest_rejects_malformed_pdf(tmp_path):
    bad = tmp_path / "bad.pdf"
    bad.write_bytes(b"not a pdf")
    try:
        ingest_file(bad, bad.name)
        assert False, "Should have raised ValueError"
    except ValueError:
        pass  # expected via header check


def test_extract_pdf_preserves_pages(test_files_dir):
    pdf = test_files_dir / "invoice_alpha.pdf"
    doc = ingest_file(pdf, pdf.name)
    extraction = extract_pdf(doc.id, doc.file_path, doc.filename)
    assert extraction.page_count >= 1
    assert any("INV-2024-001" in p.text for p in extraction.pages)
    assert all(p.source_ref.startswith("page ") for p in extraction.pages)
    logger.info("PDF pages: %d", extraction.page_count)


def test_extract_excel_preserves_sheets(test_files_dir):
    xlsx = test_files_dir / "invoice_beta.xlsx"
    doc = ingest_file(xlsx, xlsx.name)
    extraction = extract_excel(doc.id, doc.file_path, doc.filename)
    assert extraction.sheet_count >= 1
    combined = extraction.full_text
    assert "INV-2024-002" in combined or "Global Traders" in combined
    assert all(s.source_ref for s in extraction.sheets)
    logger.info("Excel sheets: %d", extraction.sheet_count)
