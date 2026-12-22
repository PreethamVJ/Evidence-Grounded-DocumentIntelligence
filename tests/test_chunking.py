"""Tests for Module 3 (chunking)."""

from app.chunking.chunker import chunk_document, chunk_excel, chunk_pdf
from app.ingestion.excel import ExcelExtraction, ExcelSheet
from app.ingestion.pdf import PDFExtraction, PDFPage


def test_chunk_pdf_preserves_page_refs():
    extraction = PDFExtraction(
        document_id="doc1",
        filename="a.pdf",
        pages=[
            PDFPage(page_number=1, text="Alpha invoice number INV-001. " * 40, source_ref="page 1"),
            PDFPage(page_number=2, text="Beta invoice number INV-002. " * 40, source_ref="page 2"),
        ],
    )
    chunks = chunk_pdf("doc1", extraction, size=200, overlap=20)
    assert len(chunks) >= 2
    for c in chunks:
        assert c.document_id == "doc1"
        assert c.page_number is not None
        assert c.source_ref.startswith("page ")
        assert c.text
    # page 1 chunks reference page 1
    p1 = [c for c in chunks if c.page_number == 1]
    p2 = [c for c in chunks if c.page_number == 2]
    assert p1 and p2
    assert all("INV-001" in c.text for c in p1)
    assert all("INV-002" in c.text for c in p2)


def test_chunk_excel_preserves_sheet_refs():
    extraction = ExcelExtraction(
        document_id="doc2",
        filename="b.xlsx",
        sheets=[
            ExcelSheet(sheet_name="Invoice", text="INV-2024-002 Total 2750.00 " * 30, source_ref="Invoice"),
            ExcelSheet(sheet_name="Summary", text="Grand total 5000.00 " * 30, source_ref="Summary"),
        ],
    )
    chunks = chunk_excel("doc2", extraction, size=200, overlap=20)
    assert len(chunks) >= 2
    sheets = {c.sheet_name for c in chunks}
    assert sheets == {"Invoice", "Summary"}
    inv_chunks = [c for c in chunks if c.sheet_name == "Invoice"]
    assert all("INV-2024-002" in c.text for c in inv_chunks)


def test_chunk_document_dispatch():
    pdf_ext = PDFExtraction(document_id="d", filename="a.pdf", pages=[PDFPage(1, "x", "page 1")])
    xl_ext = ExcelExtraction(document_id="d", filename="b.xlsx", sheets=[ExcelSheet("S", "x", "S")])
    assert isinstance(chunk_document("d", pdf_ext), list)
    assert isinstance(chunk_document("d", xl_ext), list)
