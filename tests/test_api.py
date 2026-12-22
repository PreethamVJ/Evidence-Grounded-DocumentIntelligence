"""Tests for Module 8 (FastAPI endpoints) using TestClient."""

from fastapi.testclient import TestClient

from app.main import app

client = TestClient(app)


def _make_pdf(path, text):
    import fitz

    doc = fitz.open()
    page = doc.new_page()
    page.insert_text((50, 50), text, fontsize=10)
    doc.save(str(path))
    doc.close()


def test_health():
    r = client.get("/health")
    assert r.status_code == 200
    assert r.json()["status"] == "ok"


def test_upload_and_full_pipeline(tmp_path):
    pdf_path = tmp_path / "api_invoice.pdf"
    _make_pdf(
        pdf_path,
        (
            "Acme Supplies Inc.\n"
            "Invoice #: INV-API-001\n"
            "Invoice Date: 2024-01-15\n"
            "Due Date: 2024-02-15\n"
            "Payment Terms: Net 30\n"
            "Subtotal: 1000.00\n"
            "Tax: 100.00\n"
            "Total: 1100.00\n"
        ),
    )

    with open(pdf_path, "rb") as f:
        r = client.post("/documents/upload", files={"file": ("api_invoice.pdf", f, "application/pdf")})
    assert r.status_code == 200, r.text
    body = r.json()
    doc_id = body["document_id"]
    assert body["filename"] == "api_invoice.pdf"
    assert body["file_type"] == "pdf"
    assert body["size_bytes"] > 0

    # list
    r = client.get("/documents")
    assert r.status_code == 200
    assert r.json()["count"] >= 1

    # get single
    r = client.get(f"/documents/{doc_id}")
    assert r.status_code == 200
    assert r.json()["document_id"] == doc_id

    # extract
    r = client.post(f"/documents/{doc_id}/extract")
    assert r.status_code == 200, r.text
    ext = r.json()
    assert ext.get("invoice_number") == "INV-API-001"
    assert ext.get("total_amount") == 1100.0

    # verify
    r = client.post(f"/documents/{doc_id}/verify")
    assert r.status_code == 200, r.text
    ver = r.json()
    assert "field_verifications" in ver
    assert "summary" in ver

    # results
    r = client.get(f"/documents/{doc_id}/results")
    assert r.status_code == 200
    res = r.json()
    assert res["extraction"]["invoice_number"] == "INV-API-001"

    # query
    r = client.post(f"/documents/{doc_id}/query", json={"question": "What is the invoice total?"})
    assert r.status_code == 200, r.text
    qr = r.json()
    assert "answer" in qr
    assert "evidence" in qr

    # query missing question
    r = client.post(f"/documents/{doc_id}/query", json={})
    assert r.status_code == 400


def test_upload_rejects_unsupported_type(tmp_path):
    bad = tmp_path / "notes.txt"
    bad.write_text("hello")
    with open(bad, "rb") as f:
        r = client.post("/documents/upload", files={"file": ("notes.txt", f, "text/plain")})
    assert r.status_code == 400


def test_get_nonexistent_document():
    r = client.get("/documents/00000000-0000-0000-0000-000000000000")
    assert r.status_code == 404
