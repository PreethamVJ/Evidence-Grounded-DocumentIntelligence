"""Tests for Module 6 (evidence-grounded verification)."""

import uuid

from app.extraction.llm import InvoiceExtraction
from app.retrieval.retriever import Retriever
from app.verification.verifier import FieldVerifier

DOC_ID = str(uuid.uuid4())


def _build_retriever():
    from app.chunking.chunker import Chunk
    from app.embeddings.embedding_function import EmbeddingFunction
    from app.embeddings.vector_store import VectorStore

    vs = VectorStore()
    ef = EmbeddingFunction()
    retriever = Retriever(vs, ef)
    chunks = [
        Chunk(
            chunk_id=f"{DOC_ID}_c0",
            document_id=DOC_ID,
            text="Total amount due: 1100.00. Payment terms: Net 30.",
            chunk_index=0,
            page_number=1,
            sheet_name=None,
            source_ref="page 1",
        ),
        Chunk(
            chunk_id=f"{DOC_ID}_c1",
            document_id=DOC_ID,
            text="Subtotal: 999.00. Tax: 50.00.",
            chunk_index=1,
            page_number=1,
            sheet_name=None,
            source_ref="page 1",
        ),
    ]
    ef.fit([c.text for c in chunks])
    retriever.add_chunks(chunks)
    return retriever


def test_verification_verified_when_value_in_evidence():
    retriever = _build_retriever()
    verifier = FieldVerifier(retriever)
    extraction = InvoiceExtraction(total_amount=1100.0, payment_terms="Net 30")
    result = verifier.verify_document(DOC_ID, extraction)
    statuses = {v.field_name: v.status for v in result.field_verifications}
    assert statuses["total_amount"] == "verified"
    assert statuses["payment_terms"] == "verified"
    assert result.summary["verified"] >= 2


def test_verification_missing_evidence_when_no_chunks():
    retriever = _build_retriever()
    verifier = FieldVerifier(retriever)
    # vendor_name not present in any chunk -> missing evidence
    extraction = InvoiceExtraction(vendor_name="Acme Supplies Inc.")
    result = verifier.verify_document(DOC_ID, extraction)
    statuses = {v.field_name: v.status for v in result.field_verifications}
    assert statuses["vendor_name"] == "missing_evidence"
    assert result.summary["missing_evidence"] >= 1


def test_verification_null_field_is_missing():
    retriever = _build_retriever()
    verifier = FieldVerifier(retriever)
    extraction = InvoiceExtraction(invoice_number=None)
    result = verifier.verify_document(DOC_ID, extraction)
    statuses = {v.field_name: v.status for v in result.field_verifications}
    assert statuses["invoice_number"] == "missing_evidence"
