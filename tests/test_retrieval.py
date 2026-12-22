"""Tests for Module 4 (embeddings + retrieval)."""

from app.chunking.chunker import Chunk
from app.embeddings.embedding_function import EmbeddingFunction
from app.embeddings.vector_store import VectorStore
from app.retrieval.retriever import Retriever


def test_retrieve_returns_relevant_chunk_with_metadata():
    vs = VectorStore()
    ef = EmbeddingFunction()
    retriever = Retriever(vs, ef)

    chunks = [
        Chunk(
            chunk_id="d1_c0",
            document_id="d1",
            text="The invoice total is 1100.00 and payment terms are Net 30.",
            chunk_index=0,
            page_number=1,
            sheet_name=None,
            source_ref="page 1",
        ),
        Chunk(
            chunk_id="d1_c1",
            document_id="d1",
            text="Unrelated shipping address details here.",
            chunk_index=1,
            page_number=2,
            sheet_name=None,
            source_ref="page 2",
        ),
        Chunk(
            chunk_id="d2_c0",
            document_id="d2",
            text="The invoice total is 2750.00 and payment terms are Net 15.",
            chunk_index=0,
            page_number=None,
            sheet_name="Invoice",
            source_ref="Invoice",
        ),
    ]
    ef.fit([c.text for c in chunks])
    retriever.add_chunks(chunks)

    hits = retriever.retrieve("invoice total", document_id="d1", top_k=5)
    assert len(hits) >= 1
    assert any("1100.00" in h["text"] for h in hits)
    top = hits[0]
    assert top["document_id"] == "d1"
    assert top["source_ref"] == "page 1"
    assert 0 <= top["similarity"] <= 1


def test_retrieval_document_filtering_excludes_other_doc():
    vs = VectorStore()
    ef = EmbeddingFunction()
    retriever = Retriever(vs, ef)

    chunks = [
        Chunk(
            chunk_id="d1_c0",
            document_id="d1",
            text="document one secret value 42",
            chunk_index=0,
            page_number=1,
            sheet_name=None,
            source_ref="page 1",
        ),
        Chunk(
            chunk_id="d2_c0",
            document_id="d2",
            text="document two secret value 99",
            chunk_index=0,
            page_number=1,
            sheet_name=None,
            source_ref="page 1",
        ),
    ]
    ef.fit([c.text for c in chunks])
    retriever.add_chunks(chunks)

    hits_d1 = retriever.retrieve("secret value", document_id="d1", top_k=5)
    assert all(h["document_id"] == "d1" for h in hits_d1)
    assert any("42" in h["text"] for h in hits_d1)

    hits_d2 = retriever.retrieve("secret value", document_id="d2", top_k=5)
    assert all(h["document_id"] == "d2" for h in hits_d2)
    assert any("99" in h["text"] for h in hits_d2)
