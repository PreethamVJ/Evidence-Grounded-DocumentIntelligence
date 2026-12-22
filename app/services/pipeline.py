"""End-to-end orchestration service (Phases 2-6).

Coordinates: ingest → extract text/tables → chunk → embed & index → retrieve →
structured extract → evidence-grounded verify.
"""

import uuid
from dataclasses import asdict
from typing import Optional

from app.chunking.chunker import chunk_document
from app.core.config import EMBEDDING_MODEL
from app.core.logging import logger
from app.embeddings.embedding_function import EmbeddingFunction
from app.embeddings.vector_store import VectorStore
from app.evaluation.dataset import expected_for
from app.extraction.invoice import InvoiceExtractor
from app.ingestion.document import IngestedDocument, ingest_file
from app.ingestion.excel import ExcelExtraction, extract_excel
from app.ingestion.pdf import PDFExtraction, extract_pdf
from app.retrieval.retriever import Retriever
from app.verification.verifier import FieldVerifier


class DocumentPipeline:
    def __init__(self):
        self.vector_store = VectorStore()
        self.embedding_function = EmbeddingFunction()
        self.retriever = Retriever(self.vector_store, self.embedding_function)
        self.extractor = InvoiceExtractor(retriever=self.retriever)
        self.verifier = FieldVerifier(self.retriever)
        self._fitted = False

    # ------------------------------------------------------------------ ingest
    def ingest(self, source_path, filename: Optional[str] = None) -> IngestedDocument:
        return ingest_file(source_path, filename)

    # ----------------------------------------------------------- extract text
    def extract_text(self, doc: IngestedDocument):
        if doc.file_type.value == "pdf":
            return extract_pdf(doc.id, doc.file_path, doc.filename)
        return extract_excel(doc.id, doc.file_path, doc.filename)

    # ------------------------------------------------------------------- chunk
    def chunk(self, document_id: str, extraction) -> list:
        return chunk_document(document_id, extraction)

    # --------------------------------------------------------- embed & index
    def index(self, document_id: str, chunks: list) -> None:
        if not chunks:
            return
        texts = [c.text for c in chunks]
        if not self._fitted:
            self.embedding_function.fit(texts)
            self._fitted = True
        self.retriever.add_chunks(chunks)

    # ------------------------------------------------------- structured extract
    def extract_structured(self, document_id: str, extraction):
        full_text = getattr(extraction, "full_text", "") or ""
        return self.extractor.extract(document_id, full_text)

    # ---------------------------------------------------------------- verify
    def verify(self, document_id: str, extraction) -> dict:
        result = self.verifier.verify_document(document_id, extraction)
        return result.model_dump()

    # --------------------------------------------------------------- run all
    def run(self, source_path, filename: Optional[str] = None) -> dict:
        doc = self.ingest(source_path, filename)
        extraction = self.extract_text(doc)
        doc.page_count = getattr(extraction, "page_count", None)
        doc.sheet_count = getattr(extraction, "sheet_count", None)
        chunks = self.chunk(doc.id, extraction)
        self.index(doc.id, chunks)
        structured = self.extract_structured(doc.id, extraction)
        verification = self.verify(doc.id, structured)
        return {
            "document": doc.to_info().model_dump(),
            "chunks_indexed": len(chunks),
            "extraction": structured.model_dump(),
            "verification": verification,
        }

    def query(self, document_id: str, question: str, top_k: int = 5) -> dict:
        hits = self.retriever.retrieve(question, document_id=document_id, top_k=top_k)
        evidence = []
        source_refs = []
        for h in hits:
            evidence.append({"text": h.get("text", ""), "source_ref": h.get("source_ref"), "similarity": h.get("similarity")})
            if h.get("source_ref"):
                source_refs.append(h.get("source_ref"))
        # Build a simple answer from the top evidence
        answer = self._synthesize_answer(question, evidence)
        return {"answer": answer, "evidence": evidence, "source_refs": list(dict.fromkeys(source_refs))}

    def _synthesize_answer(self, question: str, evidence: list) -> str:
        if not evidence:
            return "I could not find supporting evidence in the document for that question."
        top = evidence[0]
        return (
            "Based on the supporting evidence from the document:\n\n"
            f"{top.get('text','')}\n\n"
            f"Source reference: {top.get('source_ref')} (similarity: {top.get('similarity', 0):.2f})"
        )
