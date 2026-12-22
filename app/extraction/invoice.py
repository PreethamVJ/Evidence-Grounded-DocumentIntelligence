"""Structured invoice extraction (Module 5) using Pydantic schemas + LLM."""

from typing import Optional

from app.core.logging import logger
from app.extraction.llm import get_llm_provider
from app.retrieval.retriever import Retriever
from app.schemas.common import InvoiceExtraction


class InvoiceExtractor:
    """Extracts invoice fields from a document using a retriever + structured LLM.

    For each target field, relevant chunks are retrieved as context. Missing
    information returns null; nothing is fabricated.
    """

    FIELD_CONTEXT_QUERIES = {
        "invoice_number": "invoice number",
        "vendor_name": "vendor name",
        "invoice_date": "invoice date",
        "due_date": "due date",
        "subtotal": "subtotal",
        "tax_amount": "tax amount",
        "total_amount": "total amount",
        "payment_terms": "payment terms",
    }

    def __init__(self, retriever: Optional[Retriever] = None, llm_provider=None):
        self.retriever = retriever
        self.llm = llm_provider or get_llm_provider()

    def extract(self, document_id: str, full_text: str) -> InvoiceExtraction:
        """Extract all invoice fields for a document."""
        # Build context: use full text if no retriever, else targeted evidence per field
        context = full_text or ""

        if self.retriever is not None:
            # Retrieve evidence per field and combine for a focused context
            gathered = []
            for field, query in self.FIELD_CONTEXT_QUERIES.items():
                hits = self.retriever.retrieve(query, document_id=document_id, top_k=3)
                for h in hits:
                    gathered.append(h.get("text", ""))
            if gathered:
                context = "\n\n".join(dict.fromkeys(gathered))  # dedupe, preserve order
            else:
                context = full_text or ""

        logger.info("Extracting invoice fields for document %s", document_id)
        extraction = self.llm.extract_invoice(context)
        logger.info(
            "Extraction complete for %s: %s",
            document_id,
            extraction.model_dump(),
        )
        return extraction
