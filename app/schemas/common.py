"""Shared Pydantic schemas used across the application."""

from datetime import datetime
from enum import Enum
from typing import Any, Optional
from uuid import UUID, uuid4

from pydantic import BaseModel, Field


class VerificationStatus(str, Enum):
    VERIFIED = "verified"
    UNVERIFIED = "unverified"
    CONFLICTING = "conflicting_evidence"
    MISSING = "missing_evidence"


class DocumentType(str, Enum):
    PDF = "pdf"
    XLSX = "xlsx"
    XLS = "xls"


class DocumentInfo(BaseModel):
    id: UUID = Field(default_factory=uuid4)
    filename: str
    file_type: DocumentType
    size_bytes: int
    upload_timestamp: datetime = Field(default_factory=datetime.utcnow)
    page_count: Optional[int] = None
    sheet_count: Optional[int] = None
    status: str = "uploaded"


class ChunkMeta(BaseModel):
    document_id: UUID
    chunk_index: int
    page_number: Optional[int] = None
    sheet_name: Optional[str] = None
    source_ref: str  # human readable reference e.g. "page 3" or "Sheet1"
    text: str


class ExtractedField(BaseModel):
    field_name: str
    value: Optional[Any] = None
    status: VerificationStatus = VerificationStatus.MISSING
    evidence: Optional[str] = None
    source_ref: Optional[str] = None


class InvoiceExtraction(BaseModel):
    """Structured invoice extraction result."""

    invoice_number: Optional[str] = None
    vendor_name: Optional[str] = None
    invoice_date: Optional[str] = None
    due_date: Optional[str] = None
    subtotal: Optional[float] = None
    tax_amount: Optional[float] = None
    total_amount: Optional[float] = None
    payment_terms: Optional[str] = None

    def to_field_list(self) -> list[tuple[str, Optional[Any]]]:
        return [
            ("invoice_number", self.invoice_number),
            ("vendor_name", self.vendor_name),
            ("invoice_date", self.invoice_date),
            ("due_date", self.due_date),
            ("subtotal", self.subtotal),
            ("tax_amount", self.tax_amount),
            ("total_amount", self.total_amount),
            ("payment_terms", self.payment_terms),
        ]


class VerificationResult(BaseModel):
    document_id: UUID
    field_verifications: list[ExtractedField]
    summary: dict


class QueryResponse(BaseModel):
    answer: str
    evidence: list[dict]
    source_refs: list[str]
