"""Core document ingestion: save uploaded file, assign id, validate."""

import shutil
from pathlib import Path
from typing import Optional

from app.core.config import UPLOADS_DIR
from app.core.logging import logger
from app.schemas.common import DocumentInfo, DocumentType
from app.utils.helpers import safe_filename, unique_document_id, validate_file


class IngestedDocument:
    """In-memory representation of an ingested document with metadata."""

    def __init__(self, doc_id: str, filename: str, file_path: Path, file_type: DocumentType, size: int):
        self.id = doc_id
        self.filename = filename
        self.file_path = file_path
        self.file_type = file_type
        self.size = size
        self.page_count: Optional[int] = None
        self.sheet_count: Optional[int] = None
        self.status: str = "ingested"

    def to_info(self) -> DocumentInfo:
        return DocumentInfo(
            id=self.id,
            filename=self.filename,
            file_type=self.file_type,
            size_bytes=self.size,
            page_count=self.page_count,
            sheet_count=self.sheet_count,
            status=self.status,
        )


def ingest_file(source_path: Path, filename: Optional[str] = None) -> IngestedDocument:
    """Copy an uploaded file into the local uploads directory and return an IngestedDocument.

    Validates type/size, assigns a unique id, and stores the document locally.
    """
    filename = filename or source_path.name
    doc_id = unique_document_id()
    safe_name = f"{doc_id}_{safe_filename(filename)}"
    dest_path = UPLOADS_DIR / safe_name

    shutil.copy2(source_path, dest_path)

    file_type = validate_file(dest_path, filename)

    doc = IngestedDocument(
        doc_id=doc_id,
        filename=filename,
        file_path=dest_path,
        file_type=file_type,
        size=dest_path.stat().st_size,
    )
    logger.info("Ingested document %s -> %s", doc_id, dest_path)
    return doc
