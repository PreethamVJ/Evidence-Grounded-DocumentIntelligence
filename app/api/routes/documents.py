"""Document API routes (Module 8).

Endpoints:
    POST   /documents/upload
    GET    /documents
    GET    /documents/{document_id}
    POST   /documents/{document_id}/extract
    POST   /documents/{document_id}/verify
    POST   /documents/{document_id}/query
    GET    /documents/{document_id}/results
    GET    /health
"""

import shutil
import tempfile
from pathlib import Path
from typing import Dict

from fastapi import APIRouter, File, HTTPException, Path as PathParam, UploadFile

from app.core.config import ALLOWED_EXTENSIONS, UPLOADS_DIR
from app.core.logging import logger
from app.services.pipeline import DocumentPipeline

router = APIRouter()

# Single pipeline instance shared across requests
pipeline = DocumentPipeline()

# In-memory document registry: doc_id -> {doc, extraction, structured, verification, chunks}
DOCUMENTS: Dict[str, dict] = {}


def _allowed(filename: str) -> bool:
    return Path(filename).suffix.lower() in ALLOWED_EXTENSIONS


@router.get("/health")
async def health():
    return {"status": "ok", "service": "evidence-grounded-document-intelligence"}


@router.post("/documents/upload")
async def upload_document(file: UploadFile = File(...)):
    """Upload and ingest a PDF or Excel document."""
    filename = file.filename or "uploaded_file"
    if not _allowed(filename):
        raise HTTPException(
            status_code=400,
            detail=f"Unsupported file type. Allowed: {sorted(ALLOWED_EXTENSIONS)}",
        )

    suffix = Path(filename).suffix.lower()
    with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp:
        shutil.copyfileobj(file.file, tmp)
        tmp_path = Path(tmp.name)

    try:
        doc = pipeline.ingest(tmp_path, filename)
    except ValueError as exc:
        tmp_path.unlink(missing_ok=True)
        raise HTTPException(status_code=400, detail=str(exc))
    finally:
        tmp_path.unlink(missing_ok=True)

    extraction = pipeline.extract_text(doc)
    doc.page_count = getattr(extraction, "page_count", None)
    doc.sheet_count = getattr(extraction, "sheet_count", None)

    DOCUMENTS[doc.id] = {
        "doc": doc,
        "extraction": extraction,
        "structured": None,
        "verification": None,
        "chunks": [],
    }
    logger.info("Upload registered document %s", doc.id)
    return {
        "document_id": doc.id,
        "filename": doc.filename,
        "file_type": doc.file_type.value,
        "size_bytes": doc.size,
        "page_count": doc.page_count,
        "sheet_count": doc.sheet_count,
        "status": "uploaded",
    }


@router.get("/documents")
async def list_documents():
    """List all uploaded documents."""
    items = []
    for doc_id, rec in DOCUMENTS.items():
        doc = rec["doc"]
        items.append(
            {
                "document_id": doc.id,
                "filename": doc.filename,
                "file_type": doc.file_type.value,
                "size_bytes": doc.size,
                "page_count": doc.page_count,
                "sheet_count": doc.sheet_count,
                "status": doc.status,
                "extracted": rec["structured"] is not None,
                "verified": rec["verification"] is not None,
            }
        )
    return {"documents": items, "count": len(items)}


@router.get("/documents/{document_id}")
async def get_document(document_id: str = PathParam(...)):
    rec = DOCUMENTS.get(document_id)
    if not rec:
        raise HTTPException(status_code=404, detail="Document not found")
    doc = rec["doc"]
    return {
        "document_id": doc.id,
        "filename": doc.filename,
        "file_type": doc.file_type.value,
        "size_bytes": doc.size,
        "page_count": doc.page_count,
        "sheet_count": doc.sheet_count,
        "status": doc.status,
    }
@router.post("/documents/{document_id}/extract")
async def extract_document(document_id: str = PathParam(...)):
    """Run structured invoice extraction for a document."""
    rec = DOCUMENTS.get(document_id)
    if not rec:
        raise HTTPException(status_code=404, detail="Document not found")
    extraction = rec["extraction"]
    if extraction is None:
        raise HTTPException(status_code=400, detail="No extractable content found")
    if not rec["chunks"]:
        from app.chunking.chunker import chunk_document
        chunks = chunk_document(document_id, extraction)
        rec["chunks"] = chunks
        pipeline.index(document_id, chunks)
    structured = pipeline.extract_structured(document_id, extraction)
    rec["structured"] = structured
    return structured.model_dump()


@router.post("/documents/{document_id}/verify")
async def verify_document(document_id: str = PathParam(...)):
    """Run evidence-grounded verification of extracted fields."""
    rec = DOCUMENTS.get(document_id)
    if not rec:
        raise HTTPException(status_code=404, detail="Document not found")
    if rec["structured"] is None:
        raise HTTPException(status_code=400, detail="Run /extract first")
    verification = pipeline.verify(document_id, rec["structured"])
    rec["verification"] = verification
    return verification


@router.post("/documents/{document_id}/query")
async def query_document(document_id: str = PathParam(...), body: dict = None):
    """Ask a question about the document; returns an evidence-backed answer."""
    rec = DOCUMENTS.get(document_id)
    if not rec:
        raise HTTPException(status_code=404, detail="Document not found")
    question = (body or {}).get("question", "")
    if not question:
        raise HTTPException(status_code=400, detail="question is required")
    if not rec["chunks"]:
        from app.chunking.chunker import chunk_document
        chunks = chunk_document(document_id, rec["extraction"])
        rec["chunks"] = chunks
        pipeline.index(document_id, chunks)
    return pipeline.query(document_id, question)


@router.get("/documents/{document_id}/results")
async def get_results(document_id: str = PathParam(...)):
    """Return full extraction + verification results for a document."""
    rec = DOCUMENTS.get(document_id)
    if not rec:
        raise HTTPException(status_code=404, detail="Document not found")
    return {
        "document_id": document_id,
        "filename": rec["doc"].filename,
        "extraction": rec["structured"].model_dump() if rec["structured"] else None,
        "verification": rec["verification"],
    }

