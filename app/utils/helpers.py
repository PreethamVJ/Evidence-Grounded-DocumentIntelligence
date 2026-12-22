"""Filesystem and validation helpers."""

from pathlib import Path

from app.core.config import ALLOWED_EXTENSIONS, MAX_FILE_SIZE_BYTES
from app.core.logging import logger
from app.schemas.common import DocumentType

# libmagic is optional; used only for a best-effort mime cross-check.
try:
    import magic  # type: ignore
except Exception:  # pragma: no cover - magic optional
    magic = None


def validate_file(file_path: Path, filename: str) -> DocumentType:
    """Validate file type and size. Returns the normalized DocumentType.

    Raises ValueError on invalid/empty/malformed input.
    """
    if not file_path.exists():
        raise ValueError(f"File not found: {file_path}")

    size = file_path.stat().st_size
    if size == 0:
        raise ValueError(f"File is empty: {filename}")
    if size > MAX_FILE_SIZE_BYTES:
        raise ValueError(
            f"File exceeds max size {MAX_FILE_SIZE_BYTES // (1024 * 1024)} MB: {filename}"
        )

    suffix = Path(filename).suffix.lower()
    if suffix not in ALLOWED_EXTENSIONS:
        raise ValueError(
            f"Unsupported file type '{suffix}'. Allowed: {sorted(ALLOWED_EXTENSIONS)}"
        )

    # Cross-check with libmagic mime where available
    mime = None
    if magic is not None:
        try:
            mime = magic.from_file(str(file_path), mime=True)
        except Exception:  # pragma: no cover - magic optional
            mime = None

    doc_type = DocumentType(suffix.lstrip("."))

    # Basic content sanity: PDFs should start with %PDF; xlsx/xls are zip-based
    try:
        with open(file_path, "rb") as f:
            header = f.read(8)
        if doc_type == DocumentType.PDF and not header.startswith(b"%PDF"):
            raise ValueError("File does not appear to be a valid PDF")
        if doc_type in (DocumentType.XLSX, DocumentType.XLS) and header[:2] != b"PK":
            # .xls can be an OLE2 compound file (starts with D0 CF 11 E0), not PK
            if doc_type == DocumentType.XLS and header[:4] == b"\xd0\xcf\x11\xe0":
                pass
            else:
                raise ValueError(f"File does not appear to be a valid {doc_type.value} document")
    except ValueError:
        raise
    except Exception as exc:  # pragma: no cover
        logger.warning("Could not inspect file header for %s: %s", filename, exc)

    logger.info("Validated file %s (%s, %d bytes, mime=%s)", filename, doc_type.value, size, mime)
    return doc_type


def unique_document_id() -> str:
    import uuid

    return str(uuid.uuid4())


def safe_filename(filename: str) -> str:
    """Return a filesystem-safe filename."""
    return "".join(c if c.isalnum() or c in ".-_" else "_" for c in filename)
