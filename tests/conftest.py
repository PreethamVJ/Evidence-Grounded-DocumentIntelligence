"""Pytest fixtures: generates synthetic annotated test documents and a pipeline."""

import shutil
import tempfile
from pathlib import Path

import pytest

from app.core.config import VECTOR_DB_DIR
from app.evaluation.dataset import generate_test_documents, GROUND_TRUTH
from app.services.pipeline import DocumentPipeline


@pytest.fixture(autouse=True)
def _clear_vector_db():
    """Ensure each test starts with a clean, isolated vector store."""
    if VECTOR_DB_DIR.exists():
        for f in list(VECTOR_DB_DIR.iterdir()):
            if f.is_file():
                f.unlink()
    yield



@pytest.fixture(scope="session")
def test_files_dir():
    """A temporary directory containing generated synthetic test invoices."""
    tmp = Path(tempfile.mkdtemp(prefix="docint_test_"))
    generate_test_documents(output_dir=tmp)
    yield tmp
    shutil.rmtree(tmp, ignore_errors=True)


@pytest.fixture
def pipeline():
    return DocumentPipeline()


@pytest.fixture
def test_docs(test_files_dir, pipeline):
    """Ingest each generated test document into the pipeline; return {filename: doc_id}."""
    doc_ids = {}
    for f in sorted(test_files_dir.iterdir()):
        if f.suffix.lower() in (".pdf", ".xlsx", ".xls"):
            doc = pipeline.ingest(f, f.name)
            doc_ids[f.name] = doc
    return doc_ids
