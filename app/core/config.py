"""Application configuration loaded from environment variables."""

import os
from pathlib import Path

# Resolve the project root (parent of the `app` package)
PROJECT_ROOT = Path(__file__).resolve().parents[2]

DATA_DIR = PROJECT_ROOT / "data"
UPLOADS_DIR = DATA_DIR / "uploads"
VECTOR_DB_DIR = DATA_DIR / "vector_db"
EVALUATION_DIR = DATA_DIR / "evaluation"

# Ensure runtime directories exist
for _dir in (UPLOADS_DIR, VECTOR_DB_DIR, EVALUATION_DIR):
    _dir.mkdir(parents=True, exist_ok=True)

# Allowed document extensions and limits
ALLOWED_EXTENSIONS = {".pdf", ".xlsx", ".xls"}
MAX_FILE_SIZE_MB = 25
MAX_FILE_SIZE_BYTES = MAX_FILE_SIZE_MB * 1024 * 1024

# Embedding / retrieval settings
EMBEDDING_MODEL = "tfidf"  # lightweight offline embedding (sklearn TfidfVectorizer)
CHUNK_SIZE = 500
CHUNK_OVERLAP = 50
TOP_K = 5
SIMILARITY_THRESHOLD = 0.15

# LLM settings
OLLAMA_BASE_URL = os.getenv("OLLAMA_BASE_URL", "http://localhost:11434")
OLLAMA_MODEL = os.getenv("OLLAMA_MODEL", "llama3.2:1b")
USE_OLLAMA = os.getenv("USE_OLLAMA", "false").lower() == "true"

# Logging
LOG_LEVEL = os.getenv("LOG_LEVEL", "INFO")

# Evaluation
GROUND_TRUTH_DIR = EVALUATION_DIR / "ground_truth"


def get_settings() -> dict:
    return {
        "project_root": str(PROJECT_ROOT),
        "uploads_dir": str(UPLOADS_DIR),
        "vector_db_dir": str(VECTOR_DB_DIR),
        "evaluation_dir": str(EVALUATION_DIR),
        "allowed_extensions": sorted(ALLOWED_EXTENSIONS),
        "max_file_size_mb": MAX_FILE_SIZE_MB,
        "chunk_size": CHUNK_SIZE,
        "chunk_overlap": CHUNK_OVERLAP,
        "top_k": TOP_K,
        "embedding_model": EMBEDDING_MODEL,
        "ollama_base_url": OLLAMA_BASE_URL,
        "ollama_model": OLLAMA_MODEL,
        "use_ollama": USE_OLLAMA,
    }
