# Evidence-Grounded Document Intelligence

A document intelligence system that accepts PDF and Excel documents, extracts
structured information, retrieves supporting evidence, and **validates every
extracted field against the original source**. The goal is evidence-backed
extraction rather than ordinary document summarization.

## Tech stack (all free / locally runnable)

Python 3.11, FastAPI, Uvicorn, LangChain, PyMuPDF, Pandas, OpenPyXL/XLRD,
scikit-learn TF-IDF embeddings, NumPy disk-persisted vector store, Pydantic v2,
Ollama-ready local LLM with a rule-based offline fallback, Pytest. Designed for
8 GB RAM, no GPU, no paid APIs.
