"""Similarity-based retrieval with document-specific filtering."""

from typing import List, Optional

import numpy as np

from app.chunking.chunker import Chunk
from app.core.config import SIMILARITY_THRESHOLD, TOP_K
from app.core.logging import logger
from app.embeddings.embedding_function import EmbeddingFunction
from app.embeddings.vector_store import VectorStore


class Retriever:
    def __init__(self, vector_store: VectorStore, embedding_function: EmbeddingFunction):
        self.vector_store = vector_store
        self.embedding_function = embedding_function

    def _collection_name(self, document_id: Optional[str] = None) -> str:
        if document_id:
            return f"doc_{document_id}"
        return "global"

    def add_chunks(self, chunks: List[Chunk]) -> None:
        if not chunks:
            return
        # Group chunks by document so each document gets its own collection,
        # with the correct per-document embedding vectors.
        by_doc: dict = {}
        for ch in chunks:
            by_doc.setdefault(ch.document_id, []).append(ch)
        for doc_id, doc_chunks in by_doc.items():
            collection = self._collection_name(doc_id)
            ids = [c.chunk_id for c in doc_chunks]
            docs = [c.text for c in doc_chunks]
            embeddings = self.embedding_function.embed(docs)
            dense = embeddings.toarray() if hasattr(embeddings, "toarray") else embeddings
            metadatas = [
                {
                    "document_id": c.document_id,
                    "chunk_index": c.chunk_index,
                    "page_number": c.page_number,
                    "sheet_name": c.sheet_name or "",
                    "source_ref": c.source_ref,
                }
                for c in doc_chunks
            ]
            self.vector_store.add(collection, ids, dense, docs, metadatas)
        logger.info("Indexed %d chunks across %d documents", len(chunks), len(by_doc))

    def retrieve(
        self,
        query: str,
        document_id: Optional[str] = None,
        top_k: int = TOP_K,
    ) -> List[dict]:
        """Retrieve top-k chunks most similar to the query, optionally filtered to one document."""
        collection = self._collection_name(document_id)
        q_emb = self.embedding_function.embed_query(query)
        results = self.vector_store.query(
            collection_name=collection,
            query_embedding=q_emb,
            n_results=top_k,
        )
        hits = []
        for cid, doc, meta, dist in zip(
            results.get("ids", []),
            results.get("documents", []),
            results.get("metadatas", []),
            results.get("distances", []),
        ):
            similarity = 1.0 - dist
            if similarity < SIMILARITY_THRESHOLD:
                continue
            hits.append(
                {
                    "chunk_id": cid,
                    "text": doc,
                    "similarity": similarity,
                    "distance": dist,
                    "document_id": meta.get("document_id"),
                    "page_number": meta.get("page_number"),
                    "sheet_name": meta.get("sheet_name"),
                    "source_ref": meta.get("source_ref"),
                }
            )
        logger.info("Retrieved %d hits for query (doc=%s)", len(hits), document_id)
        return hits
