"""Lightweight disk-persisted vector store with a ChromaDB-like interface.

Provides: add (with de-duplication by id), similarity query with optional
document-level metadata filtering, and persistence to disk (JSON metadata +
NumPy vectors). This satisfies the vector-store requirements without relying
on an external ChromaDB server/download.
"""

import io
import json
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np

from app.core.config import VECTOR_DB_DIR
from app.core.logging import logger


class VectorStore:
    """In-memory vector store persisted to disk.

    Collections are keyed by document_id for easy document-specific filtering.
    """

    def __init__(self, persist_dir: Path = VECTOR_DB_DIR, embedding_function=None):
        self.persist_dir = Path(persist_dir)
        self.persist_dir.mkdir(parents=True, exist_ok=True)
        self.embedding_function = embedding_function
        # collection -> {id: {id, embedding, document, metadata}}
        self._collections: Dict[str, Dict[str, Dict[str, Any]]] = {}
        self._loaded: Dict[str, bool] = {}

    def _collection_path(self, collection_name: str) -> Path:
        return self.persist_dir / f"{collection_name}.json"

    def _vectors_path(self, collection_name: str) -> Path:
        return self.persist_dir / f"{collection_name}_vectors.npy"

    def _ids_path(self, collection_name: str) -> Path:
        return self.persist_dir / f"{collection_name}_ids.json"

    def _load_collection(self, collection_name: str):
        if self._loaded.get(collection_name):
            return
        cpath = self._collection_path(collection_name)
        ipath = self._ids_path(collection_name)
        vpath = self._vectors_path(collection_name)
        data: Dict[str, Dict[str, Any]] = {}
        if cpath.exists() and ipath.exists():
            try:
                ids = json.loads(ipath.read_text())
                meta = json.loads(cpath.read_text())
                vectors = np.load(vpath) if vpath.exists() else np.zeros((0, 0))
                for i, cid in enumerate(ids):
                    entry = meta.get(cid, {})
                    data[cid] = {
                        "id": cid,
                        "embedding": vectors[i] if i < vectors.shape[0] else None,
                        "document": entry.get("document", ""),
                        "metadata": entry.get("metadata", {}),
                    }
                logger.info("Loaded collection %s with %d vectors", collection_name, len(data))
            except Exception as exc:
                logger.warning("Failed to load collection %s: %s", collection_name, exc)
                data = {}
        self._collections[collection_name] = data
        self._loaded[collection_name] = True

    def _save_collection(self, collection_name: str):
        data = self._collections.get(collection_name, {})
        ids = list(data.keys())
        meta = {cid: {"document": data[cid]["document"], "metadata": data[cid]["metadata"]} for cid in ids}
        vectors = np.stack([data[cid]["embedding"] for cid in ids]) if ids else np.zeros((0, 0))
        try:
            self._ids_path(collection_name).write_text(json.dumps(ids))
            self._collection_path(collection_name).write_text(json.dumps(meta))
            buf = io.BytesIO()
            np.save(buf, vectors)
            self._vectors_path(collection_name).write_bytes(buf.getvalue())
            shape_path = self.persist_dir / f"{collection_name}_shape.json"
            shape_path.write_text(json.dumps({"shape": vectors.shape, "dtype": str(vectors.dtype)}))
        except Exception as exc:
            logger.error("Failed to save collection %s: %s", collection_name, exc)

    def _load_vectors_shape(self, collection_name: str):
        shape_path = self.persist_dir / f"{collection_name}_shape.json"
        if shape_path.exists():
            try:
                info = json.loads(shape_path.read_text())
                return tuple(info["shape"]), info.get("dtype", "float64")
            except Exception:
                pass
        return None, None

    def add(self, collection_name: str, ids: List[str], embeddings, documents: List[str], metadatas: List[dict]):
        """Add vectors/documents to a collection. Existing ids are updated (de-dup)."""
        self._load_collection(collection_name)
        data = self._collections.setdefault(collection_name, {})
        shape, dtype = self._load_vectors_shape(collection_name)
        for cid, emb, doc, meta in zip(ids, embeddings, documents, metadatas):
            if emb is None:
                continue
            if hasattr(emb, "toarray"):
                vec = emb.toarray().ravel()
            else:
                vec = np.asarray(emb, dtype=np.float64).ravel()
            if vec is None:
                continue
            if shape is None:
                shape = vec.shape
                dtype = vec.dtype
            data[cid] = {"id": cid, "embedding": vec, "document": doc, "metadata": meta or {}}
        self._save_collection(collection_name)
        logger.info("Added %d vectors to collection %s (total %d)", len(ids), collection_name, len(data))

    def query(
        self,
        collection_name: str,
        query_embedding,
        n_results: int = 5,
        where: Optional[Dict[str, Any]] = None,
        where_document: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, List]:
        """Semantic similarity query with optional metadata filtering.

        Returns dict with ids, documents, metadatas, distances (lists).
        """
        self._load_collection(collection_name)
        data = self._collections.get(collection_name, {})
        if hasattr(query_embedding, "toarray"):
            q = query_embedding.toarray().ravel()
        else:
            q = np.asarray(query_embedding, dtype=np.float64).ravel()

        results = {"ids": [], "documents": [], "metadatas": [], "distances": []}
        if not data:
            return results

        candidates = []
        for cid, entry in data.items():
            meta = entry.get("metadata", {})
            if where and not all(meta.get(k) == v for k, v in where.items()):
                continue
            if where_document:
                doc_text = entry.get("document", "")
                if not all(term.lower() in doc_text.lower() for term in where_document.get("$contains", [])):
                    continue
            candidates.append((cid, entry))

        if not candidates:
            return results

        vecs = np.stack([e["embedding"] for _, e in candidates])
        norms = np.linalg.norm(vecs, axis=1)
        qnorm = np.linalg.norm(q)
        if qnorm == 0:
            sims = np.zeros(vecs.shape[0])
        else:
            sims = (vecs @ q) / (norms * qnorm)
        order = np.argsort(-sims)[:n_results]
        for idx in order:
            cid, entry = candidates[int(idx)]
            results["ids"].append(cid)
            results["documents"].append(entry["document"])
            results["metadatas"].append(entry["metadata"])
            results["distances"].append(float(1.0 - sims[idx]))
        return results

    def count(self, collection_name: str) -> int:
        self._load_collection(collection_name)
        return len(self._collections.get(collection_name, {}))

    def delete_collection(self, collection_name: str):
        if collection_name in self._collections:
            del self._collections[collection_name]
        self._loaded.pop(collection_name, None)
        for ext in (".json", "_vectors.npy", "_shape.json"):
            p = self.persist_dir / f"{collection_name}{ext}"
            if p.exists():
                p.unlink()
