"""Vector index backends (FAISS and ChromaDB) for semantic similarity search."""

from __future__ import annotations

import uuid
from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import Any

import chromadb
import faiss
import numpy as np

from src.data_loader import DocumentRecord


@dataclass(frozen=True)
class RetrievedChunk:
    """Search result returned by a vector store."""

    rank: int
    doc_id: str
    text: str
    score: float
    metadata: dict[str, Any]


class BaseVectorStore(ABC):
    """Unified interface for vector similarity search backends."""

    backend_name: str

    @abstractmethod
    def build(self, documents: list[DocumentRecord], embeddings: np.ndarray) -> None:
        """Populate the vector index with documents and their normalized embeddings."""

    @abstractmethod
    def search(self, query_embedding: np.ndarray, top_k: int = 4) -> list[RetrievedChunk]:
        """Return the top-k most similar documents ranked by cosine similarity."""


class FAISSVectorStore(BaseVectorStore):
    """Exact cosine-similarity index powered by FAISS IndexFlatIP."""

    backend_name = "FAISS"

    def __init__(self) -> None:
        self._index: faiss.IndexFlatIP | None = None
        self._documents: list[DocumentRecord] = []

    def build(self, documents: list[DocumentRecord], embeddings: np.ndarray) -> None:
        if len(documents) != len(embeddings):
            raise ValueError("Number of documents must match number of embedding rows.")
        if len(documents) == 0:
            raise ValueError("Cannot build a vector index from zero documents.")

        vectors = np.ascontiguousarray(embeddings, dtype=np.float32)
        index = faiss.IndexFlatIP(vectors.shape[1])
        index.add(vectors)
        self._index = index
        self._documents = list(documents)

    def search(self, query_embedding: np.ndarray, top_k: int = 4) -> list[RetrievedChunk]:
        if self._index is None:
            raise RuntimeError("FAISS index has not been built yet.")
        k = min(max(1, top_k), len(self._documents))
        query_vec = np.ascontiguousarray(query_embedding, dtype=np.float32)
        if query_vec.ndim == 1:
            query_vec = query_vec.reshape(1, -1)

        scores, indices = self._index.search(query_vec, k)
        results: list[RetrievedChunk] = []
        for rank, (score, idx) in enumerate(zip(scores[0], indices[0]), start=1):
            if idx < 0:
                continue
            doc = self._documents[int(idx)]
            results.append(
                RetrievedChunk(
                    rank=rank,
                    doc_id=doc.doc_id,
                    text=doc.text,
                    score=float(score),
                    metadata=doc.metadata,
                )
            )
        return results


class ChromaVectorStore(BaseVectorStore):
    """In-memory ChromaDB vector store configured for cosine similarity."""

    backend_name = "ChromaDB"

    def __init__(self, collection_name: str | None = None) -> None:
        self._client = chromadb.EphemeralClient()
        self._collection_name = collection_name or f"rag_docs_{uuid.uuid4().hex[:8]}"
        self._collection = None
        self._doc_count = 0

    def build(self, documents: list[DocumentRecord], embeddings: np.ndarray) -> None:
        if len(documents) != len(embeddings):
            raise ValueError("Number of documents must match number of embedding rows.")
        if len(documents) == 0:
            raise ValueError("Cannot build a vector index from zero documents.")

        try:
            self._client.delete_collection(self._collection_name)
        except Exception:
            pass

        self._collection = self._client.create_collection(
            name=self._collection_name,
            metadata={"hnsw:space": "cosine"},
        )

        # Chroma metadata values must be primitives (str, int, float, bool)
        metadatas = [
            {
                k: (v if isinstance(v, (str, int, float, bool)) else str(v))
                for k, v in doc.metadata.items()
            }
            for doc in documents
        ]
        # Ensure unique IDs even if a custom dataset has duplicate ID strings
        ids = [f"{i}_{doc.doc_id}" for i, doc in enumerate(documents)]

        self._collection.add(
            ids=ids,
            embeddings=embeddings.tolist(),
            documents=[doc.text for doc in documents],
            metadatas=metadatas,
        )
        self._doc_count = len(documents)

    def search(self, query_embedding: np.ndarray, top_k: int = 4) -> list[RetrievedChunk]:
        if self._collection is None:
            raise RuntimeError("ChromaDB collection has not been built yet.")
        k = min(max(1, top_k), self._doc_count)
        query_vec = np.asarray(query_embedding, dtype=np.float32)
        if query_vec.ndim == 2:
            query_list = query_vec[0].tolist()
        else:
            query_list = query_vec.tolist()

        res = self._collection.query(
            query_embeddings=[query_list],
            n_results=k,
            include=["documents", "metadatas", "distances"],
        )

        docs = res.get("documents", [[]])[0]
        metas = res.get("metadatas", [[]])[0]
        dists = res.get("distances", [[]])[0]

        results: list[RetrievedChunk] = []
        for rank, (text, meta, dist) in enumerate(zip(docs, metas, dists), start=1):
            meta_dict = dict(meta or {})
            doc_id = str(meta_dict.get("_doc_id", f"DOC-{rank}"))
            similarity = 1.0 - float(dist)
            results.append(
                RetrievedChunk(
                    rank=rank,
                    doc_id=doc_id,
                    text=text,
                    score=similarity,
                    metadata=meta_dict,
                )
            )
        return results


def create_vector_store(backend: str) -> BaseVectorStore:
    """Instantiate a vector store backend ('FAISS' or 'ChromaDB')."""
    normalized = backend.strip().lower()
    if normalized == "faiss":
        return FAISSVectorStore()
    if normalized in {"chroma", "chromadb"}:
        return ChromaVectorStore()
    raise ValueError(f"Unsupported vector store backend '{backend}'. Choose 'FAISS' or 'ChromaDB'.")
