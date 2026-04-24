from __future__ import annotations

import threading
import uuid
from dataclasses import dataclass
from pathlib import Path
from typing import Sequence

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer

from app.rag import config
from app.rag.chunking import chunk_text
from app.rag.llm import GeneratedAnswer, GroqClient
from app.rag.loaders import load_text_from_path


@dataclass
class RetrievedChunk:
    score: float
    relevance: float
    doc_id: str
    file_name: str
    chunk_index: int
    text: str


class FusionRAGEngine:
    def __init__(self) -> None:
        self.lock = threading.Lock()
        self.documents: list[dict] = []
        self.chunks: list[dict] = []
        self.vectorizer = TfidfVectorizer(stop_words="english", ngram_range=(1, 2))
        self.sparse_matrix = None
        self.encoder = None
        self.dense_matrix: np.ndarray | None = None
        self.dense_backend: str | None = None
        self.llm = GroqClient()

    def _load_encoder(self):
        try:
            from sentence_transformers import SentenceTransformer

            return SentenceTransformer("all-MiniLM-L6-v2", local_files_only=True)
        except Exception:
            return None

    def add_file(self, path: Path) -> dict:
        text = load_text_from_path(path)
        if not text.strip():
            raise ValueError(f"{path.name} did not contain extractable text.")
        pieces = chunk_text(text, chunk_size=config.CHUNK_SIZE, overlap=config.CHUNK_OVERLAP)
        if not pieces:
            raise ValueError(f"{path.name} did not produce usable chunks.")

        doc_id = str(uuid.uuid4())
        document = {"id": doc_id, "file_name": path.name, "path": str(path), "chunk_count": len(pieces)}
        chunk_rows = [
            {"doc_id": doc_id, "file_name": path.name, "chunk_index": idx, "text": piece}
            for idx, piece in enumerate(pieces)
        ]

        with self.lock:
            self.documents.append(document)
            self.chunks.extend(chunk_rows)
            self._rebuild_indexes()
        return document

    def _rebuild_indexes(self) -> None:
        corpus = [chunk["text"] for chunk in self.chunks]
        if not corpus:
            self.sparse_matrix = None
            self.dense_matrix = None
            self.dense_backend = None
            return
        self.sparse_matrix = self.vectorizer.fit_transform(corpus)
        openai_embeddings = self.llm.embed_texts(corpus)
        if openai_embeddings:
            matrix = np.asarray(openai_embeddings, dtype=float)
            norms = np.linalg.norm(matrix, axis=1, keepdims=True)
            self.dense_matrix = matrix / np.clip(norms, 1e-12, None)
            self.dense_backend = "openai"
            return
        if self.encoder is None:
            self.encoder = self._load_encoder()
        if self.encoder:
            embeddings = self.encoder.encode(corpus, normalize_embeddings=True)
            self.dense_matrix = np.asarray(embeddings)
            self.dense_backend = "local"
        else:
            self.dense_matrix = None
            self.dense_backend = None

    def stats(self) -> dict:
        with self.lock:
            return {
                "document_count": len(self.documents),
                "chunk_count": len(self.chunks),
                "semantic_search": bool(self.dense_matrix is not None),
            }

    def retrieve(self, question: str, history: Sequence[dict]) -> tuple[list[RetrievedChunk], list[str]]:
        with self.lock:
            if not self.chunks or self.sparse_matrix is None:
                return [], [question]
            queries = self.llm.expand_queries(question, history)
            fused_scores = np.zeros(len(self.chunks), dtype=float)
            sparse_scores = np.zeros(len(self.chunks), dtype=float)
            dense_scores = np.zeros(len(self.chunks), dtype=float)
            for query in queries:
                query_sparse_scores, sparse_rank = self._rank_sparse(query)
                sparse_scores = np.maximum(sparse_scores, query_sparse_scores)
                fused_scores += self._rrf(sparse_rank)

                dense_result = self._rank_dense(query)
                if dense_result is not None:
                    query_dense_scores, dense_rank = dense_result
                    dense_scores = np.maximum(dense_scores, query_dense_scores)
                    fused_scores += self._rrf(dense_rank)

            top_indices = np.argsort(fused_scores)[::-1][: config.MAX_CONTEXT_CHUNKS]
            combined_relevance = np.maximum(sparse_scores, dense_scores)
            results = []
            for idx in top_indices:
                score = float(fused_scores[idx])
                relevance = float(combined_relevance[idx])
                if score <= 0 or relevance < config.MIN_RELEVANCE_SCORE:
                    continue
                chunk = self.chunks[int(idx)]
                results.append(
                    RetrievedChunk(
                        score=score,
                        relevance=relevance,
                        doc_id=chunk["doc_id"],
                        file_name=chunk["file_name"],
                        chunk_index=chunk["chunk_index"],
                        text=chunk["text"],
                    )
                )
            if not results:
                return [], queries
            if results[0].relevance < config.MIN_TOP_SCORE:
                return [], queries
            return results, queries

    def answer(self, question: str, history: Sequence[dict]) -> tuple[GeneratedAnswer, list[RetrievedChunk], list[str]]:
        retrieved, queries = self.retrieve(question, history)
        context_parts = []
        for item in retrieved:
            context_parts.append(f"[{item.file_name} | chunk {item.chunk_index}]\n{item.text}")
        context = "\n\n".join(context_parts)
        answer = self.llm.answer_question(question=question, history=history, context=context)
        return answer, retrieved, queries

    def _rank_sparse(self, query: str) -> tuple[np.ndarray, np.ndarray]:
        query_vec = self.vectorizer.transform([query])
        scores = (self.sparse_matrix @ query_vec.T).toarray().ravel()
        return scores, np.argsort(scores)[::-1]

    def _rank_dense(self, query: str) -> tuple[np.ndarray, np.ndarray] | None:
        if self.dense_matrix is None or self.dense_backend is None:
            return None
        if self.dense_backend == "openai":
            query_embeddings = self.llm.embed_texts([query])
            if not query_embeddings:
                return None
            query_vec = np.asarray(query_embeddings[0], dtype=float)
            query_vec = query_vec / max(np.linalg.norm(query_vec), 1e-12)
            scores = self.dense_matrix @ query_vec
            return scores, np.argsort(scores)[::-1]
        if self.encoder is None:
            return None
        query_vec = self.encoder.encode([query], normalize_embeddings=True)
        scores = self.dense_matrix @ np.asarray(query_vec[0])
        return scores, np.argsort(scores)[::-1]

    @staticmethod
    def _rrf(ranking: np.ndarray, k: int = 60) -> np.ndarray:
        scores = np.zeros(len(ranking), dtype=float)
        for position, idx in enumerate(ranking, start=1):
            scores[int(idx)] += 1.0 / (k + position)
        return scores
