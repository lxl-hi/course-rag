"""Sparse retrievers used by the retrieval QA prototype.

The implementation intentionally avoids third-party retrieval libraries so the
whole demo can be read in one sitting. Each retriever exposes the same small
interface: ``search(query, top_k)`` returns ranked ``RetrievalResult`` objects.
"""

from __future__ import annotations

import math
from collections import Counter
from dataclasses import dataclass

from .data import Document, tokenize


@dataclass(frozen=True)
class RetrievalResult:
    document: Document
    score: float
    normalized_score: float
    rank: int


class BaseRetriever:
    name = "base"

    def __init__(self, documents: list[Document]):
        if not documents:
            raise ValueError("documents must not be empty")
        self.documents = documents
        self.doc_tokens = [tokenize(doc.full_text) for doc in documents]

    def search(self, query: str, top_k: int = 3) -> list[RetrievalResult]:
        raise NotImplementedError

    def _pack(self, scores: list[float], top_k: int) -> list[RetrievalResult]:
        order = sorted(range(len(self.documents)), key=lambda i: (-scores[i], i))[:top_k]
        return [
            RetrievalResult(
                document=self.documents[index],
                score=float(scores[index]),
                normalized_score=self.normalize_score(scores[index]),
                rank=rank,
            )
            for rank, index in enumerate(order, start=1)
        ]

    def normalize_score(self, score: float) -> float:
        return max(0.0, min(1.0, float(score)))


class TfidfRetriever(BaseRetriever):
    name = "TF-IDF"

    def __init__(self, documents: list[Document]):
        super().__init__(documents)
        self.vocabulary = sorted({token for tokens in self.doc_tokens for token in tokens})
        self.index = {token: i for i, token in enumerate(self.vocabulary)}
        self.idf = self._compute_idf()
        self.doc_vectors = [self._vectorize(tokens) for tokens in self.doc_tokens]

    def _compute_idf(self) -> dict[str, float]:
        document_frequency = Counter(
            token for tokens in self.doc_tokens for token in set(tokens)
        )
        total = len(self.doc_tokens)
        return {
            token: math.log((total + 1) / (document_frequency[token] + 1)) + 1.0
            for token in self.vocabulary
        }

    def _vectorize(self, tokens: list[str]) -> dict[int, float]:
        counts = Counter(tokens)
        vector: dict[int, float] = {}
        for token, count in counts.items():
            if token not in self.index:
                continue
            weight = (1.0 + math.log(count)) * self.idf[token]
            vector[self.index[token]] = weight
        norm = math.sqrt(sum(value * value for value in vector.values()))
        if norm > 0:
            for index in vector:
                vector[index] /= norm
        return vector

    def search(self, query: str, top_k: int = 3) -> list[RetrievalResult]:
        query_vector = self._vectorize(tokenize(query))
        scores: list[float] = []
        for document_vector in self.doc_vectors:
            if not query_vector or not document_vector:
                scores.append(0.0)
                continue
            # Iterate over the shorter vector.
            if len(query_vector) <= len(document_vector):
                score = sum(
                    weight * document_vector.get(index, 0.0)
                    for index, weight in query_vector.items()
                )
            else:
                score = sum(
                    weight * query_vector.get(index, 0.0)
                    for index, weight in document_vector.items()
                )
            scores.append(score)
        return self._pack(scores, top_k)


class BM25Retriever(BaseRetriever):
    name = "BM25"

    def __init__(self, documents: list[Document], k1: float = 1.5, b: float = 0.75):
        super().__init__(documents)
        self.k1 = k1
        self.b = b
        self.average_length = sum(len(tokens) for tokens in self.doc_tokens) / len(
            self.doc_tokens
        )
        self.document_frequency = Counter(
            token for tokens in self.doc_tokens for token in set(tokens)
        )
        self.idf = self._compute_idf()

    def _compute_idf(self) -> dict[str, float]:
        total = len(self.doc_tokens)
        idf = {}
        for token, frequency in self.document_frequency.items():
            idf[token] = math.log(
                1.0 + (total - frequency + 0.5) / (frequency + 0.5)
            )
        return idf

    def search(self, query: str, top_k: int = 3) -> list[RetrievalResult]:
        query_tokens = tokenize(query)
        query_counts = Counter(query_tokens)
        scores: list[float] = []
        for tokens, document in zip(self.doc_tokens, self.documents):
            counts = Counter(tokens)
            length = len(tokens)
            score = 0.0
            for token, query_frequency in query_counts.items():
                if token not in counts:
                    continue
                term_frequency = counts[token]
                denominator = term_frequency + self.k1 * (
                    1 - self.b + self.b * length / max(1.0, self.average_length)
                )
                score += (
                    self.idf.get(token, 0.0)
                    * term_frequency
                    * (self.k1 + 1)
                    / denominator
                    * query_frequency
                )
            scores.append(score)
        return self._pack(scores, top_k)

    def normalize_score(self, score: float) -> float:
        # Only used for display and a small confidence term. The smooth mapping
        # keeps the score readable without claiming a probabilistic meaning.
        return float(score / (score + 6.0)) if score > 0 else 0.0


class HybridRRFRetriever(BaseRetriever):
    """Fuse BM25 and TF-IDF rankings with reciprocal rank fusion."""

    name = "BM25 + TF-IDF (RRF)"

    def __init__(
        self,
        documents: list[Document],
        rrf_k: int = 60,
        bm25: BM25Retriever | None = None,
        tfidf: TfidfRetriever | None = None,
    ):
        super().__init__(documents)
        self.rrf_k = rrf_k
        self.bm25 = bm25 or BM25Retriever(documents)
        self.tfidf = tfidf or TfidfRetriever(documents)

    def search(self, query: str, top_k: int = 3) -> list[RetrievalResult]:
        # Retrieve the full ranking from both systems so that fusion is not
        # affected by an arbitrary truncation point.
        bm25_ranking = self.bm25.search(query, top_k=len(self.documents))
        tfidf_ranking = self.tfidf.search(query, top_k=len(self.documents))
        scores = [0.0] * len(self.documents)
        doc_positions = {doc.id: i for i, doc in enumerate(self.documents)}

        for ranking in (bm25_ranking, tfidf_ranking):
            for result in ranking:
                scores[doc_positions[result.document.id]] += 1.0 / (
                    self.rrf_k + result.rank
                )

        return self._pack(scores, top_k)

    def normalize_score(self, score: float) -> float:
        # The maximum possible item appears at rank 1 in both lists.
        maximum = 2.0 / (self.rrf_k + 1.0)
        return max(0.0, min(1.0, score / maximum))


def build_retriever(name: str, documents: list[Document]) -> BaseRetriever:
    key = name.lower().replace("-", "").replace("_", "").replace(" ", "")
    if key in {"tfidf"}:
        return TfidfRetriever(documents)
    if key in {"bm25"}:
        return BM25Retriever(documents)
    if key in {"hybrid", "rrf", "hybridrrf"}:
        return HybridRRFRetriever(documents)
    raise ValueError(f"unknown retriever: {name}")
