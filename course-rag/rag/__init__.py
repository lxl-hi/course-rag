"""Small, dependency-light RAG prototype for the course paper."""

from .data import load_documents, load_questions
from .pipeline import PipelineResult, RAGPipeline
from .retriever import (
    BM25Retriever,
    HybridRRFRetriever,
    TfidfRetriever,
    build_retriever,
)

__all__ = [
    "BM25Retriever",
    "HybridRRFRetriever",
    "PipelineResult",
    "RAGPipeline",
    "TfidfRetriever",
    "build_retriever",
    "load_documents",
    "load_questions",
]
