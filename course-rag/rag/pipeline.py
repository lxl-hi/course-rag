"""End-to-end RAG demo pipeline: retrieve, select evidence, gate, answer."""

from __future__ import annotations

from dataclasses import dataclass

from .answerer import evidence_confidence, select_answer_sentence
from .data import Document
from .retriever import BaseRetriever, RetrievalResult


@dataclass(frozen=True)
class PipelineResult:
    query: str
    answer: str
    answered: bool
    confidence: float
    threshold: float
    citations: list[RetrievalResult]
    used_document: Document | None
    reason: str


class RAGPipeline:
    def __init__(
        self,
        retriever: BaseRetriever,
        threshold: float = 0.52,
        top_k: int = 3,
    ):
        self.retriever = retriever
        self.threshold = threshold
        self.top_k = top_k

    def answer(self, query: str) -> PipelineResult:
        query = query.strip()
        if not query:
            return PipelineResult(
                query=query,
                answer="请输入问题。",
                answered=False,
                confidence=0.0,
                threshold=self.threshold,
                citations=[],
                used_document=None,
                reason="空问题",
            )

        citations = self.retriever.search(query, top_k=self.top_k)
        if not citations:
            return PipelineResult(
                query=query,
                answer="知识库中没有检索到相关材料，系统选择不回答。",
                answered=False,
                confidence=0.0,
                threshold=self.threshold,
                citations=[],
                used_document=None,
                reason="没有检索结果",
            )

        top = citations[0]
        candidate = select_answer_sentence(query, top.document)
        confidence = evidence_confidence(
            query,
            top.document,
            candidate.sentence,
            top.normalized_score,
        )

        if confidence < self.threshold:
            return PipelineResult(
                query=query,
                answer=(
                    "检索到的证据不足以支持回答，系统已拒绝生成结论。"
                    "这不等于知识库中一定没有答案，也可能是问题表述或文档切分"
                    "造成的召回不足。"
                ),
                answered=False,
                confidence=confidence,
                threshold=self.threshold,
                citations=citations,
                used_document=top.document,
                reason="证据置信度低于阈值",
            )

        answer = candidate.sentence or "检索到相关段落，但未能提取出完整句子。"
        return PipelineResult(
            query=query,
            answer=answer,
            answered=True,
            confidence=confidence,
            threshold=self.threshold,
            citations=citations,
            used_document=top.document,
            reason="证据覆盖度达到阈值",
        )
