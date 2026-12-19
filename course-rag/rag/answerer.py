"""Extractive answer selection and a simple evidence gate."""

from __future__ import annotations

from dataclasses import dataclass

from .data import Document, split_sentences, tokenize


@dataclass(frozen=True)
class AnswerSentence:
    sentence: str
    query_coverage: float
    overlap_count: int


def select_answer_sentence(query: str, document: Document) -> AnswerSentence:
    """Pick the sentence that covers the largest number of query terms."""

    query_tokens = set(tokenize(query))
    sentences = split_sentences(document.text)
    if not sentences:
        return AnswerSentence("", 0.0, 0)

    best_sentence = sentences[0]
    best_score = -1.0
    best_overlap = 0

    # "Why" questions usually need the sentence that states a cause or
    # difficulty, not just the sentence that introduces the topic.
    why_question = any(marker in query for marker in ("为什么", "为何", "原因"))
    causal_markers = ("因为", "由于", "导致", "原因", "较难", "难以", "使得")

    for sentence in sentences:
        sentence_tokens = set(tokenize(sentence))
        overlap = query_tokens & sentence_tokens
        overlap_count = len(overlap)
        score = float(overlap_count)
        if why_question and any(marker in sentence for marker in causal_markers):
            score += 1.0
        # Keeping the first sentence on ties makes the behaviour stable and
        # avoids preferring an accidentally shorter but less informative span.
        if score > best_score:
            best_sentence = sentence
            best_score = score
            best_overlap = overlap_count

    coverage = (
        best_overlap / len(query_tokens) if query_tokens else 0.0
    )
    return AnswerSentence(best_sentence, coverage, best_overlap)


def evidence_confidence(
    query: str,
    document: Document,
    selected_sentence: str,
    retrieval_strength: float,
) -> float:
    """Estimate whether the retrieved passage supports an answer.

    The score combines query coverage in the whole passage, coverage in the
    selected sentence, and the normalized retrieval score. It is a heuristic,
    not a calibrated probability, which is why the paper calls it a
    "confidence score" rather than a probability.
    """

    query_tokens = set(tokenize(query))
    if not query_tokens:
        return 0.0
    document_tokens = set(tokenize(document.full_text))
    sentence_tokens = set(tokenize(selected_sentence))
    passage_coverage = len(query_tokens & document_tokens) / len(query_tokens)
    sentence_coverage = len(query_tokens & sentence_tokens) / len(query_tokens)
    score = (
        0.58 * passage_coverage
        + 0.34 * sentence_coverage
        + 0.08 * max(0.0, min(1.0, retrieval_strength))
    )
    return round(min(1.0, max(0.0, score)), 4)
