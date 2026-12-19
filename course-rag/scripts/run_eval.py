"""Run retrieval and answer-level evaluation for the course prototype."""

from __future__ import annotations

import argparse
import json
import sys
from dataclasses import asdict, dataclass
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from rag.data import (  # noqa: E402
    Document,
    load_documents,
    load_questions,
    split_sentences,
)
from rag.pipeline import RAGPipeline  # noqa: E402
from rag.retriever import (  # noqa: E402
    BaseRetriever,
    BM25Retriever,
    HybridRRFRetriever,
    TfidfRetriever,
)


@dataclass
class QuestionOutcome:
    id: str
    question: str
    answerable: bool
    confidence: float
    answered: bool
    cited_doc: str | None
    answer: str
    correct: bool
    citation_correct: bool


def first_sentence(document: Document) -> str:
    sentences = split_sentences(document.text)
    return sentences[0] if sentences else ""


def retrieval_metrics(
    retriever: BaseRetriever, questions: list[dict]
) -> dict[str, float]:
    answerable = [q for q in questions if q["answerable"]]
    hit_at_1 = 0
    hit_at_3 = 0
    reciprocal_rank = 0.0

    for question in answerable:
        results = retriever.search(question["question"], top_k=3)
        ids = [result.document.id for result in results]
        if question["gold_doc"] in ids:
            rank = ids.index(question["gold_doc"]) + 1
            if rank == 1:
                hit_at_1 += 1
            hit_at_3 += 1
            reciprocal_rank += 1.0 / rank

    total = max(1, len(answerable))
    return {
        "hit_at_1": hit_at_1 / total,
        "hit_at_3": hit_at_3 / total,
        "mrr": reciprocal_rank / total,
    }


def evaluate_pipeline(
    questions: list[dict],
    retriever: BaseRetriever,
    threshold: float,
) -> tuple[list[QuestionOutcome], dict[str, float]]:
    pipeline = RAGPipeline(retriever=retriever, threshold=threshold, top_k=3)
    outcomes: list[QuestionOutcome] = []

    for question in questions:
        result = pipeline.answer(question["question"])
        cited_doc = result.citations[0].document.id if result.citations else None
        if question["answerable"]:
            citation_correct = cited_doc == question["gold_doc"]
            correct = bool(
                result.answered
                and citation_correct
                and question["key_phrase"].lower() in result.answer.lower()
            )
        else:
            citation_correct = False
            correct = not result.answered

        outcomes.append(
            QuestionOutcome(
                id=question["id"],
                question=question["question"],
                answerable=question["answerable"],
                confidence=result.confidence,
                answered=result.answered,
                cited_doc=cited_doc,
                answer=result.answer,
                correct=correct,
                citation_correct=citation_correct,
            )
        )

    answerable = [item for item in outcomes if item.answerable]
    unanswerable = [item for item in outcomes if not item.answerable]
    answered_answerable = [item for item in answerable if item.answered]

    metrics = {
        "answer_accuracy": sum(item.correct for item in answerable)
        / max(1, len(answerable)),
        "citation_accuracy": sum(item.citation_correct for item in answered_answerable)
        / max(1, len(answered_answerable)),
        "refusal_rate": sum(not item.answered for item in unanswerable)
        / max(1, len(unanswerable)),
        "overall_accuracy": sum(item.correct for item in outcomes)
        / max(1, len(outcomes)),
    }
    return outcomes, metrics


def evaluate_naive(
    questions: list[dict], retriever: BaseRetriever
) -> tuple[list[QuestionOutcome], dict[str, float]]:
    """No-gate baseline: use rank-1 passage and its first sentence."""

    outcomes: list[QuestionOutcome] = []
    for question in questions:
        results = retriever.search(question["question"], top_k=1)
        top = results[0] if results else None
        answer = first_sentence(top.document) if top else ""
        cited = top.document.id if top else None
        if question["answerable"]:
            citation_correct = cited == question["gold_doc"]
            correct = bool(
                citation_correct
                and question["key_phrase"].lower() in answer.lower()
            )
        else:
            citation_correct = False
            correct = False
        outcomes.append(
            QuestionOutcome(
                id=question["id"],
                question=question["question"],
                answerable=question["answerable"],
                confidence=0.0,
                answered=True,
                cited_doc=cited,
                answer=answer,
                correct=correct,
                citation_correct=citation_correct,
            )
        )

    answerable = [item for item in outcomes if item.answerable]
    unanswerable = [item for item in outcomes if not item.answerable]
    metrics = {
        "answer_accuracy": sum(item.correct for item in answerable)
        / max(1, len(answerable)),
        "citation_accuracy": sum(item.citation_correct for item in answerable)
        / max(1, len(answerable)),
        "refusal_rate": 0.0,
        "overall_accuracy": sum(item.correct for item in outcomes)
        / max(1, len(outcomes)),
    }
    return outcomes, metrics


def percentage(value: float) -> str:
    return f"{value * 100:.1f}%"


def write_markdown(
    path: Path,
    split: str,
    threshold: float,
    retrieval: dict[str, dict[str, float]],
    naive_metrics: dict[str, float],
    gated_metrics: dict[str, float],
    dev_stats: dict[str, float],
    count_info: dict[str, int],
) -> None:
    lines = [
        "# 实验记录",
        "",
        f"- 运行时间：{datetime.now().strftime('%Y-%m-%d %H:%M:%S')}",
        f"- 评测划分：{split}",
        f"- 可回答问题数：{count_info['answerable']}",
        f"- 不可回答问题数：{count_info['unanswerable']}",
        f"- 证据门控阈值：{threshold:.2f}",
        "",
        "## 1. 检索结果",
        "",
        "| 检索器 | Hit@1 | Hit@3 | MRR |",
        "| --- | ---: | ---: | ---: |",
    ]
    for name, metrics in retrieval.items():
        lines.append(
            f"| {name} | {percentage(metrics['hit_at_1'])} | "
            f"{percentage(metrics['hit_at_3'])} | {metrics['mrr']:.3f} |"
        )

    lines.extend(
        [
            "",
            "## 2. 端到端回答结果",
            "",
            "| 系统 | 可回答问题准确率 | 引用准确率 | 不可回答问题拒答率 | 总体准确率 |",
            "| --- | ---: | ---: | ---: | ---: |",
            f"| 无门控 RAG 基线 | {percentage(naive_metrics['answer_accuracy'])} | "
            f"{percentage(naive_metrics['citation_accuracy'])} | "
            f"{percentage(naive_metrics['refusal_rate'])} | "
            f"{percentage(naive_metrics['overall_accuracy'])} |",
            f"| 本文证据门控 RAG | {percentage(gated_metrics['answer_accuracy'])} | "
            f"{percentage(gated_metrics['citation_accuracy'])} | "
            f"{percentage(gated_metrics['refusal_rate'])} | "
            f"{percentage(gated_metrics['overall_accuracy'])} |",
            "",
            "准确率按“问题可回答、引用正确且回答包含人工标注关键词”计算；"
            "不可回答问题拒答率单独统计；总体准确率同时计入可回答问题与不可回答问题。",
            "",
            "## 3. 阈值选取依据（开发集）",
            "",
            f"- 可回答问题的最低证据置信度：{dev_stats['min_answerable']:.3f}",
            f"- 不可回答问题的最高证据置信度：{dev_stats['max_unanswerable']:.3f}",
            f"- 固定阈值：{threshold:.2f}",
            "",
            "开发集只用于观察置信度分布和确定阈值，最终结果在测试集上统计。",
            "",
        ]
    )
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines), encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--split", choices=["dev", "test", "all"], default="test")
    parser.add_argument("--threshold", type=float, default=0.52)
    parser.add_argument("--output", default=str(ROOT / "docs" / "evaluation.md"))
    parser.add_argument("--json-output", default=str(ROOT / "docs" / "evaluation.json"))
    args = parser.parse_args()

    documents = load_documents()
    questions = load_questions()
    selected = questions if args.split == "all" else [
        q for q in questions if q["split"] == args.split
    ]
    dev_questions = [q for q in questions if q["split"] == "dev"]

    bm25 = BM25Retriever(documents)
    tfidf = TfidfRetriever(documents)
    hybrid = HybridRRFRetriever(documents)

    retrieval = {
        "TF-IDF": retrieval_metrics(tfidf, selected),
        "BM25": retrieval_metrics(bm25, selected),
        "混合检索（BM25 + TF-IDF，RRF）": retrieval_metrics(hybrid, selected),
    }

    naive_outcomes, naive_metrics = evaluate_naive(selected, hybrid)
    gated_outcomes, gated_metrics = evaluate_pipeline(selected, hybrid, args.threshold)

    dev_outcomes, _ = evaluate_pipeline(dev_questions, hybrid, args.threshold)
    dev_stats = {
        "min_answerable": min(
            item.confidence for item in dev_outcomes if item.answerable
        ),
        "max_unanswerable": max(
            item.confidence for item in dev_outcomes if not item.answerable
        ),
    }

    count_info = {
        "answerable": sum(1 for q in selected if q["answerable"]),
        "unanswerable": sum(1 for q in selected if not q["answerable"]),
    }

    write_markdown(
        Path(args.output),
        args.split,
        args.threshold,
        retrieval,
        naive_metrics,
        gated_metrics,
        dev_stats,
        count_info,
    )

    details = {
        "run_at": datetime.now().isoformat(timespec="seconds"),
        "split": args.split,
        "threshold": args.threshold,
        "counts": count_info,
        "retrieval": retrieval,
        "naive": naive_metrics,
        "gated": gated_metrics,
        "dev_stats": dev_stats,
        "naive_outcomes": [asdict(item) for item in naive_outcomes],
        "gated_outcomes": [asdict(item) for item in gated_outcomes],
    }
    json_path = Path(args.json_output)
    json_path.parent.mkdir(parents=True, exist_ok=True)
    json_path.write_text(
        json.dumps(details, ensure_ascii=False, indent=2), encoding="utf-8"
    )

    print(f"split={args.split}, threshold={args.threshold:.2f}")
    print("retrieval:")
    for name, metrics in retrieval.items():
        print(
            f"  {name}: Hit@1={metrics['hit_at_1']:.3f}, "
            f"Hit@3={metrics['hit_at_3']:.3f}, MRR={metrics['mrr']:.3f}"
        )
    print(f"naive:   {naive_metrics}")
    print(f"gated:   {gated_metrics}")
    print(f"wrote {args.output}")
    print(f"wrote {args.json_output}")


if __name__ == "__main__":
    main()
