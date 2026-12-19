"""Flask app for the retrieval QA demo."""

from __future__ import annotations

import os
from pathlib import Path

from flask import Flask, jsonify, render_template, request

from rag.data import load_documents
from rag.pipeline import RAGPipeline
from rag.retriever import HybridRRFRetriever

BASE_DIR = Path(__file__).resolve().parent
app = Flask(__name__)
app.json.ensure_ascii = False

_documents = load_documents(BASE_DIR / "data" / "corpus.json")
_pipeline = RAGPipeline(HybridRRFRetriever(_documents), threshold=0.52, top_k=3)

EXAMPLE_QUESTIONS = [
    "大模型幻觉的来源分为哪四类？",
    "RAG 最早由哪位学者系统提出？",
    "GraphRAG 适合回答哪类问题？",
    "BM25 检索有什么优点？",
    "GraphRAG 支持哪些图数据库？",
]


@app.get("/")
def index():
    query = request.args.get("q", "").strip()
    result = _pipeline.answer(query) if query else None
    return render_template(
        "index.html",
        query=query,
        result=result,
        examples=EXAMPLE_QUESTIONS,
        document_count=len(_documents),
    )


@app.get("/api/ask")
def api_ask():
    query = request.args.get("q", "").strip()
    if not query:
        return jsonify({"error": "缺少参数 q"}), 400
    result = _pipeline.answer(query)
    return jsonify(
        {
            "query": result.query,
            "answer": result.answer,
            "answered": result.answered,
            "confidence": result.confidence,
            "threshold": result.threshold,
            "citations": [
                {
                    "id": item.document.id,
                    "title": item.document.title,
                    "text": item.document.text,
                    "score": item.normalized_score,
                }
                for item in result.citations
            ],
        }
    )


@app.get("/health")
def health():
    return jsonify({"status": "ok", "documents": len(_documents)})


if __name__ == "__main__":
    port = int(os.environ.get("PORT", "5000"))
    app.run(host="127.0.0.1", port=port, debug=False)
