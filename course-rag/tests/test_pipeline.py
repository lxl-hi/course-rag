import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from rag.answerer import select_answer_sentence  # noqa: E402
from rag.data import load_documents, tokenize  # noqa: E402
from rag.pipeline import RAGPipeline  # noqa: E402
from rag.retriever import BM25Retriever, HybridRRFRetriever  # noqa: E402


class PipelineTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.documents = load_documents()
        cls.retriever = HybridRRFRetriever(cls.documents)
        cls.pipeline = RAGPipeline(cls.retriever)

    def test_tokenizer_removes_question_words(self):
        tokens = tokenize("什么是物理符号系统假设？")
        self.assertIn("物理", tokens)
        self.assertNotIn("什么", tokens)

    def test_bm25_finds_neural_document(self):
        results = BM25Retriever(self.documents).search(
            "神经网络为什么较难解释？", top_k=3
        )
        self.assertEqual(results[0].document.id, "neural-1")

    def test_why_question_selects_causal_sentence(self):
        document = next(doc for doc in self.documents if doc.id == "neural-1")
        answer = select_answer_sentence("神经网络为什么较难解释？", document)
        self.assertIn("较难解释", answer.sentence)

    def test_pipeline_answers_supported_question(self):
        result = self.pipeline.answer("BM25 检索有什么优点？")
        self.assertTrue(result.answered)
        self.assertIn("训练成本低", result.answer)
        self.assertEqual(result.citations[0].document.id, "retrieval-bm25")

    def test_pipeline_refuses_unsupported_question(self):
        result = self.pipeline.answer("GraphRAG 支持哪些图数据库？")
        self.assertFalse(result.answered)
        self.assertGreaterEqual(result.threshold, 0.0)


if __name__ == "__main__":
    unittest.main()
