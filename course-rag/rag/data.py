"""Data loading and a small amount of text preprocessing shared by all modules."""

from __future__ import annotations

import json
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CORPUS_PATH = ROOT / "data" / "corpus.json"
DEFAULT_QUESTIONS_PATH = ROOT / "data" / "eval_questions.json"


@dataclass(frozen=True)
class Document:
    id: str
    title: str
    text: str

    @property
    def full_text(self) -> str:
        return f"{self.title}。{self.text}"


# A tiny stop-word list is enough for the closed-domain demo. It is deliberately
# conservative: characters such as "可" and "要" are kept because they occur in
# meaningful words like "可靠" and "需要".
_STOP_CHARS = set("的了是在和与及或有哪谁什么吗呢啊请问为多少怎由位者")
_STOP_TOKENS = {
    "什么",
    "如何",
    "哪些",
    "请问",
    "一下",
    "是否",
    "多少",
    "怎么",
    "为什么",
    "可以",
    "通常",
    "主要",
    "包括",
    "以及",
    "一个",
    "这个",
    "那个",
    "有哪",
    "哪一",
    "中的",
    "的是",
    "是什",
    "么是",
    "分为",
    "哪四",
    "四类",
    "学者",
    "核心",
    "做法",
    "可能",
}
_EN_STOPWORDS = {
    "a",
    "an",
    "and",
    "are",
    "as",
    "at",
    "be",
    "by",
    "can",
    "do",
    "does",
    "for",
    "from",
    "how",
    "in",
    "is",
    "it",
    "of",
    "on",
    "or",
    "that",
    "the",
    "this",
    "to",
    "what",
    "when",
    "where",
    "which",
    "who",
    "why",
    "with",
}

_CJK_RE = re.compile(r"[\u4e00-\u9fff]+")
_ALNUM_RE = re.compile(r"[a-z0-9]+")


def tokenize(text: str) -> list[str]:
    """Tokenize Chinese into character bigrams and keep English/number terms.

    A full Chinese word segmenter would be more accurate, but this project has
    no external dependency. Character bigrams work reasonably well on a small,
    domain-specific corpus and make the retrieval step easy to inspect.
    """

    text = text.lower()
    tokens: list[str] = []

    for word in _ALNUM_RE.findall(text):
        if word not in _EN_STOPWORDS and word not in _STOP_CHARS:
            tokens.append(word)

    for chunk in _CJK_RE.findall(text):
        if len(chunk) == 1:
            if chunk not in _STOP_CHARS:
                tokens.append(chunk)
            continue
        for index in range(len(chunk) - 1):
            bigram = chunk[index : index + 2]
            if any(char in _STOP_CHARS for char in bigram):
                continue
            if bigram in _STOP_TOKENS:
                continue
            tokens.append(bigram)

    return tokens


def content_terms(text: str) -> set[str]:
    return set(tokenize(text))


def load_documents(path: Path | str | None = None) -> list[Document]:
    path = Path(path or DEFAULT_CORPUS_PATH)
    raw = json.loads(path.read_text(encoding="utf-8"))
    return [Document(id=item["id"], title=item["title"], text=item["text"]) for item in raw]


def load_questions(path: Path | str | None = None) -> list[dict]:
    path = Path(path or DEFAULT_QUESTIONS_PATH)
    return json.loads(path.read_text(encoding="utf-8"))


def split_sentences(text: str) -> list[str]:
    sentences = re.split(r"(?<=[。！？；])", text.strip())
    return [sentence.strip() for sentence in sentences if sentence.strip()]


def keyword_hit(text: str, keywords: Iterable[str]) -> bool:
    text = text.lower()
    return any(keyword.lower() in text for keyword in keywords)
