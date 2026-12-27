"""Pure-Python local TF-IDF style retriever implementing LangChain BaseRetriever."""

from __future__ import annotations

import math
import re
from collections import Counter
from typing import Any

from langchain_core.callbacks import CallbackManagerForRetrieverRun
from langchain_core.documents import Document
from langchain_core.retrievers import BaseRetriever
from pydantic import ConfigDict, Field

from src.rag.knowledge_base import KNOWLEDGE_BASE_DOCS

_TOKEN_RE = re.compile(r"[a-z0-9\u0900-\u097F]+")
_STOPWORDS = {
    "the", "is", "are", "was", "were", "a", "an", "and", "or", "to", "for", "of",
    "in", "on", "at", "my", "me", "i", "it", "can", "you", "will", "do", "does",
    "what", "how", "much", "hai", "hain", "ka", "ki", "ke", "ko", "mein", "me",
}


def _tokenize(text: str) -> list[str]:
    tokens = _TOKEN_RE.findall((text or "").lower())
    return [t for t in tokens if len(t) > 1 and t not in _STOPWORDS]


class LocalFAQRetriever(BaseRetriever):
    """Lightweight local retriever using TF-IDF cosine similarity (no paid embeddings)."""

    model_config = ConfigDict(arbitrary_types_allowed=True)

    documents: list[Document] = Field(default_factory=lambda: list(KNOWLEDGE_BASE_DOCS))
    k: int = 3
    min_score: float = 0.15

    def _compute_idf(self, tokenized_docs: list[list[str]]) -> dict[str, float]:
        n = len(tokenized_docs)
        df: Counter[str] = Counter()
        for doc_tokens in tokenized_docs:
            for token in set(doc_tokens):
                df[token] += 1
        return {term: math.log((n + 1) / (count + 1)) + 1.0 for term, count in df.items()}

    def _tfidf_vector(self, tokens: list[str], idf: dict[str, float]) -> dict[str, float]:
        tf = Counter(tokens)
        return {term: count * idf.get(term, 1.0) for term, count in tf.items()}

    @staticmethod
    def _cosine(vec_a: dict[str, float], vec_b: dict[str, float]) -> float:
        if not vec_a or not vec_b:
            return 0.0
        common = set(vec_a) & set(vec_b)
        num = sum(vec_a[t] * vec_b[t] for t in common)
        norm_a = math.sqrt(sum(v * v for v in vec_a.values()))
        norm_b = math.sqrt(sum(v * v for v in vec_b.values()))
        if norm_a == 0.0 or norm_b == 0.0:
            return 0.0
        return num / (norm_a * norm_b)

    def retrieve_with_scores(self, query: str) -> list[tuple[Document, float]]:
        q_tokens = _tokenize(query)
        if not q_tokens:
            return []
        tokenized_docs = [_tokenize(d.page_content) for d in self.documents]
        idf = self._compute_idf(tokenized_docs)
        q_vec = self._tfidf_vector(q_tokens, idf)

        scored: list[tuple[Document, float]] = []
        for doc, d_tokens in zip(self.documents, tokenized_docs):
            d_vec = self._tfidf_vector(d_tokens, idf)
            score = self._cosine(q_vec, d_vec)
            if score >= self.min_score:
                scored.append((doc, score))

        scored.sort(key=lambda item: item[1], reverse=True)
        return scored[: self.k]

    def _get_relevant_documents(
        self,
        query: str,
        *,
        run_manager: CallbackManagerForRetrieverRun,
    ) -> list[Document]:
        return [doc for doc, _ in self.retrieve_with_scores(query)]
