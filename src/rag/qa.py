"""Grounded local RAG QA service with strict human handoff for unknown costs/topics."""

from __future__ import annotations

import re
from typing import Any

from pydantic import BaseModel, Field

from src.rag.retriever import LocalFAQRetriever

_PRICE_QUERY_RE = re.compile(
    r"\b(cost|price|charge|charges|fee|fees|rate|how much|estimate|quote|kitna|kharcha|bill|paisa)\b|कितना|चार्ज|कीमत|खर्चा",
    re.IGNORECASE,
)
_QUESTION_RE = re.compile(
    r"(\?|\b(cost|price|charge|fee|warranty|guarantee|payment|upi|cash|card|policy|hours|timing|refund|discount)\b|वारंटी|भुगतान|पेमेंट)",
    re.IGNORECASE,
)
_UNKNOWN_COST_TERMS = (
    "compressor", "pcb", "motherboard", "inverter board", "motor replacement",
    "drum replacement", "magnetron", "coil replacement", "evaporator", "condenser",
    "custom fabrication", "copper pipe", "refund", "legal", "complaint",
    "कंप्रेसर", "मदरबोर्ड", "पीसीबी",
)


class RAGAnswerResult(BaseModel):
    """Structured RAG result guaranteeing grounded-only answers or human handoff."""

    query: str
    answer: str
    grounded: bool = False
    needs_human_handoff: bool = False
    handoff_reason: str | None = None
    is_price_query: bool = False
    sources: list[str] = Field(default_factory=list)
    score: float = 0.0
    metadata: dict[str, Any] = Field(default_factory=dict)


def is_rag_query(text: str | None) -> bool:
    """Return True if the customer utterance contains an FAQ or pricing question."""
    if not text or not text.strip():
        return False
    return bool(_QUESTION_RE.search(text) or _PRICE_QUERY_RE.search(text))


class LocalRAGService:
    """Answers strictly from retrieved mock FAQ/price list docs; hands off unknowns."""

    def __init__(self, retriever: LocalFAQRetriever | None = None, min_score: float = 0.2) -> None:
        self.retriever = retriever or LocalFAQRetriever(min_score=min_score)
        self.min_score = min_score

    def answer(self, query: str) -> RAGAnswerResult:
        cleaned = (query or "").strip()
        lowered = cleaned.lower()
        is_price = bool(_PRICE_QUERY_RE.search(cleaned))

        # Explicitly hand off known unpriced repairs or unsupported policy/legal questions
        if any(term in lowered for term in _UNKNOWN_COST_TERMS):
            return RAGAnswerResult(
                query=cleaned,
                answer=(
                    "I don't have an exact price or policy detail for that request in our verified guide. "
                    "I'm connecting you with a human support agent who can help."
                ),
                grounded=False,
                needs_human_handoff=True,
                handoff_reason="Unknown repair cost or unsupported topic; avoiding price hallucination.",
                is_price_query=is_price,
                sources=[],
                score=0.0,
            )

        hits = self.retriever.retrieve_with_scores(cleaned)
        if not hits or hits[0][1] < self.min_score:
            return RAGAnswerResult(
                query=cleaned,
                answer=(
                    "I could not find verified information for that question. "
                    "Let me transfer this to a human specialist."
                ),
                grounded=False,
                needs_human_handoff=True,
                handoff_reason="No matching evidence in local FAQ/price list.",
                is_price_query=is_price,
                sources=[],
                score=hits[0][1] if hits else 0.0,
            )

        top_doc, top_score = hits[0]
        if is_price and top_doc.metadata.get("category") != "pricing":
            return RAGAnswerResult(
                query=cleaned,
                answer=(
                    "I don't have a verified price for that specific repair. "
                    "I will hand this over to a human agent for an accurate quote."
                ),
                grounded=False,
                needs_human_handoff=True,
                handoff_reason="Price query had no matching pricing evidence.",
                is_price_query=True,
                sources=[str(d.metadata.get("doc_id", "unknown")) for d, _ in hits],
                score=top_score,
            )

        # Answer strictly from retrieved document content (strip the internal Keywords line)
        content = top_doc.page_content.split("Keywords:")[0].strip()
        return RAGAnswerResult(
            query=cleaned,
            answer=content,
            grounded=True,
            needs_human_handoff=False,
            handoff_reason=None,
            is_price_query=is_price,
            sources=[str(d.metadata.get("doc_id", "unknown")) for d, _ in hits],
            score=round(top_score, 4),
        )
