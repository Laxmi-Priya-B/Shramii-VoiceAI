"""Focused unit tests for Phase 3: IST timezone, Gemini provider, local RAG, handoff, JSONL."""

from __future__ import annotations

import json
from datetime import timezone
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import pytest

from src.agents.llm import (
    DetailExtractionResult,
    GeminiDetailLLMProvider,
    MockDetailLLMProvider,
    get_detail_llm_provider,
)
from src.config import get_settings
from src.db.models import CallOutcome
from src.rag.qa import LocalRAGService
from src.workflow.graph import run_call_simulation


def test_ist_timezone_not_interpreted_as_utc():
    provider = MockDetailLLMProvider()
    res = provider.extract("Kal dopahar 2 baje reschedule kar do, AC thanda nahi ho raha")
    assert res.requested_start is not None
    assert res.requested_start.utcoffset() is not None
    assert res.requested_start.utcoffset().total_seconds() == 5 * 3600 + 30 * 60
    assert res.requested_start.hour == 14
    utc_dt = res.requested_start.astimezone(timezone.utc)
    assert (utc_dt.hour, utc_dt.minute) == (8, 30)  # 2:00 PM IST == 08:30 UTC, NOT 14:00 UTC


def test_extract_landmark_and_follow_up_questions():
    provider = MockDetailLLMProvider()
    with_landmark = provider.extract(
        "Confirm AC repair tomorrow morning near Metro Gate 2"
    )
    assert with_landmark.address_landmark == "near Metro Gate 2"
    assert with_landmark.intent == CallOutcome.CONFIRMED

    missing_slot = provider.extract("Please reschedule my washing machine visit")
    assert missing_slot.intent == CallOutcome.RESCHEDULE
    assert missing_slot.follow_up_questions
    assert any("slot" in q.lower() or "date" in q.lower() for q in missing_slot.follow_up_questions)


def test_gemini_provider_with_mocked_chain():
    expected = DetailExtractionResult(
        language="hinglish",
        intent=CallOutcome.RESCHEDULE,
        confidence=0.96,
        appliance_type="air_conditioner",
        issue_summary="Not cooling",
        address_landmark="Opp Apollo Pharmacy",
        preferred_availability="tomorrow 2 PM IST",
    )

    class FakeStructuredRunnable:
        def __call__(self, prompt_value):
            return expected

    provider = GeminiDetailLLMProvider(llm=FakeStructuredRunnable(), timezone_name="Asia/Kolkata")
    result = provider.extract(
        "Kal 2 baje reschedule kar do, Opp Apollo Pharmacy",
        language="hinglish",
        context={"visit_id": 1},
    )
    assert result.intent == CallOutcome.RESCHEDULE
    assert result.address_landmark == "Opp Apollo Pharmacy"
    assert result.confidence == 0.96


def test_llm_provider_factory_env_selection():
    with patch("src.agents.llm.get_settings") as mock_settings:
        mock_settings.return_value = SimpleNamespace(
            llm_provider="mock", gemini_api_key=None, gemini_model="gemini-2.5-flash", default_timezone="Asia/Kolkata"
        )
        assert isinstance(get_detail_llm_provider(), MockDetailLLMProvider)

        mock_settings.return_value = SimpleNamespace(
            llm_provider="gemini", gemini_api_key=None, gemini_model="gemini-2.5-flash", default_timezone="Asia/Kolkata"
        )
        with pytest.raises(ValueError, match="GEMINI_API_KEY"):
            get_detail_llm_provider()


def test_local_rag_grounded_pricing_and_faq():
    rag = LocalRAGService()
    ac_res = rag.answer("How much does AC gas refill cost?")
    assert ac_res.grounded is True
    assert ac_res.needs_human_handoff is False
    assert "2,500" in ac_res.answer
    assert "price_ac" in ac_res.sources

    warranty_res = rag.answer("What is the warranty on spare parts?")
    assert warranty_res.grounded is True
    assert warranty_res.needs_human_handoff is False
    assert "90-day" in warranty_res.answer


def test_local_rag_unknown_cost_and_unsupported_trigger_handoff():
    rag = LocalRAGService()
    unknown_cost = rag.answer("How much does refrigerator compressor replacement cost?")
    assert unknown_cost.grounded is False
    assert unknown_cost.needs_human_handoff is True
    assert "Rs." not in unknown_cost.answer  # never hallucinate a price

    unsupported = rag.answer("Can I get a legal refund for last year's invoice?")
    assert unsupported.grounded is False
    assert unsupported.needs_human_handoff is True


def test_workflow_rag_unknown_cost_routes_to_human_handoff():
    state = run_call_simulation(
        customer_text="How much does refrigerator compressor replacement cost?",
        max_retries=2,
        llm_provider=MockDetailLLMProvider(),
    )
    assert state["rag_answer"] is not None
    assert state["rag_answer"]["needs_human_handoff"] is True
    assert state["decision_route"] == "escalated"
    assert state["needs_human_handoff"] is True
    assert state["status"] == "human_handoff"


def test_workflow_rag_grounded_price_query():
    state = run_call_simulation(
        customer_text="Confirm AC visit, and how much is AC gas refill cost?",
        max_retries=2,
        llm_provider=MockDetailLLMProvider(),
    )
    assert state["rag_answer"] is not None
    assert state["rag_answer"]["grounded"] is True
    assert "2,500" in state["rag_answer"]["answer"]


def test_bilingual_jsonl_has_10_valid_examples():
    path = Path("data/bilingual_training_examples.jsonl")
    assert path.exists()
    lines = [line.strip() for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
    assert len(lines) == 10
    languages = set()
    for line in lines:
        obj = json.loads(line)
        assert {"id", "language", "input", "output"} <= set(obj.keys())
        languages.add(obj["language"])
    assert {"en", "hi", "hinglish"} <= languages
