"""Unit tests for Phase 2 agents and LangGraph workflow (no paid APIs or live DB required)."""

from __future__ import annotations

from typing import Any

from src.agents.calling_agent import calling_agent_node, classify_calling_input
from src.agents.decision_agent import DecisionAgent, SchedulingOptimizer, WaitlistOptimizer
from src.agents.detail_agent import DetailAgent
from src.agents.llm import DetailExtractionResult, MockDetailLLMProvider
from src.db.models import CallOutcome
from src.workflow.graph import run_call_simulation


# --- Calling Agent tests ---


def test_calling_agent_dtmf_inputs():
    assert classify_calling_input("1", None) == "confirmed"
    assert classify_calling_input("2", None) == "cancelled"
    assert classify_calling_input("3", None) == "reschedule"
    assert classify_calling_input("9", None) == "opt_out"
    assert classify_calling_input("7", None) == "invalid_input"
    assert classify_calling_input(None, None) == "no_response"


def test_calling_agent_text_and_transcript():
    updates = calling_agent_node(
        {
            "customer_id": 1,
            "current_visit_id": 10,
            "customer_text": "Yes, confirmed for tomorrow",
            "attempt_count": 0,
            "max_retries": 2,
        }
    )
    assert updates["calling_status"] == "confirmed"
    assert updates["attempt_count"] == 1
    assert updates["transcript"] is not None
    assert len(updates["transcript"].turns) == 2


# --- Detail Agent tests (English, Hindi, Hinglish, safety, ambiguity, pluggable LLM) ---


def test_detail_agent_english_extraction():
    agent = DetailAgent(provider=MockDetailLLMProvider())
    updates = agent.run(
        {
            "call_sid": "c-en-1",
            "customer_id": 1,
            "current_visit_id": 2,
            "calling_status": "reschedule",
            "customer_text": "Please reschedule my AC repair to tomorrow morning 10 am, it is not cooling and call before arrival.",
        }
    )
    data = DetailExtractionResult.model_validate(updates["detail_output"])
    assert data.language == "en"
    assert data.intent == CallOutcome.RESCHEDULE
    assert data.appliance_type == "air_conditioner"
    assert data.issue_summary == "Not cooling properly"
    assert data.requested_start is not None
    assert "call_before_arrival" in data.customer_preferences
    assert data.safety_concern is False


def test_detail_agent_hinglish_extraction():
    agent = DetailAgent(provider=MockDetailLLMProvider())
    updates = agent.run(
        {
            "call_sid": "c-hing-1",
            "customer_id": 2,
            "current_visit_id": 3,
            "calling_status": "reschedule",
            "customer_text": "Kal dopahar 2 baje reschedule kar do, mera fridge thanda nahi hai aur paani leak ho raha hai.",
        }
    )
    data = DetailExtractionResult.model_validate(updates["detail_output"])
    assert data.language == "hinglish"
    assert data.intent == CallOutcome.RESCHEDULE
    assert data.appliance_type == "refrigerator"
    assert data.requested_start is not None
    assert data.safety_concern is False


def test_detail_agent_hindi_devanagari_extraction():
    agent = DetailAgent(provider=MockDetailLLMProvider())
    updates = agent.run(
        {
            "call_sid": "c-hi-1",
            "customer_id": 3,
            "current_visit_id": 4,
            "calling_status": "confirmed",
            "customer_text": "हां ठीक है, कल सुबह मेरा एसी चेक कर लीजिए।",
        }
    )
    data = DetailExtractionResult.model_validate(updates["detail_output"])
    assert data.language == "hi"
    assert data.intent == CallOutcome.CONFIRMED
    assert data.appliance_type == "air_conditioner"


def test_detail_agent_safety_detection():
    agent = DetailAgent(provider=MockDetailLLMProvider())
    updates = agent.run(
        {
            "call_sid": "c-safe-1",
            "customer_id": 4,
            "current_visit_id": 5,
            "calling_status": "text_response",
            "customer_text": "There is sparking and smoke coming from the washing machine!",
        }
    )
    data = DetailExtractionResult.model_validate(updates["detail_output"])
    assert data.safety_concern is True
    assert "electrical_sparking" in data.safety_flags
    assert "smoke_or_burning" in data.safety_flags


def test_detail_agent_ambiguity_detection():
    agent = DetailAgent(provider=MockDetailLLMProvider())
    updates = agent.run(
        {
            "call_sid": "c-amb-1",
            "customer_id": 5,
            "current_visit_id": 6,
            "calling_status": "text_response",
            "customer_text": "Maybe, shayad pata nahi dekhte hain",
        }
    )
    data = DetailExtractionResult.model_validate(updates["detail_output"])
    assert data.is_ambiguous is True
    assert data.needs_clarification is True


def test_detail_agent_pluggable_provider():
    class CustomStubLLM:
        def extract(self, text: str, language: str | None = None, context: dict[str, Any] | None = None):
            return DetailExtractionResult(
                language="en",
                intent=CallOutcome.CONFIRMED,
                confidence=0.99,
                appliance_type="microwave",
                issue_summary="Stubbed issue",
            )

    agent = DetailAgent(provider=CustomStubLLM())
    updates = agent.run(
        {
            "call_sid": "c-stub-1",
            "customer_id": 1,
            "calling_status": "confirmed",
            "customer_text": "whatever",
        }
    )
    assert updates["detail_output"]["appliance_type"] == "microwave"
    assert updates["detail_output"]["confidence"] == 0.99


# --- Decision Agent & LangGraph workflow tests ---


def test_phase4_optimizer_protocols_exist():
    assert hasattr(SchedulingOptimizer, "optimize_schedule")
    assert hasattr(WaitlistOptimizer, "match_waitlist")


def test_decision_agent_persists_with_injected_fn():
    recorded: list[tuple] = []

    def fake_persist(call_response, transcript, extracted, decision_log):
        recorded.append((call_response, transcript, extracted, decision_log))
        return {
            "pg_call_response_id": 99,
            "mongo_transcript_id": "tx-1",
            "mongo_extracted_id": "ex-1",
            "mongo_decision_id": "dl-1",
        }

    from unittest.mock import patch

    with patch("src.agents.persistence.is_customer_opted_out", return_value=False):
        final_state = run_call_simulation(
            customer_id=1,
            visit_id=1,
            dtmf_input="1",
            persist_to_db=True,
            persist_fn=fake_persist,
            llm_provider=MockDetailLLMProvider(),
        )
    assert final_state["decision_route"] == "confirmed"
    assert len(recorded) == 1
    assert final_state["call_responses"][-1].mongo_transcript_id == "tx-1"
    assert final_state["call_responses"][-1].mongo_extracted_id == "ex-1"
    assert not final_state.get("errors")


def test_workflow_cancel_and_reschedule_routes():
    cancelled = run_call_simulation(dtmf_input="2", llm_provider=MockDetailLLMProvider())
    assert cancelled["decision_route"] == "cancelled"

    rescheduled = run_call_simulation(
        customer_text="Please reschedule to tomorrow afternoon 3 pm",
        llm_provider=MockDetailLLMProvider(),
    )
    assert rescheduled["decision_route"] == "rescheduled"


def test_workflow_retry_then_confirm():
    state = run_call_simulation(
        raw_inputs=[
            {"dtmf": "8", "text": None},  # invalid input -> retry
            {"dtmf": "1", "text": None},  # confirmed
        ],
        max_retries=2,
        llm_provider=MockDetailLLMProvider(),
    )
    assert state["attempt_count"] == 2
    assert state["decision_route"] == "confirmed"
    assert len(state["decision_logs"]) == 2
    assert state["decision_logs"][0].outcome == "retry"
    assert state["decision_logs"][1].outcome == "confirmed"


def test_workflow_retry_exhausted_escalates():
    state = run_call_simulation(
        raw_inputs=[
            {"dtmf": None, "text": None},
            {"dtmf": None, "text": None},
        ],
        max_retries=2,
    )
    assert state["attempt_count"] == 2
    assert state["decision_route"] == "escalated"


def test_workflow_safety_concern_escalates_immediately():
    state = run_call_simulation(
        customer_text="Gas leak and burning smell from appliance",
        max_retries=3,
        llm_provider=MockDetailLLMProvider(),
    )
    assert state["attempt_count"] == 1
    assert state["decision_route"] == "escalated"
    assert state["detail_output"]["safety_concern"] is True


def test_workflow_opt_out_terminates_immediately():
    state = run_call_simulation(dtmf_input="9", max_retries=3)
    assert state["attempt_count"] == 1
    assert state["opted_out"] is True
    assert state["decision_route"] == "escalated"
