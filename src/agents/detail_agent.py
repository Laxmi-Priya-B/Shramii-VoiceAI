"""Detail Agent: extracts validated structured details in English, Hindi, and Hinglish."""

from __future__ import annotations

import uuid
from typing import Any

from src.agents.llm import (
    DetailExtractionResult,
    DetailLLMProvider,
    get_detail_llm_provider,
)
from src.db.models import CallOutcome
from src.schemas.models import ExtractedCallJSON
from src.schemas.state import AgentState


def _dtmf_fallback_text(calling_status: str) -> str:
    return {
        "confirmed": "confirm",
        "cancelled": "cancel",
        "reschedule": "reschedule",
        "opt_out": "stop calling opt out",
    }.get(calling_status, "")


class DetailAgent:
    """Extracts structured repair visit details using a pluggable LLM provider."""

    def __init__(self, provider: DetailLLMProvider | None = None) -> None:
        self.provider: DetailLLMProvider = provider or get_detail_llm_provider()

    def run(self, state: AgentState) -> dict[str, Any]:
        calling_status = state.get("calling_status", "no_response")
        raw_text = (state.get("customer_text") or "").strip()
        effective_text = raw_text or _dtmf_fallback_text(calling_status)
        context = {
            "visit_id": state.get("current_visit_id"),
            "waitlist_entry_id": state.get("current_waitlist_entry_id"),
            "calling_status": calling_status,
            "scheduled_start": state.get("current_scheduled_start"),
            "scheduled_end": state.get("current_scheduled_end"),
            "appliance_type": state.get("current_appliance_type"),
        }

        if calling_status == "no_response":
            result = DetailExtractionResult(
                language=state.get("language", "en") if state.get("language") in ("en", "hi", "hinglish") else "en",
                intent=CallOutcome.NO_ANSWER,
                confidence=1.0,
                is_ambiguous=False,
                needs_clarification=False,
                raw_notes="No customer response received.",
            )
        elif calling_status == "invalid_input" and not raw_text:
            result = DetailExtractionResult(
                language=state.get("language", "en") if state.get("language") in ("en", "hi", "hinglish") else "en",
                intent=CallOutcome.CALLBACK_REQUESTED,
                confidence=0.2,
                is_ambiguous=True,
                ambiguity_reason="Invalid DTMF or unrecognized input.",
                needs_clarification=True,
                raw_notes=f"DTMF: {state.get('dtmf_input')}",
            )
        else:
            raw_result = self.provider.extract(
                text=effective_text,
                language=state.get("language"),
                context=context,
            )
            result = DetailExtractionResult.model_validate(raw_result)

        call_sid = state.get("call_sid") or f"sim-{uuid.uuid4().hex[:12]}"
        extracted = ExtractedCallJSON(
            call_sid=call_sid,
            customer_id=state.get("customer_id") or 0,
            visit_id=state.get("current_visit_id"),
            waitlist_entry_id=state.get("current_waitlist_entry_id"),
            intent=result.intent,
            confidence=result.confidence,
            requested_start=result.requested_start,
            requested_end=result.requested_end,
            cancellation_reason=result.cancellation_reason,
            special_instructions=result.special_instructions,
            raw_payload=result.model_dump(mode="json"),
        )

        return {
            "language": result.language,
            "detail_output": result.model_dump(mode="json"),
            "follow_up_questions": list(result.follow_up_questions),
            "extracted_results": [extracted],
            "status": f"extracted:{result.intent.value}",
        }


def detail_agent_node(state: AgentState) -> dict[str, Any]:
    """Default LangGraph node using MockDetailLLMProvider."""
    return DetailAgent().run(state)
