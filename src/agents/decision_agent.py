"""Decision Agent: routes call outcomes, defines Phase 4 optimizer interfaces, and persists logs."""

from __future__ import annotations

import uuid
from typing import Any, Callable, Protocol

from src.agents.llm import build_customer_reply
from src.agents.persistence import persist_call_artifacts
from src.db.models import CallOutcome
from src.schemas.models import (
    CallResponseSchema,
    DecisionLogDocument,
    ExtractedCallJSON,
    FinalScheduleSchema,
    TranscriptDocument,
    TranscriptTurn,
    VisitSchema,
    WaitingListEntrySchema,
)
from src.schemas.state import AgentState


# --- Phase 4 placeholder interfaces (no optimization implemented in Phase 2) ---


class SchedulingOptimizer(Protocol):
    """Interface for Phase 4 schedule optimization."""

    def optimize_schedule(
        self,
        visits: list[VisitSchema],
        technician_ids: list[int],
        call_responses: list[CallResponseSchema],
    ) -> list[FinalScheduleSchema]:
        ...


class WaitlistOptimizer(Protocol):
    """Interface for Phase 4 waitlist backfill matching."""

    def match_waitlist(
        self,
        freed_slots: list[dict[str, Any]],
        waiting_list: list[WaitingListEntrySchema],
        technician_ids: list[int],
    ) -> list[dict[str, Any]]:
        ...


PersistenceFn = Callable[
    [CallResponseSchema, TranscriptDocument | None, ExtractedCallJSON | None, DecisionLogDocument],
    dict[str, Any],
]


class DecisionAgent:
    """Routes call outcomes and persists responses, transcripts, JSON, and decision logs."""

    def __init__(
        self,
        persist_fn: PersistenceFn | None = None,
        scheduling_optimizer: SchedulingOptimizer | None = None,
        waitlist_optimizer: WaitlistOptimizer | None = None,
    ) -> None:
        self.persist_fn: PersistenceFn = persist_fn or persist_call_artifacts
        self.scheduling_optimizer = scheduling_optimizer
        self.waitlist_optimizer = waitlist_optimizer

    def run(self, state: AgentState) -> dict[str, Any]:
        run_id = state.get("run_id") or f"run-{uuid.uuid4().hex[:8]}"
        call_sid = state.get("call_sid") or f"sim-{uuid.uuid4().hex[:12]}"
        customer_id = state.get("customer_id") or 0
        visit_id = state.get("current_visit_id")
        waitlist_entry_id = state.get("current_waitlist_entry_id")
        call_purpose = state.get("call_purpose", "confirmation")
        if call_purpose not in ("confirmation", "backfill_offer"):
            call_purpose = "confirmation"

        calling_status = state.get("calling_status", "no_response")
        attempt = state.get("attempt_count", 1)
        max_retries = state.get("max_retries", 2)
        opted_out = state.get("opted_out", False) or calling_status == "opt_out"

        extracted_list = state.get("extracted_results") or []
        latest_extracted = extracted_list[-1] if extracted_list else None
        detail = state.get("detail_output") or {}

        safety_concern = bool(detail.get("safety_concern"))
        safety_flags = list(detail.get("safety_flags") or [])
        is_ambiguous = bool(detail.get("is_ambiguous"))
        rag_answer = state.get("rag_answer") or {}
        needs_human_handoff = bool(state.get("needs_human_handoff")) or bool(
            rag_answer.get("needs_human_handoff")
        )
        handoff_reason = state.get("handoff_reason") or rag_answer.get("handoff_reason")

        constraints_checked = [
            "retry_limit",
            "opt_out_status",
            "safety_check",
            "rag_grounding",
            "ambiguity_check",
        ]

        if opted_out:
            route = "escalated"
            decision_type = "escalate"
            # Opt-out is NOT a cancellation: keep appointment pending manual review
            outcome = CallOutcome.CALLBACK_REQUESTED
            rationale = "Customer opted out of automated calls; appointment retained pending manual review (do-not-call)."
        elif safety_concern:
            route = "escalated"
            decision_type = "escalate"
            outcome = CallOutcome.CALLBACK_REQUESTED
            rationale = f"Safety concern detected ({', '.join(safety_flags)}); immediate human escalation."
        elif needs_human_handoff:
            route = "escalated"
            decision_type = "escalate"
            outcome = CallOutcome.CALLBACK_REQUESTED
            rationale = handoff_reason or "Unsupported question or unknown repair cost; human handoff required."
        elif calling_status in ("no_response", "invalid_input") or is_ambiguous:
            if attempt < max_retries:
                route = "retry"
                decision_type = "skip_slot"
                outcome = CallOutcome.NO_ANSWER if calling_status == "no_response" else CallOutcome.CALLBACK_REQUESTED
                rationale = f"Status '{calling_status}' (ambiguous={is_ambiguous}) on attempt {attempt}/{max_retries}; retrying."
            else:
                route = "escalated"
                decision_type = "escalate"
                outcome = CallOutcome.NO_ANSWER if calling_status == "no_response" else CallOutcome.CALLBACK_REQUESTED
                rationale = f"Retry limit reached ({attempt}/{max_retries}) for '{calling_status}'; escalating."
        elif calling_status == "cancelled" or (latest_extracted and latest_extracted.intent in (CallOutcome.CANCELLED, CallOutcome.DECLINED_OFFER)):
            route = "cancelled"
            decision_type = "cancel_visit"
            outcome = latest_extracted.intent if latest_extracted else CallOutcome.CANCELLED
            rationale = "Customer cancelled or is unavailable; slot released for waitlist backfill."
        elif calling_status == "reschedule" or (latest_extracted and latest_extracted.intent in (CallOutcome.RESCHEDULE, CallOutcome.CALLBACK_REQUESTED)):
            route = "rescheduled"
            decision_type = "reschedule_visit"
            outcome = latest_extracted.intent if latest_extracted else CallOutcome.RESCHEDULE
            rationale = "Customer requested rescheduling; queued for schedule optimization."
        elif calling_status == "confirmed" or (latest_extracted and latest_extracted.intent in (CallOutcome.CONFIRMED, CallOutcome.ACCEPTED_OFFER)):
            route = "confirmed"
            decision_type = "confirm_visit"
            outcome = latest_extracted.intent if latest_extracted else CallOutcome.CONFIRMED
            rationale = "Customer confirmed the scheduled visit."
        else:
            route = "escalated"
            decision_type = "escalate"
            outcome = CallOutcome.FAILED
            rationale = f"Unhandled calling status '{calling_status}'; escalating."

        call_response = CallResponseSchema(
            call_sid=call_sid,
            customer_id=customer_id,
            visit_id=visit_id,
            waitlist_entry_id=waitlist_entry_id,
            call_purpose=call_purpose,  # type: ignore[arg-type]
            outcome=outcome,
            confidence=latest_extracted.confidence if latest_extracted else None,
            requested_start=latest_extracted.requested_start if latest_extracted else None,
            requested_end=latest_extracted.requested_end if latest_extracted else None,
            summary=rationale,
        )

        decision_log = DecisionLogDocument(
            run_id=run_id,
            visit_id=visit_id,
            waitlist_entry_id=waitlist_entry_id,
            decision_type=decision_type,  # type: ignore[arg-type]
            rationale=rationale,
            constraints_checked=constraints_checked,
            outcome=route,
            metadata={
                "call_sid": call_sid,
                "customer_id": customer_id,
                "attempt_count": attempt,
                "max_retries": max_retries,
                "calling_status": calling_status,
                "safety_concern": safety_concern,
                "safety_flags": safety_flags,
                "is_ambiguous": is_ambiguous,
                "opted_out": opted_out,
                "rag_grounded": rag_answer.get("grounded") if rag_answer else None,
                "rag_sources": rag_answer.get("sources") if rag_answer else None,
                "needs_human_handoff": route == "escalated",
            },
        )

        errors: list[str] = []
        if state.get("persist_to_db", False):
            try:
                refs = self.persist_fn(
                    call_response,
                    state.get("transcript"),
                    latest_extracted,
                    decision_log,
                )
                call_response = call_response.model_copy(
                    update={
                        "mongo_transcript_id": refs.get("mongo_transcript_id"),
                        "mongo_extracted_id": refs.get("mongo_extracted_id"),
                    }
                )
            except Exception as exc:
                errors.append(f"persistence_error: {exc}")

        # Build natural-language final AI reply matching the actual outcome & language
        final_reply = build_customer_reply(
            decision_route=route,
            language=state.get("language") or "en",
            scheduled_start=state.get("current_scheduled_start"),
            requested_start=latest_extracted.requested_start if latest_extracted else None,
            rag_answer=rag_answer or None,
            reason=rationale,
            schedule_confirmed=False,  # scheduling optimizer confirms later
        )

        updated_transcript = state.get("transcript")
        if updated_transcript is not None and route != "retry":
            turns = list(updated_transcript.turns)
            turns.append(
                TranscriptTurn(
                    speaker="agent",
                    text=final_reply,
                    timestamp_ms=attempt * 10000 + 8000,
                )
            )
            updated_transcript = updated_transcript.model_copy(
                update={
                    "turns": turns,
                    "full_text": "\n".join(f"{t.speaker.upper()}: {t.text}" for t in turns),
                }
            )

        updates: dict[str, Any] = {
            "decision_route": route,
            "needs_human_handoff": route == "escalated" or needs_human_handoff,
            "handoff_reason": rationale if route == "escalated" else None,
            "final_ai_reply": final_reply,
            "transcript": updated_transcript,
            "call_responses": [call_response],
            "decision_logs": [decision_log],
            "status": f"decided:{route}",
        }
        if errors:
            updates["errors"] = errors
        return updates


def decision_agent_node(state: AgentState) -> dict[str, Any]:
    """Default LangGraph node for DecisionAgent."""
    return DecisionAgent().run(state)
