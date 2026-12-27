"""Shared LangGraph state definition."""

import operator
from typing import Annotated, Any, TypedDict

from src.schemas.models import (
    CallResponseSchema,
    DecisionLogDocument,
    ExtractedCallJSON,
    FinalScheduleSchema,
    TranscriptDocument,
    VisitSchema,
    WaitingListEntrySchema,
)


class AgentState(TypedDict, total=False):
    """Shared state passed between scheduling workflow nodes."""

    run_id: str
    target_date: str

    # Loaded from PostgreSQL
    visits: list[VisitSchema]
    waiting_list: list[WaitingListEntrySchema]
    available_technician_ids: list[int]

    # Active item being processed
    current_visit_id: int | None
    current_waitlist_entry_id: int | None
    freed_slots: list[dict[str, Any]]

    # Phase 2 call & conversation state
    call_sid: str
    customer_id: int | None
    call_purpose: str  # "confirmation" | "backfill_offer"
    language: str
    dtmf_input: str | None
    customer_text: str | None
    raw_inputs: list[dict[str, Any]]
    transcript: TranscriptDocument | None
    calling_status: str
    detail_output: dict[str, Any] | None
    decision_route: str
    attempt_count: int
    max_retries: int
    opted_out: bool
    persist_to_db: bool

    # Phase 3 RAG, follow-up & human handoff state
    follow_up_questions: list[str]
    rag_query: str | None
    rag_answer: dict[str, Any] | None
    needs_human_handoff: bool
    handoff_reason: str | None

    # Phase 6 existing appointment context & natural-language reply
    current_scheduled_start: str | None
    current_scheduled_end: str | None
    current_appliance_type: str | None
    final_ai_reply: str | None

    # Call & extraction outputs
    call_responses: Annotated[list[CallResponseSchema], operator.add]
    extracted_results: Annotated[list[ExtractedCallJSON], operator.add]

    # Scheduling outputs & audit trail
    final_schedule: list[FinalScheduleSchema]
    decision_logs: Annotated[list[DecisionLogDocument], operator.add]

    # Control / diagnostics
    status: str
    errors: Annotated[list[str], operator.add]
