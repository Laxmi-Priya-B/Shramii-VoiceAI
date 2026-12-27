"""Pydantic v2 schemas for relational entities and MongoDB documents."""

from datetime import datetime, timezone
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator

from src.db.models import CallOutcome, FinalScheduleStatus, VisitStatus, WaitlistStatus


def _utcnow() -> datetime:
    return datetime.now(timezone.utc)


class CustomerSchema(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: int | None = None
    full_name: str
    phone: str
    email: str | None = None
    address: str
    city: str
    postal_code: str | None = None
    preferred_language: str = "en"


class TechnicianSchema(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: int | None = None
    full_name: str
    phone: str
    skills: str
    service_area: str
    is_active: bool = True


class VisitSchema(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: int | None = None
    customer_id: int
    technician_id: int | None = None
    appliance_type: str
    issue_summary: str
    scheduled_start: datetime
    scheduled_end: datetime
    status: VisitStatus = VisitStatus.SCHEDULED
    priority: int = Field(default=2, ge=1, le=3)

    @model_validator(mode="after")
    def validate_range(self) -> "VisitSchema":
        if self.scheduled_end <= self.scheduled_start:
            raise ValueError("scheduled_end must be after scheduled_start")
        return self


class WaitingListEntrySchema(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: int | None = None
    customer_id: int
    appliance_type: str
    issue_summary: str
    preferred_window_start: datetime | None = None
    preferred_window_end: datetime | None = None
    priority: int = Field(default=2, ge=1, le=3)
    status: WaitlistStatus = WaitlistStatus.WAITING
    notes: str | None = None


class CallResponseSchema(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: int | None = None
    call_sid: str
    customer_id: int
    visit_id: int | None = None
    waitlist_entry_id: int | None = None
    call_purpose: Literal["confirmation", "backfill_offer"]
    outcome: CallOutcome
    confidence: float | None = Field(default=None, ge=0.0, le=1.0)
    requested_start: datetime | None = None
    requested_end: datetime | None = None
    mongo_transcript_id: str | None = None
    mongo_extracted_id: str | None = None
    summary: str | None = None


class FinalScheduleSchema(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: int | None = None
    visit_id: int
    customer_id: int
    technician_id: int
    slot_start: datetime
    slot_end: datetime
    status: FinalScheduleStatus = FinalScheduleStatus.CONFIRMED
    source: Literal["original", "rescheduled", "waitlist_backfill"] = "original"
    decision_log_ref: str | None = None

    @model_validator(mode="after")
    def validate_range(self) -> "FinalScheduleSchema":
        if self.slot_end <= self.slot_start:
            raise ValueError("slot_end must be after slot_start")
        return self


# --- MongoDB document schemas ---


class TranscriptTurn(BaseModel):
    speaker: Literal["agent", "customer", "system"]
    text: str
    timestamp_ms: int | None = None


class TranscriptDocument(BaseModel):
    call_sid: str
    customer_id: int
    visit_id: int | None = None
    waitlist_entry_id: int | None = None
    language: str = "en"
    turns: list[TranscriptTurn] = Field(default_factory=list)
    full_text: str = ""
    duration_seconds: float | None = None
    created_at: datetime = Field(default_factory=_utcnow)


class ExtractedCallJSON(BaseModel):
    call_sid: str
    customer_id: int
    visit_id: int | None = None
    waitlist_entry_id: int | None = None
    intent: CallOutcome
    confidence: float = Field(ge=0.0, le=1.0)
    requested_start: datetime | None = None
    requested_end: datetime | None = None
    cancellation_reason: str | None = None
    special_instructions: str | None = None
    raw_payload: dict[str, Any] = Field(default_factory=dict)
    created_at: datetime = Field(default_factory=_utcnow)


class DecisionLogDocument(BaseModel):
    run_id: str
    visit_id: int | None = None
    waitlist_entry_id: int | None = None
    technician_id: int | None = None
    decision_type: Literal[
        "confirm_visit",
        "reschedule_visit",
        "cancel_visit",
        "offer_waitlist_slot",
        "book_waitlist_slot",
        "skip_slot",
        "escalate",
    ]
    rationale: str
    constraints_checked: list[str] = Field(default_factory=list)
    outcome: str
    metadata: dict[str, Any] = Field(default_factory=dict)
    created_at: datetime = Field(default_factory=_utcnow)
