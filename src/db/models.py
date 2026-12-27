"""SQLAlchemy ORM models for Neon PostgreSQL."""

from datetime import datetime, timezone
from enum import Enum

from sqlalchemy import (
    Boolean,
    CheckConstraint,
    DateTime,
    ForeignKey,
    Index,
    Integer,
    String,
    Text,
    func,
    text,
)
from sqlalchemy.dialects.postgresql import ExcludeConstraint
from sqlalchemy.orm import DeclarativeBase, Mapped, mapped_column, relationship


def _utcnow() -> datetime:
    return datetime.now(timezone.utc)


class Base(DeclarativeBase):
    """Base class for all ORM models."""


class VisitStatus(str, Enum):
    SCHEDULED = "scheduled"
    CONFIRMED = "confirmed"
    RESCHEDULE_REQUESTED = "reschedule_requested"
    CANCELLED = "cancelled"
    RESCHEDULED = "rescheduled"
    COMPLETED = "completed"
    NO_SHOW = "no_show"


class WaitlistStatus(str, Enum):
    WAITING = "waiting"
    OFFERED = "offered"
    BOOKED = "booked"
    DECLINED = "declined"
    EXPIRED = "expired"


class CallOutcome(str, Enum):
    CONFIRMED = "confirmed"
    RESCHEDULE = "reschedule"
    CANCELLED = "cancelled"
    NO_ANSWER = "no_answer"
    VOICEMAIL = "voicemail"
    ACCEPTED_OFFER = "accepted_offer"
    DECLINED_OFFER = "declined_offer"
    CALLBACK_REQUESTED = "callback_requested"
    FAILED = "failed"


class FinalScheduleStatus(str, Enum):
    LOCKED = "locked"
    CONFIRMED = "confirmed"
    CANCELLED = "cancelled"
    COMPLETED = "completed"


class Customer(Base):
    __tablename__ = "customers"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    full_name: Mapped[str] = mapped_column(String(120), nullable=False)
    phone: Mapped[str] = mapped_column(String(32), nullable=False, unique=True, index=True)
    email: Mapped[str | None] = mapped_column(String(180), nullable=True)
    address: Mapped[str] = mapped_column(Text, nullable=False)
    city: Mapped[str] = mapped_column(String(80), nullable=False)
    postal_code: Mapped[str | None] = mapped_column(String(20), nullable=True)
    preferred_language: Mapped[str] = mapped_column(String(16), nullable=False, default="en")
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), nullable=False, default=_utcnow, server_default=func.now()
    )

    visits: Mapped[list["Visit"]] = relationship(back_populates="customer")
    waitlist_entries: Mapped[list["WaitingListEntry"]] = relationship(back_populates="customer")
    call_responses: Mapped[list["CallResponse"]] = relationship(back_populates="customer")


class Technician(Base):
    __tablename__ = "technicians"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    full_name: Mapped[str] = mapped_column(String(120), nullable=False)
    phone: Mapped[str] = mapped_column(String(32), nullable=False, unique=True)
    skills: Mapped[str] = mapped_column(Text, nullable=False)  # comma-separated appliance types
    service_area: Mapped[str] = mapped_column(String(80), nullable=False)
    is_active: Mapped[bool] = mapped_column(Boolean, nullable=False, default=True)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), nullable=False, default=_utcnow, server_default=func.now()
    )

    visits: Mapped[list["Visit"]] = relationship(back_populates="technician")
    final_schedules: Mapped[list["FinalSchedule"]] = relationship(back_populates="technician")


class Visit(Base):
    __tablename__ = "visits"
    __table_args__ = (
        CheckConstraint("scheduled_end > scheduled_start", name="ck_visits_valid_time_range"),
        ExcludeConstraint(
            ("technician_id", "="),
            (text("tstzrange(scheduled_start, scheduled_end, '[)')"), "&&"),
            name="excl_visits_no_overlapping_technician_booking",
            using="gist",
            where=(
                "technician_id IS NOT NULL "
                "AND status NOT IN ('cancelled', 'rescheduled', 'no_show')"
            ),
        ),
        Index("ix_visits_scheduled_start", "scheduled_start"),
        Index("ix_visits_status", "status"),
    )

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    customer_id: Mapped[int] = mapped_column(ForeignKey("customers.id", ondelete="RESTRICT"), nullable=False)
    technician_id: Mapped[int | None] = mapped_column(
        ForeignKey("technicians.id", ondelete="SET NULL"), nullable=True
    )
    appliance_type: Mapped[str] = mapped_column(String(80), nullable=False)
    issue_summary: Mapped[str] = mapped_column(Text, nullable=False)
    scheduled_start: Mapped[datetime] = mapped_column(DateTime(timezone=True), nullable=False)
    scheduled_end: Mapped[datetime] = mapped_column(DateTime(timezone=True), nullable=False)
    status: Mapped[str] = mapped_column(
        String(32), nullable=False, default=VisitStatus.SCHEDULED.value
    )
    priority: Mapped[int] = mapped_column(Integer, nullable=False, default=2)  # 1=high, 2=normal, 3=low
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), nullable=False, default=_utcnow, server_default=func.now()
    )
    updated_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        nullable=False,
        default=_utcnow,
        onupdate=_utcnow,
        server_default=func.now(),
    )

    customer: Mapped["Customer"] = relationship(back_populates="visits")
    technician: Mapped["Technician | None"] = relationship(back_populates="visits")
    call_responses: Mapped[list["CallResponse"]] = relationship(back_populates="visit")
    final_schedule: Mapped["FinalSchedule | None"] = relationship(back_populates="visit")


class WaitingListEntry(Base):
    __tablename__ = "waiting_list"
    __table_args__ = (
        CheckConstraint(
            "preferred_window_end IS NULL OR preferred_window_start IS NULL "
            "OR preferred_window_end > preferred_window_start",
            name="ck_waiting_list_valid_window",
        ),
        Index("ix_waiting_list_status_priority", "status", "priority"),
    )

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    customer_id: Mapped[int] = mapped_column(ForeignKey("customers.id", ondelete="RESTRICT"), nullable=False)
    appliance_type: Mapped[str] = mapped_column(String(80), nullable=False)
    issue_summary: Mapped[str] = mapped_column(Text, nullable=False)
    preferred_window_start: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)
    preferred_window_end: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)
    priority: Mapped[int] = mapped_column(Integer, nullable=False, default=2)  # 1=high, 2=normal, 3=low
    status: Mapped[str] = mapped_column(
        String(32), nullable=False, default=WaitlistStatus.WAITING.value
    )
    notes: Mapped[str | None] = mapped_column(Text, nullable=True)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), nullable=False, default=_utcnow, server_default=func.now()
    )

    customer: Mapped["Customer"] = relationship(back_populates="waitlist_entries")
    call_responses: Mapped[list["CallResponse"]] = relationship(back_populates="waitlist_entry")


class CallResponse(Base):
    __tablename__ = "call_responses"
    __table_args__ = (
        Index("ix_call_responses_call_sid", "call_sid"),
        Index("ix_call_responses_outcome", "outcome"),
    )

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    call_sid: Mapped[str] = mapped_column(String(64), nullable=False, unique=True)
    customer_id: Mapped[int] = mapped_column(ForeignKey("customers.id", ondelete="RESTRICT"), nullable=False)
    visit_id: Mapped[int | None] = mapped_column(ForeignKey("visits.id", ondelete="SET NULL"), nullable=True)
    waitlist_entry_id: Mapped[int | None] = mapped_column(
        ForeignKey("waiting_list.id", ondelete="SET NULL"), nullable=True
    )
    call_purpose: Mapped[str] = mapped_column(String(40), nullable=False)  # confirmation | backfill_offer
    outcome: Mapped[str] = mapped_column(String(40), nullable=False)
    confidence: Mapped[float | None] = mapped_column(nullable=True)
    requested_start: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)
    requested_end: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)
    mongo_transcript_id: Mapped[str | None] = mapped_column(String(64), nullable=True)
    mongo_extracted_id: Mapped[str | None] = mapped_column(String(64), nullable=True)
    summary: Mapped[str | None] = mapped_column(Text, nullable=True)
    recorded_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), nullable=False, default=_utcnow, server_default=func.now()
    )

    customer: Mapped["Customer"] = relationship(back_populates="call_responses")
    visit: Mapped["Visit | None"] = relationship(back_populates="call_responses")
    waitlist_entry: Mapped["WaitingListEntry | None"] = relationship(back_populates="call_responses")


class FinalSchedule(Base):
    __tablename__ = "final_schedule"
    __table_args__ = (
        CheckConstraint("slot_end > slot_start", name="ck_final_schedule_valid_time_range"),
        ExcludeConstraint(
            ("technician_id", "="),
            (text("tstzrange(slot_start, slot_end, '[)')"), "&&"),
            name="excl_final_schedule_no_overlapping_technician_booking",
            using="gist",
            where="status <> 'cancelled'",
        ),
        Index("ix_final_schedule_slot_start", "slot_start"),
    )

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    visit_id: Mapped[int] = mapped_column(
        ForeignKey("visits.id", ondelete="RESTRICT"), nullable=False, unique=True
    )
    customer_id: Mapped[int] = mapped_column(ForeignKey("customers.id", ondelete="RESTRICT"), nullable=False)
    technician_id: Mapped[int] = mapped_column(
        ForeignKey("technicians.id", ondelete="RESTRICT"), nullable=False
    )
    slot_start: Mapped[datetime] = mapped_column(DateTime(timezone=True), nullable=False)
    slot_end: Mapped[datetime] = mapped_column(DateTime(timezone=True), nullable=False)
    status: Mapped[str] = mapped_column(
        String(32), nullable=False, default=FinalScheduleStatus.CONFIRMED.value
    )
    source: Mapped[str] = mapped_column(
        String(32), nullable=False, default="original"
    )  # original | rescheduled | waitlist_backfill
    decision_log_ref: Mapped[str | None] = mapped_column(String(64), nullable=True)
    confirmed_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), nullable=False, default=_utcnow, server_default=func.now()
    )

    visit: Mapped["Visit"] = relationship(back_populates="final_schedule")
    technician: Mapped["Technician"] = relationship(back_populates="final_schedules")
