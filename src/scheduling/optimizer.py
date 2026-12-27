"""Deterministic SchedulingOptimizer and WaitlistOptimizer implementations."""

from __future__ import annotations

from datetime import date, datetime, time, timedelta
from typing import Any, Callable
from zoneinfo import ZoneInfo

from pydantic import BaseModel, Field
from sqlalchemy import select
from sqlalchemy.exc import IntegrityError
from sqlalchemy.orm import Session

from src.config import get_settings
from src.db.models import CallOutcome, FinalSchedule, FinalScheduleStatus, Visit, VisitStatus
from src.schemas.models import (
    CallResponseSchema,
    DecisionLogDocument,
    FinalScheduleSchema,
    TechnicianSchema,
    VisitSchema,
    WaitingListEntrySchema,
)


def _overlaps(a_start: datetime, a_end: datetime, b_start: datetime, b_end: datetime) -> bool:
    """Half-open interval overlap check [start, end) matching PostgreSQL tstzrange."""
    return a_start < b_end and b_start < a_end


def _parse_skills(skills_str: str) -> set[str]:
    return {s.strip().lower() for s in (skills_str or "").split(",") if s.strip()}


def _has_skill(tech: TechnicianSchema | None, appliance_type: str) -> bool:
    if tech is None:
        return True
    return appliance_type.strip().lower() in _parse_skills(tech.skills)


class ScheduleDecisionRecord(BaseModel):
    """One-line explainable scheduling decision."""

    visit_id: int | None = None
    waitlist_entry_id: int | None = None
    technician_id: int | None = None
    action: str
    slot_start: datetime | None = None
    slot_end: datetime | None = None
    reason: str
    alternatives: list[dict[str, str]] = Field(default_factory=list)


class OptimizationResult(BaseModel):
    """Combined Phase 4 schedule optimization output."""

    final_schedule: list[FinalScheduleSchema] = Field(default_factory=list)
    reserved_pending: list[dict[str, Any]] = Field(default_factory=list)
    freed_slots: list[dict[str, Any]] = Field(default_factory=list)
    decisions: list[ScheduleDecisionRecord] = Field(default_factory=list)
    decision_logs: list[DecisionLogDocument] = Field(default_factory=list)
    escalated_visit_ids: list[int] = Field(default_factory=list)
    waitlist_booked_ids: list[int] = Field(default_factory=list)
    occupied_by_tech: dict[int, list[tuple[datetime, datetime]]] = Field(default_factory=dict)


def validate_consolidated_schedule(entries: list[dict[str, Any]]) -> dict[str, Any]:
    """Validate consolidated schedule (confirmed, rescheduled, pending-reserved, waitlist).

    Checks for overlapping bookings per technician and duplicate visit/waitlist bookings.
    """
    by_tech: dict[int, list[dict[str, Any]]] = {}
    seen_visits: set[int] = set()
    seen_waitlist: set[int] = set()
    duplicate_count = 0
    overlap_count = 0
    conflicts: list[str] = []

    for row in entries:
        tid = row.get("technician_id")
        if tid is None:
            continue
        vid = row.get("visit_id")
        wlid = row.get("waitlist_entry_id")
        if vid is not None:
            if vid in seen_visits:
                duplicate_count += 1
                conflicts.append(f"Duplicate booking for visit {vid}")
            seen_visits.add(vid)
        if wlid is not None:
            if wlid in seen_waitlist:
                duplicate_count += 1
                conflicts.append(f"Duplicate booking for waitlist entry {wlid}")
            seen_waitlist.add(wlid)
        by_tech.setdefault(tid, []).append(row)

    for tid, items in by_tech.items():
        ordered = sorted(items, key=lambda r: r["slot_start"])
        for i in range(len(ordered)):
            a = ordered[i]
            for j in range(i + 1, len(ordered)):
                b = ordered[j]
                if _overlaps(a["slot_start"], a["slot_end"], b["slot_start"], b["slot_end"]):
                    overlap_count += 1
                    conflicts.append(
                        f"Overlap for tech {tid}: "
                        f"({a.get('source')} {a['slot_start'].isoformat()}–{a['slot_end'].isoformat()}) "
                        f"vs ({b.get('source')} {b['slot_start'].isoformat()}–{b['slot_end'].isoformat()})"
                    )
                elif b["slot_start"] >= a["slot_end"]:
                    break

    return {
        "is_valid": overlap_count == 0 and duplicate_count == 0,
        "overlap_count": overlap_count,
        "duplicate_count": duplicate_count,
        "conflicts": conflicts,
    }


def find_alternative_slots(
    technician_id: int,
    target_date: date,
    occupied_by_tech: dict[int, list[tuple[datetime, datetime]]],
    tz_name: str | None = None,
    duration_minutes: int = 90,
    limit: int = 3,
) -> list[dict[str, str]]:
    """Return up to `limit` free IST candidate slots on `target_date` for a technician."""
    tz = ZoneInfo(tz_name or get_settings().default_timezone)
    candidates = [(9, 0), (10, 30), (12, 0), (14, 0), (15, 30), (17, 0)]
    busy = occupied_by_tech.get(technician_id, [])
    alts: list[dict[str, str]] = []
    for hour, minute in candidates:
        start_dt = datetime.combine(target_date, time(hour, minute), tzinfo=tz)
        end_dt = start_dt + timedelta(minutes=duration_minutes)
        if not any(_overlaps(start_dt, end_dt, b_s, b_e) for b_s, b_e in busy):
            alts.append(
                {
                    "technician_id": str(technician_id),
                    "slot_start": start_dt.isoformat(),
                    "slot_end": end_dt.isoformat(),
                }
            )
            if len(alts) >= limit:
                break
    return alts


class DefaultSchedulingOptimizer:
    """Implements SchedulingOptimizer with overlap prevention and alternative slot offers."""

    def __init__(self, timezone_name: str | None = None) -> None:
        self.tz_name = timezone_name or get_settings().default_timezone

    def optimize_schedule(
        self,
        visits: list[VisitSchema],
        technician_ids: list[int],
        call_responses: list[CallResponseSchema],
    ) -> list[FinalScheduleSchema]:
        """Protocol method returning FinalScheduleSchema list."""
        return self.optimize_with_details(
            visits=visits,
            technicians=[
                TechnicianSchema(
                    id=tid, full_name=f"Tech {tid}", phone=f"+91000000{tid}", skills="", service_area=""
                )
                for tid in technician_ids
            ],
            call_responses=call_responses,
            run_id="opt",
        ).final_schedule

    def optimize_with_details(
        self,
        visits: list[VisitSchema],
        technicians: list[TechnicianSchema],
        call_responses: list[CallResponseSchema],
        run_id: str,
    ) -> OptimizationResult:
        tz = ZoneInfo(self.tz_name)
        resp_by_visit: dict[int, CallResponseSchema] = {}
        for resp in call_responses:
            if resp.visit_id is not None:
                resp_by_visit[resp.visit_id] = resp

        tech_map = {t.id: t for t in technicians if t.id is not None}
        occupied: dict[int, list[tuple[datetime, datetime]]] = {
            tid: [] for tid in tech_map
        }

        final_schedule: list[FinalScheduleSchema] = []
        reserved_pending: list[dict[str, Any]] = []
        freed_slots: list[dict[str, Any]] = []
        decisions: list[ScheduleDecisionRecord] = []
        logs: list[DecisionLogDocument] = []
        escalated_visit_ids: list[int] = []

        # Pass 1A: lock confirmed bookings first
        # Pass 1B: reserve unresolved / pending-review / opt-out / no-answer slots so nothing overlaps them
        # Pass 1C: release ONLY explicitly cancelled/declined slots
        reschedule_queue: list[tuple[VisitSchema, CallResponseSchema]] = []
        ordered_visits = sorted(visits, key=lambda v: (v.priority, v.scheduled_start, v.id or 0))
        pending_visits: list[tuple[VisitSchema, CallOutcome]] = []

        for visit in ordered_visits:
            if visit.id is None or visit.technician_id is None:
                continue
            resp = resp_by_visit.get(visit.id)
            outcome = resp.outcome if resp else CallOutcome.NO_ANSWER
            start_ist = visit.scheduled_start.astimezone(tz)
            end_ist = visit.scheduled_end.astimezone(tz)

            if outcome in (CallOutcome.CONFIRMED, CallOutcome.ACCEPTED_OFFER):
                busy = occupied.setdefault(visit.technician_id, [])
                if any(_overlaps(start_ist, end_ist, b_s, b_e) for b_s, b_e in busy):
                    escalated_visit_ids.append(visit.id)
                    reason = f"Confirmed visit {visit.id} conflicts with an already-locked slot; escalated."
                    decisions.append(
                        ScheduleDecisionRecord(
                            visit_id=visit.id, technician_id=visit.technician_id, action="escalate", reason=reason
                        )
                    )
                    logs.append(
                        DecisionLogDocument(
                            run_id=run_id,
                            visit_id=visit.id,
                            technician_id=visit.technician_id,
                            decision_type="escalate",
                            rationale=reason,
                            constraints_checked=["no_overlap"],
                            outcome="escalated",
                        )
                    )
                    continue

                busy.append((start_ist, end_ist))
                entry = FinalScheduleSchema(
                    visit_id=visit.id,
                    customer_id=visit.customer_id,
                    technician_id=visit.technician_id,
                    slot_start=start_ist,
                    slot_end=end_ist,
                    status=FinalScheduleStatus.CONFIRMED,
                    source="original",
                    decision_log_ref=f"{run_id}:visit:{visit.id}",
                )
                final_schedule.append(entry)
                reason = f"Preserved confirmed booking for visit {visit.id} at {start_ist.strftime('%I:%M %p IST').lstrip('0')}."
                decisions.append(
                    ScheduleDecisionRecord(
                        visit_id=visit.id,
                        technician_id=visit.technician_id,
                        action="keep_confirmed",
                        slot_start=start_ist,
                        slot_end=end_ist,
                        reason=reason,
                    )
                )
                logs.append(
                    DecisionLogDocument(
                        run_id=run_id,
                        visit_id=visit.id,
                        technician_id=visit.technician_id,
                        decision_type="confirm_visit",
                        rationale=reason,
                        constraints_checked=["no_overlap", "confirmed"],
                        outcome="confirmed",
                    )
                )

            elif outcome in (CallOutcome.CANCELLED, CallOutcome.DECLINED_OFFER):
                freed_slots.append(
                    {
                        "source_visit_id": visit.id,
                        "technician_id": visit.technician_id,
                        "slot_start": start_ist,
                        "slot_end": end_ist,
                        "appliance_type": visit.appliance_type,
                    }
                )
                reason = f"Released cancelled slot {start_ist.strftime('%I:%M %p IST').lstrip('0')} for waitlist backfill."
                decisions.append(
                    ScheduleDecisionRecord(
                        visit_id=visit.id,
                        technician_id=visit.technician_id,
                        action="release_slot",
                        slot_start=start_ist,
                        slot_end=end_ist,
                        reason=reason,
                    )
                )
                logs.append(
                    DecisionLogDocument(
                        run_id=run_id,
                        visit_id=visit.id,
                        technician_id=visit.technician_id,
                        decision_type="cancel_visit",
                        rationale=reason,
                        constraints_checked=["slot_released"],
                        outcome="cancelled",
                    )
                )

            elif outcome == CallOutcome.RESCHEDULE and resp is not None:
                reschedule_queue.append((visit, resp))

            else:
                pending_visits.append((visit, outcome))

        # Pass 1B: reserve pending-review / unresolved / opt-out slots so nothing steals or overlaps them
        for visit, outcome in pending_visits:
            assert visit.id is not None and visit.technician_id is not None
            start_ist = visit.scheduled_start.astimezone(tz)
            end_ist = visit.scheduled_end.astimezone(tz)
            busy = occupied.setdefault(visit.technician_id, [])
            if not any(_overlaps(start_ist, end_ist, b_s, b_e) for b_s, b_e in busy):
                busy.append((start_ist, end_ist))
            reserved_pending.append(
                {
                    "visit_id": visit.id,
                    "waitlist_entry_id": None,
                    "customer_id": visit.customer_id,
                    "technician_id": visit.technician_id,
                    "slot_start": start_ist,
                    "slot_end": end_ist,
                    "source": "pending_review",
                    "status": "pending_review",
                }
            )
            escalated_visit_ids.append(visit.id)
            reason = (
                f"Visit {visit.id} kept reserved pending human follow-up "
                f"(outcome: {outcome.value.replace('_', ' ')})."
            )
            decisions.append(
                ScheduleDecisionRecord(
                    visit_id=visit.id,
                    technician_id=visit.technician_id,
                    action="reserve_pending",
                    slot_start=start_ist,
                    slot_end=end_ist,
                    reason=reason,
                )
            )
            logs.append(
                DecisionLogDocument(
                    run_id=run_id,
                    visit_id=visit.id,
                    technician_id=visit.technician_id,
                    decision_type="escalate",
                    rationale=reason,
                    constraints_checked=["pending_slot_reserved"],
                    outcome="escalated",
                )
            )

        # Pass 2: process reschedule requests without double-booking or stealing pending slots
        for visit, resp in reschedule_queue:
            assert visit.id is not None and visit.technician_id is not None
            orig_start = visit.scheduled_start.astimezone(tz)
            orig_end = visit.scheduled_end.astimezone(tz)
            req_start = resp.requested_start.astimezone(tz) if resp.requested_start else None
            req_end = resp.requested_end.astimezone(tz) if resp.requested_end else None

            def _hold_original_pending(reason_text: str, alts: list[dict[str, str]]) -> None:
                orig_busy = occupied.setdefault(visit.technician_id, [])
                if not any(_overlaps(orig_start, orig_end, b_s, b_e) for b_s, b_e in orig_busy):
                    orig_busy.append((orig_start, orig_end))
                reserved_pending.append(
                    {
                        "visit_id": visit.id,
                        "waitlist_entry_id": None,
                        "customer_id": visit.customer_id,
                        "technician_id": visit.technician_id,
                        "slot_start": orig_start,
                        "slot_end": orig_end,
                        "source": "pending_review",
                        "status": "pending_review",
                    }
                )
                escalated_visit_ids.append(visit.id)
                decisions.append(
                    ScheduleDecisionRecord(
                        visit_id=visit.id,
                        technician_id=visit.technician_id,
                        action="offer_alternatives",
                        slot_start=req_start,
                        slot_end=req_end,
                        reason=reason_text,
                        alternatives=alts,
                    )
                )
                logs.append(
                    DecisionLogDocument(
                        run_id=run_id,
                        visit_id=visit.id,
                        technician_id=visit.technician_id,
                        decision_type="reschedule_visit",
                        rationale=reason_text,
                        constraints_checked=["no_overlap", "pending_slot_reserved", "alternative_lookup"],
                        outcome="alternative_offered",
                        metadata={"alternatives": alts},
                    )
                )

            if not req_start or not req_end:
                alts = find_alternative_slots(visit.technician_id, orig_start.date(), occupied, self.tz_name)
                _hold_original_pending(
                    f"Reschedule request for visit {visit.id} lacked a specific slot; original kept reserved and alternatives offered.",
                    alts,
                )
                continue

            orig_tech = tech_map.get(visit.technician_id)
            chosen_tech_id: int | None = None
            candidate_techs = [visit.technician_id] + [
                tid for tid in tech_map if tid != visit.technician_id
            ]
            for tid in candidate_techs:
                cand_tech = tech_map.get(tid)
                if cand_tech and cand_tech.skills and not _has_skill(cand_tech, visit.appliance_type):
                    continue
                cand_busy = occupied.setdefault(tid, [])
                # Ignore the visit's own original slot when comparing against itself
                if not any(_overlaps(req_start, req_end, b_s, b_e) for b_s, b_e in cand_busy):
                    chosen_tech_id = tid
                    break

            if chosen_tech_id is None:
                alt_tech_id = (
                    visit.technician_id
                    if (orig_tech and (not orig_tech.skills or _has_skill(orig_tech, visit.appliance_type)))
                    else next(
                        (tid for tid, t in tech_map.items() if not t.skills or _has_skill(t, visit.appliance_type)),
                        visit.technician_id,
                    )
                )
                alts = find_alternative_slots(alt_tech_id, req_start.date(), occupied, self.tz_name)
                _hold_original_pending(
                    f"Requested slot {req_start.strftime('%I:%M %p IST').lstrip('0')} is full for skilled technicians; "
                    f"avoided double-booking, kept original slot reserved, and offered {len(alts)} alternative(s).",
                    alts,
                )
                continue

            occupied.setdefault(chosen_tech_id, []).append((req_start, req_end))
            actually_moved = (req_start != orig_start) or (chosen_tech_id != visit.technician_id)
            if actually_moved:
                freed_slots.append(
                    {
                        "source_visit_id": visit.id,
                        "technician_id": visit.technician_id,
                        "slot_start": orig_start,
                        "slot_end": orig_end,
                        "appliance_type": visit.appliance_type,
                    }
                )
            final_schedule.append(
                FinalScheduleSchema(
                    visit_id=visit.id,
                    customer_id=visit.customer_id,
                    technician_id=chosen_tech_id,
                    slot_start=req_start,
                    slot_end=req_end,
                    status=FinalScheduleStatus.CONFIRMED,
                    source="rescheduled" if actually_moved else "original",
                    decision_log_ref=f"{run_id}:visit:{visit.id}",
                )
            )
            if actually_moved:
                reason = (
                    f"Rescheduled visit {visit.id} to free slot {req_start.strftime('%I:%M %p IST').lstrip('0')} "
                    f"with skilled technician {chosen_tech_id}."
                )
                action = "reschedule_booked"
                outcome_lbl = "rescheduled"
            else:
                reason = (
                    f"Visit {visit.id} remains at its original slot {req_start.strftime('%I:%M %p IST').lstrip('0')} "
                    f"with technician {chosen_tech_id}."
                )
                action = "keep_confirmed"
                outcome_lbl = "confirmed"

            decisions.append(
                ScheduleDecisionRecord(
                    visit_id=visit.id,
                    technician_id=chosen_tech_id,
                    action=action,
                    slot_start=req_start,
                    slot_end=req_end,
                    reason=reason,
                )
            )
            logs.append(
                DecisionLogDocument(
                    run_id=run_id,
                    visit_id=visit.id,
                    technician_id=chosen_tech_id,
                    decision_type="reschedule_visit" if actually_moved else "confirm_visit",
                    rationale=reason,
                    constraints_checked=["no_overlap", "skill_match", "free_slot_confirmed"],
                    outcome=outcome_lbl,
                )
            )

        return OptimizationResult(
            final_schedule=final_schedule,
            reserved_pending=reserved_pending,
            freed_slots=freed_slots,
            decisions=decisions,
            decision_logs=logs,
            escalated_visit_ids=escalated_visit_ids,
            occupied_by_tech=occupied,
        )


WaitlistConfirmFn = Callable[[WaitingListEntrySchema, dict[str, Any]], bool]


class DefaultWaitlistOptimizer:
    """Fills freed slots deterministically by priority/skill/window after confirmation."""

    def __init__(self, timezone_name: str | None = None) -> None:
        self.tz_name = timezone_name or get_settings().default_timezone

    def match_waitlist(
        self,
        freed_slots: list[dict[str, Any]],
        waiting_list: list[WaitingListEntrySchema],
        technician_ids: list[int],
    ) -> list[dict[str, Any]]:
        """Protocol method returning candidate offers (does NOT auto-book)."""
        matches: list[dict[str, Any]] = []
        ordered = sorted(waiting_list, key=lambda e: (e.priority, e.id or 0))
        for slot in freed_slots:
            s_start: datetime = slot["slot_start"]
            s_end: datetime = slot["slot_end"]
            for entry in ordered:
                if entry.status.value != "waiting":
                    continue
                if entry.preferred_window_start and entry.preferred_window_end:
                    if not _overlaps(s_start, s_end, entry.preferred_window_start, entry.preferred_window_end):
                        continue
                matches.append(
                    {
                        "waitlist_entry_id": entry.id,
                        "customer_id": entry.customer_id,
                        "technician_id": slot["technician_id"],
                        "slot_start": s_start,
                        "slot_end": s_end,
                        "appliance_type": entry.appliance_type,
                    }
                )
                break
        return matches

    def fill_freed_slots(
        self,
        freed_slots: list[dict[str, Any]],
        waiting_list: list[WaitingListEntrySchema],
        technicians: list[TechnicianSchema],
        run_id: str,
        confirm_fn: WaitlistConfirmFn | None = None,
        occupied_by_tech: dict[int, list[tuple[datetime, datetime]]] | None = None,
    ) -> tuple[list[dict[str, Any]], list[ScheduleDecisionRecord], list[DecisionLogDocument]]:
        """Offer freed slots in priority order; ONLY book when free AND confirm_fn returns True."""
        tz = ZoneInfo(self.tz_name)
        tech_map = {t.id: t for t in technicians if t.id is not None}
        ordered = sorted(waiting_list, key=lambda e: (e.priority, e.id or 0))
        booked_entry_ids: set[int] = set()
        busy_map: dict[int, list[tuple[datetime, datetime]]] = {
            tid: list(slots) for tid, slots in (occupied_by_tech or {}).items()
        }

        booked_assignments: list[dict[str, Any]] = []
        decisions: list[ScheduleDecisionRecord] = []
        logs: list[DecisionLogDocument] = []

        for slot in freed_slots:
            s_start: datetime = slot["slot_start"].astimezone(tz)
            s_end: datetime = slot["slot_end"].astimezone(tz)
            tech_id: int = slot["technician_id"]
            tech = tech_map.get(tech_id)
            tech_busy = busy_map.setdefault(tech_id, [])

            # Safety guard: NEVER offer or book a slot that overlaps any reserved/confirmed booking
            if any(_overlaps(s_start, s_end, b_s, b_e) for b_s, b_e in tech_busy):
                continue

            filled = False

            for entry in ordered:
                if entry.id is None or entry.id in booked_entry_ids:
                    continue
                if entry.status.value != "waiting":
                    continue
                if tech and not _has_skill(tech, entry.appliance_type):
                    continue
                if entry.preferred_window_start and entry.preferred_window_end:
                    w_start = entry.preferred_window_start.astimezone(tz)
                    w_end = entry.preferred_window_end.astimezone(tz)
                    if not _overlaps(s_start, s_end, w_start, w_end):
                        continue

                # Never auto-schedule without explicit confirmation
                accepted = bool(confirm_fn(entry, slot)) if confirm_fn is not None else False
                if accepted:
                    booked_entry_ids.add(entry.id)
                    tech_busy.append((s_start, s_end))
                    assignment = {
                        "waitlist_entry_id": entry.id,
                        "customer_id": entry.customer_id,
                        "technician_id": tech_id,
                        "appliance_type": entry.appliance_type,
                        "issue_summary": entry.issue_summary,
                        "slot_start": s_start,
                        "slot_end": s_end,
                        "source": "waitlist_backfill",
                    }
                    booked_assignments.append(assignment)
                    reason = (
                        f"Booked waitlisted entry {entry.id} (P{entry.priority}) into freed "
                        f"{s_start.strftime('%H:%M IST')} slot after customer confirmation."
                    )
                    decisions.append(
                        ScheduleDecisionRecord(
                            waitlist_entry_id=entry.id,
                            technician_id=tech_id,
                            action="waitlist_booked",
                            slot_start=s_start,
                            slot_end=s_end,
                            reason=reason,
                        )
                    )
                    logs.append(
                        DecisionLogDocument(
                            run_id=run_id,
                            waitlist_entry_id=entry.id,
                            technician_id=tech_id,
                            decision_type="book_waitlist_slot",
                            rationale=reason,
                            constraints_checked=["priority_order", "skill_match", "window_match", "confirmed"],
                            outcome="waitlist_booked",
                        )
                    )
                    filled = True
                    break
                else:
                    reason = (
                        f"Offered freed {s_start.strftime('%H:%M IST')} slot to waitlisted entry "
                        f"{entry.id}; not booked without confirmation."
                    )
                    decisions.append(
                        ScheduleDecisionRecord(
                            waitlist_entry_id=entry.id,
                            technician_id=tech_id,
                            action="waitlist_offer_pending_or_declined",
                            slot_start=s_start,
                            slot_end=s_end,
                            reason=reason,
                        )
                    )
                    logs.append(
                        DecisionLogDocument(
                            run_id=run_id,
                            waitlist_entry_id=entry.id,
                            technician_id=tech_id,
                            decision_type="offer_waitlist_slot",
                            rationale=reason,
                            constraints_checked=["priority_order", "skill_match", "requires_confirmation"],
                            outcome="offer_not_confirmed",
                        )
                    )

            if not filled:
                reason = f"Freed slot {s_start.strftime('%H:%M IST')} for tech {tech_id} left open (no confirmed waitlist match)."
                decisions.append(
                    ScheduleDecisionRecord(
                        technician_id=tech_id,
                        action="slot_left_open",
                        slot_start=s_start,
                        slot_end=s_end,
                        reason=reason,
                    )
                )

        return booked_assignments, decisions, logs


def persist_final_schedule_idempotent(
    session: Session,
    entries: list[FinalScheduleSchema],
) -> dict[str, int]:
    """Transactionally upsert final_schedule rows by visit_id with savepoint overlap protection."""
    counts = {"inserted": 0, "updated": 0, "conflict_skipped": 0}
    for entry in entries:
        try:
            with session.begin_nested():
                existing = session.scalar(
                    select(FinalSchedule).where(FinalSchedule.visit_id == entry.visit_id)
                )
                if existing is None:
                    session.add(
                        FinalSchedule(
                            visit_id=entry.visit_id,
                            customer_id=entry.customer_id,
                            technician_id=entry.technician_id,
                            slot_start=entry.slot_start,
                            slot_end=entry.slot_end,
                            status=entry.status.value,
                            source=entry.source,
                            decision_log_ref=entry.decision_log_ref,
                        )
                    )
                    session.flush()
                    counts["inserted"] += 1
                else:
                    existing.technician_id = entry.technician_id
                    existing.slot_start = entry.slot_start
                    existing.slot_end = entry.slot_end
                    existing.status = entry.status.value
                    existing.source = entry.source
                    existing.decision_log_ref = entry.decision_log_ref
                    session.flush()
                    counts["updated"] += 1
        except IntegrityError:
            counts["conflict_skipped"] += 1
    return counts


def persist_waitlist_backfill_idempotent(
    session: Session,
    assignments: list[dict[str, Any]],
    run_id: str,
) -> dict[str, int]:
    """Transactionally book confirmed waitlist assignments into visits and final_schedule.

    Idempotent: skips entries already booked for the same customer/slot, and protects
    against technician overlaps using PostgreSQL exclusion constraints + savepoints.
    """
    from src.db.models import WaitingListEntry, WaitlistStatus

    counts = {"booked": 0, "already_booked": 0, "conflict_skipped": 0}
    for item in assignments:
        wl_id = item.get("waitlist_entry_id")
        cust_id = item["customer_id"]
        tech_id = item["technician_id"]
        slot_start: datetime = item["slot_start"]
        slot_end: datetime = item["slot_end"]

        try:
            with session.begin_nested():
                existing_visit = session.scalar(
                    select(Visit).where(
                        Visit.customer_id == cust_id,
                        Visit.scheduled_start == slot_start,
                        Visit.status.in_([VisitStatus.SCHEDULED.value, VisitStatus.CONFIRMED.value]),
                    )
                )
                if existing_visit is not None:
                    counts["already_booked"] += 1
                    continue

                visit = Visit(
                    customer_id=cust_id,
                    technician_id=tech_id,
                    appliance_type=item["appliance_type"],
                    issue_summary=item.get("issue_summary", "Waitlist backfill"),
                    scheduled_start=slot_start,
                    scheduled_end=slot_end,
                    status=VisitStatus.CONFIRMED.value,
                    priority=1,
                )
                session.add(visit)
                session.flush()

                session.add(
                    FinalSchedule(
                        visit_id=visit.id,
                        customer_id=cust_id,
                        technician_id=tech_id,
                        slot_start=slot_start,
                        slot_end=slot_end,
                        status=FinalScheduleStatus.CONFIRMED.value,
                        source="waitlist_backfill",
                        decision_log_ref=f"{run_id}:waitlist:{wl_id}",
                    )
                )
                if wl_id is not None:
                    wl_row = session.scalar(
                        select(WaitingListEntry).where(WaitingListEntry.id == wl_id)
                    )
                    if wl_row is not None:
                        wl_row.status = WaitlistStatus.BOOKED.value
                session.flush()
                counts["booked"] += 1
        except IntegrityError:
            counts["conflict_skipped"] += 1
    return counts

