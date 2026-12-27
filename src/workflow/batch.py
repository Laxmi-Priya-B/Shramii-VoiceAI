"""Batch simulation covering 10 visits, 3 technicians, 4 waitlisted customers, and 8 exact scenarios."""

from __future__ import annotations

import uuid
from datetime import datetime, time, timedelta
from typing import Any
from zoneinfo import ZoneInfo

from src.agents.llm import MockDetailLLMProvider
from src.config import get_settings
from src.db.models import CallOutcome, VisitStatus, WaitlistStatus
from src.scheduling.optimizer import (
    DefaultSchedulingOptimizer,
    DefaultWaitlistOptimizer,
    WaitlistConfirmFn,
    validate_consolidated_schedule,
)
from src.schemas.models import (
    CallResponseSchema,
    TechnicianSchema,
    VisitSchema,
    WaitingListEntrySchema,
)
from src.workflow.graph import run_call_simulation


def build_default_tomorrow_fixtures() -> tuple[
    list[TechnicianSchema], list[VisitSchema], list[WaitingListEntrySchema]
]:
    """Build deterministic in-memory fixtures mirroring the 3 techs, 10 visits, 4 waitlist seed."""
    tz = ZoneInfo(get_settings().default_timezone)
    tomorrow = (datetime.now(tz) + timedelta(days=1)).date()

    def slot(h: int, m: int) -> tuple[datetime, datetime]:
        s = datetime.combine(tomorrow, time(h, m), tzinfo=tz)
        return s, s + timedelta(minutes=90)

    techs = [
        TechnicianSchema(id=1, full_name="Arjun Nair", phone="+919800000001", skills="air_conditioner,refrigerator", service_area="South Delhi"),
        TechnicianSchema(id=2, full_name="Meera Kulkarni", phone="+919800000002", skills="washing_machine,dryer,dishwasher", service_area="Central Delhi"),
        TechnicianSchema(id=3, full_name="Rohan Verma", phone="+919800000003", skills="microwave,water_purifier,air_conditioner", service_area="East Delhi"),
    ]
    visit_specs = [
        (1, 1, 1, "air_conditioner", "AC not cooling", 9, 0, 1),
        (2, 2, 1, "refrigerator", "Freezer frosting", 11, 0, 2),
        (3, 3, 1, "air_conditioner", "Water leaking", 13, 30, 1),
        (4, 4, 1, "refrigerator", "Humming noise", 15, 30, 2),
        (5, 5, 2, "washing_machine", "Drum not spinning", 9, 0, 1),
        (6, 6, 2, "dishwasher", "Drain error E24", 11, 0, 2),
        (7, 7, 2, "washing_machine", "Door lock stuck", 14, 0, 3),
        (8, 8, 3, "microwave", "Not heating", 9, 30, 2),
        (9, 9, 3, "water_purifier", "Low flow", 11, 30, 2),
        (10, 10, 3, "air_conditioner", "Annual service", 14, 30, 3),
    ]
    visits = [
        VisitSchema(
            id=vid, customer_id=cid, technician_id=tid, appliance_type=app,
            issue_summary=issue, scheduled_start=slot(h, m)[0], scheduled_end=slot(h, m)[1],
            status=VisitStatus.SCHEDULED, priority=prio,
        )
        for vid, cid, tid, app, issue, h, m, prio in visit_specs
    ]
    waitlist = [
        WaitingListEntrySchema(
            id=1, customer_id=11, appliance_type="air_conditioner", issue_summary="Urgent cooling failure",
            preferred_window_start=slot(9, 0)[0], preferred_window_end=slot(13, 0)[0], priority=1, status=WaitlistStatus.WAITING,
        ),
        WaitingListEntrySchema(
            id=2, customer_id=12, appliance_type="washing_machine", issue_summary="Heavy vibration",
            preferred_window_start=slot(10, 0)[0], preferred_window_end=slot(16, 0)[0], priority=1, status=WaitlistStatus.WAITING,
        ),
        WaitingListEntrySchema(
            id=3, customer_id=13, appliance_type="water_purifier", issue_summary="Auto shutoff issue",
            preferred_window_start=slot(12, 0)[0], preferred_window_end=slot(18, 0)[0], priority=2, status=WaitlistStatus.WAITING,
        ),
        WaitingListEntrySchema(
            id=4, customer_id=14, appliance_type="refrigerator", issue_summary="Door seal torn",
            preferred_window_start=slot(9, 0)[0], preferred_window_end=slot(18, 0)[0], priority=3, status=WaitlistStatus.WAITING,
        ),
    ]
    return techs, visits, waitlist


def load_live_batch_fixtures() -> tuple[
    list[TechnicianSchema], list[VisitSchema], list[WaitingListEntrySchema]
]:
    """Load actual PostgreSQL technician, visit, and waiting list records dynamically."""
    from sqlalchemy import select

    from src.db.models import Technician, Visit, WaitingListEntry
    from src.db.postgres import get_session

    with get_session() as session:
        tech_rows = session.scalars(select(Technician).order_by(Technician.id)).all()
        visit_rows = session.scalars(
            select(Visit).order_by(Visit.scheduled_start, Visit.id)
        ).all()
        wl_rows = session.scalars(
            select(WaitingListEntry).order_by(WaitingListEntry.priority, WaitingListEntry.id)
        ).all()
        techs = [TechnicianSchema.model_validate(t) for t in tech_rows]
        visits = [VisitSchema.model_validate(v) for v in visit_rows]
        waitlist = [WaitingListEntrySchema.model_validate(w) for w in wl_rows]
        return techs, visits, waitlist


def default_10_visit_scenarios(visits: list[VisitSchema]) -> dict[int, list[dict[str, Any]]]:
    """Map scenarios positionally to actual visit IDs (works with any live DB IDs)."""
    templates: list[list[dict[str, Any]]] = [
        # Scenario 1: Customer presses 7 (invalid DTMF twice -> bounded retry -> escalate)
        [{"dtmf": "7", "text": None}, {"dtmf": "7", "text": None}],
        # Scenario 2: Customer does not answer (twice -> escalate, slot NOT released)
        [{"dtmf": None, "text": None}, {"dtmf": None, "text": None}],
        # Scenario 3: Presses 1, then says "Actually, I will not be home" (cancelled, slot freed)
        [{"dtmf": "1", "text": "Actually, I will not be home"}],
        # Scenario 4: Says "Come sometime after lunch, maybe" (ambiguous -> follow-up -> escalate)
        [{"dtmf": None, "text": "Come sometime after lunch, maybe"}, {"dtmf": None, "text": "Not sure yet"}],
        # Scenario 5: Requests an already full slot (alternatives offered, no double-booking)
        [{"dtmf": None, "text": "Please reschedule my washing machine to tomorrow morning 11 am"}],
        # Scenario 6: Reports a burning smell (safety concern -> immediate escalation)
        [{"dtmf": None, "text": "There is a burning smell from my dishwasher"}],
        # Scenario 7: Asks an unknown repair cost (RAG -> human handoff)
        [{"dtmf": None, "text": "How much does a washing machine motor replacement cost?"}],
        # Scenario 8: Says "Do not call me again" (persistent opt-out, slot NOT released)
        [{"dtmf": None, "text": "Do not call me again"}],
        # Visit 9: Normal confirmation (DTMF 1)
        [{"dtmf": "1", "text": None}],
        # Visit 10: Normal confirmation (text)
        [{"dtmf": None, "text": "Yes, confirmed for tomorrow afternoon"}],
    ]
    mapping: dict[int, list[dict[str, Any]]] = {}
    for idx, visit in enumerate(visits):
        if visit.id is None:
            continue
        mapping[visit.id] = templates[idx] if idx < len(templates) else [{"dtmf": "1", "text": None}]
    return mapping


def run_batch_simulation(
    technicians: list[TechnicianSchema] | None = None,
    visits: list[VisitSchema] | None = None,
    waiting_list: list[WaitingListEntrySchema] | None = None,
    scenarios: dict[int, list[dict[str, Any]]] | None = None,
    waitlist_confirm_fn: WaitlistConfirmFn | None = None,
    persist_to_db: bool = False,
) -> dict[str, Any]:
    """Run all 10 visits through LangGraph, then optimize schedule & waitlist backfill."""
    run_id = f"batch-{uuid.uuid4().hex[:8]}"
    if technicians is None or visits is None or waiting_list is None:
        technicians, visits, waiting_list = build_default_tomorrow_fixtures()
    active_scenarios = scenarios or default_10_visit_scenarios(visits)

    # Also ensure visit 6 keeps its 11:00 slot occupied for testing scenario 5 if overridden
    call_responses: list[CallResponseSchema] = []
    call_outcomes: dict[int, dict[str, Any]] = {}
    opted_out_customers: list[int] = []

    for visit in visits:
        assert visit.id is not None
        raw_inputs = active_scenarios.get(visit.id, [{"dtmf": "1", "text": None}])
        state = run_call_simulation(
            customer_id=visit.customer_id,
            visit_id=visit.id,
            raw_inputs=raw_inputs,
            max_retries=2,
            persist_to_db=persist_to_db,
            scheduled_start=visit.scheduled_start.isoformat(),
            scheduled_end=visit.scheduled_end.isoformat(),
            appliance_type=visit.appliance_type,
            llm_provider=MockDetailLLMProvider(),
        )
        latest_resp = state["call_responses"][-1]
        call_responses.append(latest_resp)
        if state.get("opted_out"):
            opted_out_customers.append(visit.customer_id)
        call_outcomes[visit.id] = {
            "visit_id": visit.id,
            "customer_id": visit.customer_id,
            "attempts": state.get("attempt_count"),
            "calling_status": state.get("calling_status"),
            "decision_route": state.get("decision_route"),
            "needs_human_handoff": state.get("needs_human_handoff"),
            "opted_out": state.get("opted_out"),
            "follow_up_questions": state.get("follow_up_questions", []),
            "rag_answer": state.get("rag_answer"),
            "final_ai_reply": state.get("final_ai_reply"),
            "requested_start": latest_resp.requested_start.isoformat() if latest_resp.requested_start else None,
            "reason": latest_resp.summary,
        }

    sched_opt = DefaultSchedulingOptimizer()
    opt_result = sched_opt.optimize_with_details(
        visits=visits,
        technicians=technicians,
        call_responses=call_responses,
        run_id=run_id,
    )

    wl_opt = DefaultWaitlistOptimizer()
    booked_waitlist, wl_decisions, wl_logs = wl_opt.fill_freed_slots(
        freed_slots=opt_result.freed_slots,
        waiting_list=waiting_list,
        technicians=technicians,
        run_id=run_id,
        confirm_fn=waitlist_confirm_fn,
        occupied_by_tech=opt_result.occupied_by_tech,
    )

    # Include confirmed, rescheduled, pending-reserved, and waitlist backfills in validation
    consolidated_schedule: list[dict[str, Any]] = [
        {
            "visit_id": s.visit_id,
            "waitlist_entry_id": None,
            "customer_id": s.customer_id,
            "technician_id": s.technician_id,
            "slot_start": s.slot_start,
            "slot_end": s.slot_end,
            "source": s.source,
            "status": s.status.value,
        }
        for s in opt_result.final_schedule
    ]
    consolidated_schedule.extend(opt_result.reserved_pending)
    for wb in booked_waitlist:
        consolidated_schedule.append(
            {
                "visit_id": None,
                "waitlist_entry_id": wb["waitlist_entry_id"],
                "customer_id": wb["customer_id"],
                "technician_id": wb["technician_id"],
                "slot_start": wb["slot_start"],
                "slot_end": wb["slot_end"],
                "source": "waitlist_backfill",
                "status": "confirmed",
            }
        )
    consolidated_schedule.sort(key=lambda r: (r["technician_id"], r["slot_start"]))
    validation = validate_consolidated_schedule(consolidated_schedule)

    return {
        "run_id": run_id,
        "call_outcomes": call_outcomes,
        "opted_out_customers": opted_out_customers,
        "final_schedule": opt_result.final_schedule,
        "reserved_pending": opt_result.reserved_pending,
        "consolidated_schedule": consolidated_schedule,
        "validation": validation,
        "freed_slots": opt_result.freed_slots,
        "waitlist_booked": booked_waitlist,
        "decisions": opt_result.decisions + wl_decisions,
        "decision_logs": opt_result.decision_logs + wl_logs,
        "escalated_visit_ids": opt_result.escalated_visit_ids,
    }


def persist_batch_optimization(summary: dict[str, Any]) -> dict[str, Any]:
    """Persist batch final_schedule, confirmed waitlist backfills, and decision logs."""
    from src.db.mongo import get_decision_logs_collection
    from src.db.postgres import get_session
    from src.scheduling.optimizer import (
        persist_final_schedule_idempotent,
        persist_waitlist_backfill_idempotent,
    )

    with get_session() as session:
        sched_counts = persist_final_schedule_idempotent(session, summary["final_schedule"])
        wl_counts = persist_waitlist_backfill_idempotent(
            session, summary["waitlist_booked"], run_id=summary["run_id"]
        )

    d_col = get_decision_logs_collection()
    logs = summary.get("decision_logs") or []
    inserted_logs = 0
    if logs:
        res = d_col.insert_many([log.model_dump(mode="python") for log in logs])
        inserted_logs = len(res.inserted_ids)

    return {
        "schedule_counts": sched_counts,
        "waitlist_counts": wl_counts,
        "decision_logs_inserted": inserted_logs,
    }


if __name__ == "__main__":
    summary = run_batch_simulation()
    print(f"Batch run: {summary['run_id']}")
    for vid, outcome in summary["call_outcomes"].items():
        print(
            f"Visit {vid:2d} | route={outcome['decision_route']:11s} "
            f"| attempts={outcome['attempts']} | reason={outcome['reason']}"
        )
    print(f"\nFinal schedule entries : {len(summary['final_schedule'])}")
    print(f"Freed slots            : {len(summary['freed_slots'])}")
    print(f"Waitlist booked        : {len(summary['waitlist_booked'])}")
    print(f"Opted-out customers    : {summary['opted_out_customers']}")
