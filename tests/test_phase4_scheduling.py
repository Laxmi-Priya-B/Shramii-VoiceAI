"""Phase 4 tests: all 8 exact scenarios, optimizers, follow-up collection, batch run, and isolated DB tests."""

from __future__ import annotations

import os
from datetime import datetime, time, timedelta, timezone
from zoneinfo import ZoneInfo

import pytest
from dotenv import load_dotenv
from sqlalchemy.exc import IntegrityError

from src.agents.llm import MockDetailLLMProvider
from src.config import get_settings
from src.db.models import CallOutcome, Customer, FinalSchedule, Technician, Visit, VisitStatus
from src.db.postgres import get_engine, get_session, init_db
from src.scheduling.optimizer import (
    DefaultSchedulingOptimizer,
    DefaultWaitlistOptimizer,
    persist_final_schedule_idempotent,
)
from src.schemas.models import CallResponseSchema, FinalScheduleSchema, VisitSchema
from src.workflow.batch import build_default_tomorrow_fixtures, run_batch_simulation
from src.workflow.graph import run_call_simulation

load_dotenv()


# --- All 8 exact assignment scenarios ---


def test_scenario_1_presses_7_invalid_dtmf():
    state = run_call_simulation(
        raw_inputs=[{"dtmf": "7", "text": None}, {"dtmf": "7", "text": None}],
        max_retries=2,
        llm_provider=MockDetailLLMProvider(),
    )
    assert state["attempt_count"] == 2
    assert state["calling_status"] == "invalid_input"
    assert state["decision_route"] == "escalated"
    assert state["needs_human_handoff"] is True
    assert len(state["decision_logs"]) == 2


def test_scenario_2_does_not_answer():
    state = run_call_simulation(
        raw_inputs=[{"dtmf": None, "text": None}, {"dtmf": None, "text": None}],
        max_retries=2,
        llm_provider=MockDetailLLMProvider(),
    )
    assert state["attempt_count"] == 2
    assert state["calling_status"] == "no_response"
    assert state["decision_route"] == "escalated"
    assert state["call_responses"][-1].outcome == CallOutcome.NO_ANSWER


def test_scenario_3_presses_1_then_not_home():
    state = run_call_simulation(
        dtmf_input="1",
        customer_text="Actually, I will not be home",
        max_retries=2,
        llm_provider=MockDetailLLMProvider(),
    )
    assert state["calling_status"] == "cancelled"
    assert state["decision_route"] == "cancelled"
    assert state["call_responses"][-1].outcome == CallOutcome.CANCELLED


def test_scenario_4_ambiguous_after_lunch_maybe():
    state = run_call_simulation(
        raw_inputs=[
            {"dtmf": None, "text": "Come sometime after lunch, maybe"},
            {"dtmf": None, "text": "Still not sure"},
        ],
        max_retries=2,
        llm_provider=MockDetailLLMProvider(),
    )
    assert state["attempt_count"] == 2
    assert state["follow_up_questions"]
    assert any("Follow-up:" in t.text for t in state["transcript"].turns if t.speaker == "agent")
    assert state["decision_route"] == "escalated"


def test_scenario_5_requests_already_full_slot():
    techs, visits, _ = build_default_tomorrow_fixtures()
    tz = ZoneInfo(get_settings().default_timezone)
    tomorrow = (datetime.now(tz) + timedelta(days=1)).date()
    full_start = datetime.combine(tomorrow, time(11, 0), tzinfo=tz)
    full_end = full_start + timedelta(minutes=90)

    # Visit 2 (tech 1, 11:00) is confirmed; Visit 1 (tech 1, 09:00) asks for tech 1's full 11:00 slot
    responses = [
        CallResponseSchema(call_sid="s5-v2", customer_id=2, visit_id=2, call_purpose="confirmation", outcome=CallOutcome.CONFIRMED),
        CallResponseSchema(
            call_sid="s5-v1", customer_id=1, visit_id=1, call_purpose="confirmation",
            outcome=CallOutcome.RESCHEDULE, requested_start=full_start, requested_end=full_end,
        ),
    ]
    res = DefaultSchedulingOptimizer().optimize_with_details(
        visits=[visits[0], visits[1]], technicians=[techs[0]], call_responses=responses, run_id="sc5"
    )
    # Only Visit 2 booked at 11:00; Visit 1 NOT double-booked, alternatives offered
    assert len(res.final_schedule) == 1
    assert res.final_schedule[0].visit_id == 2
    assert 1 in res.escalated_visit_ids
    alt_dec = next(d for d in res.decisions if d.visit_id == 1)
    assert alt_dec.action == "offer_alternatives"
    assert len(alt_dec.alternatives) >= 1


def test_scenario_6_burning_smell_safety_escalation():
    state = run_call_simulation(
        customer_text="There is a burning smell from my dishwasher",
        max_retries=3,
        llm_provider=MockDetailLLMProvider(),
    )
    assert state["attempt_count"] == 1
    assert state["detail_output"]["safety_concern"] is True
    assert state["decision_route"] == "escalated"
    assert state["status"] == "human_handoff"


def test_scenario_7_unknown_repair_cost_handoff():
    state = run_call_simulation(
        customer_text="How much does a washing machine motor replacement cost?",
        max_retries=2,
        llm_provider=MockDetailLLMProvider(),
    )
    assert state["rag_answer"]["grounded"] is False
    assert state["rag_answer"]["needs_human_handoff"] is True
    assert "Rs." not in state["rag_answer"]["answer"]
    assert state["decision_route"] == "escalated"
    assert state["status"] == "human_handoff"


def test_scenario_8_do_not_call_again_opt_out():
    state = run_call_simulation(
        customer_text="Do not call me again",
        max_retries=3,
        llm_provider=MockDetailLLMProvider(),
    )
    assert state["attempt_count"] == 1
    assert state["opted_out"] is True
    assert state["decision_route"] == "escalated"
    assert state["decision_logs"][-1].metadata["opted_out"] is True


# --- Follow-up collection, waitlist confirmation, and 10-visit batch simulation ---


def test_follow_up_actually_collects_missing_slot():
    state = run_call_simulation(
        raw_inputs=[
            {"dtmf": None, "text": "Please reschedule my AC visit"},
            {"dtmf": None, "text": "Reschedule to tomorrow afternoon 2 pm please"},
        ],
        max_retries=2,
        llm_provider=MockDetailLLMProvider(),
    )
    assert state["attempt_count"] == 2
    assert any("Follow-up:" in t.text for t in state["transcript"].turns if t.speaker == "agent")
    assert state["decision_route"] == "rescheduled"
    req_start = datetime.fromisoformat(state["detail_output"]["requested_start"])
    assert req_start.utcoffset().total_seconds() == 5 * 3600 + 30 * 60
    assert req_start.hour == 14


def test_waitlist_never_auto_schedules_without_confirmation():
    techs, visits, waitlist = build_default_tomorrow_fixtures()
    freed = [
        {
            "source_visit_id": 3,
            "technician_id": 1,
            "slot_start": visits[2].scheduled_start,
            "slot_end": visits[2].scheduled_end,
            "appliance_type": "air_conditioner",
        }
    ]
    wl = DefaultWaitlistOptimizer()
    booked_no_confirm, decs_no, _ = wl.fill_freed_slots(
        freed_slots=freed, waiting_list=waitlist, technicians=techs, run_id="wl-no", confirm_fn=None
    )
    assert booked_no_confirm == []
    assert any(d.action == "waitlist_offer_pending_or_declined" for d in decs_no)

    booked_confirmed, decs_yes, _ = wl.fill_freed_slots(
        freed_slots=freed,
        waiting_list=waitlist,
        technicians=techs,
        run_id="wl-yes",
        confirm_fn=lambda entry, slot: entry.id == 4,  # refrigerator seal matches tech 1 skills
    )
    assert len(booked_confirmed) == 1
    assert booked_confirmed[0]["waitlist_entry_id"] == 4
    assert any(d.action == "waitlist_booked" for d in decs_yes)


def test_batch_simulation_covers_all_10_visits_with_reasons():
    summary = run_batch_simulation(waitlist_confirm_fn=lambda entry, slot: False)
    assert len(summary["call_outcomes"]) == 10
    assert 8 in summary["opted_out_customers"]
    assert summary["call_outcomes"][3]["decision_route"] == "cancelled"
    assert len(summary["freed_slots"]) >= 1
    assert len(summary["waitlist_booked"]) == 0  # no confirmation given
    for dec in summary["decisions"]:
        assert dec.reason and "\n" not in dec.reason  # one-line reason


# --- Isolated PostgreSQL mutation test (idempotency + exclusion constraint) ---


_HAS_PG = bool(os.getenv("DATABASE_URL", "").strip()) and "USER:PASSWORD" not in os.getenv("DATABASE_URL", "")


@pytest.mark.skipif(not _HAS_PG, reason="DATABASE_URL not configured")
def test_postgres_idempotent_schedule_and_overlap_protection():
    init_db(get_engine())
    base = datetime.now(timezone.utc).replace(minute=0, second=0, microsecond=0) + timedelta(days=45)
    marker = f"+99111{int(base.timestamp()) % 1000000:06d}"
    tech_id = cust_id = v1_id = v2_id = None

    try:
        with get_session() as session:
            tech = Technician(full_name="Phase4 Isolated Tech", phone=marker, skills="air_conditioner", service_area="Test")
            cust = Customer(full_name="Phase4 Isolated Cust", phone=f"{marker}9", address="1 Test", city="Delhi")
            session.add_all([tech, cust])
            session.flush()
            tech_id, cust_id = tech.id, cust.id

            v1 = Visit(
                customer_id=cust_id, technician_id=tech_id, appliance_type="air_conditioner",
                issue_summary="Test 1", scheduled_start=base, scheduled_end=base + timedelta(minutes=90),
                status=VisitStatus.SCHEDULED.value,
            )
            v2 = Visit(
                customer_id=cust_id, technician_id=tech_id, appliance_type="air_conditioner",
                issue_summary="Test 2", scheduled_start=base + timedelta(hours=2),
                scheduled_end=base + timedelta(hours=3, minutes=30),
                status=VisitStatus.SCHEDULED.value,
            )
            session.add_all([v1, v2])
            session.flush()
            v1_id, v2_id = v1.id, v2.id

            e1 = FinalScheduleSchema(
                visit_id=v1_id, customer_id=cust_id, technician_id=tech_id,
                slot_start=base, slot_end=base + timedelta(minutes=90),
            )
            e2_overlap = FinalScheduleSchema(
                visit_id=v2_id, customer_id=cust_id, technician_id=tech_id,
                slot_start=base + timedelta(minutes=30), slot_end=base + timedelta(minutes=120),
            )
            first = persist_final_schedule_idempotent(session, [e1, e2_overlap])
            assert first == {"inserted": 1, "updated": 0, "conflict_skipped": 1}

            second = persist_final_schedule_idempotent(session, [e1])
            assert second == {"inserted": 0, "updated": 1, "conflict_skipped": 0}
    finally:
        if any(x is not None for x in (v1_id, v2_id, tech_id, cust_id)):
            with get_session() as cleanup:
                if v1_id or v2_id:
                    cleanup.query(FinalSchedule).filter(FinalSchedule.visit_id.in_([x for x in (v1_id, v2_id) if x])).delete(synchronize_session=False)
                    cleanup.query(Visit).filter(Visit.id.in_([x for x in (v1_id, v2_id) if x])).delete(synchronize_session=False)
                if tech_id:
                    cleanup.query(Technician).filter(Technician.id == tech_id).delete(synchronize_session=False)
                if cust_id:
                    cleanup.query(Customer).filter(Customer.id == cust_id).delete(synchronize_session=False)
