"""Phase 6 regression tests for implicit rescheduling, alias normalization, live IDs, opt-out, and replies."""

from __future__ import annotations

from datetime import datetime, time, timedelta
from zoneinfo import ZoneInfo

from src.agents.llm import (
    DetailExtractionResult,
    GeminiDetailLLMProvider,
    MockDetailLLMProvider,
    build_customer_reply,
    normalize_appliance_type,
)
from src.db.models import CallOutcome, VisitStatus, WaitlistStatus
from src.scheduling.optimizer import DefaultSchedulingOptimizer
from src.schemas.models import (
    CallResponseSchema,
    TechnicianSchema,
    VisitSchema,
    WaitingListEntrySchema,
)
from src.workflow.batch import run_batch_simulation
from src.workflow.graph import run_call_simulation

IST = ZoneInfo("Asia/Kolkata")


def test_implicit_reschedule_hinglish_not_confirmed():
    tomorrow = (datetime.now(IST) + timedelta(days=1)).date()
    orig_start = datetime.combine(tomorrow, time(9, 0), tzinfo=IST)
    orig_end = orig_start + timedelta(minutes=90)

    state = run_call_simulation(
        customer_id=1,
        visit_id=15,
        customer_text="Kal subah nahi, dopahar 2 baje aa jaiye. AC thanda nahi kar raha hai.",
        scheduled_start=orig_start.isoformat(),
        scheduled_end=orig_end.isoformat(),
        appliance_type="air_conditioner",
        llm_provider=MockDetailLLMProvider(),
    )
    assert state["decision_route"] == "rescheduled"
    d_out = state["detail_output"]
    assert d_out["intent"] == "reschedule"
    assert d_out["appliance_type"] == "air_conditioner"
    req_start = datetime.fromisoformat(d_out["requested_start"])
    assert req_start.utcoffset().total_seconds() == 5 * 3600 + 30 * 60
    assert req_start.hour == 14
    assert state["final_ai_reply"]
    # Must NOT claim the reschedule is already booked/confirmed before optimizer runs
    assert "reschedule ho gaya" not in state["final_ai_reply"].lower()


def test_mocked_gemini_normalizes_alias_and_ist_time_and_detects_reschedule():
    tomorrow = (datetime.now(IST) + timedelta(days=1)).date()
    orig_start = datetime.combine(tomorrow, time(9, 0), tzinfo=IST)

    # Simulate Gemini returning alias "AC", intent=CONFIRMED, and naive 14:00 timestamp
    class FakeGeminiRunnable:
        def __call__(self, prompt_value):
            return DetailExtractionResult(
                language="hinglish",
                intent=CallOutcome.CONFIRMED,
                confidence=0.82,
                appliance_type="AC",
                issue_summary="Not cooling",
                requested_start=datetime.combine(tomorrow, time(14, 0)),  # naive!
            )

    provider = GeminiDetailLLMProvider(llm=FakeGeminiRunnable(), timezone_name="Asia/Kolkata")
    result = provider.extract(
        "Kal subah nahi, dopahar 2 baje aa jaiye",
        language="hinglish",
        context={"scheduled_start": orig_start.isoformat(), "appliance_type": "AC"},
    )
    assert result.appliance_type == "air_conditioner"
    assert result.requested_start is not None
    assert result.requested_start.utcoffset().total_seconds() == 5 * 3600 + 30 * 60
    assert result.intent == CallOutcome.RESCHEDULE


def test_appliance_alias_normalization():
    assert normalize_appliance_type("AC") == "air_conditioner"
    assert normalize_appliance_type("Split AC") == "air_conditioner"
    assert normalize_appliance_type("fridge") == "refrigerator"
    assert normalize_appliance_type("RO") == "water_purifier"


def test_opt_out_is_distinct_from_cancellation_and_keeps_slot():
    state = run_call_simulation(
        customer_text="Do not call me again",
        max_retries=3,
        llm_provider=MockDetailLLMProvider(),
    )
    assert state["opted_out"] is True
    assert state["decision_route"] == "escalated"
    assert state["call_responses"][-1].outcome != CallOutcome.CANCELLED


def test_batch_simulation_works_with_live_db_ids_8_to_10_and_15_to_24():
    tomorrow = (datetime.now(IST) + timedelta(days=1)).date()

    def s(h: int, m: int) -> tuple[datetime, datetime]:
        dt = datetime.combine(tomorrow, time(h, m), tzinfo=IST)
        return dt, dt + timedelta(minutes=90)

    techs = [
        TechnicianSchema(id=8, full_name="Tech A", phone="+911", skills="air_conditioner,refrigerator", service_area="South"),
        TechnicianSchema(id=9, full_name="Tech B", phone="+912", skills="washing_machine,dishwasher", service_area="Central"),
        TechnicianSchema(id=10, full_name="Tech C", phone="+913", skills="microwave,water_purifier,air_conditioner", service_area="East"),
    ]
    visits = [
        VisitSchema(id=15 + i, customer_id=100 + i, technician_id=8 + (i % 3),
                    appliance_type="air_conditioner" if i % 3 != 1 else "washing_machine",
                    issue_summary=f"Issue {i}", scheduled_start=s(9 + (i // 3) * 2, 0)[0],
                    scheduled_end=s(9 + (i // 3) * 2, 0)[1], status=VisitStatus.SCHEDULED, priority=2)
        for i in range(10)
    ]
    waitlist = [
        WaitingListEntrySchema(id=50, customer_id=200, appliance_type="air_conditioner",
                               issue_summary="Urgent AC", preferred_window_start=s(9, 0)[0],
                               preferred_window_end=s(18, 0)[0], priority=1, status=WaitlistStatus.WAITING)
    ]
    summary = run_batch_simulation(
        technicians=techs, visits=visits, waiting_list=waitlist,
        waitlist_confirm_fn=lambda entry, slot: True,
    )
    assert set(summary["call_outcomes"].keys()) == set(range(15, 25))
    assert summary["consolidated_schedule"]
    assert any(r["source"] == "waitlist_backfill" for r in summary["consolidated_schedule"])


def test_final_ai_reply_never_falsely_claims_rescheduled():
    reply = build_customer_reply(
        decision_route="rescheduled",
        language="hinglish",
        requested_start="2026-12-28T14:00:00+05:30",
        schedule_confirmed=False,
    )
    assert "note kar li hai" in reply.lower()
    assert "ho gaya" not in reply.lower()
