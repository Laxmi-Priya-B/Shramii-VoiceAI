"""Phase 5 tests: waitlist backfilling, persistent opt-out blocking, batch persistence, LangSmith demo."""

from __future__ import annotations

import os
from datetime import datetime, timedelta, timezone
from unittest.mock import patch

import pytest
from dotenv import load_dotenv

from src.agents.calling_agent import calling_agent_node
from src.agents.llm import MockDetailLLMProvider
from src.db.models import Customer, FinalSchedule, Technician, Visit, VisitStatus, WaitingListEntry, WaitlistStatus
from src.db.postgres import get_engine, get_session, init_db
from src.scheduling.optimizer import persist_waitlist_backfill_idempotent
from src.workflow.batch import run_batch_simulation
from src.workflow.graph import run_call_simulation
from src.workflow.langsmith_demo import run_langsmith_demo

load_dotenv()


def test_waitlist_backfill_with_simulated_confirmation():
    summary = run_batch_simulation(waitlist_confirm_fn=lambda entry, slot: True)
    assert len(summary["freed_slots"]) >= 1
    assert len(summary["waitlist_booked"]) >= 1
    first = summary["waitlist_booked"][0]
    assert first["source"] == "waitlist_backfill"
    assert any(d.action == "waitlist_booked" for d in summary["decisions"])


def test_persistent_opt_out_blocks_subsequent_call():
    with patch("src.agents.persistence.is_customer_opted_out", return_value=True):
        updates = calling_agent_node(
            {
                "customer_id": 8,
                "current_visit_id": 8,
                "dtmf_input": "1",
                "persist_to_db": True,
                "attempt_count": 0,
                "max_retries": 2,
            }
        )
    assert updates["calling_status"] == "opt_out"
    assert updates["opted_out"] is True
    assert updates["status"] == "opted_out_blocked"
    assert "blocked" in updates["transcript"].turns[0].text.lower()


def test_langsmith_demo_success_failure_and_business_escalation():
    result = run_langsmith_demo()
    assert result["success_trace"]["decision_route"] == "confirmed"
    assert result["failed_trace"]["raised"] is True
    assert result["failed_trace"]["error_type"] == "RuntimeError"
    assert result["business_escalation"]["decision_route"] == "escalated"
    assert result["business_escalation"]["needs_human_handoff"] is True
    assert result["business_escalation"]["status"] == "human_handoff"


_HAS_PG = bool(os.getenv("DATABASE_URL", "").strip()) and "USER:PASSWORD" not in os.getenv("DATABASE_URL", "")


@pytest.mark.skipif(not _HAS_PG, reason="DATABASE_URL not configured")
def test_postgres_waitlist_backfill_persistence_and_idempotency():
    init_db(get_engine())
    base = datetime.now(timezone.utc).replace(minute=0, second=0, microsecond=0) + timedelta(days=60)
    marker = f"+99222{int(base.timestamp()) % 1000000:06d}"
    tech_id = cust_id = wl_id = None
    created_visit_ids: list[int] = []

    try:
        with get_session() as session:
            tech = Technician(full_name="Phase5 Backfill Tech", phone=marker, skills="air_conditioner", service_area="Test")
            cust = Customer(full_name="Phase5 Backfill Cust", phone=f"{marker}8", address="2 Test", city="Delhi")
            session.add_all([tech, cust])
            session.flush()
            tech_id, cust_id = tech.id, cust.id

            wl = WaitingListEntry(
                customer_id=cust_id, appliance_type="air_conditioner", issue_summary="Urgent AC",
                priority=1, status=WaitlistStatus.WAITING.value,
            )
            session.add(wl)
            session.flush()
            wl_id = wl.id

            assignment = {
                "waitlist_entry_id": wl_id,
                "customer_id": cust_id,
                "technician_id": tech_id,
                "appliance_type": "air_conditioner",
                "issue_summary": "Urgent AC",
                "slot_start": base,
                "slot_end": base + timedelta(minutes=90),
            }
            first = persist_waitlist_backfill_idempotent(session, [assignment], run_id="p5-test")
            assert first == {"booked": 1, "already_booked": 0, "conflict_skipped": 0}

            second = persist_waitlist_backfill_idempotent(session, [assignment], run_id="p5-test")
            assert second == {"booked": 0, "already_booked": 1, "conflict_skipped": 0}

            created_visit_ids = [
                v.id for v in session.query(Visit).filter(Visit.customer_id == cust_id).all()
            ]
    finally:
        with get_session() as cleanup:
            if created_visit_ids:
                cleanup.query(FinalSchedule).filter(FinalSchedule.visit_id.in_(created_visit_ids)).delete(synchronize_session=False)
                cleanup.query(Visit).filter(Visit.id.in_(created_visit_ids)).delete(synchronize_session=False)
            if wl_id:
                cleanup.query(WaitingListEntry).filter(WaitingListEntry.id == wl_id).delete(synchronize_session=False)
            if tech_id:
                cleanup.query(Technician).filter(Technician.id == tech_id).delete(synchronize_session=False)
            if cust_id:
                cleanup.query(Customer).filter(Customer.id == cust_id).delete(synchronize_session=False)
