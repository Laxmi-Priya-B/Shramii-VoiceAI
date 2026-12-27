"""Runnable CLI text simulation for the Phase 2 LangGraph workflow.

Examples:
    python -m src.workflow.cli --dtmf 1
    python -m src.workflow.cli --text "Kal dopahar 2 baje reschedule kar do, AC thanda nahi ho raha"
    python -m src.workflow.cli --interactive
"""

from __future__ import annotations

import argparse
import json
import uuid

from src.agents.calling_agent import calling_agent_node
from src.agents.decision_agent import DecisionAgent
from src.agents.detail_agent import DetailAgent
from src.schemas.state import AgentState
from src.workflow.graph import run_call_simulation


def _print_summary(state: AgentState) -> None:
    print("\n=== Simulation Result ===")
    print(f"Call SID       : {state.get('call_sid')}")
    print(f"Attempts       : {state.get('attempt_count')}/{state.get('max_retries')}")
    print(f"Calling Status : {state.get('calling_status')}")
    print(f"Decision Route : {state.get('decision_route')}")
    print(f"Language       : {state.get('language')}")
    if state.get("detail_output"):
        print("\n--- Extracted Details (Pydantic JSON) ---")
        print(json.dumps(state["detail_output"], indent=2, ensure_ascii=False))
    if state.get("decision_logs"):
        latest = state["decision_logs"][-1]
        print("\n--- Latest Decision Log ---")
        print(f"Type     : {latest.decision_type}")
        print(f"Outcome  : {latest.outcome}")
        print(f"Rationale: {latest.rationale}")
    if state.get("errors"):
        print("\n--- Errors ---")
        for err in state["errors"]:
            print(f"- {err}")


def _run_interactive(customer_id: int, visit_id: int | None, max_retries: int, persist: bool) -> None:
    detail_agent = DetailAgent()
    decision_agent = DecisionAgent()
    state: AgentState = {
        "run_id": f"run-{uuid.uuid4().hex[:8]}",
        "call_sid": f"sim-{uuid.uuid4().hex[:12]}",
        "customer_id": customer_id,
        "current_visit_id": visit_id,
        "call_purpose": "confirmation",
        "language": "",
        "attempt_count": 0,
        "max_retries": max_retries,
        "opted_out": False,
        "persist_to_db": persist,
        "call_responses": [],
        "extracted_results": [],
        "decision_logs": [],
        "errors": [],
    }
    print("Interactive Voice AI simulation (Press 1=confirm, 2=cancel, 3=reschedule, 9=opt-out, blank=no response)")
    while True:
        dtmf = input("\nDTMF (optional): ").strip() or None
        text = input("Customer speech (optional): ").strip() or None
        state["dtmf_input"] = dtmf
        state["customer_text"] = text

        state.update(calling_agent_node(state))
        if state.get("calling_status") not in ("opt_out", "no_response"):
            detail_updates = detail_agent.run(state)
            for k in ("language", "detail_output", "status"):
                if k in detail_updates:
                    state[k] = detail_updates[k]  # type: ignore[literal-required]
            state["extracted_results"] = state.get("extracted_results", []) + detail_updates.get("extracted_results", [])

        dec_updates = decision_agent.run(state)
        for k in ("decision_route", "status"):
            if k in dec_updates:
                state[k] = dec_updates[k]  # type: ignore[literal-required]
        state["call_responses"] = state.get("call_responses", []) + dec_updates.get("call_responses", [])
        state["decision_logs"] = state.get("decision_logs", []) + dec_updates.get("decision_logs", [])
        state["errors"] = state.get("errors", []) + dec_updates.get("errors", [])

        if state.get("decision_route") != "retry" or state.get("attempt_count", 0) >= max_retries:
            break
        print(f"-> Retrying call ({state.get('attempt_count')}/{max_retries} attempts used)...")

    _print_summary(state)


def main() -> None:
    parser = argparse.ArgumentParser(description="Shramii Voice AI Phase 2 CLI text simulation")
    parser.add_argument("--customer-id", type=int, default=1)
    parser.add_argument("--visit-id", type=int, default=1)
    parser.add_argument("--dtmf", type=str, default=None, help="DTMF digit (1, 2, 3, 9)")
    parser.add_argument("--text", type=str, default=None, help="Simulated customer utterance")
    parser.add_argument("--max-retries", type=int, default=2)
    parser.add_argument("--persist", action="store_true", help="Persist outputs to PostgreSQL and MongoDB")
    parser.add_argument("--interactive", action="store_true", help="Run interactive multi-turn prompt")
    args = parser.parse_args()

    if args.interactive:
        _run_interactive(args.customer_id, args.visit_id, args.max_retries, args.persist)
        return

    final_state = run_call_simulation(
        customer_id=args.customer_id,
        visit_id=args.visit_id,
        dtmf_input=args.dtmf,
        customer_text=args.text,
        max_retries=args.max_retries,
        persist_to_db=args.persist,
    )
    _print_summary(final_state)


if __name__ == "__main__":
    main()
