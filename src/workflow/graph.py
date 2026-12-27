"""LangGraph StateGraph connecting Calling, Detail, local RAG, Decision, and human handoff."""

from __future__ import annotations

import uuid
from typing import Any

from langgraph.graph import END, START, StateGraph

from src.agents.calling_agent import calling_agent_node
from src.agents.decision_agent import DecisionAgent, PersistenceFn
from src.agents.detail_agent import DetailAgent
from src.agents.llm import DetailLLMProvider
from src.rag.qa import LocalRAGService, is_rag_query
from src.schemas.state import AgentState


def _route_after_calling(state: AgentState) -> str:
    """Skip Detail Agent for opt-out and no-response; route other inputs through Detail Agent."""
    status = state.get("calling_status", "no_response")
    if status in ("opt_out", "no_response"):
        return "decision_agent"
    return "detail_agent"


def _route_after_detail(state: AgentState) -> str:
    """Route FAQ/pricing questions through local RAG before Decision Agent."""
    if state.get("rag_query") or is_rag_query(state.get("customer_text")):
        return "rag_lookup"
    return "decision_agent"


def _route_after_decision(state: AgentState) -> str:
    """Retry with bounded loop, hand off escalations to human_handoff, or finish."""
    route = state.get("decision_route", "escalated")
    attempt = state.get("attempt_count", 0)
    max_retries = state.get("max_retries", 2)
    if route == "retry" and attempt < max_retries:
        return "calling_agent"
    if route == "escalated" or state.get("needs_human_handoff"):
        return "human_handoff"
    return END


def human_handoff_node(state: AgentState) -> dict[str, Any]:
    """Terminal node marking conversation for human support handoff."""
    reason = state.get("handoff_reason") or "Escalated for human review."
    return {
        "needs_human_handoff": True,
        "handoff_reason": reason,
        "status": "human_handoff",
    }


def build_workflow(
    llm_provider: DetailLLMProvider | None = None,
    persist_fn: PersistenceFn | None = None,
    rag_service: LocalRAGService | None = None,
):
    """Compile the Phase 3 LangGraph workflow with RAG and human handoff."""
    detail_agent = DetailAgent(provider=llm_provider)
    decision_agent = DecisionAgent(persist_fn=persist_fn)
    rag = rag_service or LocalRAGService()

    def rag_lookup_node(state: AgentState) -> dict[str, Any]:
        query = (state.get("rag_query") or state.get("customer_text") or "").strip()
        result = rag.answer(query)
        return {
            "rag_query": query,
            "rag_answer": result.model_dump(mode="json"),
            "needs_human_handoff": result.needs_human_handoff,
            "handoff_reason": result.handoff_reason,
            "status": "rag:handoff" if result.needs_human_handoff else "rag:grounded",
        }

    graph = StateGraph(AgentState)
    graph.add_node("calling_agent", calling_agent_node)
    graph.add_node("detail_agent", detail_agent.run)
    graph.add_node("rag_lookup", rag_lookup_node)
    graph.add_node("decision_agent", decision_agent.run)
    graph.add_node("human_handoff", human_handoff_node)

    graph.add_edge(START, "calling_agent")
    graph.add_conditional_edges(
        "calling_agent",
        _route_after_calling,
        {"detail_agent": "detail_agent", "decision_agent": "decision_agent"},
    )
    graph.add_conditional_edges(
        "detail_agent",
        _route_after_detail,
        {"rag_lookup": "rag_lookup", "decision_agent": "decision_agent"},
    )
    graph.add_edge("rag_lookup", "decision_agent")
    graph.add_conditional_edges(
        "decision_agent",
        _route_after_decision,
        {"calling_agent": "calling_agent", "human_handoff": "human_handoff", END: END},
    )
    graph.add_edge("human_handoff", END)
    return graph.compile()


def run_call_simulation(
    customer_id: int = 1,
    visit_id: int | None = 1,
    raw_inputs: list[dict[str, Any]] | None = None,
    dtmf_input: str | None = None,
    customer_text: str | None = None,
    rag_query: str | None = None,
    max_retries: int = 2,
    language: str | None = None,
    persist_to_db: bool = False,
    scheduled_start: str | None = None,
    scheduled_end: str | None = None,
    appliance_type: str | None = None,
    llm_provider: DetailLLMProvider | None = None,
    persist_fn: PersistenceFn | None = None,
    rag_service: LocalRAGService | None = None,
) -> AgentState:
    """Execute a single simulated call through the compiled LangGraph workflow."""
    app = build_workflow(
        llm_provider=llm_provider,
        persist_fn=persist_fn,
        rag_service=rag_service,
    )
    initial_state: AgentState = {
        "run_id": f"run-{uuid.uuid4().hex[:8]}",
        "call_sid": f"sim-{uuid.uuid4().hex[:12]}",
        "customer_id": customer_id,
        "current_visit_id": visit_id,
        "current_scheduled_start": scheduled_start,
        "current_scheduled_end": scheduled_end,
        "current_appliance_type": appliance_type,
        "call_purpose": "confirmation",
        "language": language,  # type: ignore[typeddict-item]
        "dtmf_input": dtmf_input,
        "customer_text": customer_text,
        "rag_query": rag_query,
        "raw_inputs": list(raw_inputs) if raw_inputs is not None else [],
        "attempt_count": 0,
        "max_retries": max_retries,
        "opted_out": False,
        "persist_to_db": persist_to_db,
        "follow_up_questions": [],
        "needs_human_handoff": False,
        "call_responses": [],
        "extracted_results": [],
        "decision_logs": [],
        "errors": [],
    }
    return app.invoke(initial_state)
