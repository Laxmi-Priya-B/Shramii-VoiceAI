"""LangSmith tracing demo: 1 success trace, 1 genuine failed trace, 1 business escalation.

Run:
    python -m src.workflow.langsmith_demo
"""

from __future__ import annotations

import os
from typing import Any

from src.agents.llm import DetailExtractionResult, MockDetailLLMProvider
from src.config import get_settings
from src.workflow.graph import run_call_simulation


def configure_langsmith_env() -> dict[str, Any]:
    """Export LangSmith env vars from Settings when configured; never print API keys."""
    settings = get_settings()
    enabled = bool(settings.langsmith_tracing and settings.langsmith_api_key)
    if enabled:
        os.environ.setdefault("LANGSMITH_TRACING", "true")
        os.environ.setdefault("LANGCHAIN_TRACING_V2", "true")
        os.environ.setdefault("LANGSMITH_API_KEY", settings.langsmith_api_key or "")
        os.environ.setdefault("LANGSMITH_PROJECT", settings.langsmith_project)
        os.environ.setdefault("LANGSMITH_ENDPOINT", settings.langsmith_endpoint)
    return {
        "tracing_enabled": enabled,
        "project": settings.langsmith_project,
        "endpoint": settings.langsmith_endpoint,
        "has_api_key": bool(settings.langsmith_api_key),
    }


class _FailingLLMProvider:
    """Stub LLM provider that raises a genuine runtime error to produce a failed trace."""

    def extract(
        self,
        text: str,
        language: str | None = None,
        context: dict[str, Any] | None = None,
    ) -> DetailExtractionResult:
        raise RuntimeError("Simulated LLM provider timeout for LangSmith failed-trace demo.")


def run_langsmith_demo() -> dict[str, Any]:
    """Execute success, genuine failure, and business-level escalation runs."""
    cfg = configure_langsmith_env()
    results: dict[str, Any] = {"langsmith_config": cfg}

    # 1. Successful trace
    ok_state = run_call_simulation(
        customer_id=1,
        visit_id=1,
        customer_text="Yes, confirm my AC visit tomorrow morning",
        max_retries=2,
        llm_provider=MockDetailLLMProvider(),
    )
    results["success_trace"] = {
        "call_sid": ok_state.get("call_sid"),
        "decision_route": ok_state.get("decision_route"),
        "status": ok_state.get("status"),
    }

    # 2. Genuine failed trace (unhandled exception inside detail_agent node)
    try:
        run_call_simulation(
            customer_id=2,
            visit_id=2,
            customer_text="Reschedule my refrigerator visit",
            max_retries=1,
            llm_provider=_FailingLLMProvider(),
        )
        results["failed_trace"] = {"raised": False, "error": None}
    except Exception as exc:
        results["failed_trace"] = {
            "raised": True,
            "error_type": type(exc).__name__,
            "error": str(exc),
        }

    # 3. Business-level human escalation (no exception — safety hazard escalation)
    esc_state = run_call_simulation(
        customer_id=6,
        visit_id=6,
        customer_text="There is a burning smell from my dishwasher",
        max_retries=2,
        llm_provider=MockDetailLLMProvider(),
    )
    results["business_escalation"] = {
        "call_sid": esc_state.get("call_sid"),
        "decision_route": esc_state.get("decision_route"),
        "status": esc_state.get("status"),
        "needs_human_handoff": esc_state.get("needs_human_handoff"),
        "reason": esc_state.get("handoff_reason"),
    }

    return results


if __name__ == "__main__":
    summary = run_langsmith_demo()
    cfg = summary["langsmith_config"]
    print("=== LangSmith Demo Summary ===")
    print(
        f"Tracing configured : {cfg['tracing_enabled']} "
        f"(project={cfg['project']}, api_key_set={cfg['has_api_key']})"
    )
    if not cfg["tracing_enabled"]:
        print(
            "Note: Set LANGSMITH_TRACING=true and LANGSMITH_API_KEY in .env to upload traces "
            "to LangSmith. No trace URLs are claimed without live verification."
        )
    print(f"1. Success trace      : {summary['success_trace']}")
    print(f"2. Failed trace       : {summary['failed_trace']}")
    print(f"3. Business escalation: {summary['business_escalation']}")
