"""Calling Agent: simulates outbound calls with text and DTMF inputs."""

from __future__ import annotations

import uuid
from typing import Any

from src.schemas.models import TranscriptDocument, TranscriptTurn
from src.schemas.state import AgentState

DTMF_ACTIONS: dict[str, str] = {
    "1": "confirmed",
    "2": "cancelled",
    "3": "reschedule",
    "9": "opt_out",
}

_OPTOUT_PHRASES = (
    "stop calling", "opt out", "unsubscribe", "do not call", "don't call",
    "remove my number", "call mat karo", "dubara call mat", "कॉल मत करो",
)
_CANCEL_PHRASES = (
    "cancel", "don't come", "do not come", "not needed", "cancel kardo",
    "will not be home", "won't be home", "not be home", "not home", "not available",
    "out of town", "ghar par nahi", "nahi chahiye", "रद्द", "कैंसल", "मत आइए",
)
_RESCHEDULE_PHRASES = (
    "reschedule", "re-schedule", "postpone", "change time", "another day",
    "different time", "later", "badal", "baad mein",
    "समय बदल", "बाद में",
)
_CONFIRM_PHRASES = (
    "confirm", "yes", "ok", "okay", "sure", "haan", "han", "theek hai",
    "thik hai", "हां", "हाँ", "ठीक है", "कन्फर्म",
)
_IMPLICIT_RESCHEDULE_TOKENS = ("subah nahi", "morning nahi", "dopahar nahi", "shaam nahi", "not in the morning", "not at ")


def classify_calling_input(dtmf: str | None, text: str | None) -> str:
    """Classify DTMF or text input into a calling outcome status.

    Explicit text overrides a stale/conflicting DTMF press (e.g. pressing 1 then saying
    "Actually, I will not be home").
    """
    clean_dtmf = (dtmf or "").strip()
    clean_text = (text or "").strip()

    if not clean_dtmf and not clean_text:
        return "no_response"

    if clean_text:
        lowered = clean_text.lower()
        if any(p in lowered for p in _OPTOUT_PHRASES):
            return "opt_out"
        if any(p in lowered for p in _CANCEL_PHRASES):
            return "cancelled"
        if any(p in lowered for p in _IMPLICIT_RESCHEDULE_TOKENS):
            return "reschedule"
        if any(p in lowered for p in _RESCHEDULE_PHRASES):
            return "reschedule"
        if any(p in lowered for p in ("not sure", "maybe", "shayad", "pata nahi", "dekhte hain")):
            return "text_response"
        if any(p in lowered for p in _CONFIRM_PHRASES) and not clean_dtmf:
            return "confirmed"
        if not clean_dtmf:
            if len(clean_text.split()) >= 2:
                return "text_response"
            return "invalid_input"
        # Text was present alongside DTMF (e.g. "1" + ambiguous/safety text) -> let Detail Agent inspect
        if len(clean_text.split()) >= 2:
            return "text_response"

    if clean_dtmf:
        if clean_dtmf in DTMF_ACTIONS:
            return DTMF_ACTIONS[clean_dtmf]
        return "invalid_input"

    return "invalid_input"


def calling_agent_node(state: AgentState) -> dict[str, Any]:
    """LangGraph node simulating one outbound call attempt.

    Checks persistent opt-out before dialing when `persist_to_db=True` or `opted_out=True`.
    """
    attempt = state.get("attempt_count", 0) + 1
    max_retries = state.get("max_retries", 2)
    call_sid = state.get("call_sid") or f"sim-{uuid.uuid4().hex[:12]}"
    customer_id = state.get("customer_id") or 0
    visit_id = state.get("current_visit_id")
    waitlist_entry_id = state.get("current_waitlist_entry_id")
    language = state.get("language") or "en"

    # Persistent opt-out gate: never place an automated call to an opted-out customer
    already_opted_out = bool(state.get("opted_out", False))
    if not already_opted_out and state.get("persist_to_db", False) and customer_id:
        from src.agents.persistence import is_customer_opted_out

        already_opted_out = is_customer_opted_out(customer_id)

    if already_opted_out:
        blocked_turn = TranscriptTurn(
            speaker="system",
            text=f"Automated call blocked: customer {customer_id} previously opted out.",
            timestamp_ms=0,
        )
        transcript = TranscriptDocument(
            call_sid=call_sid,
            customer_id=customer_id,
            visit_id=visit_id,
            waitlist_entry_id=waitlist_entry_id,
            language=language,
            turns=[blocked_turn],
            full_text=f"SYSTEM: {blocked_turn.text}",
            duration_seconds=0.0,
        )
        return {
            "call_sid": call_sid,
            "attempt_count": attempt,
            "max_retries": max_retries,
            "calling_status": "opt_out",
            "opted_out": True,
            "transcript": transcript,
            "status": "opted_out_blocked",
        }

    # Pull next simulated input from queue if provided, else use single dtmf_input/customer_text
    raw_inputs = list(state.get("raw_inputs") or [])
    if raw_inputs:
        current_input = raw_inputs.pop(0)
        dtmf = current_input.get("dtmf")
        text = current_input.get("text")
    else:
        dtmf = state.get("dtmf_input")
        text = state.get("customer_text")

    status = classify_calling_input(dtmf, text)
    opted_out = status == "opt_out" or state.get("opted_out", False)

    existing_transcript = state.get("transcript")
    turns = list(existing_transcript.turns) if existing_transcript else []

    follow_ups = list(state.get("follow_up_questions") or [])
    if attempt > 1 and follow_ups:
        prompt_text = f"Follow-up: {follow_ups[0]}"
    else:
        prompt_text = (
            f"Hello, calling to confirm your appliance repair visit"
            f"{' (retry ' + str(attempt) + ')' if attempt > 1 else ''}. "
            f"Press 1 to confirm, 2 to cancel, 3 to reschedule, 9 to opt out, or speak your reply."
        )
    turns.append(TranscriptTurn(speaker="agent", text=prompt_text, timestamp_ms=(attempt - 1) * 10000))

    if status == "no_response":
        customer_display = "[NO_RESPONSE]"
    elif dtmf and text:
        customer_display = f"[DTMF:{dtmf}] {text}"
    elif dtmf:
        customer_display = f"[DTMF:{dtmf}]"
    else:
        customer_display = text or ""

    turns.append(TranscriptTurn(speaker="customer", text=customer_display, timestamp_ms=(attempt - 1) * 10000 + 3000))

    if status == "opt_out":
        turns.append(
            TranscriptTurn(
                speaker="agent",
                text="Understood. You have been opted out of further automated calls.",
                timestamp_ms=(attempt - 1) * 10000 + 6000,
            )
        )
    elif status == "invalid_input" and attempt < max_retries:
        turns.append(
            TranscriptTurn(
                speaker="agent",
                text="Sorry, I didn't understand that input. We will try again shortly.",
                timestamp_ms=(attempt - 1) * 10000 + 6000,
            )
        )

    full_text = "\n".join(f"{t.speaker.upper()}: {t.text}" for t in turns)
    transcript = TranscriptDocument(
        call_sid=call_sid,
        customer_id=customer_id,
        visit_id=visit_id,
        waitlist_entry_id=waitlist_entry_id,
        language=language,
        turns=turns,
        full_text=full_text,
        duration_seconds=float(len(turns) * 3),
    )

    return {
        "call_sid": call_sid,
        "attempt_count": attempt,
        "max_retries": max_retries,
        "raw_inputs": raw_inputs,
        "dtmf_input": dtmf,
        "customer_text": text,
        "calling_status": status,
        "opted_out": opted_out,
        "transcript": transcript,
        "status": f"called:{status}",
    }
