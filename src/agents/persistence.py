"""Persistence helpers reusing existing PostgreSQL and MongoDB modules."""

from __future__ import annotations

from typing import Any

from sqlalchemy import select

from src.db.models import CallResponse
from src.db.mongo import (
    get_decision_logs_collection,
    get_extracted_json_collection,
    get_transcripts_collection,
)
from src.db.postgres import get_session
from src.schemas.models import (
    CallResponseSchema,
    DecisionLogDocument,
    ExtractedCallJSON,
    TranscriptDocument,
)


def persist_call_artifacts(
    call_response: CallResponseSchema,
    transcript: TranscriptDocument | None,
    extracted: ExtractedCallJSON | None,
    decision_log: DecisionLogDocument,
) -> dict[str, Any]:
    """Persist transcript, extracted JSON, decision log (MongoDB) and call response (PostgreSQL)."""
    mongo_transcript_id: str | None = None
    mongo_extracted_id: str | None = None

    if transcript is not None:
        t_col = get_transcripts_collection()
        t_doc = transcript.model_dump(mode="python")
        t_col.replace_one({"call_sid": transcript.call_sid}, t_doc, upsert=True)
        stored = t_col.find_one({"call_sid": transcript.call_sid}, {"_id": 1})
        mongo_transcript_id = str(stored["_id"]) if stored else None

    if extracted is not None:
        e_col = get_extracted_json_collection()
        e_doc = extracted.model_dump(mode="python")
        e_col.replace_one({"call_sid": extracted.call_sid}, e_doc, upsert=True)
        stored = e_col.find_one({"call_sid": extracted.call_sid}, {"_id": 1})
        mongo_extracted_id = str(stored["_id"]) if stored else None

    d_col = get_decision_logs_collection()
    d_result = d_col.insert_one(decision_log.model_dump(mode="python"))
    mongo_decision_id = str(d_result.inserted_id)

    pg_call_response_id: int | None = None
    with get_session() as session:
        existing = session.scalar(
            select(CallResponse).where(CallResponse.call_sid == call_response.call_sid)
        )
        if existing is None:
            record = CallResponse(
                call_sid=call_response.call_sid,
                customer_id=call_response.customer_id,
                visit_id=call_response.visit_id,
                waitlist_entry_id=call_response.waitlist_entry_id,
                call_purpose=call_response.call_purpose,
                outcome=call_response.outcome.value,
                confidence=call_response.confidence,
                requested_start=call_response.requested_start,
                requested_end=call_response.requested_end,
                mongo_transcript_id=mongo_transcript_id,
                mongo_extracted_id=mongo_extracted_id,
                summary=call_response.summary,
            )
            session.add(record)
            session.flush()
            pg_call_response_id = record.id
        else:
            existing.outcome = call_response.outcome.value
            existing.confidence = call_response.confidence
            existing.requested_start = call_response.requested_start
            existing.requested_end = call_response.requested_end
            existing.mongo_transcript_id = mongo_transcript_id
            existing.mongo_extracted_id = mongo_extracted_id
            existing.summary = call_response.summary
            session.flush()
            pg_call_response_id = existing.id

    return {
        "pg_call_response_id": pg_call_response_id,
        "mongo_transcript_id": mongo_transcript_id,
        "mongo_extracted_id": mongo_extracted_id,
        "mongo_decision_id": mongo_decision_id,
    }


def is_customer_opted_out(customer_id: int) -> bool:
    """Check MongoDB decision_logs for persistent opt-out status for a customer."""
    d_col = get_decision_logs_collection()
    doc = d_col.find_one(
        {"metadata.customer_id": customer_id, "metadata.opted_out": True},
        {"_id": 1},
    )
    return doc is not None

