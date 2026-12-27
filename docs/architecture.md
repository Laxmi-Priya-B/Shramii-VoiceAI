# Architecture — Shramii Voice AI

## End-to-End LangGraph Workflow
```mermaid
flowchart TD
    S(["Start"]) --> CA["Calling Agent (DTMF / Text / Opt-Out Gate)"]
    CA -->|"opt_out or no_response"| DEC["Decision Agent"]
    CA -->|"text or keypad reply"| DA["Detail Agent (Mock or Gemini + IST Normalizer)"]
    DA -->|"FAQ or price question"| RAG["Local TF-IDF RAG Lookup"]
    DA -->|"Standard response"| DEC
    RAG --> DEC
    DEC -->|"retry & attempt < max_retries"| CA
    DEC -->|"escalated / safety / unknown cost / opt-out"| HH["Human Handoff"]
    DEC -->|"confirmed / cancelled / rescheduled"| END(["End"])
    HH --> END
```

## Scheduling, Waitlist Backfill & Persistence
```mermaid
flowchart LR
    V["10 Tomorrow Visits (PostgreSQL)"] --> SIM["Batch Simulation"]
    T["3 Technicians + Skills"] --> OPT["DefaultSchedulingOptimizer"]
    WL["4 Waitlisted Customers"] --> WLO["DefaultWaitlistOptimizer"]
    SIM --> OPT
    OPT -->|"Confirmed & Rescheduled (no overlap)"| FS["final_schedule (PG EXCLUDE gist)"]
    OPT -->|"Cancelled / Moved Slots"| FREED["Freed Slots"]
    FREED --> WLO
    WLO -->|"Only after confirmation"| FS
    SIM --> MDB["MongoDB: transcripts, extracted_json, decision_logs"]
    SIM --> CR["PostgreSQL: call_responses"]
```

## Key Design Decisions
- **Timezone Safety:** All relative expressions (`kal`, `tomorrow`, `dopahar 2 baje`, `2 PM`) normalize to timezone-aware `Asia/Kolkata` (`+05:30`).
- **Opt-Out vs Cancellation:** Opt-out marks `metadata.opted_out = true` in MongoDB and escalates for manual handling *without* releasing the customer's slot.
- **Database Integrity:** `visits` and `final_schedule` both enforce `EXCLUDE USING gist (technician_id WITH =, tstzrange(..., '[)') WITH &&)`. Batch writes use savepoints (`session.begin_nested()`) so one conflict never aborts the batch.
