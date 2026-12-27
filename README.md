# Shramii Voice AI — Appliance Repair Scheduling System

AI-powered appointment confirmation, multilingual detail extraction, local RAG QA, and conflict-free technician scheduling for home appliance repairs.

> **Demo Notice:** All outbound customer calls in this repository are **simulated** locally (DTMF + text). No real telephone calls are placed.

## Purpose & Features
- **3 Modular Agents orchestrated with LangGraph:**
  1. **Calling Agent** — simulates outbound calls with DTMF (`1`/`2`/`3`/`7`/`9`) and natural-language replies, handles retries, invalid keys, no-answer, conflicting DTMF+text, and persistent opt-out blocking.
  2. **Detail Agent** — extracts structured appliance details, issues, landmarks, preferences, IST time slots, ambiguity, and safety concerns in **English, Hindi (Devanagari), and Hinglish** using a pluggable LLM interface (`MockDetailLLMProvider` or `GeminiDetailLLMProvider` with `gemini-3.5-flash-lite`).
  3. **Decision Agent** — routes `confirmed`, `cancelled`, `rescheduled`, `retry`, and `escalated` cases, keeps opt-outs distinct from cancellations, appends a natural-language final reply, and persists records.
- **Lightweight Local RAG** — pure-Python TF-IDF retriever over a mock FAQ & pricing list (no paid embeddings). Answers only from retrieved evidence and triggers **human handoff** for unknown repair costs or unsupported topics.
- **Scheduling & Waitlist Optimization** — deterministic `DefaultSchedulingOptimizer` and `DefaultWaitlistOptimizer` with technician skill matching, IST timezone handling (`Asia/Kolkata`, UTC+05:30), savepoint-protected PostgreSQL transactions, exclusion constraints (`EXCLUDE USING gist`), alternative slot offers on conflicts, and mandatory confirmation before booking waitlisted customers.
- **Streamlit Demo Dashboard (`app.py`)** — 6 clean light-themed pages: Home, AI Call Center, Technician Schedule, Waiting List, Human Assistance, and Developer Console (housing all 8 mandatory scenarios, raw JSON, DB records, and SQL/MongoDB queries).
- **10 Bilingual JSONL Training Examples** — `data/bilingual_training_examples.jsonl` (no fine-tuning performed).

## Architecture Overview
See [docs/architecture.md](docs/architecture.md) for Mermaid diagrams and [docs/integration_design.md](docs/integration_design.md) for the one-page production telephony design.

## Setup (Windows / PowerShell)
```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
Copy-Item .env.example .env
# Fill in your Neon PostgreSQL, MongoDB Atlas, and optional Gemini/LangSmith credentials in .env
```

## Environment Variables
| Variable | Default | Purpose |
|---|---|---|
| `DATABASE_URL` | — | Neon PostgreSQL URL (`?sslmode=require`) |
| `MONGODB_URI` | — | MongoDB Atlas connection string |
| `MONGODB_DB_NAME` | `shramii_voice_ai` | MongoDB database name |
| `DEFAULT_TIMEZONE` | `Asia/Kolkata` | Local timezone (IST, UTC+05:30) |
| `LLM_PROVIDER` | `mock` | `mock` or `gemini` |
| `GEMINI_API_KEY` | — | Required when `LLM_PROVIDER=gemini` |
| `GEMINI_MODEL` | `gemini-3.5-flash-lite` | Gemini model ID |
| `LANGSMITH_TRACING` | `false` | Enable LangSmith tracing (`true`/`false`) |
| `LANGSMITH_API_KEY` | — | LangSmith API key |
| `LANGSMITH_PROJECT` | `shramii-voice-ai` | LangSmith project name |
| `LANGSMITH_ENDPOINT` | `https://aws.api.smith.langchain.com` | LangSmith ingest endpoint |
| `DEMO_ALLOW_DB_VIEW` | `false` | Guard live DB browsing in Developer Console |
| `DEMO_ALLOW_DB_WRITES` | `false` | Guard live DB writes on public deployments |

> Never commit `.env` or hardcode API keys. For Streamlit Community Cloud, configure the same keys via **App Settings → Secrets**.

## Database Schemas
- **PostgreSQL (Neon):** `customers`, `technicians`, `visits`, `waiting_list`, `call_responses`, `final_schedule`. Overlapping bookings per technician are blocked at database level via `btree_gist` `EXCLUDE USING gist (technician_id WITH =, tstzrange(..., '[)') WITH &&)`.
- **MongoDB Atlas:** `transcripts`, `extracted_json`, `decision_logs`.
- **Reporting Queries:** [queries/reporting_queries.sql](queries/reporting_queries.sql).

## Key Commands
```powershell
# Launch Streamlit dashboard
.\.venv\Scripts\streamlit.exe run app.py

# Seed mock data (3 technicians, 10 tomorrow visits, 4 waitlisted customers)
.\.venv\Scripts\python.exe -m src.db.seed

# Run CLI single-call simulation
.\.venv\Scripts\python.exe -m src.workflow.cli --interactive

# Run 10-visit batch simulation
.\.venv\Scripts\python.exe -m src.workflow.batch

# Run LangSmith trace demo (1 success, 1 genuine failure, 1 business escalation)
.\.venv\Scripts\python.exe -m src.workflow.langsmith_demo

# Run offline tests
.\.venv\Scripts\python.exe -m pytest -v tests/test_phase2_agents.py tests/test_phase3_llm_rag.py tests/test_phase4_scheduling.py tests/test_phase5_demo_and_backfill.py tests/test_phase6_fixes.py -k "not test_postgres_"

# Run live DB & isolated mutation tests (requires network & .env)
.\.venv\Scripts\python.exe -m pytest -v tests/test_db_connections.py tests/test_phase4_scheduling.py tests/test_phase5_demo_and_backfill.py -k "test_db_connections or test_postgres_"
```

## Honest Limitations
- Calls are simulated via text/DTMF; no live PSTN/VoIP telephony, STT, or TTS is integrated.
- The local RAG knowledge base is a curated mock FAQ/price list using TF-IDF retrieval rather than a vector database.
- LangSmith trace uploads require outbound network access to your configured endpoint; no trace URLs are fabricated when offline.
- The 10 bilingual JSONL examples are provided for assignment documentation only; no fine-tuning is performed.
