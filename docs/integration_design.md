# Production Integration Design (One-Page)

## 1. Telephony & Webhooks
- Replace the simulated `calling_agent_node` input source with a programmable telephony provider (e.g., Exotel, Twilio, or Plivo).
- Outbound dialer initiates calls for next-day visits and sends signed webhooks (`/webhooks/call-status`, `/webhooks/dtmf`, `/webhooks/recording`) to a stateless FastAPI worker.
- Verify webhook HMAC signatures on every request and enforce idempotency keys using `call_sid` (already unique in PostgreSQL `call_responses` and MongoDB `transcripts`).

## 2. Speech-to-Text (STT) & Text-to-Speech (TTS)
- **STT:** Stream customer audio (8 kHz mulaw/PCM) to a multilingual Hindi/English/Hinglish ASR service (e.g., Deepgram, Google Cloud STT, or Sarvam AI) with barge-in detection and silence timeouts mapped to `no_response`.
- **TTS:** Synthesize agent prompts and `final_ai_reply` using low-latency regional voices matching the customer's `preferred_language`.

## 3. Retries, Opt-Out & Timeouts
- Bounded retries (default `max_retries = 2`) scheduled with exponential backoff via a durable task queue (e.g., Celery/Redis or Cloud Tasks) during permitted IST calling windows (`09:00–20:00 IST`).
- Before dialing, query persistent opt-out state (`is_customer_opted_out(customer_id)`) backed by a dedicated DNC registry/audit log so opted-out customers are never re-dialed.

## 4. Security & Privacy
- Store credentials exclusively in a secret manager; never expose PII or DB records on public dashboards (`DEMO_ALLOW_DB_VIEW=false`).
- Encrypt call recordings at rest, apply retention TTL policies to transcripts, and log all agent decisions with `run_id` and `call_sid` for auditability.

## 5. Escalation & Observability
- Safety hazards (smoke, sparking, gas leak), unverified repair costs, opt-outs, and retry exhaustion route directly to a human support queue with transcript, extracted JSON, and suggested follow-up.
- Export traces to LangSmith (`LANGSMITH_ENDPOINT=https://aws.api.smith.langchain.com`) and monitor confirmation rate, reschedule fill rate, escalation volume, and DB conflict counts.
