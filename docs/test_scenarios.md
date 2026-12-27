# Mandatory Test Scenarios — Expected vs Actual Outcomes

| # | Scenario | Input | Expected Outcome | Verified Actual Outcome |
|---|---|---|---|---|
| 1 | Invalid keypad input | DTMF `7` (twice) | Bounded retry (2/2), then escalate; both attempts logged | `invalid_input` → 2 attempts → `escalated` (`needs_human_handoff=True`) |
| 2 | Customer does not answer | Empty DTMF & text (twice) | Bounded retry (2/2), then escalate; slot **not** released | `no_response` → 2 attempts → `escalated` (`CallOutcome.NO_ANSWER`) |
| 3 | Conflicting DTMF + text | DTMF `1` + `"Actually, I will not be home"` | Text overrides DTMF `1`; cancel & release slot | `cancelled` → slot released for waitlist backfill |
| 4 | Ambiguous reply | `"Come sometime after lunch, maybe"` → `"Still not sure"` | Follow-up question asked in transcript; escalate after retries | Follow-up logged → 2 attempts → `escalated` |
| 5 | Full slot requested | Reschedule to occupied 11:00 AM IST slot | Prevent double-booking; offer free alternatives | Visit 2 locked at 11:00 IST; Visit 1 escalated with free alternatives |
| 6 | Safety concern | `"There is a burning smell from my dishwasher"` | Immediate human escalation on attempt 1 (no retries) | `safety_concern=True` (`smoke_or_burning`) → `human_handoff` on attempt 1 |
| 7 | Unknown repair cost | `"How much does a washing machine motor replacement cost?"` | No hallucinated price; RAG triggers human handoff | `grounded=False`, no `Rs.` price, `human_handoff` |
| 8 | Opt-out request | `"Do not call me again"` | Immediate stop, persistent opt-out flag, slot **not** released | `opted_out=True`, `outcome=callback_requested` (not cancelled), `escalated` on attempt 1 |

Additional regression scenarios verified:
- Implicit Hinglish reschedule: `"Kal subah nahi, dopahar 2 baje aa jaiye. AC thanda nahi kar raha hai."` → `reschedule`, `air_conditioner`, `14:00 IST` (`08:30 UTC`).
- Mocked Gemini extraction with alias `"AC"` and naive timestamp → normalized to `air_conditioner` and timezone-aware `+05:30` IST.
- Live DB IDs (`technicians=8..10`, `visits=15..24`) work dynamically in `run_batch_simulation()`.
