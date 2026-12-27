# Three-Minute Demo Script — Shramii Voice AI

1. **0:00 – 0:30 | Home Page**
   - Open `streamlit run app.py`.
   - Highlight the headline *"AI-powered appliance repair scheduling"*, the simulated-calls notice, the 3-step workflow, and tomorrow's snapshot (10 visits, 3 technicians, 4 waitlisted customers).
   - Click **Simulate All 10 Customer Calls** to run the real LangGraph batch workflow with live progress updates.

2. **0:30 – 1:15 | Technician Schedule (Before & After)**
   - Show the side-by-side **Original** vs **After AI Optimization** timelines grouped by technician in readable IST.
   - Point out confirmed visits staying locked, the cancelled slot freed for waitlist backfill, and zero overlapping bookings.

3. **1:15 – 2:00 | AI Call Center (Multilingual + Safety)**
   - Select an AC customer and enter: `"Kal subah nahi, dopahar 2 baje aa jaiye. AC thanda nahi kar raha hai."`
   - Show the 3-stage agent progress (`Calling Agent → Detail Agent → Decision Agent`), chat bubbles with a natural Hinglish reply, normalized `Air Conditioner` appliance, and `2:00 PM IST` requested slot alongside the original appointment.

4. **2:00 – 2:30 | Waiting List & Human Assistance**
   - Open **Waiting List** to show priority, appliance skill match, selection reason, and confirmation status (`never booked without confirmation`).
   - Open **Human Assistance** to show urgent safety, unknown pricing, ambiguous, and opt-out cases separated cleanly for human follow-up.

5. **2:30 – 3:00 | Developer Console & Observability**
   - Show the **8 mandatory test scenarios**, raw JSON, SQL/MongoDB reporting queries, and explain that live DB browsing is gated behind `DEMO_ALLOW_DB_VIEW`.
   - Mention the local LangSmith demo command (`python -m src.workflow.langsmith_demo`) producing a success trace, a genuine failed trace, and a business escalation.
