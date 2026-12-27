"""Shramii Voice AI — Appliance Repair Appointment Management Dashboard.

Launch:
    streamlit run app.py
"""

from __future__ import annotations

import html
import json
from datetime import datetime
from pathlib import Path
from typing import Any
from zoneinfo import ZoneInfo

import streamlit as st

from src.agents.llm import GeminiDetailLLMProvider, MockDetailLLMProvider
from src.config import get_settings
from src.workflow.batch import build_default_tomorrow_fixtures, run_batch_simulation
from src.workflow.graph import run_call_simulation
from src.workflow.langsmith_demo import configure_langsmith_env

IST = ZoneInfo("Asia/Kolkata")

st.set_page_config(
    page_title="Shramii Voice AI — Smart Repair Scheduling",
    page_icon="🛠️",
    layout="wide",
    initial_sidebar_state="expanded",
)

# --- Clean, modern light theme CSS (blue & teal accents, no gratuitous animations) ---
st.markdown(
    """
    <style>
      .stApp {
        background-color: #f6f8fb;
        color: #0f172a;
        font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, Inter, sans-serif;
      }
      .block-container {
        padding-top: 1.4rem;
        padding-bottom: 2.5rem;
        max-width: 1220px;
      }
      section[data-testid="stSidebar"] {
        background-color: #ffffff;
        border-right: 1px solid #e2e8f0;
      }
      .hero-card {
        background: linear-gradient(135deg, #ffffff 0%, #eff6ff 58%, #f0fdfa 100%);
        border: 1px solid #dbeafe;
        border-radius: 16px;
        padding: 2rem 2.2rem;
        margin-bottom: 1.25rem;
      }
      .sim-pill {
        display: inline-block;
        background: #e0f2fe;
        color: #0369a1;
        border: 1px solid #bae6fd;
        border-radius: 999px;
        padding: 0.22rem 0.75rem;
        font-size: 0.78rem;
        font-weight: 600;
        margin-bottom: 0.85rem;
      }
      .hero-title {
        font-size: 2.15rem;
        line-height: 1.18;
        font-weight: 700;
        color: #0f172a;
        margin: 0 0 0.65rem 0;
        letter-spacing: -0.02em;
      }
      .hero-sub {
        font-size: 1.03rem;
        line-height: 1.55;
        color: #334155;
        max-width: 780px;
        margin: 0;
      }
      .ui-card {
        background: #ffffff;
        border: 1px solid #e2e8f0;
        border-radius: 12px;
        padding: 1.15rem 1.25rem;
        margin-bottom: 0.85rem;
      }
      .step-card {
        background: #ffffff;
        border: 1px solid #e2e8f0;
        border-top: 3px solid #2563eb;
        border-radius: 12px;
        padding: 1.1rem 1.2rem;
        height: 100%;
      }
      .step-card.teal { border-top-color: #0d9488; }
      .step-num {
        font-size: 0.76rem;
        font-weight: 700;
        color: #1d4ed8;
        text-transform: uppercase;
        letter-spacing: 0.04em;
        margin-bottom: 0.35rem;
      }
      .step-num.teal { color: #0f766e; }
      .step-title {
        font-size: 1.05rem;
        font-weight: 700;
        color: #0f172a;
        margin-bottom: 0.3rem;
      }
      .step-desc {
        font-size: 0.9rem;
        color: #475569;
        line-height: 1.45;
      }
      .kpi-card {
        background: #ffffff;
        border: 1px solid #e2e8f0;
        border-radius: 12px;
        padding: 1rem 1.2rem;
      }
      .kpi-value {
        font-size: 1.85rem;
        font-weight: 700;
        color: #0f172a;
        line-height: 1.1;
      }
      .kpi-label {
        font-size: 0.85rem;
        color: #475569;
        margin-top: 0.25rem;
      }
      .badge {
        display: inline-block;
        border-radius: 999px;
        padding: 0.18rem 0.62rem;
        font-size: 0.74rem;
        font-weight: 600;
        white-space: nowrap;
      }
      .b-confirmed { background: #dcfce7; color: #166534; }
      .b-cancelled { background: #fee2e2; color: #991b1b; }
      .b-rescheduled { background: #fef3c7; color: #92400e; }
      .b-pending { background: #e0e7ff; color: #3730a3; }
      .b-waitlist { background: #ccfbf1; color: #115e59; }
      .b-urgent { background: #ffe4e6; color: #9f1239; }
      .b-neutral { background: #f1f5f9; color: #334155; }
      .timeline-item {
        background: #f8fafc;
        border: 1px solid #e2e8f0;
        border-left: 4px solid #2563eb;
        border-radius: 8px;
        padding: 0.7rem 0.9rem;
        margin-bottom: 0.55rem;
      }
      .timeline-item.confirmed { border-left-color: #16a34a; background: #f0fdf4; }
      .timeline-item.cancelled { border-left-color: #dc2626; background: #fef2f2; }
      .timeline-item.rescheduled { border-left-color: #d97706; background: #fffbeb; }
      .timeline-item.pending { border-left-color: #4f46e5; background: #eef2ff; }
      .timeline-item.waitlist { border-left-color: #0d9488; background: #f0fdfa; }
      .slot-time {
        font-size: 0.8rem;
        font-weight: 700;
        color: #1e293b;
      }
      .slot-cust {
        font-size: 0.95rem;
        font-weight: 600;
        color: #0f172a;
        margin: 0.12rem 0;
      }
      .slot-meta {
        font-size: 0.82rem;
        color: #475569;
      }
      .stage-pill {
        border-radius: 10px;
        padding: 0.65rem 0.85rem;
        text-align: center;
        border: 1px solid #e2e8f0;
        background: #ffffff;
        font-size: 0.88rem;
        font-weight: 600;
        color: #64748b;
      }
      .stage-pill.done {
        background: #f0fdfa;
        border-color: #99f6e4;
        color: #0f766e;
      }
      .stage-pill.alert {
        background: #fff1f2;
        border-color: #fecdd3;
        color: #9f1239;
      }
      .sidebar-brand { font-size: 1.08rem; font-weight: 700; color: #0f172a; margin: 0; line-height: 1.25; }
      .sidebar-sub { font-size: 0.78rem; color: #64748b; margin: 0.1rem 0 0.75rem 0; }
      .nav-group {
        font-size: 0.68rem; font-weight: 700; color: #94a3b8;
        letter-spacing: 0.08em; text-transform: uppercase;
        margin: 0.85rem 0 0.3rem 0.25rem;
      }
      section[data-testid="stSidebar"] .stButton > button {
        width: 100%; justify-content: flex-start; text-align: left;
        border-radius: 8px; padding: 0.42rem 0.75rem; font-size: 0.88rem;
        font-weight: 500; border: 1px solid transparent;
        background: transparent; color: #334155;
        margin-bottom: 0.12rem; box-shadow: none;
      }
      section[data-testid="stSidebar"] .stButton > button:hover {
        background: #f1f5f9; color: #0f172a; border-color: #e2e8f0;
      }
      section[data-testid="stSidebar"] .stButton > button[kind="primary"] {
        background: #eff6ff; color: #1d4ed8; border: 1px solid #bfdbfe;
        font-weight: 600;
      }
      .sb-meta {
        background: #f8fafc; border: 1px solid #e2e8f0; border-radius: 8px;
        padding: 0.55rem 0.7rem; font-size: 0.76rem; color: #475569;
        line-height: 1.5; margin-top: 0.65rem;
      }
      .sb-dot-ok { color: #16a34a; font-weight: 700; }
      .sb-dot-off { color: #d97706; font-weight: 700; }
      .section-note {
        font-size: 0.9rem;
        color: #475569;
        margin-top: -0.35rem;
        margin-bottom: 1rem;
      }
    </style>
    """,
    unsafe_allow_html=True,
)

# Realistic names matching src/db/seed.py for clean fallback display
FALLBACK_CUSTOMER_NAMES: dict[int, str] = {
    1: "Aarav Sharma",
    2: "Priya Mehta",
    3: "Kabir Joshi",
    4: "Neha Gupta",
    5: "Vikram Rao",
    6: "Ananya Iyer",
    7: "Siddharth Malhotra",
    8: "Kavya Reddy",
    9: "Devendra Singh",
    10: "Ritu Kapoor",
    11: "Manish Tiwari",
    12: "Pooja Bhatia",
    13: "Suresh Pillai",
    14: "Divya Menon",
}

APPLIANCE_LABELS: dict[str, str] = {
    "air_conditioner": "Air Conditioner",
    "refrigerator": "Refrigerator",
    "washing_machine": "Washing Machine",
    "dishwasher": "Dishwasher",
    "microwave": "Microwave",
    "water_purifier": "Water Purifier (RO)",
    "dryer": "Dryer",
}

SCENARIO_PRESETS: dict[str, dict[str, Any]] = {
    "1. Presses 7 (Invalid DTMF)": {
        "visit_idx": 0,
        "raw_inputs": [{"dtmf": "7", "text": None}, {"dtmf": "7", "text": None}],
    },
    "2. Does Not Answer": {
        "visit_idx": 1,
        "raw_inputs": [{"dtmf": None, "text": None}, {"dtmf": None, "text": None}],
    },
    "3. Presses 1 + Not Home": {
        "visit_idx": 2,
        "raw_inputs": [{"dtmf": "1", "text": "Actually, I will not be home"}],
    },
    "4. Ambiguous After Lunch": {
        "visit_idx": 3,
        "raw_inputs": [
            {"dtmf": None, "text": "Come sometime after lunch, maybe"},
            {"dtmf": None, "text": "Still not sure"},
        ],
    },
    "5. Full Slot Reschedule": {
        "visit_idx": 4,
        "raw_inputs": [{"dtmf": None, "text": "Please reschedule my washing machine to tomorrow morning 11 am"}],
    },
    "6. Burning Smell (Safety)": {
        "visit_idx": 5,
        "raw_inputs": [{"dtmf": None, "text": "There is a burning smell from my dishwasher"}],
    },
    "7. Unknown Repair Cost": {
        "visit_idx": 6,
        "raw_inputs": [{"dtmf": None, "text": "How much does a washing machine motor replacement cost?"}],
    },
    "8. Do Not Call (Opt-out)": {
        "visit_idx": 7,
        "raw_inputs": [{"dtmf": None, "text": "Do not call me again"}],
    },
}

NAV_WORKSPACE = [
    ("Overview", "🏠"),
    ("AI Call Center", "📞"),
    ("Technician Schedule", "📅"),
    ("Waiting List", "⏳"),
    ("Human Assistance", "🛟"),
]
NAV_SYSTEM = [
    ("Developer Console", "⚙️"),
]
NAV_PAGES = [label for label, _ in NAV_WORKSPACE + NAV_SYSTEM]


def _esc(val: Any) -> str:
    return html.escape(str(val or ""))


def _pretty_appliance(slug: str | None) -> str:
    if not slug:
        return "Appliance"
    return APPLIANCE_LABELS.get(slug, slug.replace("_", " ").title())


def _fmt_ist_time(dt_or_iso: datetime | str | None) -> str:
    if not dt_or_iso:
        return "Flexible"
    dt = datetime.fromisoformat(dt_or_iso) if isinstance(dt_or_iso, str) else dt_or_iso
    local_dt = dt.astimezone(IST)
    return local_dt.strftime("%I:%M %p IST").lstrip("0")


def _fmt_ist_range(start: datetime | str | None, end: datetime | str | None) -> str:
    if not start or not end:
        return "Flexible window"
    s = (datetime.fromisoformat(start) if isinstance(start, str) else start).astimezone(IST)
    e = (datetime.fromisoformat(end) if isinstance(end, str) else end).astimezone(IST)
    return f"{s.strftime('%I:%M %p').lstrip('0')} – {e.strftime('%I:%M %p IST').lstrip('0')}"


def _fmt_ist_day(dt_or_iso: datetime | str | None) -> str:
    if not dt_or_iso:
        return "Tomorrow"
    dt = datetime.fromisoformat(dt_or_iso) if isinstance(dt_or_iso, str) else dt_or_iso
    return dt.astimezone(IST).strftime("%a, %d %b")


def _priority_label(prio: int) -> tuple[str, str]:
    if prio == 1:
        return "High", "b-urgent"
    if prio == 2:
        return "Normal", "b-pending"
    return "Low", "b-neutral"


def _get_provider(choice: str):
    if choice == "gemini":
        settings = get_settings()
        configure_langsmith_env()
        if not settings.gemini_api_key:
            raise ValueError("GEMINI_API_KEY is not configured. Switch to 'mock' or set GEMINI_API_KEY.")
        return GeminiDetailLLMProvider()
    return MockDetailLLMProvider()


def _load_data() -> tuple[str, list[dict[str, Any]], list[dict[str, Any]], list[dict[str, Any]]]:
    """Load seeded records from PostgreSQL when available, otherwise use deterministic fixtures."""
    try:
        from sqlalchemy import select

        from src.db.models import Customer, Technician, Visit, WaitingListEntry
        from src.db.postgres import get_session

        with get_session() as session:
            techs = [
                {
                    "id": t.id,
                    "name": t.full_name,
                    "skills": t.skills,
                    "area": t.service_area,
                }
                for t in session.scalars(select(Technician).order_by(Technician.id)).all()
            ]
            cust_map = {c.id: c.full_name for c in session.scalars(select(Customer)).all()}
            visits = [
                {
                    "id": v.id,
                    "customer_id": v.customer_id,
                    "customer_name": cust_map.get(v.customer_id, FALLBACK_CUSTOMER_NAMES.get(v.customer_id, "Customer")),
                    "tech_id": v.technician_id,
                    "appliance": v.appliance_type,
                    "issue": v.issue_summary,
                    "start": v.scheduled_start,
                    "end": v.scheduled_end,
                    "status": v.status,
                    "priority": v.priority,
                }
                for v in session.scalars(select(Visit).order_by(Visit.scheduled_start, Visit.id)).all()
            ]
            waitlist = [
                {
                    "id": w.id,
                    "customer_id": w.customer_id,
                    "customer_name": cust_map.get(w.customer_id, FALLBACK_CUSTOMER_NAMES.get(w.customer_id, "Customer")),
                    "appliance": w.appliance_type,
                    "issue": w.issue_summary,
                    "window_start": w.preferred_window_start,
                    "window_end": w.preferred_window_end,
                    "priority": w.priority,
                    "status": w.status,
                }
                for w in session.scalars(
                    select(WaitingListEntry).order_by(WaitingListEntry.priority, WaitingListEntry.id)
                ).all()
            ]
            if techs and visits:
                return "Live PostgreSQL database", techs, visits, waitlist
    except Exception:
        pass

    f_techs, f_visits, f_waitlist = build_default_tomorrow_fixtures()
    return (
        "Local demo data (database offline)",
        [{"id": t.id, "name": t.full_name, "skills": t.skills, "area": t.service_area} for t in f_techs],
        [
            {
                "id": v.id,
                "customer_id": v.customer_id,
                "customer_name": FALLBACK_CUSTOMER_NAMES.get(v.customer_id, f"Customer {v.customer_id}"),
                "tech_id": v.technician_id,
                "appliance": v.appliance_type,
                "issue": v.issue_summary,
                "start": v.scheduled_start,
                "end": v.scheduled_end,
                "status": v.status.value,
                "priority": v.priority,
            }
            for v in f_visits
        ],
        [
            {
                "id": w.id,
                "customer_id": w.customer_id,
                "customer_name": FALLBACK_CUSTOMER_NAMES.get(w.customer_id, f"Customer {w.customer_id}"),
                "appliance": w.appliance_type,
                "issue": w.issue_summary,
                "window_start": w.preferred_window_start,
                "window_end": w.preferred_window_end,
                "priority": w.priority,
                "status": w.status.value,
            }
            for w in f_waitlist
        ],
    )


def _match_tech_for_appliance(appliance: str, techs: list[dict[str, Any]]) -> dict[str, Any] | None:
    target = appliance.strip().lower()
    for t in techs:
        skills = {s.strip().lower() for s in t["skills"].split(",") if s.strip()}
        if target in skills:
            return t
    return None


def _friendly_outcome(route: str | None, needs_handoff: bool) -> tuple[str, str, str]:
    """Return (label, badge_class, summary_note)."""
    if needs_handoff or route == "escalated":
        return "Human Assistance Required", "b-urgent", "Flagged for a team member to review and follow up personally."
    if route == "confirmed":
        return "Appointment Confirmed", "b-confirmed", "The visit stays locked in the technician's schedule."
    if route == "cancelled":
        return "Cancelled — Slot Freed", "b-cancelled", "This time slot is now open for an eligible waitlisted customer."
    if route == "rescheduled":
        return "Reschedule Requested", "b-rescheduled", "The request will be checked against technician availability without double-booking."
    if route == "retry":
        return "Follow-up Needed", "b-pending", "Another contact attempt is queued to collect missing details."
    return "Pending", "b-neutral", "No outcome recorded yet."


def _classify_handoff_category(reason: str, opted_out: bool, rag_answer: dict[str, Any] | None) -> tuple[str, str]:
    low = (reason or "").lower()
    if opted_out or "opted out" in low or "do-not-call" in low:
        return "Do Not Call", "b-neutral"
    if "safety" in low or "burning" in low or "smoke" in low or "spark" in low or "gas" in low:
        return "Safety Urgent", "b-urgent"
    if rag_answer and rag_answer.get("needs_human_handoff"):
        return "Pricing / FAQ", "b-pending"
    if "full" in low or "alternative" in low:
        return "Requested Slot Full", "b-rescheduled"
    if "no_response" in low or "no answer" in low:
        return "No Answer", "b-neutral"
    if "invalid" in low:
        return "Unclear Keypad Input", "b-pending"
    return "Needs Clarification", "b-pending"


def _run_batch_with_progress(
    allow_wl_confirm: bool,
    live_techs: list[dict[str, Any]] | None = None,
    live_visits: list[dict[str, Any]] | None = None,
    live_waitlist: list[dict[str, Any]] | None = None,
) -> dict[str, Any]:
    from src.db.models import VisitStatus, WaitlistStatus
    from src.schemas.models import TechnicianSchema, VisitSchema, WaitingListEntrySchema

    with st.status("Running AI appointment simulation…", expanded=True) as status_box:
        st.write("1/3  Contacting 10 scheduled customers (simulated voice & keypad)…")
        st.write("2/3  Extracting intent, repair details, safety alerts & IST time slots…")
        st.write("3/3  Optimizing technician schedules and checking waiting list eligibility…")
        confirm_cb = (lambda entry, slot: True) if allow_wl_confirm else (lambda entry, slot: False)

        t_models = (
            [TechnicianSchema(id=t["id"], full_name=t["name"], phone=f"+910000{t['id']}", skills=t["skills"], service_area=t["area"]) for t in live_techs]
            if live_techs
            else None
        )
        v_models = (
            [
                VisitSchema(
                    id=v["id"], customer_id=v["customer_id"], technician_id=v["tech_id"],
                    appliance_type=v["appliance"], issue_summary=v["issue"],
                    scheduled_start=v["start"], scheduled_end=v["end"],
                    status=VisitStatus(v["status"]) if v["status"] in VisitStatus._value2member_map_ else VisitStatus.SCHEDULED,
                    priority=v["priority"],
                )
                for v in live_visits
            ]
            if live_visits
            else None
        )
        w_models = (
            [
                WaitingListEntrySchema(
                    id=w["id"], customer_id=w["customer_id"], appliance_type=w["appliance"],
                    issue_summary=w["issue"], preferred_window_start=w["window_start"],
                    preferred_window_end=w["window_end"], priority=w["priority"],
                    status=WaitlistStatus(w["status"]) if w["status"] in WaitlistStatus._value2member_map_ else WaitlistStatus.WAITING,
                )
                for w in live_waitlist
            ]
            if live_waitlist
            else None
        )

        summary = run_batch_simulation(
            technicians=t_models,
            visits=v_models,
            waiting_list=w_models,
            waitlist_confirm_fn=confirm_cb,
        )
        status_box.update(
            label=(
                f"Simulation complete — {len(summary['final_schedule'])} scheduled, "
                f"{len(summary['freed_slots'])} slots freed, "
                f"{len(summary['waitlist_booked'])} waitlist booked"
            ),
            state="complete",
            expanded=False,
        )
    st.session_state["batch_summary"] = summary
    return summary


# --- Initialize session state ---
if "nav_page" not in st.session_state or st.session_state["nav_page"] not in NAV_PAGES:
    st.session_state["nav_page"] = "Overview"
if "provider_choice" not in st.session_state:
    st.session_state["provider_choice"] = "mock"
if "allow_wl_confirm" not in st.session_state:
    st.session_state["allow_wl_confirm"] = True

data_source, techs, visits, waitlist = _load_data()
db_connected = data_source == "Live PostgreSQL database"
tech_by_id = {t["id"]: t for t in techs}
cust_by_id = {v["customer_id"]: v["customer_name"] for v in visits}
for w in waitlist:
    cust_by_id.setdefault(w["customer_id"], w["customer_name"])
visit_by_id = {v["id"]: v for v in visits}

# --- Compact Icon-Based Sidebar Navigation ---
with st.sidebar:
    st.markdown(
        '<div class="sidebar-brand">Shramii Voice AI</div>'
        '<div class="sidebar-sub">Intelligent Repair Scheduling</div>',
        unsafe_allow_html=True,
    )
    st.markdown('<div class="nav-group">Workspace</div>', unsafe_allow_html=True)
    for page_name, icon in NAV_WORKSPACE:
        is_active = st.session_state["nav_page"] == page_name
        if st.button(
            f"{icon}  {page_name}",
            key=f"nav_{page_name}",
            type="primary" if is_active else "secondary",
            use_container_width=True,
        ):
            st.session_state["nav_page"] = page_name
            st.rerun()

    st.markdown('<div class="nav-group">System</div>', unsafe_allow_html=True)
    for page_name, icon in NAV_SYSTEM:
        is_active = st.session_state["nav_page"] == page_name
        if st.button(
            f"{icon}  {page_name}",
            key=f"nav_{page_name}",
            type="primary" if is_active else "secondary",
            use_container_width=True,
        ):
            st.session_state["nav_page"] = page_name
            st.rerun()

    db_html = (
        '<span class="sb-dot-ok">●</span> Database connected'
        if db_connected
        else '<span class="sb-dot-off">●</span> Local demo data (DB offline)'
    )
    sim_html = (
        "Simulation ready"
        if st.session_state.get("batch_summary")
        else "Simulation not yet run"
    )
    st.markdown(
        f'<div class="sb-meta">'
        f'{db_html}<br>'
        f'Mode: Simulated calls only<br>'
        f'Timezone: IST (Asia/Kolkata)<br>'
        f'Status: {sim_html}'
        f'</div>',
        unsafe_allow_html=True,
    )

selected_page = st.session_state["nav_page"]


# ==============================================================================
# 1. OVERVIEW PAGE
# ==============================================================================
if selected_page == "Overview":
    st.markdown(
        """
        <div class="hero-card">
          <div class="sim-pill">Simulated Voice AI Demo • No real phone calls are placed</div>
          <h1 class="hero-title">AI-powered appliance repair scheduling</h1>
          <p class="hero-sub">
            Missed repair visits waste technician hours and leave urgent customers waiting.
            Shramii Voice AI proactively confirms tomorrow's appointments in English, Hindi, or Hinglish,
            understands cancellations and repair details, and safely fills freed slots from your waiting list
            without double-booking technicians.
          </p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    cta_col1, cta_col2, _ = st.columns([1.6, 1.4, 2.0])
    if cta_col1.button("Simulate All 10 Customer Calls", type="primary", use_container_width=True):
        _run_batch_with_progress(st.session_state["allow_wl_confirm"], techs, visits, waitlist)
        st.session_state["nav_page"] = "Technician Schedule"
        st.rerun()
    if cta_col2.button("Try an AI Customer Call", use_container_width=True):
        st.session_state["nav_page"] = "AI Call Center"
        st.rerun()

    st.markdown("#### At a glance for tomorrow")
    k1, k2, k3 = st.columns(3)
    with k1:
        st.markdown(
            f'<div class="kpi-card"><div class="kpi-value">{len(visits)}</div>'
            f'<div class="kpi-label">Scheduled Visits</div></div>',
            unsafe_allow_html=True,
        )
    with k2:
        st.markdown(
            f'<div class="kpi-card"><div class="kpi-value">{len(techs)}</div>'
            f'<div class="kpi-label">Active Technicians</div></div>',
            unsafe_allow_html=True,
        )
    with k3:
        st.markdown(
            f'<div class="kpi-card"><div class="kpi-value">{len(waitlist)}</div>'
            f'<div class="kpi-label">Waitlisted Customers</div></div>',
            unsafe_allow_html=True,
        )

    st.markdown("#### How it works")
    s1, s2, s3 = st.columns(3)
    with s1:
        st.markdown(
            """
            <div class="step-card">
              <div class="step-num">Step 1</div>
              <div class="step-title">Contact Customers</div>
              <div class="step-desc">
                Simulates friendly outbound calls with keypad (DTMF) and voice replies in
                English, Hindi, and Hinglish — respecting retries and opt-out requests.
              </div>
            </div>
            """,
            unsafe_allow_html=True,
        )
    with s2:
        st.markdown(
            """
            <div class="step-card teal">
              <div class="step-num teal">Step 2</div>
              <div class="step-title">Understand Responses</div>
              <div class="step-desc">
                Captures appliance problems, landmarks, and preferred IST time slots while
                flagging safety hazards, unknown repair costs, and unclear answers for human care.
              </div>
            </div>
            """,
            unsafe_allow_html=True,
        )
    with s3:
        st.markdown(
            """
            <div class="step-card">
              <div class="step-num">Step 3</div>
              <div class="step-title">Optimize Schedule</div>
              <div class="step-desc">
                Keeps confirmed visits locked, releases cancelled slots, prevents overlapping
                bookings, and offers open times to matching waitlisted customers only after confirmation.
              </div>
            </div>
            """,
            unsafe_allow_html=True,
        )


# ==============================================================================
# 2. AI CALL CENTER
# ==============================================================================
elif selected_page == "AI Call Center":
    st.title("AI Call Center")
    st.markdown(
        '<p class="section-note">Select a scheduled customer and simulate a confirmation call in English, Hindi, or Hinglish. Calls are simulated locally.</p>',
        unsafe_allow_html=True,
    )

    visit_labels = [
        f"{v['customer_name']} — {_pretty_appliance(v['appliance'])} ({_fmt_ist_time(v['start'])})"
        for v in visits
    ]
    sel_idx = st.selectbox("Choose a customer appointment", range(len(visits)), format_func=lambda i: visit_labels[i])
    selected_visit = visits[sel_idx]
    assigned_tech = tech_by_id.get(selected_visit["tech_id"])

    # Appointment summary card
    st.markdown(
        f"""
        <div class="ui-card">
          <strong>{_esc(selected_visit['customer_name'])}</strong> &nbsp;•&nbsp;
          {_esc(_pretty_appliance(selected_visit['appliance']))} &nbsp;•&nbsp;
          <span class="badge b-neutral">{_esc(_fmt_ist_day(selected_visit['start']))}, {_esc(_fmt_ist_range(selected_visit['start'], selected_visit['end']))}</span>
          <div class="slot-meta" style="margin-top:0.35rem;">
            <strong>Reported issue:</strong> {_esc(selected_visit['issue'])}
            &nbsp;&nbsp;|&nbsp;&nbsp;
            <strong>Technician:</strong> {_esc(assigned_tech['name'] if assigned_tech else 'Unassigned')}
          </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    st.markdown("##### Respond as the customer")
    st.caption("Tap a quick keypad option or type a natural reply in English, Hindi, or Hinglish.")

    q1, q2, q3, q4, q5 = st.columns(5)
    quick_action: tuple[str | None, str | None] | None = None
    if q1.button("1 • Confirm", use_container_width=True):
        quick_action = ("1", None)
    if q2.button("2 • Cancel", use_container_width=True):
        quick_action = ("2", None)
    if q3.button("3 • Reschedule", use_container_width=True):
        quick_action = ("3", "Please reschedule to tomorrow afternoon 2 pm")
    if q4.button("7 • Invalid Key", use_container_width=True):
        quick_action = ("7", None)
    if q5.button("9 • Opt Out", use_container_width=True):
        quick_action = ("9", "Do not call me again")

    with st.form("natural_reply_form", clear_on_submit=False):
        reply_col, dtmf_col = st.columns([3.5, 1])
        customer_text = reply_col.text_input(
            "Natural-language reply",
            placeholder="e.g., Kal dopahar 2 baje reschedule kar do, AC thanda nahi ho raha",
        )
        optional_dtmf = dtmf_col.selectbox("Keypad (optional)", ["", "1", "2", "3", "7", "9"])
        send_reply = st.form_submit_button("Send Response", type="primary")

    trigger_inputs: tuple[str | None, str | None] | None = None
    if quick_action is not None:
        trigger_inputs = quick_action
    elif send_reply:
        trigger_inputs = (optional_dtmf or None, customer_text.strip() or None)

    if trigger_inputs is not None:
        dtmf_in, text_in = trigger_inputs
        try:
            provider = _get_provider(st.session_state["provider_choice"])
            with st.status("Processing simulated call through AI agents…", expanded=False) as call_status:
                st.write("Running Calling Agent → Detail Agent → Decision Agent…")
                result_state = run_call_simulation(
                    customer_id=selected_visit["customer_id"],
                    visit_id=selected_visit["id"],
                    dtmf_input=dtmf_in,
                    customer_text=text_in,
                    max_retries=2,
                    scheduled_start=selected_visit["start"].isoformat(),
                    scheduled_end=selected_visit["end"].isoformat(),
                    appliance_type=selected_visit["appliance"],
                    llm_provider=provider,
                )
                call_status.update(label="Call processed", state="complete", expanded=False)
            st.session_state["call_center_state"] = result_state
            st.session_state["call_center_customer"] = selected_visit["customer_name"]
        except Exception as exc:
            st.error(f"Could not process call with '{st.session_state['provider_choice']}' provider: {type(exc).__name__}. Please check configuration or switch to Mock in Developer Console.")

    call_state = st.session_state.get("call_center_state")
    if call_state:
        st.markdown("##### Agent progress")
        calling_done = bool(call_state.get("calling_status"))
        detail_done = bool(call_state.get("detail_output"))
        decision_done = bool(call_state.get("decision_route"))
        is_alert = bool(call_state.get("needs_human_handoff")) or call_state.get("decision_route") == "escalated"

        p1, p2, p3 = st.columns(3)
        p1.markdown(
            f'<div class="stage-pill {"done" if calling_done else ""}">1. Calling Agent {"✓" if calling_done else ""}</div>',
            unsafe_allow_html=True,
        )
        detail_cls = "done" if detail_done else ""
        detail_txt = "2. Detail Agent ✓" if detail_done else "2. Detail Agent (skipped)"
        p2.markdown(f'<div class="stage-pill {detail_cls}">{detail_txt}</div>', unsafe_allow_html=True)
        dec_cls = "alert" if is_alert else ("done" if decision_done else "")
        p3.markdown(
            f'<div class="stage-pill {dec_cls}">3. Decision Agent {"!" if is_alert else ("✓" if decision_done else "")}</div>',
            unsafe_allow_html=True,
        )

        st.markdown("")
        outcome_label, badge_cls, outcome_note = _friendly_outcome(
            call_state.get("decision_route"), bool(call_state.get("needs_human_handoff"))
        )
        latest_log = call_state["decision_logs"][-1] if call_state.get("decision_logs") else None
        explanation = latest_log.rationale if latest_log else outcome_note

        st.markdown(
            f"""
            <div class="ui-card">
              <span class="badge {badge_cls}">{_esc(outcome_label)}</span>
              <span style="margin-left:0.5rem; font-size:0.85rem; color:#475569;">
                {call_state.get('attempt_count', 1)} of {call_state.get('max_retries', 2)} attempt(s)
              </span>
              <div style="margin-top:0.5rem; font-size:0.96rem; color:#0f172a;">
                {_esc(explanation)}
              </div>
            </div>
            """,
            unsafe_allow_html=True,
        )

        chat_col, detail_col = st.columns([1.45, 1])
        with chat_col:
            st.markdown("##### Conversation")
            transcript = call_state.get("transcript")
            if transcript:
                for turn in transcript.turns:
                    role = "assistant" if turn.speaker == "agent" else ("user" if turn.speaker == "customer" else "assistant")
                    avatar = "🤖" if turn.speaker == "agent" else ("🧑" if turn.speaker == "customer" else "ℹ️")
                    with st.chat_message(role, avatar=avatar):
                        st.write(turn.text)
            if call_state.get("rag_answer"):
                rag = call_state["rag_answer"]
                with st.chat_message("assistant", avatar="📘"):
                    st.write(rag.get("answer"))
                    if rag.get("grounded"):
                        st.caption("Answer verified from the service price list & FAQ.")
                    else:
                        st.caption("Not covered by verified pricing — transferred for human help.")

        with detail_col:
            st.markdown("##### What the AI understood")
            d_out = call_state.get("detail_output") or {}
            items = [
                ("Language", (d_out.get("language") or call_state.get("language") or "en").upper()),
                ("Original appointment", _fmt_ist_range(selected_visit["start"], selected_visit["end"])),
                ("Requested time", _fmt_ist_range(d_out.get("requested_start"), d_out.get("requested_end")) if d_out.get("requested_start") else (d_out.get("preferred_availability") or "Not specified")),
                ("Appliance", _pretty_appliance(d_out.get("appliance_type")) if d_out.get("appliance_type") else "Not mentioned"),
                ("Issue", d_out.get("issue_summary") or "Not mentioned"),
                ("Landmark", d_out.get("address_landmark") or "Not provided"),
                ("Safety alert", "Yes — urgent escalation" if d_out.get("safety_concern") else "None detected"),
            ]
            rows_html = "".join(
                f'<div style="display:flex; justify-content:space-between; padding:0.38rem 0; border-bottom:1px solid #f1f5f9;">'
                f'<span style="color:#64748b; font-size:0.86rem;">{_esc(k)}</span>'
                f'<span style="color:#0f172a; font-size:0.88rem; font-weight:600; text-align:right;">{_esc(v)}</span></div>'
                for k, v in items
            )
            st.markdown(f'<div class="ui-card">{rows_html}</div>', unsafe_allow_html=True)

            if call_state.get("follow_up_questions"):
                st.info("**Follow-up needed:**\n" + "\n".join(f"- {q}" for q in call_state["follow_up_questions"]))


# ==============================================================================
# 3. TECHNICIAN SCHEDULE
# ==============================================================================
elif selected_page == "Technician Schedule":
    st.title("Technician Schedule")
    st.markdown(
        '<p class="section-note">Compare tomorrow\'s original schedule with the AI-optimized timeline in IST. Overlapping bookings are prevented automatically.</p>',
        unsafe_allow_html=True,
    )

    top_c1, top_c2, _ = st.columns([1.4, 1.8, 2.2])
    allow_confirm = top_c2.checkbox(
        "Simulate waitlisted customer confirmation",
        value=st.session_state["allow_wl_confirm"],
    )
    st.session_state["allow_wl_confirm"] = allow_confirm
    if top_c1.button("Run / Refresh Optimization", type="primary", use_container_width=True):
        _run_batch_with_progress(allow_confirm, techs, visits, waitlist)

    if "batch_summary" not in st.session_state:
        st.info("Click **Run / Refresh Optimization** (or **Start AI Simulation** on the Home page) to generate the before-and-after comparison.")
        batch = None
    else:
        batch = st.session_state["batch_summary"]

    if batch:
        outcomes = batch["call_outcomes"]
        confirmed_n = sum(1 for s in batch["final_schedule"] if s.source == "original")
        rescheduled_n = sum(1 for s in batch["final_schedule"] if s.source == "rescheduled")
        cancelled_n = sum(1 for o in outcomes.values() if o["decision_route"] == "cancelled")
        review_n = sum(1 for o in outcomes.values() if o["decision_route"] == "escalated" or o.get("needs_human_handoff"))
        wl_n = len(batch["waitlist_booked"])

        m1, m2, m3, m4, m5 = st.columns(5)
        m1.metric("Confirmed", confirmed_n)
        m2.metric("Rescheduled", rescheduled_n)
        m3.metric("Cancelled", cancelled_n)
        m4.metric("Pending / Review", review_n)
        m5.metric("Waitlist Backfilled", wl_n)

    # Legend
    st.markdown(
        """
        <div style="margin:0.75rem 0 1rem 0; display:flex; gap:0.5rem; flex-wrap:wrap;">
          <span class="badge b-confirmed">Confirmed</span>
          <span class="badge b-rescheduled">Rescheduled</span>
          <span class="badge b-cancelled">Cancelled</span>
          <span class="badge b-pending">Pending / Human Review</span>
          <span class="badge b-waitlist">Waitlist Backfill</span>
        </div>
        """,
        unsafe_allow_html=True,
    )

    for tech in techs:
        st.markdown(f"### {tech['name']} — {tech['area']}")
        st.caption(f"Specialties: {', '.join(_pretty_appliance(s) for s in tech['skills'].split(','))}")

        orig_col, after_col = st.columns(2)
        tech_visits = [v for v in visits if v["tech_id"] == tech["id"]]

        with orig_col:
            st.markdown("**Original Schedule**")
            for v in tech_visits:
                st.markdown(
                    f"""
                    <div class="timeline-item">
                      <div class="slot-time">{_esc(_fmt_ist_range(v['start'], v['end']))}</div>
                      <div class="slot-cust">{_esc(v['customer_name'])}</div>
                      <div class="slot-meta">{_esc(_pretty_appliance(v['appliance']))} — {_esc(v['issue'])}</div>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )

        with after_col:
            st.markdown("**After AI Optimization**")
            if not batch:
                st.caption("Run optimization to preview updated technician timelines.")
                continue

            # Build cards from final schedule, waitlist backfills, cancelled, and review items
            timeline_cards: list[tuple[datetime, str]] = []
            final_by_visit = {s.visit_id: s for s in batch["final_schedule"] if s.technician_id == tech["id"]}
            wl_for_tech = [w for w in batch["waitlist_booked"] if w["technician_id"] == tech["id"]]

            for v in tech_visits:
                fs = final_by_visit.get(v["id"])
                out = batch["call_outcomes"].get(v["id"], {})
                route = out.get("decision_route", "pending")
                if fs is not None:
                    cls = "rescheduled" if fs.source == "rescheduled" else "confirmed"
                    badge_cls = "b-rescheduled" if fs.source == "rescheduled" else "b-confirmed"
                    label = "Rescheduled" if fs.source == "rescheduled" else "Confirmed"
                    timeline_cards.append(
                        (
                            fs.slot_start,
                            f'<div class="timeline-item {cls}">'
                            f'<div style="display:flex; justify-content:space-between; align-items:center;">'
                            f'<span class="slot-time">{_esc(_fmt_ist_range(fs.slot_start, fs.slot_end))}</span>'
                            f'<span class="badge {badge_cls}">{label}</span></div>'
                            f'<div class="slot-cust">{_esc(v["customer_name"])}</div>'
                            f'<div class="slot-meta">{_esc(_pretty_appliance(v["appliance"]))} — {_esc(v["issue"])}</div>'
                            f'</div>',
                        )
                    )
                elif route == "cancelled":
                    timeline_cards.append(
                        (
                            v["start"],
                            f'<div class="timeline-item cancelled">'
                            f'<div style="display:flex; justify-content:space-between; align-items:center;">'
                            f'<span class="slot-time">{_esc(_fmt_ist_range(v["start"], v["end"]))}</span>'
                            f'<span class="badge b-cancelled">Cancelled</span></div>'
                            f'<div class="slot-cust">{_esc(v["customer_name"])}</div>'
                            f'<div class="slot-meta">Slot released for waiting list</div>'
                            f'</div>',
                        )
                    )
                else:
                    timeline_cards.append(
                        (
                            v["start"],
                            f'<div class="timeline-item pending">'
                            f'<div style="display:flex; justify-content:space-between; align-items:center;">'
                            f'<span class="slot-time">{_esc(_fmt_ist_range(v["start"], v["end"]))}</span>'
                            f'<span class="badge b-pending">Pending Review</span></div>'
                            f'<div class="slot-cust">{_esc(v["customer_name"])}</div>'
                            f'<div class="slot-meta">{_esc(out.get("reason") or "Awaiting human follow-up.")}</div>'
                            f'</div>',
                        )
                    )

            for wb in wl_for_tech:
                cname = cust_by_id.get(wb["customer_id"], "Waitlisted Customer")
                timeline_cards.append(
                    (
                        wb["slot_start"],
                        f'<div class="timeline-item waitlist">'
                        f'<div style="display:flex; justify-content:space-between; align-items:center;">'
                        f'<span class="slot-time">{_esc(_fmt_ist_range(wb["slot_start"], wb["slot_end"]))}</span>'
                        f'<span class="badge b-waitlist">Waitlist Backfill</span></div>'
                        f'<div class="slot-cust">{_esc(cname)}</div>'
                        f'<div class="slot-meta">{_esc(_pretty_appliance(wb["appliance_type"]))} — {_esc(wb.get("issue_summary", ""))}</div>'
                        f'</div>',
                    )
                )

            timeline_cards.sort(key=lambda item: item[0])
            for _, card_html in timeline_cards:
                st.markdown(card_html, unsafe_allow_html=True)

        st.markdown("")


# ==============================================================================
# 4. WAITING LIST
# ==============================================================================
elif selected_page == "Waiting List":
    st.title("Waiting List")
    st.markdown(
        '<p class="section-note">Waitlisted customers are matched by priority, appliance skill, and preferred IST availability — and are never booked without confirmation.</p>',
        unsafe_allow_html=True,
    )

    wc1, wc2, _ = st.columns([1.6, 1.8, 2.2])
    wl_confirm = wc2.checkbox(
        "Simulate customer confirms open slot",
        value=st.session_state["allow_wl_confirm"],
        key="wl_confirm_box",
    )
    st.session_state["allow_wl_confirm"] = wl_confirm
    if wc1.button("Check Open Slots & Match", type="primary", use_container_width=True):
        _run_batch_with_progress(wl_confirm, techs, visits, waitlist)

    batch = st.session_state.get("batch_summary")
    booked_by_wl = {
        w["waitlist_entry_id"]: w for w in (batch["waitlist_booked"] if batch else [])
    }

    for entry in waitlist:
        prio_text, prio_cls = _priority_label(entry["priority"])
        matched_tech = _match_tech_for_appliance(entry["appliance"], techs)
        booked = booked_by_wl.get(entry["id"])

        if booked:
            conf_badge = '<span class="badge b-confirmed">Confirmation received & booked</span>'
            why = (
                f"Selected for priority ({prio_text}), matching {_pretty_appliance(entry['appliance'])} skill "
                f"({tech_by_id.get(booked['technician_id'], {}).get('name', 'technician')}), "
                f"and overlapping {_fmt_ist_range(booked['slot_start'], booked['slot_end'])}."
            )
        else:
            conf_badge = '<span class="badge b-pending">Confirmation pending</span>'
            if matched_tech:
                why = (
                    f"Matched with {matched_tech['name']} based on {_pretty_appliance(entry['appliance'])} skill. "
                    f"Waiting for an open slot and customer confirmation before booking."
                )
            else:
                why = "No technician currently lists this appliance specialty."

        st.markdown(
            f"""
            <div class="ui-card">
              <div style="display:flex; justify-content:space-between; align-items:center; flex-wrap:wrap; gap:0.5rem;">
                <div>
                  <strong style="font-size:1.05rem; color:#0f172a;">{_esc(entry['customer_name'])}</strong>
                  &nbsp;&nbsp;<span class="badge {prio_cls}">{prio_text} Priority</span>
                </div>
                <div>{conf_badge}</div>
              </div>
              <div class="slot-meta" style="margin-top:0.5rem;">
                <strong>Appliance:</strong> {_esc(_pretty_appliance(entry['appliance']))} ({_esc(entry['issue'])})
                &nbsp;&nbsp;|&nbsp;&nbsp;
                <strong>Availability:</strong> {_esc(_fmt_ist_range(entry['window_start'], entry['window_end']))}
                &nbsp;&nbsp;|&nbsp;&nbsp;
                <strong>Matching technician:</strong> {_esc(matched_tech['name'] if matched_tech else 'None')}
              </div>
              <div style="margin-top:0.45rem; font-size:0.88rem; color:#334155;">
                <strong>Selection reason:</strong> {_esc(why)}
              </div>
            </div>
            """,
            unsafe_allow_html=True,
        )


# ==============================================================================
# 5. HUMAN ASSISTANCE
# ==============================================================================
elif selected_page == "Human Assistance":
    st.title("Human Assistance")
    st.markdown(
        '<p class="section-note">Cases that involve safety concerns, unclear replies, pricing questions, full slots, or opt-outs are routed here for personal follow-up.</p>',
        unsafe_allow_html=True,
    )

    if "batch_summary" not in st.session_state:
        if st.button("Load Cases from AI Simulation", type="primary"):
            _run_batch_with_progress(st.session_state["allow_wl_confirm"], techs, visits, waitlist)
            st.rerun()
        st.info("Run the AI simulation to inspect cases requiring human attention.")
    else:
        batch = st.session_state["batch_summary"]
        flagged = [
            (vid, info)
            for vid, info in batch["call_outcomes"].items()
            if info.get("needs_human_handoff") or info.get("decision_route") == "escalated"
        ]
        if not flagged:
            st.success("All simulated appointments are resolved — no cases currently need human review.")
        else:
            st.caption(f"Showing **{len(flagged)}** case(s) needing team review.")
            for vid, info in flagged:
                v = visit_by_id.get(vid, {})
                cname = v.get("customer_name") or cust_by_id.get(info.get("customer_id"), "Customer")
                appliance = _pretty_appliance(v.get("appliance")) if v else "Appliance"
                time_str = _fmt_ist_range(v.get("start"), v.get("end")) if v else "TBD"
                cat_label, cat_cls = _classify_handoff_category(
                    info.get("reason", ""),
                    bool(info.get("opted_out")),
                    info.get("rag_answer"),
                )
                extra_note = ""
                if info.get("follow_up_questions"):
                    extra_note = f"<div class='slot-meta' style='margin-top:0.3rem;'><strong>Suggested question:</strong> {_esc(info['follow_up_questions'][0])}</div>"

                st.markdown(
                    f"""
                    <div class="ui-card">
                      <div style="display:flex; justify-content:space-between; align-items:center; flex-wrap:wrap; gap:0.5rem;">
                        <div>
                          <strong style="font-size:1.02rem; color:#0f172a;">{_esc(cname)}</strong>
                          &nbsp;•&nbsp;<span class="slot-meta">{_esc(appliance)} • {_esc(time_str)}</span>
                        </div>
                        <span class="badge {cat_cls}">{_esc(cat_label)}</span>
                      </div>
                      <div style="margin-top:0.45rem; font-size:0.9rem; color:#1e293b;">
                        {_esc(info.get('reason') or 'Escalated for manual review.')}
                      </div>
                      {extra_note}
                    </div>
                    """,
                    unsafe_allow_html=True,
                )


# ==============================================================================
# 6. DEVELOPER CONSOLE
# ==============================================================================
elif selected_page == "Developer Console":
    st.title("Developer Console")
    st.markdown(
        '<p class="section-note">Technical tools, the 8 mandatory test scenarios, raw JSON payloads, database records, and reporting queries.</p>',
        unsafe_allow_html=True,
    )

    dev_tabs = st.tabs(
        ["8 Test Scenarios & Model", "Database Records", "SQL & MongoDB Queries", "Technical Logs"]
    )

    with dev_tabs[0]:
        prov = st.selectbox(
            "LLM Provider",
            ["mock", "gemini"],
            index=0 if st.session_state["provider_choice"] == "mock" else 1,
        )
        st.session_state["provider_choice"] = prov
        st.caption("API keys are loaded from environment variables only and are never displayed.")

        st.subheader("Run Mandatory Scenarios")
        cols = st.columns(4)
        for idx, (label, cfg) in enumerate(SCENARIO_PRESETS.items()):
            if cols[idx % 4].button(label, use_container_width=True, key=f"dev_sc_{idx}"):
                v_ref = visits[cfg["visit_idx"]] if cfg["visit_idx"] < len(visits) else visits[0]
                try:
                    st.session_state["dev_last_state"] = run_call_simulation(
                        customer_id=v_ref["customer_id"],
                        visit_id=v_ref["id"],
                        raw_inputs=cfg["raw_inputs"],
                        max_retries=2,
                        scheduled_start=v_ref["start"].isoformat(),
                        scheduled_end=v_ref["end"].isoformat(),
                        appliance_type=v_ref["appliance"],
                        llm_provider=_get_provider(prov),
                    )
                    st.session_state["dev_last_label"] = label
                except Exception as exc:
                    st.error(f"Scenario failed with provider '{prov}': {type(exc).__name__}")

        dev_state = st.session_state.get("dev_last_state")
        if dev_state:
            st.markdown(f"#### Output: {st.session_state.get('dev_last_label', '')}")
            st.write(
                {
                    "call_sid": dev_state.get("call_sid"),
                    "attempts": f"{dev_state.get('attempt_count')}/{dev_state.get('max_retries')}",
                    "calling_status": dev_state.get("calling_status"),
                    "decision_route": dev_state.get("decision_route"),
                    "needs_human_handoff": dev_state.get("needs_human_handoff"),
                    "opted_out": dev_state.get("opted_out"),
                    "status": dev_state.get("status"),
                }
            )
            st.markdown("**Raw Extracted JSON**")
            st.json(dev_state.get("detail_output") or {})
            if dev_state.get("rag_answer"):
                st.markdown("**RAG Result JSON**")
                st.json(dev_state["rag_answer"])
            if dev_state.get("transcript"):
                st.markdown("**Raw Transcript**")
                st.code(dev_state["transcript"].full_text, language="text")

    with dev_tabs[1]:
        if not get_settings().demo_allow_db_view:
            st.info(
                "Live database record browsing is disabled in public/isolated demo mode. "
                "Set `DEMO_ALLOW_DB_VIEW=true` in a private local `.env` to inspect saved records."
            )
        else:
            st.subheader("PostgreSQL Records")
            try:
                from sqlalchemy import select

                from src.db.models import CallResponse, FinalSchedule
                from src.db.postgres import get_session

                with get_session() as session:
                    cr_rows = [
                        {
                            "id": r.id,
                            "call_sid": r.call_sid,
                            "visit_id": r.visit_id,
                            "outcome": r.outcome,
                            "summary": r.summary,
                        }
                        for r in session.scalars(select(CallResponse).order_by(CallResponse.id.desc()).limit(25)).all()
                    ]
                    fs_rows = [
                        {
                            "visit_id": s.visit_id,
                            "technician_id": s.technician_id,
                            "slot_start": s.slot_start.isoformat(),
                            "source": s.source,
                            "status": s.status,
                        }
                        for s in session.scalars(select(FinalSchedule).order_by(FinalSchedule.slot_start)).all()
                    ]
                st.markdown("**`call_responses`**")
                st.dataframe(cr_rows, use_container_width=True, hide_index=True)
                st.markdown("**`final_schedule`**")
                st.dataframe(fs_rows, use_container_width=True, hide_index=True)
            except Exception as exc:
                st.info(f"PostgreSQL records unavailable: {type(exc).__name__}")

            st.subheader("MongoDB Records")
            try:
                from src.db.mongo import (
                    get_decision_logs_collection,
                    get_extracted_json_collection,
                    get_transcripts_collection,
                )

                st.write(
                    {
                        "transcripts_count": get_transcripts_collection().count_documents({}),
                        "extracted_json_count": get_extracted_json_collection().count_documents({}),
                    }
                )
                d_rows = list(get_decision_logs_collection().find({}, {"_id": 0}).sort("created_at", -1).limit(15))
                st.code(json.dumps(d_rows, indent=2, default=str)[:5000] if d_rows else "[]", language="json")
            except Exception as exc:
                st.info(f"MongoDB records unavailable: {type(exc).__name__}")

    with dev_tabs[2]:
        q_path = Path("queries/reporting_queries.sql")
        if q_path.exists():
            st.code(q_path.read_text(encoding="utf-8"), language="sql")
        else:
            st.warning("queries/reporting_queries.sql not found.")

    with dev_tabs[3]:
        batch = st.session_state.get("batch_summary")
        if not batch:
            st.caption("No batch run logs yet. Start a simulation from Home or Technician Schedule.")
        else:
            st.write({"run_id": batch["run_id"], "opted_out_customers": batch["opted_out_customers"]})
            st.dataframe(
                [
                    {
                        "visit_id": d.visit_id,
                        "waitlist_entry_id": d.waitlist_entry_id,
                        "technician_id": d.technician_id,
                        "action": d.action,
                        "reason": d.reason,
                    }
                    for d in batch["decisions"]
                ],
                use_container_width=True,
                hide_index=True,
            )
