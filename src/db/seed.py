"""Idempotent mock seed data: 3 technicians, 10 visits tomorrow, 4 waitlisted customers."""

from datetime import datetime, time, timedelta
from zoneinfo import ZoneInfo

from sqlalchemy import select
from sqlalchemy.orm import Session

from src.config import get_settings
from src.db.models import Customer, Technician, Visit, VisitStatus, WaitingListEntry, WaitlistStatus
from src.db.postgres import get_session, init_db


TECHNICIANS_DATA = [
    {
        "full_name": "Arjun Nair",
        "phone": "+919800000001",
        "skills": "air_conditioner,refrigerator",
        "service_area": "South Delhi",
    },
    {
        "full_name": "Meera Kulkarni",
        "phone": "+919800000002",
        "skills": "washing_machine,dryer,dishwasher",
        "service_area": "Central Delhi",
    },
    {
        "full_name": "Rohan Verma",
        "phone": "+919800000003",
        "skills": "microwave,water_purifier,air_conditioner",
        "service_area": "East Delhi",
    },
]

# 10 visits tomorrow distributed across 3 technicians with non-overlapping 90-minute slots.
# (customer_name, phone, address, city, appliance, issue, tech_index, start_hour, start_min, priority)
TOMORROW_VISITS_DATA = [
    ("Aarav Sharma", "+919810000001", "12 Lajpat Nagar", "New Delhi", "air_conditioner", "AC not cooling properly", 0, 9, 0, 1),
    ("Priya Mehta", "+919810000002", "45 Greater Kailash 1", "New Delhi", "refrigerator", "Freezer frosting excessively", 0, 11, 0, 2),
    ("Kabir Joshi", "+919810000003", "8 Saket Block B", "New Delhi", "air_conditioner", "Water leaking from indoor unit", 0, 13, 30, 1),
    ("Neha Gupta", "+919810000004", "27 Malviya Nagar", "New Delhi", "refrigerator", "Compressor making humming noise", 0, 15, 30, 2),
    ("Vikram Rao", "+919810000005", "19 Karol Bagh", "New Delhi", "washing_machine", "Drum not spinning during rinse", 1, 9, 0, 1),
    ("Ananya Iyer", "+919810000006", "63 Rajendra Nagar", "New Delhi", "dishwasher", "Drain pump error E24", 1, 11, 0, 2),
    ("Siddharth Malhotra", "+919810000007", "34 Patel Nagar", "New Delhi", "washing_machine", "Door lock sensor stuck", 1, 14, 0, 3),
    ("Kavya Reddy", "+919810000008", "77 Mayur Vihar Phase 1", "New Delhi", "microwave", "Not heating food", 2, 9, 30, 2),
    ("Devendra Singh", "+919810000009", "52 Preet Vihar", "New Delhi", "water_purifier", "RO filter replacement and low flow", 2, 11, 30, 2),
    ("Ritu Kapoor", "+919810000010", "90 Laxmi Nagar", "New Delhi", "air_conditioner", "Annual servicing and gas check", 2, 14, 30, 3),
]

# 4 waitlisted customers
WAITLIST_DATA = [
    ("Manish Tiwari", "+919820000001", "14 Hauz Khas", "New Delhi", "air_conditioner", "Urgent cooling failure", 1, 9, 13),
    ("Pooja Bhatia", "+919820000002", "29 Connaught Place", "New Delhi", "washing_machine", "Heavy vibration on spin cycle", 1, 10, 16),
    ("Suresh Pillai", "+919820000003", "81 Shahdara", "New Delhi", "water_purifier", "Auto shutoff not working", 2, 12, 18),
    ("Divya Menon", "+919820000004", "40 Defence Colony", "New Delhi", "refrigerator", "Door seal torn", 3, 9, 18),
]


def _tomorrow_dt(tz: ZoneInfo, hour: int, minute: int) -> datetime:
    tomorrow = (datetime.now(tz) + timedelta(days=1)).date()
    return datetime.combine(tomorrow, time(hour, minute), tzinfo=tz)


def seed_database(session: Session) -> dict[str, int]:
    """Seed mock technicians, customers, visits for tomorrow, and waiting list entries.

    Idempotent: skips records that already exist by unique phone / matching visit slot.
    """
    tz = ZoneInfo(get_settings().default_timezone)
    created = {"technicians": 0, "customers": 0, "visits": 0, "waiting_list": 0}

    technicians: list[Technician] = []
    for tech_data in TECHNICIANS_DATA:
        existing = session.scalar(select(Technician).where(Technician.phone == tech_data["phone"]))
        if existing:
            technicians.append(existing)
            continue
        tech = Technician(**tech_data)
        session.add(tech)
        session.flush()
        technicians.append(tech)
        created["technicians"] += 1

    for (
        full_name,
        phone,
        address,
        city,
        appliance,
        issue,
        tech_idx,
        start_hour,
        start_min,
        priority,
    ) in TOMORROW_VISITS_DATA:
        customer = session.scalar(select(Customer).where(Customer.phone == phone))
        if customer is None:
            customer = Customer(full_name=full_name, phone=phone, address=address, city=city)
            session.add(customer)
            session.flush()
            created["customers"] += 1

        start_dt = _tomorrow_dt(tz, start_hour, start_min)
        end_dt = start_dt + timedelta(minutes=90)
        existing_visit = session.scalar(
            select(Visit).where(
                Visit.customer_id == customer.id,
                Visit.scheduled_start == start_dt,
            )
        )
        if existing_visit is None:
            visit = Visit(
                customer_id=customer.id,
                technician_id=technicians[tech_idx].id,
                appliance_type=appliance,
                issue_summary=issue,
                scheduled_start=start_dt,
                scheduled_end=end_dt,
                status=VisitStatus.SCHEDULED.value,
                priority=priority,
            )
            session.add(visit)
            created["visits"] += 1

    for (
        full_name,
        phone,
        address,
        city,
        appliance,
        issue,
        priority,
        win_start_h,
        win_end_h,
    ) in WAITLIST_DATA:
        customer = session.scalar(select(Customer).where(Customer.phone == phone))
        if customer is None:
            customer = Customer(full_name=full_name, phone=phone, address=address, city=city)
            session.add(customer)
            session.flush()
            created["customers"] += 1

        existing_entry = session.scalar(
            select(WaitingListEntry).where(
                WaitingListEntry.customer_id == customer.id,
                WaitingListEntry.appliance_type == appliance,
                WaitingListEntry.status == WaitlistStatus.WAITING.value,
            )
        )
        if existing_entry is None:
            entry = WaitingListEntry(
                customer_id=customer.id,
                appliance_type=appliance,
                issue_summary=issue,
                preferred_window_start=_tomorrow_dt(tz, win_start_h, 0),
                preferred_window_end=_tomorrow_dt(tz, win_end_h, 0),
                priority=priority,
                status=WaitlistStatus.WAITING.value,
            )
            session.add(entry)
            created["waiting_list"] += 1

    return created


if __name__ == "__main__":
    init_db()
    with get_session() as db_session:
        summary = seed_database(db_session)
    print(f"Seed complete: {summary}")
