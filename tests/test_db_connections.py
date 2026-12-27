"""Database connection tests for Neon PostgreSQL and MongoDB Atlas.

Tests are skipped when required credentials are not configured in the environment.
"""

import os
from datetime import datetime, timedelta, timezone

import pytest
from dotenv import load_dotenv
from sqlalchemy.exc import IntegrityError

from src.config import get_settings
from src.db.models import Customer, Technician, Visit, VisitStatus
from src.db.mongo import (
    DECISION_LOGS_COLLECTION,
    EXTRACTED_JSON_COLLECTION,
    TRANSCRIPTS_COLLECTION,
    get_mongo_db,
    init_mongo_indexes,
    ping_mongo,
)
from src.db.postgres import get_engine, get_session, init_db, ping_postgres

load_dotenv()


def _has_real_env(var_name: str, placeholder_token: str) -> bool:
    value = os.getenv(var_name, "").strip()
    return bool(value) and placeholder_token not in value


HAS_POSTGRES = _has_real_env("DATABASE_URL", "USER:PASSWORD")
HAS_MONGO = _has_real_env("MONGODB_URI", "USER:PASSWORD")


def test_settings_load():
    settings = get_settings()
    assert settings.mongodb_db_name


@pytest.mark.skipif(not HAS_POSTGRES, reason="DATABASE_URL not configured with real credentials")
def test_postgres_connection():
    assert ping_postgres() is True


@pytest.mark.skipif(not HAS_POSTGRES, reason="DATABASE_URL not configured with real credentials")
def test_postgres_schema_and_overlap_constraint():
    init_db(get_engine())
    now = datetime.now(timezone.utc).replace(minute=0, second=0, microsecond=0) + timedelta(days=30)
    marker = f"+99000{int(now.timestamp()) % 1000000:06d}"

    with get_session() as session:
        tech = Technician(
            full_name="Test Overlap Tech",
            phone=marker,
            skills="air_conditioner",
            service_area="Test Area",
        )
        cust = Customer(
            full_name="Test Overlap Customer",
            phone=f"{marker}1",
            address="1 Test St",
            city="Test City",
        )
        session.add_all([tech, cust])
        session.flush()

        v1 = Visit(
            customer_id=cust.id,
            technician_id=tech.id,
            appliance_type="air_conditioner",
            issue_summary="Test visit 1",
            scheduled_start=now,
            scheduled_end=now + timedelta(hours=1),
            status=VisitStatus.SCHEDULED.value,
        )
        session.add(v1)
        session.flush()

        # Overlapping visit for the same technician must raise IntegrityError (ExclusionConstraint)
        v2 = Visit(
            customer_id=cust.id,
            technician_id=tech.id,
            appliance_type="air_conditioner",
            issue_summary="Overlapping visit",
            scheduled_start=now + timedelta(minutes=30),
            scheduled_end=now + timedelta(minutes=90),
            status=VisitStatus.SCHEDULED.value,
        )
        session.add(v2)
        with pytest.raises(IntegrityError):
            session.flush()

        session.rollback()


@pytest.mark.skipif(not HAS_MONGO, reason="MONGODB_URI not configured with real credentials")
def test_mongo_connection_and_collections():
    assert ping_mongo() is True
    db = get_mongo_db()
    init_mongo_indexes(db)
    for col_name in (TRANSCRIPTS_COLLECTION, EXTRACTED_JSON_COLLECTION, DECISION_LOGS_COLLECTION):
        assert db[col_name].index_information()
