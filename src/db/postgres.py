"""Neon PostgreSQL engine, session factory, and schema initialization."""

from contextlib import contextmanager
from typing import Iterator

from sqlalchemy import Engine, create_engine, text
from sqlalchemy.orm import Session, sessionmaker

from src.config import get_settings
from src.db.models import Base

_engine: Engine | None = None
_SessionLocal: sessionmaker[Session] | None = None


def get_engine() -> Engine:
    """Create or return the singleton SQLAlchemy engine."""
    global _engine
    if _engine is None:
        settings = get_settings()
        _engine = create_engine(
            settings.normalized_database_url(),
            pool_pre_ping=True,
            pool_recycle=300,
            future=True,
        )
    return _engine


def get_session_factory() -> sessionmaker[Session]:
    """Return the singleton SQLAlchemy sessionmaker."""
    global _SessionLocal
    if _SessionLocal is None:
        _SessionLocal = sessionmaker(bind=get_engine(), autoflush=False, expire_on_commit=False)
    return _SessionLocal


@contextmanager
def get_session() -> Iterator[Session]:
    """Context manager yielding a database session with commit/rollback handling."""
    session = get_session_factory()()
    try:
        yield session
        session.commit()
    except Exception:
        session.rollback()
        raise
    finally:
        session.close()


def init_db(engine: Engine | None = None) -> None:
    """Enable btree_gist and create all PostgreSQL tables and constraints."""
    eng = engine or get_engine()
    with eng.begin() as conn:
        conn.execute(text("CREATE EXTENSION IF NOT EXISTS btree_gist;"))
    Base.metadata.create_all(bind=eng)


def ping_postgres(engine: Engine | None = None) -> bool:
    """Verify PostgreSQL connectivity with a simple SELECT 1."""
    eng = engine or get_engine()
    with eng.connect() as conn:
        result = conn.execute(text("SELECT 1")).scalar_one()
    return result == 1
