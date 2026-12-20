"""Database engine, session management, and URL normalization for PostgreSQL / Neon."""
from contextlib import contextmanager
from typing import Iterator
from urllib.parse import urlsplit, urlunsplit

from sqlalchemy import Engine, create_engine, text
from sqlalchemy.orm import DeclarativeBase, Session, sessionmaker


class Base(DeclarativeBase):
    """Declarative base for FraudShield AI ORM models."""


def normalize_database_url(url: str) -> str:
    """Normalize PostgreSQL / Neon URLs for SQLAlchemy + psycopg2."""
    cleaned = url.strip()
    if cleaned.startswith("postgres://"):
        return "postgresql+psycopg2://" + cleaned[len("postgres://"):]
    if cleaned.startswith("postgresql://"):
        return "postgresql+psycopg2://" + cleaned[len("postgresql://"):]
    return cleaned


def redact_database_url(url: str) -> str:
    """Mask password in a database URL before exposing in health/logs."""
    parts = urlsplit(url)
    if "@" not in parts.netloc:
        return url
    auth, host = parts.netloc.rsplit("@", 1)
    if ":" in auth:
        user, _ = auth.split(":", 1)
        safe_netloc = f"{user}:***@{host}"
    else:
        safe_netloc = f"***@{host}"
    return urlunsplit((parts.scheme, safe_netloc, parts.path, parts.query, parts.fragment))


def is_postgres_url(url: str) -> bool:
    return normalize_database_url(url).startswith("postgresql")


def create_db_engine(database_url: str) -> Engine:
    """Create a SQLAlchemy engine tuned for local PostgreSQL, Neon, or test SQLite."""
    normalized = normalize_database_url(database_url)
    if normalized.startswith("sqlite"):
        return create_engine(
            normalized,
            connect_args={"check_same_thread": False},
            future=True,
        )
    return create_engine(
        normalized,
        pool_pre_ping=True,
        pool_recycle=300,
        future=True,
    )


def create_session_factory(engine: Engine) -> sessionmaker[Session]:
    return sessionmaker(bind=engine, autoflush=False, expire_on_commit=False, future=True)


def init_db(engine: Engine) -> None:
    """Ensure all database tables exist (safe idempotent startup check)."""
    from . import db_models  # noqa: F401  registers ORM models on Base.metadata

    Base.metadata.create_all(bind=engine)


def check_db_health(engine: Engine) -> bool:
    """Return True if a lightweight SELECT 1 succeeds."""
    try:
        with engine.connect() as conn:
            conn.execute(text("SELECT 1"))
        return True
    except Exception:
        return False


@contextmanager
def session_scope(factory: sessionmaker[Session]) -> Iterator[Session]:
    session = factory()
    try:
        yield session
        session.commit()
    except Exception:
        session.rollback()
        raise
    finally:
        session.close()
