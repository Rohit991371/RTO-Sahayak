"""Database connection setup.

Single source of truth for how the app reaches Postgres. Everything else
imports `engine` / `session_scope` from here — no module builds its own
connection string.

Connection string comes from the DATABASE_URL env var only. There is no
hardcoded fallback with credentials in it: a missing DATABASE_URL is a
startup error, not a silent connect-to-localhost-as-postgres.
"""

from __future__ import annotations

import logging
import os
from contextlib import contextmanager
from typing import Iterator

from sqlalchemy import create_engine, event, text
from sqlalchemy.engine import Engine
from sqlalchemy.orm import Session, sessionmaker

logger = logging.getLogger(__name__)

# Registers the vector type adapter with psycopg2 so vector columns
# round-trip as Python lists instead of strings.
try:
    from pgvector.psycopg2 import register_vector

    _HAS_PGVECTOR_ADAPTER = True
except ImportError:  # pragma: no cover - local sqlite fallback path
    _HAS_PGVECTOR_ADAPTER = False


def get_database_url() -> str:
    """Read DATABASE_URL, failing loudly if absent.

    Expected form (docker-compose sets this for you):
        postgresql+psycopg2://rto:rto_pw@db:5432/rto_sahayak
    """
    url = os.getenv("DATABASE_URL", "").strip()
    if not url:
        raise RuntimeError(
            "DATABASE_URL is not set. Copy .env.example to .env, or run via "
            "docker compose which sets it for you. Expected form: "
            "postgresql+psycopg2://user:pass@host:5432/dbname"
        )
    # Accept the bare postgres:// form that hosted providers hand out.
    if url.startswith("postgres://"):
        url = url.replace("postgres://", "postgresql+psycopg2://", 1)
    elif url.startswith("postgresql://"):
        url = url.replace("postgresql://", "postgresql+psycopg2://", 1)
    return url


def build_engine(url: str | None = None, *, echo: bool = False) -> Engine:
    """Create the pooled engine.

    pool_pre_ping guards against the stale-connection failure you hit when
    the Postgres container restarts under the app — without it the first
    request after a DB bounce always dies.
    """
    url = url or get_database_url()
    eng = create_engine(
        url,
        echo=echo,
        pool_size=int(os.getenv("DB_POOL_SIZE", "5")),
        max_overflow=int(os.getenv("DB_MAX_OVERFLOW", "10")),
        pool_timeout=30,
        pool_recycle=1800,
        pool_pre_ping=True,
        future=True,
        connect_args={
            "connect_timeout": int(os.getenv("DB_CONNECT_TIMEOUT", "10")),
            "application_name": "rto_sahayak",
        },
    )

    if _HAS_PGVECTOR_ADAPTER:

        @event.listens_for(eng, "connect")
        def _register_vector(dbapi_conn, _record):  # pragma: no cover
            register_vector(dbapi_conn)

    return eng


_engine: Engine | None = None
_SessionFactory: sessionmaker | None = None


def engine() -> Engine:
    """Lazily-built process-wide engine."""
    global _engine
    if _engine is None:
        _engine = build_engine()
    return _engine


def session_factory() -> sessionmaker:
    global _SessionFactory
    if _SessionFactory is None:
        _SessionFactory = sessionmaker(
            bind=engine(), autoflush=False, autocommit=False, future=True
        )
    return _SessionFactory


@contextmanager
def session_scope() -> Iterator[Session]:
    """Transactional scope. Commits on success, rolls back on any exception."""
    session = session_factory()()
    try:
        yield session
        session.commit()
    except Exception:
        session.rollback()
        raise
    finally:
        session.close()


def healthcheck() -> dict:
    """Used by GET /health and by init_db's wait loop."""
    try:
        with engine().connect() as conn:
            conn.execute(text("SELECT 1"))
            has_vector = conn.execute(
                text("SELECT count(*) FROM pg_extension WHERE extname = 'vector'")
            ).scalar_one()
            chunk_count = conn.execute(
                text(
                    "SELECT count(*) FROM chunks WHERE embedding IS NOT NULL"
                )
            ).scalar_one()
        return {
            "database": "up",
            "pgvector": bool(has_vector),
            "embedded_chunks": int(chunk_count),
        }
    except Exception as exc:  # noqa: BLE001 - health must never raise
        return {"database": "down", "error": str(exc)[:200]}
