"""Backend selection: Postgres+pgvector, or local SQLite.

The whole point of this module is that nothing above it changes when the
backend changes. `get_backend()` returns an object with a uniform surface, and
the API/UI/eval harness call that surface. Both paths run the same guardrails,
prompts, chunking, embeddings, checklist extraction and RRF fusion — only the
storage and the dense-search implementation differ.

Selection rule:
  * DATABASE_URL set        -> Postgres (production/Docker path)
  * DATABASE_URL unset      -> SQLite   (local demo path)
  * BACKEND=sqlite          -> force SQLite even if DATABASE_URL is set

Making the fallback automatic rather than a flag matters: the demo must not
fail because someone forgot to pass --local.
"""

from __future__ import annotations

import logging
import os
from typing import Protocol

from app.config import Settings, get_settings

logger = logging.getLogger(__name__)


class Backend(Protocol):
    name: str

    def session(self): ...
    def list_services(self, session) -> list[dict]: ...
    def get_service_record(self, session, service_id: str) -> dict | None: ...
    def insights(self, session) -> dict: ...
    def recent_audit(self, session, limit: int) -> list[dict]: ...
    def save_feedback(self, session, request_id, rating, reason_code, comment) -> bool: ...
    def stats(self, session) -> dict: ...


# ---------------------------------------------------------------------------
class PostgresBackend:
    name = "postgres+pgvector"

    def __init__(self, settings: Settings) -> None:
        self.settings = settings
        from db.session import session_factory

        self._factory = session_factory

    def session(self):
        return self._factory()()

    def list_services(self, session) -> list[dict]:
        from app.retrieval import list_services

        return list_services(session)

    def get_service_record(self, session, service_id: str) -> dict | None:
        from app.retrieval import get_service_record

        return get_service_record(session, service_id)

    def search(self, session, query, filters, *, settings, embedder, top_k=None,
               mode="hybrid_rrf"):
        from app.retrieval import hybrid_search

        return hybrid_search(
            session, query, filters, settings=settings, embedder=embedder,
            top_k=top_k, mode=mode,
        )

    def write_audit(self, session, trace) -> None:
        from app.orchestrator import write_audit

        write_audit(session, trace)

    def save_feedback(self, session, request_id, rating, reason_code, comment) -> bool:
        from sqlalchemy import text

        exists = session.execute(
            text("SELECT 1 FROM audit_log WHERE request_id = CAST(:r AS uuid)"),
            {"r": request_id},
        ).scalar()
        if not exists:
            return False
        session.execute(
            text(
                """INSERT INTO feedback (request_id, rating, reason_code, comment_redacted)
                   VALUES (CAST(:r AS uuid), :rating, :reason, :comment)
                   ON CONFLICT (request_id) DO UPDATE SET
                     rating = EXCLUDED.rating, reason_code = EXCLUDED.reason_code,
                     comment_redacted = EXCLUDED.comment_redacted, created_at = now()"""
            ),
            {"r": request_id, "rating": rating, "reason": reason_code, "comment": comment},
        )
        session.commit()
        return True

    def mark_voice_output(self, session, request_id: str) -> None:
        from sqlalchemy import text

        session.execute(
            text("UPDATE audit_log SET voice_output_used = true "
                 "WHERE request_id = CAST(:r AS uuid)"),
            {"r": request_id},
        )
        session.commit()

    def insights(self, session) -> dict:
        from sqlalchemy import text

        def rows(sql: str) -> list[dict]:
            result = session.execute(text(sql))
            cols = list(result.keys())
            return [dict(zip(cols, r)) for r in result.all()]

        metrics = rows("SELECT * FROM v_quality_metrics")
        return {
            "quality_metrics": metrics[0] if metrics else {},
            "service_demand": rows(
                "SELECT * FROM v_service_demand WHERE service_id IS NOT NULL "
                "ORDER BY request_count DESC LIMIT 20"),
            "unanswered": rows("SELECT * FROM v_unanswered_queries LIMIT 25"),
            "language_mix": rows(
                "SELECT * FROM v_language_mix ORDER BY request_count DESC"),
            "feedback_summary": rows(
                """SELECT coalesce(reason_code,'no_reason') AS reason, count(*) AS n,
                          count(*) FILTER (WHERE rating=1) AS up,
                          count(*) FILTER (WHERE rating=-1) AS down
                   FROM feedback GROUP BY 1 ORDER BY n DESC"""),
            "note": "Postgres + pgvector with HNSW approximate nearest-neighbour search.",
        }

    def recent_audit(self, session, limit: int = 20) -> list[dict]:
        from sqlalchemy import text

        result = session.execute(
            text(
                """SELECT a.created_at, a.request_id, a.input_mode, a.query_redacted,
                          a.detected_language, a.resolved_service_id, a.outcome,
                          a.top_score, a.prompt_version, a.model_used,
                          a.model_fallback_used, a.validation_passed,
                          a.guardrail_flags, a.pii_types_found, a.latency_ms,
                          a.voice_output_used, f.rating
                   FROM audit_log a
                   LEFT JOIN feedback f ON f.request_id = a.request_id
                   ORDER BY a.created_at DESC LIMIT :lim"""
            ),
            {"lim": limit},
        )
        cols = list(result.keys())
        return [dict(zip(cols, r)) for r in result.all()]

    def stats(self, session) -> dict:
        from sqlalchemy import text

        chunks, embedded = session.execute(
            text("SELECT count(*), count(embedding) FROM chunks")
        ).one()
        services = session.execute(text("SELECT count(*) FROM services")).scalar_one()
        return {"services": services, "chunks": chunks, "embedded_chunks": embedded}


# ---------------------------------------------------------------------------
class SQLiteBackend:
    name = "sqlite (local fallback)"

    def __init__(self, settings: Settings) -> None:
        from db.local_sqlite import LocalRetriever, LocalSession, connect

        self.settings = settings
        db_path = os.getenv("SQLITE_PATH") or None
        self._conn = connect(db_path)
        self._retriever = LocalRetriever(self._conn)
        self._session = LocalSession(self._conn)

    @property
    def retriever(self):
        return self._retriever

    def session(self):
        # One shared connection: SQLite in WAL mode handles the concurrency a
        # single-user demo produces, and per-request connections would each
        # need the schema check.
        return self._session

    def list_services(self, _session=None) -> list[dict]:
        return self._retriever.list_services()

    def get_service_record(self, _session, service_id: str) -> dict | None:
        return self._retriever.get_service_record(service_id)

    def search(self, _session, query, filters, *, settings, embedder, top_k=None,
               mode="hybrid_rrf"):
        return self._retriever.search(
            query, filters, settings=settings, embedder=embedder, top_k=top_k, mode=mode
        )

    def write_audit(self, _session, trace) -> None:
        self._retriever.write_audit(trace)

    def save_feedback(self, _session, request_id, rating, reason_code, comment) -> bool:
        return self._retriever.save_feedback(request_id, rating, reason_code, comment)

    def mark_voice_output(self, _session, request_id: str) -> None:
        self._retriever.mark_voice_output(request_id)

    def insights(self, _session=None) -> dict:
        return self._retriever.insights()

    def recent_audit(self, _session=None, limit: int = 20) -> list[dict]:
        return self._retriever.recent_audit(limit)

    def stats(self, _session=None) -> dict:
        return self._retriever.stats()


# ---------------------------------------------------------------------------
_backend: Backend | None = None


def get_backend(settings: Settings | None = None, *, force: str | None = None) -> Backend:
    global _backend
    if _backend is not None and force is None:
        return _backend

    settings = settings or get_settings()
    choice = (force or os.getenv("BACKEND") or "").lower()

    if choice == "sqlite" or (not choice and not settings.database_url):
        if not choice:
            logger.info(
                "DATABASE_URL not set — using local SQLite backend. "
                "Dense search is exact brute force, not HNSW. "
                "Run via docker compose for the Postgres+pgvector path."
            )
        backend: Backend = SQLiteBackend(settings)
    else:
        backend = PostgresBackend(settings)

    if force is None:
        _backend = backend
    return backend


def reset_backend() -> None:
    """Test hook."""
    global _backend
    _backend = None
