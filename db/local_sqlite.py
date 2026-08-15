"""Local SQLite runtime — demo fallback when Docker/Postgres is unavailable.

Why this exists: docker-compose.yml is the graded deployment deliverable, but
Docker is not installed on every demo machine. This module runs the SAME
pipeline against SQLite so the demo never depends on a container.

What is faithful, and what is not — stated plainly because the difference
matters when reading eval numbers:

  FAITHFUL
  * Sparse leg is genuine BM25. SQLite FTS5's `bm25()` is a real BM25
    implementation, arguably closer to textbook BM25 than Postgres's
    ts_rank_cd. The sparse ranking here is not a simulation.
  * RRF fusion, metadata pre-filtering, top_k, and the score threshold are the
    identical code path — filters are applied in the SQL WHERE, as in Postgres.
  * Chunking, embeddings, guardrails, prompts, checklist extraction and audit
    semantics are shared modules, not reimplementations.

  NOT FAITHFUL
  * Dense search is brute-force exact cosine in Python, not HNSW approximate
    search. At 240 chunks this is ~1 ms and returns EXACT nearest neighbours,
    so recall is actually higher than HNSW's. It does not demonstrate ANN
    behaviour or index tuning — that requires the Postgres path.
  * No `vector` type, no HNSW index, no generated tsvector column.

So: use this to demo and to iterate. Use Postgres to make claims about ANN
indexing performance.
"""

from __future__ import annotations

import json
import logging
import math
import pathlib
import sqlite3
import uuid
from dataclasses import dataclass
from datetime import date, datetime
from typing import Any

logger = logging.getLogger(__name__)

DEFAULT_DB_PATH = pathlib.Path("data/local/rto_sahayak.sqlite3")

SCHEMA = """
PRAGMA journal_mode = WAL;
PRAGMA foreign_keys = ON;

CREATE TABLE IF NOT EXISTS services (
    id                 INTEGER PRIMARY KEY AUTOINCREMENT,
    service_id         TEXT NOT NULL,
    service_name       TEXT NOT NULL,
    state              TEXT NOT NULL,
    applicant_type     TEXT NOT NULL,
    vehicle_type       TEXT NOT NULL,
    source_type        TEXT NOT NULL,
    source_url         TEXT,
    source_date        TEXT NOT NULL,
    description        TEXT NOT NULL,
    eligibility        TEXT,
    documents_required TEXT NOT NULL DEFAULT '[]',
    process_steps      TEXT NOT NULL DEFAULT '[]',
    validity           TEXT,
    appointment_notes  TEXT,
    faqs               TEXT NOT NULL DEFAULT '[]',
    grievance_pointers TEXT,
    dataset_version    TEXT NOT NULL,
    ingest_warnings    TEXT NOT NULL DEFAULT '[]',
    created_at         TEXT NOT NULL DEFAULT (datetime('now')),
    UNIQUE (service_id, state, dataset_version)
);

CREATE TABLE IF NOT EXISTS chunks (
    id              INTEGER PRIMARY KEY AUTOINCREMENT,
    -- Nullable to mirror the Postgres schema, where form chunks from Sarvam
    -- Vision have no owning service record.
    service_pk      INTEGER REFERENCES services(id) ON DELETE CASCADE,
    service_id      TEXT NOT NULL,
    state           TEXT NOT NULL,
    applicant_type  TEXT NOT NULL,
    vehicle_type    TEXT NOT NULL,
    source_type     TEXT NOT NULL,
    source_date     TEXT NOT NULL,
    field_group     TEXT NOT NULL,
    ordinal         INTEGER NOT NULL DEFAULT 0,
    chunk_strategy  TEXT NOT NULL,
    chunk_text      TEXT NOT NULL,
    token_count     INTEGER NOT NULL DEFAULT 0,
    embedding       TEXT,               -- JSON float array
    embedding_model TEXT,
    content_hash    TEXT NOT NULL,
    UNIQUE (service_pk, field_group, ordinal)
);

CREATE INDEX IF NOT EXISTS chunks_filter_idx
    ON chunks (state, field_group, vehicle_type, applicant_type);
CREATE INDEX IF NOT EXISTS chunks_service_idx ON chunks (service_id, field_group);

-- FTS5 external-content table over chunk_text. This provides real BM25.
CREATE VIRTUAL TABLE IF NOT EXISTS chunks_fts USING fts5(
    chunk_text,
    content='chunks',
    content_rowid='id',
    tokenize='unicode61 remove_diacritics 2'
);

-- Triggers keep FTS in sync, mirroring the GENERATED tsvector in Postgres.
CREATE TRIGGER IF NOT EXISTS chunks_ai AFTER INSERT ON chunks BEGIN
    INSERT INTO chunks_fts (rowid, chunk_text) VALUES (new.id, new.chunk_text);
END;
CREATE TRIGGER IF NOT EXISTS chunks_ad AFTER DELETE ON chunks BEGIN
    INSERT INTO chunks_fts (chunks_fts, rowid, chunk_text)
    VALUES ('delete', old.id, old.chunk_text);
END;
CREATE TRIGGER IF NOT EXISTS chunks_au AFTER UPDATE ON chunks BEGIN
    INSERT INTO chunks_fts (chunks_fts, rowid, chunk_text)
    VALUES ('delete', old.id, old.chunk_text);
    INSERT INTO chunks_fts (rowid, chunk_text) VALUES (new.id, new.chunk_text);
END;

CREATE TABLE IF NOT EXISTS audit_log (
    id                  INTEGER PRIMARY KEY AUTOINCREMENT,
    request_id          TEXT NOT NULL UNIQUE,
    session_id          TEXT,
    input_mode          TEXT NOT NULL,
    query_redacted      TEXT NOT NULL,
    detected_language   TEXT,
    language_source     TEXT,
    stt_confidence      REAL,
    pii_types_found     TEXT NOT NULL DEFAULT '[]',
    resolved_service_id TEXT,
    metadata_filters    TEXT NOT NULL DEFAULT '{}',
    retrieved_chunk_ids TEXT NOT NULL DEFAULT '[]',
    retrieval_scores    TEXT NOT NULL DEFAULT '{}',
    top_score           REAL,
    prompt_version      TEXT,
    model_used          TEXT,
    model_fallback_used INTEGER NOT NULL DEFAULT 0,
    answer_text         TEXT,
    checklist_returned  TEXT,
    citations           TEXT NOT NULL DEFAULT '[]',
    outcome             TEXT NOT NULL,
    guardrail_flags     TEXT NOT NULL DEFAULT '[]',
    validation_passed   INTEGER NOT NULL DEFAULT 1,
    latency_ms          INTEGER,
    tokens_in           INTEGER DEFAULT 0,
    tokens_out          INTEGER DEFAULT 0,
    voice_output_used   INTEGER NOT NULL DEFAULT 0,
    error_detail        TEXT,
    created_at          TEXT NOT NULL DEFAULT (datetime('now'))
);

CREATE INDEX IF NOT EXISTS audit_created_idx ON audit_log (created_at DESC);
CREATE INDEX IF NOT EXISTS audit_outcome_idx ON audit_log (outcome);

CREATE TABLE IF NOT EXISTS feedback (
    id               INTEGER PRIMARY KEY AUTOINCREMENT,
    request_id       TEXT NOT NULL UNIQUE
        REFERENCES audit_log(request_id) ON DELETE CASCADE,
    rating           INTEGER NOT NULL CHECK (rating IN (-1, 1)),
    reason_code      TEXT,
    comment_redacted TEXT,
    created_at       TEXT NOT NULL DEFAULT (datetime('now'))
);

CREATE TABLE IF NOT EXISTS eval_runs (
    id              INTEGER PRIMARY KEY AUTOINCREMENT,
    run_label       TEXT NOT NULL,
    prompt_version  TEXT NOT NULL,
    model_used      TEXT NOT NULL,
    retrieval_mode  TEXT NOT NULL,
    total_cases     INTEGER NOT NULL DEFAULT 0,
    passed_cases    INTEGER NOT NULL DEFAULT 0,
    mean_latency_ms INTEGER,
    notes           TEXT,
    created_at      TEXT NOT NULL DEFAULT (datetime('now'))
);

CREATE TABLE IF NOT EXISTS eval_results (
    id                  INTEGER PRIMARY KEY AUTOINCREMENT,
    run_id              INTEGER NOT NULL REFERENCES eval_runs(id) ON DELETE CASCADE,
    case_id             TEXT NOT NULL,
    query               TEXT NOT NULL,
    expected_service_id TEXT,
    actual_service_id   TEXT,
    expected_behaviour  TEXT NOT NULL,
    service_correct     INTEGER,
    grounded            INTEGER,
    cited               INTEGER,
    checklist_exact     INTEGER,
    behaved_correctly   INTEGER,
    passed              INTEGER NOT NULL DEFAULT 0,
    latency_ms          INTEGER,
    failure_note        TEXT,
    UNIQUE (run_id, case_id)
);
"""


def connect(db_path: str | pathlib.Path | None = None) -> sqlite3.Connection:
    path = pathlib.Path(db_path or DEFAULT_DB_PATH)
    path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(str(path), check_same_thread=False)
    conn.row_factory = sqlite3.Row
    conn.executescript(SCHEMA)
    conn.commit()
    return conn


# ===========================================================================
# Session shim
# ===========================================================================
class LocalSession:
    """Duck-types the small slice of SQLAlchemy's Session that the app uses.

    Only `execute`, `commit`, `rollback` and `close` are needed, because all
    Postgres-specific SQL lives behind the retrieval/orchestrator seams that
    LocalRetriever replaces. This is a shim, not an ORM.
    """

    def __init__(self, conn: sqlite3.Connection) -> None:
        self.conn = conn
        self.is_local = True

    def execute(self, statement: Any, params: dict | None = None):
        sql = getattr(statement, "text", str(statement))
        return _LocalResult(self.conn, sql, params or {})

    def connection(self):
        return self

    def commit(self) -> None:
        self.conn.commit()

    def rollback(self) -> None:
        self.conn.rollback()

    def close(self) -> None:
        pass  # connection is process-wide and reused


class _LocalResult:
    """Translates the handful of Postgres-flavoured statements the app issues
    into SQLite equivalents. Deliberately narrow: it handles the statements
    that exist, and raises loudly on anything unrecognised rather than
    silently returning empty results."""

    def __init__(self, conn: sqlite3.Connection, sql: str, params: dict) -> None:
        self.conn = conn
        self.raw_sql = sql
        self.params = params
        self._rows: list[Any] | None = None
        self._keys: list[str] = []

    def _run(self) -> list[Any]:
        if self._rows is not None:
            return self._rows

        sql = self.raw_sql.strip()
        low = sql.lower()

        # Postgres casts and functions that SQLite does not know.
        sql = (
            sql.replace("CAST(:request_id AS uuid)", ":request_id")
               .replace("CAST(:rid AS uuid)", ":rid")
               .replace("CAST(:pii_types AS text[])", ":pii_types")
               .replace("CAST(:metadata_filters AS jsonb)", ":metadata_filters")
               .replace("CAST(:chunk_ids AS bigint[])", ":chunk_ids")
               .replace("CAST(:retrieval_scores AS jsonb)", ":retrieval_scores")
               .replace("CAST(:checklist AS jsonb)", ":checklist")
               .replace("CAST(:citations AS jsonb)", ":citations")
               .replace("CAST(:guardrail_flags AS text[])", ":guardrail_flags")
               .replace("now()", "datetime('now')")
        )

        params = dict(self.params)
        # List/dict params become JSON text; booleans become 0/1.
        for key, value in list(params.items()):
            if isinstance(value, (list, tuple)):
                params[key] = json.dumps(list(value), default=str)
            elif isinstance(value, dict):
                params[key] = json.dumps(value, default=str)
            elif isinstance(value, bool):
                params[key] = int(value)
            elif isinstance(value, (date, datetime)):
                params[key] = value.isoformat()

        if low.startswith("select 1") and "audit_log" not in low:
            self._rows, self._keys = [(1,)], ["?column?"]
            return self._rows

        try:
            cur = self.conn.execute(sql, params)
            self._keys = [d[0] for d in cur.description] if cur.description else []
            self._rows = cur.fetchall() if cur.description else []
            self.rowcount = cur.rowcount
        except sqlite3.Error as exc:
            logger.error("local SQL failed: %s\nSQL: %s", exc, sql[:400])
            raise

        return self._rows

    def all(self) -> list[Any]:
        return self._run()

    def first(self):
        rows = self._run()
        return rows[0] if rows else None

    def one(self):
        rows = self._run()
        if not rows:
            raise ValueError("no rows returned")
        return rows[0]

    def scalar(self):
        row = self.first()
        return row[0] if row else None

    def scalar_one(self):
        return self.one()[0]

    def scalars(self):
        self._run()
        return self

    def keys(self) -> list[str]:
        self._run()
        return self._keys


# ===========================================================================
# Local retrieval
# ===========================================================================
@dataclass
class _Filters:
    state: str | None = "Odisha"
    service_id: str | None = None
    service_ids: list[str] | None = None
    applicant_type: str | None = None
    vehicle_type: str | None = None
    field_groups: list[str] | None = None


def _where(f: _Filters) -> tuple[str, list]:
    clauses = ["c.embedding IS NOT NULL"]
    args: list = []
    if f.state:
        clauses.append("c.state = ?")
        args.append(f.state)
    if f.service_id:
        clauses.append("c.service_id = ?")
        args.append(f.service_id)
    elif f.service_ids:
        clauses.append(f"c.service_id IN ({','.join('?' * len(f.service_ids))})")
        args.extend(f.service_ids)
    if f.applicant_type:
        clauses.append(
            "(c.applicant_type = ? OR c.applicant_type IN "
            "('any','individual_or_commercial'))"
        )
        args.append(f.applicant_type)
    if f.vehicle_type:
        clauses.append(
            "(c.vehicle_type = ? OR c.vehicle_type = 'any' OR "
            " c.vehicle_type = 'two_wheeler_or_four_wheeler')"
        )
        args.append(f.vehicle_type)
    if f.field_groups:
        clauses.append(f"c.field_group IN ({','.join('?' * len(f.field_groups))})")
        args.extend(f.field_groups)
    return " AND ".join(clauses), args


def _fts_query(text: str) -> str:
    """Build a safe FTS5 MATCH expression.

    FTS5 treats many characters as operators, so every token is quoted and
    OR-joined. Quoting also means a query like `form 29/30?` cannot raise a
    syntax error, which is the SQLite analogue of using
    websearch_to_tsquery in Postgres.
    """
    import re

    tokens = re.findall(r"[\wऀ-ൿ]+", text.lower())
    tokens = [t for t in tokens if len(t) > 1][:32]
    if not tokens:
        return '""'
    return " OR ".join(f'"{t}"' for t in tokens)


class LocalRetriever:
    """Drop-in replacement for app.retrieval when running on SQLite."""

    def __init__(self, conn: sqlite3.Connection) -> None:
        self.conn = conn

    def _rows_to_chunks(self, rows) -> list:
        from app.models import RetrievedChunk

        out = []
        for r in rows:
            chunk_text = r["chunk_text"]
            body = chunk_text.split("\n", 1)[1] if "\n" in chunk_text else chunk_text
            out.append(RetrievedChunk(
                chunk_id=r["id"], service_id=r["service_id"],
                service_name=r["service_name"], field_group=r["field_group"],
                ordinal=r["ordinal"], chunk_text=chunk_text, body=body,
                source_url=r["source_url"],
                source_date=date.fromisoformat(r["source_date"]),
                source_type=r["source_type"],
            ))
        return out

    def dense(self, qvec: list[float], f: _Filters, limit: int) -> list[tuple]:
        """Exact cosine over the filtered candidate set.

        Brute force is correct here: 240 chunks x 1024 dims is ~250k
        multiply-adds, well under a millisecond, and it returns EXACT nearest
        neighbours rather than HNSW's approximation.
        """
        where, args = _where(f)
        rows = self.conn.execute(
            f"""SELECT c.id, c.service_id, s.service_name, c.field_group, c.ordinal,
                       c.chunk_text, s.source_url, c.source_date, c.source_type,
                       c.embedding
                FROM chunks c JOIN services s ON s.id = c.service_pk
                WHERE {where}""",
            args,
        ).fetchall()
        if not rows:
            return []

        qnorm = math.sqrt(sum(v * v for v in qvec)) or 1.0
        scored = []
        for r in rows:
            vec = json.loads(r["embedding"])
            dot = sum(a * b for a, b in zip(qvec, vec))
            vnorm = math.sqrt(sum(b * b for b in vec)) or 1.0
            scored.append((r, dot / (qnorm * vnorm)))
        scored.sort(key=lambda kv: -kv[1])
        top = scored[:limit]
        chunks = self._rows_to_chunks([r for r, _ in top])
        return list(zip(chunks, [s for _, s in top]))

    def sparse(self, qtext: str, f: _Filters, limit: int) -> list[tuple]:
        """Real BM25 via FTS5. bm25() returns negative values where more
        negative is better, so it is negated to make higher = better."""
        where, args = _where(f)
        match = _fts_query(qtext)
        try:
            rows = self.conn.execute(
                f"""SELECT c.id, c.service_id, s.service_name, c.field_group,
                           c.ordinal, c.chunk_text, s.source_url, c.source_date,
                           c.source_type, -bm25(chunks_fts) AS score
                    FROM chunks_fts
                    JOIN chunks c ON c.id = chunks_fts.rowid
                    JOIN services s ON s.id = c.service_pk
                    WHERE chunks_fts MATCH ? AND {where}
                    ORDER BY score DESC LIMIT ?""",
                [match, *args, limit],
            ).fetchall()
        except sqlite3.Error as exc:
            logger.warning("local sparse leg failed (%s); dense-only", exc)
            return []
        chunks = self._rows_to_chunks(rows)
        return list(zip(chunks, [r["score"] for r in rows]))

    def form_number(self, qtext: str, f: _Filters, limit: int) -> list[tuple]:
        import re

        m = re.search(r"\bform\s*-?\s*(\d{1,2}\s*[a-g]?)\b", qtext, re.IGNORECASE)
        if not m:
            return []
        form_no = re.sub(r"\s+", "", m.group(1)).upper()
        where, args = _where(f)
        rows = self.conn.execute(
            f"""SELECT c.id, c.service_id, s.service_name, c.field_group, c.ordinal,
                       c.chunk_text, s.source_url, c.source_date, c.source_type
                FROM chunks c JOIN services s ON s.id = c.service_pk
                WHERE {where} AND c.chunk_text LIKE ?
                LIMIT ?""",
            [*args, f"%Form {form_no}%", limit],
        ).fetchall()
        chunks = self._rows_to_chunks(rows)
        return list(zip(chunks, [1.0] * len(chunks)))

    def search(
        self, query: str, filters, *, settings, embedder, top_k=None, mode="hybrid_rrf"
    ):
        """Same RRF fusion as the Postgres path — imported, not duplicated."""
        from app.retrieval import RetrievalResult, reciprocal_rank_fusion

        f = _Filters(
            state=filters.state, service_id=filters.service_id,
            service_ids=filters.service_ids, applicant_type=filters.applicant_type,
            vehicle_type=filters.vehicle_type, field_groups=filters.field_groups,
        )
        top_k = top_k or settings.retrieval_top_k
        dense = sparse = forms = []
        degraded, reason = False, None

        if mode in ("dense_only", "hybrid_rrf"):
            try:
                dense = self.dense(embedder.embed_one(query), f, settings.dense_candidates)
            except Exception as exc:  # noqa: BLE001
                logger.error("local dense leg failed: %s", exc)
                degraded, reason = True, f"dense leg unavailable ({type(exc).__name__})"
        if mode in ("sparse_only", "hybrid_rrf"):
            sparse = self.sparse(query, f, settings.sparse_candidates)
            forms = self.form_number(query, f, 10)

        if mode == "dense_only":
            legs = [(dense, 1.0, "dense")]
        elif mode == "sparse_only":
            legs = [(sparse, 1.0, "sparse"), (forms, 0.6, "form")]
        else:
            legs = [(dense, 1.0, "dense"), (sparse, 1.0, "sparse"),
                    (forms, 0.6, "form")]

        chunks = reciprocal_rank_fusion(legs, settings.rrf_k, top_k)
        if not dense and not sparse and not forms:
            degraded = True
            reason = reason or "no chunks matched the metadata filter"

        return RetrievalResult(
            chunks=chunks, mode=mode, dense_hits=len(dense),
            sparse_hits=len(sparse) + len(forms),
            filters_applied=filters.as_audit_dict(),
            top_score=chunks[0].fused_score if chunks else 0.0,
            degraded=degraded, degraded_reason=reason,
        )

    # ------------------------------------------------------------------
    def list_services(self) -> list[dict]:
        rows = self.conn.execute(
            """SELECT service_id, service_name, state, applicant_type, vehicle_type,
                      source_url, source_date, source_type, documents_required,
                      process_steps, ingest_warnings
               FROM services ORDER BY service_id"""
        ).fetchall()
        return [
            {
                "service_id": r["service_id"], "service_name": r["service_name"],
                "state": r["state"], "applicant_type": r["applicant_type"],
                "vehicle_type": r["vehicle_type"], "source_url": r["source_url"],
                "source_date": r["source_date"], "source_type": r["source_type"],
                "doc_count": len(json.loads(r["documents_required"])),
                "step_count": len(json.loads(r["process_steps"])),
                "ingest_warnings": json.loads(r["ingest_warnings"]),
            }
            for r in rows
        ]

    def get_service_record(self, service_id: str) -> dict | None:
        r = self.conn.execute(
            "SELECT * FROM services WHERE service_id = ? LIMIT 1", (service_id,)
        ).fetchone()
        if not r:
            return None
        return {
            "service_id": r["service_id"], "service_name": r["service_name"],
            "state": r["state"], "applicant_type": r["applicant_type"],
            "vehicle_type": r["vehicle_type"], "source_type": r["source_type"],
            "source_url": r["source_url"],
            "source_date": date.fromisoformat(r["source_date"]),
            "description": r["description"], "eligibility": r["eligibility"],
            "documents_required": json.loads(r["documents_required"]),
            "process_steps": json.loads(r["process_steps"]),
            "validity": r["validity"], "appointment_notes": r["appointment_notes"],
            "faqs": json.loads(r["faqs"]),
            "grievance_pointers": r["grievance_pointers"],
            "ingest_warnings": json.loads(r["ingest_warnings"]),
        }

    # ------------------------------------------------------------------
    def write_audit(self, trace) -> None:
        try:
            self.conn.execute(
                """INSERT OR REPLACE INTO audit_log (
                    request_id, session_id, input_mode, query_redacted,
                    detected_language, language_source, stt_confidence,
                    pii_types_found, resolved_service_id, metadata_filters,
                    retrieved_chunk_ids, retrieval_scores, top_score,
                    prompt_version, model_used, model_fallback_used, answer_text,
                    checklist_returned, citations, outcome, guardrail_flags,
                    validation_passed, latency_ms, tokens_in, tokens_out,
                    voice_output_used, error_detail
                ) VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)""",
                (
                    trace.request_id, trace.session_id, trace.input_mode,
                    (trace.query_redacted or "")[:2000], trace.detected_language,
                    trace.language_source, trace.stt_confidence,
                    json.dumps(trace.pii_types), trace.resolved_service_id,
                    json.dumps(trace.metadata_filters, default=str),
                    json.dumps(trace.retrieved_chunk_ids),
                    json.dumps(trace.retrieval_scores, default=str),
                    trace.top_score, trace.prompt_version, trace.model_used,
                    int(trace.model_fallback_used),
                    (trace.answer_text or "")[:8000] or None,
                    json.dumps(trace.checklist_json, default=str)
                    if trace.checklist_json else None,
                    json.dumps(trace.citations, default=str), trace.outcome,
                    json.dumps(trace.guardrail_flags), int(trace.validation_passed),
                    trace.latency_ms, trace.tokens_in, trace.tokens_out,
                    int(trace.voice_output_used),
                    (trace.error_detail or "")[:1000] or None,
                ),
            )
            self.conn.commit()
        except sqlite3.Error as exc:
            logger.error("local audit write failed: %s", exc)

    def save_feedback(
        self, request_id: str, rating: int, reason_code: str | None,
        comment: str | None,
    ) -> bool:
        exists = self.conn.execute(
            "SELECT 1 FROM audit_log WHERE request_id = ?", (request_id,)
        ).fetchone()
        if not exists:
            return False
        self.conn.execute(
            """INSERT INTO feedback (request_id, rating, reason_code, comment_redacted)
               VALUES (?,?,?,?)
               ON CONFLICT (request_id) DO UPDATE SET
                   rating = excluded.rating,
                   reason_code = excluded.reason_code,
                   comment_redacted = excluded.comment_redacted,
                   created_at = datetime('now')""",
            (request_id, rating, reason_code, comment),
        )
        self.conn.commit()
        return True

    def mark_voice_output(self, request_id: str) -> None:
        self.conn.execute(
            "UPDATE audit_log SET voice_output_used = 1 WHERE request_id = ?",
            (request_id,),
        )
        self.conn.commit()

    # ------------------------------------------------------------------
    def insights(self) -> dict:
        def q(sql: str) -> list[dict]:
            cur = self.conn.execute(sql)
            cols = [d[0] for d in cur.description]
            return [dict(zip(cols, r)) for r in cur.fetchall()]

        metrics = q(
            """SELECT count(*) AS total_requests,
                      round(100.0 * sum(CASE WHEN outcome='answered' THEN 1 ELSE 0 END)
                            / max(count(*),1), 1) AS answer_rate_pct,
                      round(100.0 * sum(CASE WHEN citations <> '[]' THEN 1 ELSE 0 END)
                            / max(sum(CASE WHEN outcome='answered' THEN 1 ELSE 0 END),1), 1)
                            AS citation_rate_pct,
                      round(100.0 * sum(CASE WHEN validation_passed=0 THEN 1 ELSE 0 END)
                            / max(count(*),1), 1) AS validation_failure_pct,
                      round(100.0 * sum(CASE WHEN model_fallback_used=1 THEN 1 ELSE 0 END)
                            / max(count(*),1), 1) AS fallback_rate_pct,
                      round(100.0 * sum(CASE WHEN pii_types_found <> '[]' THEN 1 ELSE 0 END)
                            / max(count(*),1), 1) AS pii_redaction_rate_pct,
                      cast(avg(latency_ms) AS int) AS mean_latency_ms
               FROM audit_log"""
        )
        return {
            "quality_metrics": metrics[0] if metrics else {},
            "service_demand": q(
                """SELECT a.resolved_service_id AS service_id, count(*) AS request_count,
                          sum(CASE WHEN a.outcome='answered' THEN 1 ELSE 0 END) AS answered_count,
                          sum(CASE WHEN a.outcome<>'answered' THEN 1 ELSE 0 END) AS unanswered_count,
                          round(avg(a.top_score), 4) AS mean_top_score,
                          cast(avg(a.latency_ms) AS int) AS mean_latency_ms,
                          sum(CASE WHEN f.rating=1 THEN 1 ELSE 0 END) AS thumbs_up,
                          sum(CASE WHEN f.rating=-1 THEN 1 ELSE 0 END) AS thumbs_down
                   FROM audit_log a LEFT JOIN feedback f ON f.request_id = a.request_id
                   WHERE a.resolved_service_id IS NOT NULL
                   GROUP BY a.resolved_service_id ORDER BY request_count DESC"""
            ),
            "unanswered": q(
                """SELECT created_at, query_redacted, detected_language, input_mode,
                          outcome, top_score, guardrail_flags
                   FROM audit_log WHERE outcome <> 'answered'
                   ORDER BY created_at DESC LIMIT 25"""
            ),
            "language_mix": q(
                """SELECT coalesce(detected_language,'unknown') AS language, input_mode,
                          count(*) AS request_count,
                          sum(voice_output_used) AS spoke_answer_count,
                          round(avg(stt_confidence), 3) AS mean_stt_confidence
                   FROM audit_log GROUP BY 1,2 ORDER BY request_count DESC"""
            ),
            "feedback_summary": q(
                """SELECT coalesce(reason_code,'no_reason') AS reason, count(*) AS n,
                          sum(CASE WHEN rating=1 THEN 1 ELSE 0 END) AS up,
                          sum(CASE WHEN rating=-1 THEN 1 ELSE 0 END) AS down
                   FROM feedback GROUP BY 1 ORDER BY n DESC"""
            ),
            "note": "Local SQLite runtime. Dense search is exact (brute force), not HNSW.",
        }

    def recent_audit(self, limit: int = 20) -> list[dict]:
        cur = self.conn.execute(
            """SELECT a.created_at, a.request_id, a.input_mode, a.query_redacted,
                      a.detected_language, a.resolved_service_id, a.outcome,
                      a.top_score, a.prompt_version, a.model_used,
                      a.model_fallback_used, a.validation_passed, a.guardrail_flags,
                      a.pii_types_found, a.latency_ms, a.voice_output_used, f.rating
               FROM audit_log a LEFT JOIN feedback f ON f.request_id = a.request_id
               ORDER BY a.created_at DESC LIMIT ?""",
            (limit,),
        )
        cols = [d[0] for d in cur.description]
        return [dict(zip(cols, r)) for r in cur.fetchall()]

    def stats(self) -> dict:
        chunks, embedded = self.conn.execute(
            "SELECT count(*), count(embedding) FROM chunks"
        ).fetchone()
        services = self.conn.execute("SELECT count(*) FROM services").fetchone()[0]
        return {"services": services, "chunks": chunks, "embedded_chunks": embedded}


# ===========================================================================
# Ingest into SQLite
# ===========================================================================
def ingest_local(
    db_path: str | pathlib.Path | None = None, *, reembed: bool = False
) -> dict:
    """Validate -> chunk -> embed -> upsert, against SQLite."""
    from app.chunking import chunk_service, strategy_summary
    from app.config import get_settings
    from app.embeddings import get_embedder
    from app.ingest import detect_warnings, load_dataset, write_prepared

    settings = get_settings()
    root = pathlib.Path(__file__).resolve().parent.parent
    ds = load_dataset(root / settings.dataset_path)
    warnings = detect_warnings(ds.services)
    embedder = get_embedder(settings)

    conn = connect(db_path)
    warn_by_service: dict[str, list[dict]] = {}
    for w in warnings:
        warn_by_service.setdefault(w.service_id, []).append(w.as_dict())

    chunks_by_service: dict[str, list] = {}
    embedded = skipped = 0

    for rec in ds.services:
        c = rec.content
        conn.execute(
            """INSERT INTO services (
                service_id, service_name, state, applicant_type, vehicle_type,
                source_type, source_url, source_date, description, eligibility,
                documents_required, process_steps, validity, appointment_notes,
                faqs, grievance_pointers, dataset_version, ingest_warnings
               ) VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)
               ON CONFLICT (service_id, state, dataset_version) DO UPDATE SET
                 service_name=excluded.service_name,
                 documents_required=excluded.documents_required,
                 process_steps=excluded.process_steps,
                 faqs=excluded.faqs,
                 ingest_warnings=excluded.ingest_warnings""",
            (
                rec.service_id, rec.service_name, rec.state, rec.applicant_type,
                rec.vehicle_type, rec.source_type, rec.source_url,
                rec.source_date.isoformat(), c.description, c.eligibility,
                json.dumps(c.documents_required, ensure_ascii=False),
                json.dumps(c.process_steps, ensure_ascii=False), c.validity,
                c.appointment_notes,
                json.dumps([f.model_dump() for f in c.faqs], ensure_ascii=False),
                c.grievance_pointers, ds.dataset_meta.version,
                json.dumps(warn_by_service.get(rec.service_id, []), ensure_ascii=False),
            ),
        )
        service_pk = conn.execute(
            "SELECT id FROM services WHERE service_id=? AND state=? AND dataset_version=?",
            (rec.service_id, rec.state, ds.dataset_meta.version),
        ).fetchone()[0]

        made = chunk_service(rec.model_dump(mode="python"), embedder, settings)
        chunks_by_service[rec.service_id] = made

        prior = {}
        if not reembed:
            # Key on (hash, model, dim), not hash alone. A content hash is
            # unchanged when only the EMBEDDING model or its DIMENSION changes,
            # so hashing alone silently kept 1024-dim vectors in place after the
            # switch to sarvam-1's 2048 dims — leaving the index unusable while
            # reporting "0 embedded, all skipped".
            prior = {
                (r["field_group"], r["ordinal"]): (
                    r["content_hash"], r["embedding_model"], r["dim"]
                )
                for r in conn.execute(
                    "SELECT field_group, ordinal, content_hash, embedding_model, "
                    "       json_array_length(embedding) AS dim "
                    "FROM chunks WHERE service_pk = ?", (service_pk,)
                ).fetchall()
            }

        want = (embedder.name, embedder.dim)
        to_embed = [
            ch for ch in made
            if prior.get((ch.field_group, ch.ordinal))
            != (ch.content_hash, want[0], want[1])
        ]
        skipped += len(made) - len(to_embed)

        if to_embed:
            vectors = embedder.embed_batch([ch.chunk_text for ch in to_embed])
            embedded += len(to_embed)
            for ch, vec in zip(to_embed, vectors):
                conn.execute(
                    """INSERT INTO chunks (
                        service_pk, service_id, state, applicant_type, vehicle_type,
                        source_type, source_date, field_group, ordinal,
                        chunk_strategy, chunk_text, token_count, embedding,
                        embedding_model, content_hash
                       ) VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)
                       ON CONFLICT (service_pk, field_group, ordinal) DO UPDATE SET
                         chunk_text=excluded.chunk_text,
                         chunk_strategy=excluded.chunk_strategy,
                         token_count=excluded.token_count,
                         embedding=excluded.embedding,
                         embedding_model=excluded.embedding_model,
                         content_hash=excluded.content_hash""",
                    (
                        service_pk, ch.service_id, rec.state, rec.applicant_type,
                        rec.vehicle_type, rec.source_type, rec.source_date.isoformat(),
                        ch.field_group, ch.ordinal, ch.chunk_strategy, ch.chunk_text,
                        ch.token_count, json.dumps([round(v, 7) for v in vec]),
                        embedder.name, ch.content_hash,
                    ),
                )

    conn.commit()
    # Rebuild FTS wholesale: ON CONFLICT updates fire the update trigger, but a
    # full rebuild is cheap here and guarantees the index matches the table.
    conn.execute("INSERT INTO chunks_fts(chunks_fts) VALUES('rebuild')")
    conn.commit()

    write_prepared(ds, chunks_by_service, warnings, root / "data" / "prepared")
    all_chunks = [c for cs in chunks_by_service.values() for c in cs]

    return {
        "backend": "sqlite",
        "db_path": str(pathlib.Path(db_path or DEFAULT_DB_PATH)),
        "services": len(ds.services),
        "chunks": len(all_chunks),
        "embedded": embedded,
        "skipped": skipped,
        "warnings": len(warnings),
        "embedder": embedder.name,
        "strategy_summary": strategy_summary(all_chunks),
    }
