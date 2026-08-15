"""Hybrid retrieval: dense (pgvector HNSW) + sparse (Postgres FTS) fused by RRF.

Both legs run against the SAME metadata pre-filter, applied in the SQL WHERE
clause rather than as post-hoc re-ranking. That distinction matters: filtering
after the fact means asking for k results and getting fewer than k eligible
ones. Filtering inside the query means k eligible results.

Fusion is Reciprocal Rank Fusion:

    score(d) = Σ_legs  weight_leg / (k + rank_leg(d))

RRF rather than score normalisation because cosine distance and ts_rank_cd
live on incomparable scales, and any min-max normalisation is unstable when
one leg returns a single row or none at all. RRF only needs ordinal ranks, so
it degrades gracefully to single-leg behaviour.
"""

from __future__ import annotations

import logging
import re
from dataclasses import dataclass, field

from sqlalchemy import text
from sqlalchemy.orm import Session

from app.config import Settings, get_settings
from app.embeddings import Embedder, get_embedder
from app.models import RetrievedChunk, RetrievalMode

logger = logging.getLogger(__name__)

# Form numbers are the highest-signal exact tokens in this corpus and the
# main reason the sparse leg exists. Extracted so they can be boosted.
_FORM_RE = re.compile(r"\bform\s*-?\s*(\d{1,2}\s*[a-g]?)\b", re.IGNORECASE)


@dataclass
class RetrievalFilters:
    """Metadata pre-filter. Every field None => unconstrained on that axis."""

    state: str | None = "Odisha"
    service_id: str | None = None
    service_ids: list[str] | None = None
    applicant_type: str | None = None
    vehicle_type: str | None = None
    field_groups: list[str] | None = None

    def as_audit_dict(self) -> dict:
        return {
            k: v
            for k, v in {
                "state": self.state,
                "service_id": self.service_id,
                "service_ids": self.service_ids,
                "applicant_type": self.applicant_type,
                "vehicle_type": self.vehicle_type,
                "field_groups": self.field_groups,
            }.items()
            if v is not None
        }


@dataclass
class RetrievalResult:
    chunks: list[RetrievedChunk]
    mode: RetrievalMode
    dense_hits: int = 0
    sparse_hits: int = 0
    filters_applied: dict = field(default_factory=dict)
    top_score: float = 0.0
    degraded: bool = False
    degraded_reason: str | None = None


def _build_filter_sql(f: RetrievalFilters, params: dict) -> str:
    """Compose the shared WHERE fragment.

    Bound parameters only — no string interpolation of user-controllable
    values anywhere in this module. `field_groups` and `service_ids` become
    ANY(:array) rather than IN (...) so the parameter count is fixed.
    """
    clauses = ["c.embedding IS NOT NULL"]

    if f.state:
        clauses.append("c.state = :f_state")
        params["f_state"] = f.state
    if f.service_id:
        clauses.append("c.service_id = :f_service_id")
        params["f_service_id"] = f.service_id
    elif f.service_ids:
        clauses.append("c.service_id = ANY(:f_service_ids)")
        params["f_service_ids"] = list(f.service_ids)

    # applicant/vehicle filters accept the record's own 'any'/'or' values so a
    # two-wheeler query still matches a service marked as covering either.
    if f.applicant_type:
        clauses.append(
            "(c.applicant_type = :f_applicant OR c.applicant_type IN "
            "('any','individual_or_commercial'))"
        )
        params["f_applicant"] = f.applicant_type
    if f.vehicle_type:
        clauses.append(
            "(c.vehicle_type = :f_vehicle OR c.vehicle_type = 'any' OR "
            " c.vehicle_type = 'two_wheeler_or_four_wheeler')"
        )
        params["f_vehicle"] = f.vehicle_type
    if f.field_groups:
        clauses.append("c.field_group = ANY(:f_field_groups)")
        params["f_field_groups"] = list(f.field_groups)

    return " AND ".join(clauses)


# The ::halfvec(2048) casts are NOT optional and NOT cosmetic.
#
# pgvector's HNSW index cannot be built on `vector` above 2000 dimensions, and
# sarvam-1 emits 2048. The index is therefore built on
# `(embedding::halfvec(2048)) halfvec_cosine_ops` — and Postgres will only use
# an expression index when the query's ORDER BY expression matches it exactly.
# Drop or reword these casts and the query still returns correct results, but
# via a sequential scan over every chunk, with the index silently unused.
#
# LEFT JOIN, not JOIN: form chunks from Sarvam Vision have service_pk NULL, and
# an inner join would drop them from retrieval entirely.
DENSE_SQL = """
SELECT c.id, c.service_id, COALESCE(s.service_name, d.document_name),
       c.field_group, c.ordinal, c.chunk_text,
       COALESCE(s.source_url, d.source_url), c.source_date, c.source_type,
       1 - (c.embedding::halfvec(2048) <=> CAST(:qvec AS halfvec(2048)))
         AS dense_score
FROM chunks c
LEFT JOIN services s ON s.id = c.service_pk
LEFT JOIN vision_documents d ON d.id = c.document_pk
WHERE {filters}
ORDER BY c.embedding::halfvec(2048) <=> CAST(:qvec AS halfvec(2048))
LIMIT :limit
"""

# websearch_to_tsquery, not plainto_tsquery: it tolerates arbitrary citizen
# punctuation without raising, and supports quoted phrases if a user types
# them. plainto_tsquery on a query like "form 29/30?" produces a worse parse.
SPARSE_SQL = """
SELECT c.id, c.service_id, COALESCE(s.service_name, d.document_name),
       c.field_group, c.ordinal, c.chunk_text,
       COALESCE(s.source_url, d.source_url), c.source_date, c.source_type,
       ts_rank_cd(c.tsv, websearch_to_tsquery('english', :qtext), 32)
         AS sparse_score
FROM chunks c
LEFT JOIN services s ON s.id = c.service_pk
LEFT JOIN vision_documents d ON d.id = c.document_pk
WHERE {filters}
  AND c.tsv @@ websearch_to_tsquery('english', :qtext)
ORDER BY sparse_score DESC
LIMIT :limit
"""

# Trigram rescue leg. Fires only when the query names a form number: English
# stemming splits "Form 29" into tokens that also match "Form 2", and the
# dense leg cannot tell 29 from 30. Direct substring similarity can.
TRIGRAM_SQL = """
SELECT c.id, c.service_id, COALESCE(s.service_name, d.document_name),
       c.field_group, c.ordinal, c.chunk_text,
       COALESCE(s.source_url, d.source_url), c.source_date, c.source_type,
       similarity(c.chunk_text, :qtext) AS sparse_score
FROM chunks c
LEFT JOIN services s ON s.id = c.service_pk
LEFT JOIN vision_documents d ON d.id = c.document_pk
WHERE {filters}
  AND c.chunk_text ILIKE :form_like
ORDER BY sparse_score DESC
LIMIT :limit
"""


def _row_to_chunk(row) -> RetrievedChunk:
    chunk_text = row[5]
    # Strip the provenance header for display; it was an embedding aid, and
    # showing it to a citizen is noise.
    body = chunk_text.split("\n", 1)[1] if "\n" in chunk_text else chunk_text
    return RetrievedChunk(
        chunk_id=row[0],
        service_id=row[1],
        service_name=row[2],
        field_group=row[3],
        ordinal=row[4],
        chunk_text=chunk_text,
        body=body,
        source_url=row[6],
        source_date=row[7],
        source_type=row[8],
    )


def dense_search(
    session: Session, qvec: list[float], filters: RetrievalFilters, limit: int,
    ef_search: int = 64,
) -> list[tuple[RetrievedChunk, float]]:
    params: dict = {"limit": limit}
    where = _build_filter_sql(filters, params)
    params["qvec"] = "[" + ",".join(f"{v:.7f}" for v in qvec) + "]"

    # ef_search trades recall for latency at query time. Set per-transaction
    # so it cannot leak into other sessions from the pool.
    session.execute(text("SET LOCAL hnsw.ef_search = :ef"), {"ef": ef_search})
    rows = session.execute(text(DENSE_SQL.format(filters=where)), params).all()
    return [(_row_to_chunk(r), float(r[9] or 0.0)) for r in rows]


def sparse_search(
    session: Session, qtext: str, filters: RetrievalFilters, limit: int
) -> list[tuple[RetrievedChunk, float]]:
    params: dict = {"limit": limit, "qtext": qtext}
    where = _build_filter_sql(filters, params)
    try:
        rows = session.execute(text(SPARSE_SQL.format(filters=where)), params).all()
    except Exception as exc:  # noqa: BLE001
        # A tsquery parse failure must not take down retrieval; the dense leg
        # can still answer.
        logger.warning("sparse leg failed (%s); continuing dense-only", type(exc).__name__)
        return []
    return [(_row_to_chunk(r), float(r[9] or 0.0)) for r in rows]


def form_number_search(
    session: Session, qtext: str, filters: RetrievalFilters, limit: int
) -> list[tuple[RetrievedChunk, float]]:
    """Exact-ish match on a named form number. Returns [] when none named."""
    match = _FORM_RE.search(qtext)
    if not match:
        return []
    form_no = re.sub(r"\s+", "", match.group(1)).upper()
    params: dict = {"limit": limit, "qtext": qtext, "form_like": f"%Form {form_no}%"}
    where = _build_filter_sql(filters, params)
    try:
        rows = session.execute(text(TRIGRAM_SQL.format(filters=where)), params).all()
    except Exception as exc:  # noqa: BLE001
        logger.warning("form-number leg failed (%s)", type(exc).__name__)
        return []
    if rows:
        logger.info("form-number leg matched 'Form %s' -> %d chunks", form_no, len(rows))
    return [(_row_to_chunk(r), float(r[9] or 0.0)) for r in rows]


def reciprocal_rank_fusion(
    legs: list[tuple[list[tuple[RetrievedChunk, float]], float, str]],
    k: int,
    top_k: int,
) -> list[RetrievedChunk]:
    """Fuse ranked legs. `legs` is [(results, weight, leg_name), ...]."""
    fused: dict[int, RetrievedChunk] = {}
    scores: dict[int, float] = {}

    for results, weight, leg_name in legs:
        for rank, (chunk, raw_score) in enumerate(results, start=1):
            cid = chunk.chunk_id
            if cid not in fused:
                fused[cid] = chunk
            existing = fused[cid]
            if leg_name == "dense":
                existing.dense_rank, existing.dense_score = rank, raw_score
            else:
                # First sparse-family leg to see this chunk owns the fields;
                # the form leg is a superset signal, not a replacement.
                if existing.sparse_rank is None:
                    existing.sparse_rank, existing.sparse_score = rank, raw_score
            scores[cid] = scores.get(cid, 0.0) + weight / (k + rank)

    for cid, score in scores.items():
        fused[cid].fused_score = score

    return sorted(fused.values(), key=lambda c: c.fused_score, reverse=True)[:top_k]


def hybrid_search(
    session: Session,
    query: str,
    filters: RetrievalFilters | None = None,
    *,
    settings: Settings | None = None,
    embedder: Embedder | None = None,
    top_k: int | None = None,
    mode: RetrievalMode = "hybrid_rrf",
) -> RetrievalResult:
    """Main entry point. `mode` is settable so the eval harness can measure
    dense_only vs sparse_only vs hybrid_rrf on the same query set — that
    comparison is the evidence for the hybrid claim, not an assertion."""
    settings = settings or get_settings()
    embedder = embedder or get_embedder(settings)
    filters = filters or RetrievalFilters()
    top_k = top_k or settings.retrieval_top_k

    dense: list[tuple[RetrievedChunk, float]] = []
    sparse: list[tuple[RetrievedChunk, float]] = []
    forms: list[tuple[RetrievedChunk, float]] = []
    degraded, reason = False, None

    if mode in ("dense_only", "hybrid_rrf"):
        try:
            qvec = embedder.embed_one(query)
            dense = dense_search(
                session, qvec, filters, settings.dense_candidates,
                settings.hnsw_ef_search,
            )
        except Exception as exc:  # noqa: BLE001
            logger.error("dense leg failed: %s", exc)
            degraded, reason = True, f"dense leg unavailable ({type(exc).__name__})"

    if mode in ("sparse_only", "hybrid_rrf"):
        sparse = sparse_search(session, query, filters, settings.sparse_candidates)
        forms = form_number_search(session, query, filters, 10)

    if mode == "dense_only":
        legs = [(dense, 1.0, "dense")]
    elif mode == "sparse_only":
        legs = [(sparse, 1.0, "sparse"), (forms, 0.6, "form")]
    else:
        # Equal dense/sparse weight: neither leg is reliably better across the
        # query mix (Hinglish paraphrase favours dense, form numbers favour
        # sparse). The form leg gets a lower weight because it is a precision
        # booster on an already-matched signal, not an independent ranking.
        legs = [(dense, 1.0, "dense"), (sparse, 1.0, "sparse"), (forms, 0.6, "form")]

    chunks = reciprocal_rank_fusion(legs, settings.rrf_k, top_k)

    if not dense and not sparse and not forms:
        degraded = True
        reason = reason or "no chunks matched the metadata filter"

    return RetrievalResult(
        chunks=chunks,
        mode=mode,
        dense_hits=len(dense),
        sparse_hits=len(sparse) + len(forms),
        filters_applied=filters.as_audit_dict(),
        top_score=chunks[0].fused_score if chunks else 0.0,
        degraded=degraded,
        degraded_reason=reason,
    )


def list_services(session: Session) -> list[dict]:
    """Populates the UI's service selector and the intent router's candidate
    list. Ordered by service_id for a stable dropdown."""
    rows = session.execute(
        text(
            """
            SELECT service_id, service_name, state, applicant_type, vehicle_type,
                   source_url, source_date, source_type,
                   jsonb_array_length(documents_required) AS doc_count,
                   jsonb_array_length(process_steps)      AS step_count,
                   ingest_warnings
            FROM services ORDER BY service_id
            """
        )
    ).all()
    return [
        {
            "service_id": r[0], "service_name": r[1], "state": r[2],
            "applicant_type": r[3], "vehicle_type": r[4], "source_url": r[5],
            "source_date": r[6].isoformat() if r[6] else None, "source_type": r[7],
            "doc_count": r[8], "step_count": r[9], "ingest_warnings": r[10] or [],
        }
        for r in rows
    ]


def get_service_record(session: Session, service_id: str) -> dict | None:
    """Full structured record. Used by the checklist tool, which must read
    documents_required from here rather than from retrieved chunks."""
    row = session.execute(
        text(
            """
            SELECT service_id, service_name, state, applicant_type, vehicle_type,
                   source_type, source_url, source_date, description, eligibility,
                   documents_required, process_steps, validity, appointment_notes,
                   faqs, grievance_pointers, ingest_warnings
            FROM services WHERE service_id = :sid LIMIT 1
            """
        ),
        {"sid": service_id},
    ).first()
    if not row:
        return None
    return {
        "service_id": row[0], "service_name": row[1], "state": row[2],
        "applicant_type": row[3], "vehicle_type": row[4], "source_type": row[5],
        "source_url": row[6], "source_date": row[7], "description": row[8],
        "eligibility": row[9], "documents_required": row[10] or [],
        "process_steps": row[11] or [], "validity": row[12],
        "appointment_notes": row[13], "faqs": row[14] or [],
        "grievance_pointers": row[15], "ingest_warnings": row[16] or [],
    }
