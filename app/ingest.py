"""Raw -> prepared -> indexed pipeline.

    python -m app.ingest                 # validate, chunk, embed, upsert
    python -m app.ingest --dry-run       # everything except DB writes
    python -m app.ingest --reembed       # force re-embed unchanged chunks
    python -m app.ingest --report        # what is currently indexed

Idempotent by content hash: re-running skips chunks whose text has not
changed, so re-ingest is cheap and does not burn embedding quota.

Data-quality warnings are recorded on services.ingest_warnings and printed,
never silently corrected. Editing source data to make it self-consistent
would void the grounding guarantee — the system's whole claim is that every
statement traces to the source as given.
"""

from __future__ import annotations

import argparse
import json
import logging
import pathlib
import sys
from dataclasses import dataclass

from sqlalchemy import text

from app.chunking import Chunk, chunk_service, strategy_summary
from app.config import get_settings
from app.embeddings import get_embedder
from app.models import Dataset, ServiceRecord
from db.session import session_scope

logging.basicConfig(level=logging.INFO, format="%(asctime)s  %(levelname)-7s %(message)s")
logger = logging.getLogger("ingest")


# ---------------------------------------------------------------------------
# Data-quality checks
# ---------------------------------------------------------------------------
@dataclass
class Warning_:
    code: str
    service_id: str
    detail: str

    def as_dict(self) -> dict:
        return {"code": self.code, "detail": self.detail}


def detect_warnings(records: list[ServiceRecord]) -> list[Warning_]:
    """Cross-record and within-record consistency checks.

    These are the four issues found in v2.1 plus the generic rules that would
    catch equivalents in a future dataset version.
    """
    warnings: list[Warning_] = []
    by_id = {r.service_id: r for r in records}

    # 1. DL validity conflict. DL_NEW and DL_RENEWAL describe the same
    #    document's lifetime with irreconcilable numbers.
    dl_new, dl_ren = by_id.get("DL_NEW"), by_id.get("DL_RENEWAL")
    if dl_new and dl_ren:
        v_new = (dl_new.content.validity or "").lower()
        v_ren = (dl_ren.content.validity or "").lower()
        if "20 year" in v_new and "10 year" in v_ren:
            detail = (
                "DL validity is stated inconsistently across records: "
                f"DL_NEW says {dl_new.content.validity!r}; "
                f"DL_RENEWAL says {dl_ren.content.validity!r}. "
                "Neither is presented as authoritative; verify on the source portal."
            )
            warnings.append(Warning_("VALIDITY_CONFLICT", "DL_NEW", detail))
            warnings.append(Warning_("VALIDITY_CONFLICT", "DL_RENEWAL", detail))

    for rec in records:
        c = rec.content

        # 2. Conditional/branching steps inside a linear array.
        branching = [
            s for s in c.process_steps
            if s.lower().startswith(("if passed", "if failed", "if ", "upon "))
        ]
        if len(branching) >= 2:
            warnings.append(
                Warning_(
                    "CONDITIONAL_STEPS",
                    rec.service_id,
                    f"{len(branching)} process steps are conditional branches stored "
                    "in a linear list; they are mutually exclusive outcomes, not "
                    "sequential actions.",
                )
            )

        # 3. Known source typo (kept verbatim in the stored text).
        if " a active " in f" {c.description} ":
            warnings.append(
                Warning_(
                    "SOURCE_TYPO",
                    rec.service_id,
                    "description contains 'a active' (source typo); text preserved verbatim.",
                )
            )

        # 4. source_date not in the past -> staleness caveat is untestable.
        import datetime as dt

        if rec.source_date >= dt.date.today():
            warnings.append(
                Warning_(
                    "SOURCE_DATE_NOT_PAST",
                    rec.service_id,
                    f"source_date {rec.source_date} is today or future-dated; "
                    "age-based staleness caveat cannot be exercised by real age.",
                )
            )

        # Generic hygiene.
        if not c.documents_required:
            warnings.append(
                Warning_("NO_DOCUMENTS", rec.service_id,
                         "documents_required is empty; checklist generation unavailable.")
            )
        if not c.process_steps:
            warnings.append(
                Warning_("NO_STEPS", rec.service_id, "process_steps is empty.")
            )
        if not c.faqs:
            warnings.append(
                Warning_("NO_FAQS", rec.service_id,
                         "no FAQ pairs; the highest-precision chunk type is absent.")
            )

    return warnings


# ---------------------------------------------------------------------------
# Load + validate
# ---------------------------------------------------------------------------
def load_dataset(path: pathlib.Path) -> Dataset:
    if not path.exists():
        raise FileNotFoundError(f"dataset not found: {path}")
    raw = json.loads(path.read_text(encoding="utf-8"))
    # Pydantic validation is the gate: a malformed record fails here, before
    # anything touches the DB or an embedding API.
    return Dataset.model_validate(raw)


def write_prepared(ds: Dataset, chunks_by_service: dict[str, list[Chunk]],
                   warnings: list[Warning_], out_dir: pathlib.Path) -> None:
    """Emit the 'prepared dataset' deliverable — the mentor-vetted Data Layer
    artifact showing raw -> prepared transformation."""
    out_dir.mkdir(parents=True, exist_ok=True)

    warn_by_service: dict[str, list[dict]] = {}
    for w in warnings:
        warn_by_service.setdefault(w.service_id, []).append(w.as_dict())

    prepared = {
        "dataset_meta": ds.dataset_meta.model_dump(mode="json"),
        "prepared_at_note": "Generated by app/ingest.py; do not edit by hand.",
        "services": [
            {
                **rec.model_dump(mode="json", exclude={"content"}),
                "content": rec.content.model_dump(mode="json"),
                "ingest_warnings": warn_by_service.get(rec.service_id, []),
                "chunk_count": len(chunks_by_service.get(rec.service_id, [])),
            }
            for rec in ds.services
        ],
    }
    (out_dir / "services_prepared.json").write_text(
        json.dumps(prepared, indent=2, ensure_ascii=False), encoding="utf-8"
    )

    all_chunks = [c for cs in chunks_by_service.values() for c in cs]
    (out_dir / "chunks_preview.json").write_text(
        json.dumps(
            [
                {
                    "service_id": c.service_id,
                    "field_group": c.field_group,
                    "ordinal": c.ordinal,
                    "chunk_strategy": c.chunk_strategy,
                    "token_count": c.token_count,
                    "chunk_text": c.chunk_text,
                    "meta": c.meta,
                }
                for c in all_chunks
            ],
            indent=2,
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )
    logger.info("Prepared artifacts written to %s", out_dir)


# ---------------------------------------------------------------------------
# Upsert
# ---------------------------------------------------------------------------
UPSERT_SERVICE = text(
    """
    INSERT INTO services (
        service_id, service_name, state, applicant_type, vehicle_type,
        source_type, source_url, source_date, description, eligibility,
        documents_required, process_steps, validity, appointment_notes,
        faqs, grievance_pointers, dataset_version, ingest_warnings
    ) VALUES (
        :service_id, :service_name, :state, :applicant_type, :vehicle_type,
        :source_type, :source_url, :source_date, :description, :eligibility,
        CAST(:documents_required AS jsonb), CAST(:process_steps AS jsonb),
        :validity, :appointment_notes, CAST(:faqs AS jsonb), :grievance_pointers,
        :dataset_version, CAST(:ingest_warnings AS jsonb)
    )
    ON CONFLICT (service_id, state, dataset_version) DO UPDATE SET
        service_name       = EXCLUDED.service_name,
        applicant_type     = EXCLUDED.applicant_type,
        vehicle_type       = EXCLUDED.vehicle_type,
        source_type        = EXCLUDED.source_type,
        source_url         = EXCLUDED.source_url,
        source_date        = EXCLUDED.source_date,
        description        = EXCLUDED.description,
        eligibility        = EXCLUDED.eligibility,
        documents_required = EXCLUDED.documents_required,
        process_steps      = EXCLUDED.process_steps,
        validity           = EXCLUDED.validity,
        appointment_notes  = EXCLUDED.appointment_notes,
        faqs               = EXCLUDED.faqs,
        grievance_pointers = EXCLUDED.grievance_pointers,
        ingest_warnings    = EXCLUDED.ingest_warnings,
        updated_at         = now()
    RETURNING id
    """
)

UPSERT_CHUNK = text(
    """
    INSERT INTO chunks (
        service_pk, service_id, state, applicant_type, vehicle_type,
        source_type, source_date, field_group, ordinal, chunk_strategy,
        chunk_text, token_count, embedding, embedding_model, content_hash
    ) VALUES (
        :service_pk, :service_id, :state, :applicant_type, :vehicle_type,
        :source_type, :source_date, :field_group, :ordinal, :chunk_strategy,
        :chunk_text, :token_count, CAST(:embedding AS vector), :embedding_model,
        :content_hash
    )
    ON CONFLICT (service_pk, field_group, ordinal) DO UPDATE SET
        chunk_strategy  = EXCLUDED.chunk_strategy,
        chunk_text      = EXCLUDED.chunk_text,
        token_count     = EXCLUDED.token_count,
        embedding       = EXCLUDED.embedding,
        embedding_model = EXCLUDED.embedding_model,
        content_hash    = EXCLUDED.content_hash
    """
)


def existing_hashes(
    conn, dataset_version: str
) -> dict[tuple[str, str, int], tuple[str, str | None, int | None]]:
    """Fingerprint of what is already embedded.

    Keyed on (content_hash, embedding_model, dimension) rather than the content
    hash alone. A hash is unchanged when only the embedding model or its
    dimension changes, so hash-only comparison silently leaves stale vectors in
    place — e.g. keeping 1024-dim vectors after switching to sarvam-1's 2048,
    which reports "all skipped" while leaving the index unusable.
    """
    rows = conn.execute(
        text(
            """
            SELECT c.service_id, c.field_group, c.ordinal, c.content_hash,
                   c.embedding_model,
                   CASE WHEN c.embedding IS NULL
                        THEN NULL ELSE vector_dims(c.embedding) END AS dim
            FROM chunks c
            JOIN services s ON s.id = c.service_pk
            WHERE s.dataset_version = :v
            """
        ),
        {"v": dataset_version},
    ).all()
    return {(r[0], r[1], r[2]): (r[3], r[4], r[5]) for r in rows}


def run_ingest(*, dry_run: bool = False, reembed: bool = False) -> dict:
    settings = get_settings()
    root = pathlib.Path(__file__).resolve().parent.parent
    ds_path = root / settings.dataset_path

    logger.info("Loading + validating %s", ds_path)
    ds = load_dataset(ds_path)
    logger.info(
        "Validated %d services, dataset version %s", len(ds.services), ds.dataset_meta.version
    )

    warnings = detect_warnings(ds.services)
    if warnings:
        logger.warning("--- %d data-quality warnings (surfaced, not corrected) ---", len(warnings))
        for w in warnings:
            logger.warning("  [%s] %s: %s", w.code, w.service_id, w.detail)

    embedder = get_embedder(settings)
    logger.info("Embedder: %s (dim=%d)", embedder.name, embedder.dim)

    chunks_by_service: dict[str, list[Chunk]] = {}
    for rec in ds.services:
        made = chunk_service(rec.model_dump(mode="python"), embedder, settings)
        chunks_by_service[rec.service_id] = made
        logger.info("  %-28s -> %3d chunks", rec.service_id, len(made))

    all_chunks = [c for cs in chunks_by_service.values() for c in cs]
    logger.info("Total chunks: %d", len(all_chunks))

    logger.info("--- chunk strategy by field group ---")
    for fg, strategies in sorted(strategy_summary(all_chunks).items()):
        parts = ", ".join(f"{k}={v}" for k, v in sorted(strategies.items()))
        logger.info("  %-20s %s", fg, parts)

    write_prepared(ds, chunks_by_service, warnings, root / "data" / "prepared")

    if dry_run:
        logger.info("--dry-run: no database writes performed.")
        return {
            "services": len(ds.services),
            "chunks": len(all_chunks),
            "warnings": len(warnings),
            "embedded": 0,
            "dry_run": True,
        }

    warn_by_service: dict[str, list[dict]] = {}
    for w in warnings:
        warn_by_service.setdefault(w.service_id, []).append(w.as_dict())

    embedded_count = 0
    skipped_count = 0

    with session_scope() as session:
        conn = session.connection()
        prior = {} if reembed else existing_hashes(conn, ds.dataset_meta.version)

        for rec in ds.services:
            c = rec.content
            service_pk = conn.execute(
                UPSERT_SERVICE,
                {
                    "service_id": rec.service_id,
                    "service_name": rec.service_name,
                    "state": rec.state,
                    "applicant_type": rec.applicant_type,
                    "vehicle_type": rec.vehicle_type,
                    "source_type": rec.source_type,
                    "source_url": rec.source_url,
                    "source_date": rec.source_date,
                    "description": c.description,
                    "eligibility": c.eligibility,
                    "documents_required": json.dumps(c.documents_required, ensure_ascii=False),
                    "process_steps": json.dumps(c.process_steps, ensure_ascii=False),
                    "validity": c.validity,
                    "appointment_notes": c.appointment_notes,
                    "faqs": json.dumps(
                        [f.model_dump() for f in c.faqs], ensure_ascii=False
                    ),
                    "grievance_pointers": c.grievance_pointers,
                    "dataset_version": ds.dataset_meta.version,
                    "ingest_warnings": json.dumps(
                        warn_by_service.get(rec.service_id, []), ensure_ascii=False
                    ),
                },
            ).scalar_one()

            service_chunks = chunks_by_service[rec.service_id]

            # Only embed what actually changed — this is what makes re-ingest
            # cheap and keeps embedding quota from being burned on no-ops.
            want = (embedder.name, embedder.dim)
            to_embed: list[Chunk] = [
                ch for ch in service_chunks
                if prior.get((ch.service_id, ch.field_group, ch.ordinal))
                != (ch.content_hash, want[0], want[1])
            ]
            skipped_count += len(service_chunks) - len(to_embed)

            vectors: dict[int, list[float]] = {}
            if to_embed:
                # Batched: one HTTP round trip per service rather than per chunk.
                batch = embedder.embed_batch([ch.chunk_text for ch in to_embed])
                vectors = {id(ch): vec for ch, vec in zip(to_embed, batch)}
                embedded_count += len(to_embed)

            for ch in service_chunks:
                vec = vectors.get(id(ch))
                if vec is None:
                    continue  # unchanged; existing row keeps its embedding
                conn.execute(
                    UPSERT_CHUNK,
                    {
                        "service_pk": service_pk,
                        "service_id": ch.service_id,
                        "state": rec.state,
                        "applicant_type": rec.applicant_type,
                        "vehicle_type": rec.vehicle_type,
                        "source_type": rec.source_type,
                        "source_date": rec.source_date,
                        "field_group": ch.field_group,
                        "ordinal": ch.ordinal,
                        "chunk_strategy": ch.chunk_strategy,
                        "chunk_text": ch.chunk_text,
                        "token_count": ch.token_count,
                        "embedding": "[" + ",".join(f"{v:.7f}" for v in vec) + "]",
                        "embedding_model": embedder.name,
                        "content_hash": ch.content_hash,
                    },
                )

        # Remove chunks that no longer exist in the source (e.g. a FAQ was
        # deleted upstream) so the index cannot serve deleted content.
        live_keys = [
            f"{c.service_id}|{c.field_group}|{c.ordinal}" for c in all_chunks
        ]
        deleted = conn.execute(
            text(
                """
                DELETE FROM chunks c
                USING services s
                WHERE c.service_pk = s.id
                  AND s.dataset_version = :v
                  AND (c.service_id || '|' || c.field_group || '|' || c.ordinal)
                      <> ALL(:keys)
                """
            ),
            {"v": ds.dataset_meta.version, "keys": live_keys},
        ).rowcount

    logger.info(
        "Ingest complete: %d embedded, %d unchanged (skipped), %d stale deleted.",
        embedded_count, skipped_count, deleted or 0,
    )
    return {
        "services": len(ds.services),
        "chunks": len(all_chunks),
        "warnings": len(warnings),
        "embedded": embedded_count,
        "skipped": skipped_count,
        "deleted": deleted or 0,
        "embedder": embedder.name,
        "dry_run": False,
    }


def report() -> None:
    with session_scope() as session:
        conn = session.connection()
        print("\n--- services ---")
        for row in conn.execute(
            text(
                """
                SELECT s.service_id, s.vehicle_type, s.applicant_type,
                       jsonb_array_length(s.documents_required) AS docs,
                       jsonb_array_length(s.process_steps)      AS steps,
                       jsonb_array_length(s.faqs)               AS faqs,
                       jsonb_array_length(s.ingest_warnings)    AS warns,
                       (SELECT count(*) FROM chunks c WHERE c.service_pk = s.id) AS chunks
                FROM services s ORDER BY s.service_id
                """
            )
        ).all():
            print(
                f"  {row[0]:<28} {row[1]:<24} docs={row[3]:<2} steps={row[4]:<2} "
                f"faqs={row[5]:<2} warn={row[6]:<2} chunks={row[7]}"
            )

        print("\n--- chunks by field_group x strategy ---")
        for row in conn.execute(
            text(
                """
                SELECT field_group, chunk_strategy, count(*),
                       count(embedding) AS embedded, round(avg(token_count)) AS avg_tok
                FROM chunks GROUP BY 1,2 ORDER BY 1,2
                """
            )
        ).all():
            print(
                f"  {row[0]:<20} {row[1]:<10} n={row[2]:<4} embedded={row[3]:<4} "
                f"avg_tokens={int(row[4] or 0)}"
            )

        total, embedded, models = conn.execute(
            text(
                """
                SELECT count(*), count(embedding),
                       string_agg(DISTINCT embedding_model, ', ')
                FROM chunks
                """
            )
        ).one()
        print(f"\nTotal chunks: {total}  embedded: {embedded}  model(s): {models}")
        if models and "," in str(models):
            print(
                "  WARNING: chunks embedded by more than one model are not "
                "comparable. Re-run with --reembed."
            )


def main() -> int:
    ap = argparse.ArgumentParser(description="Ingest the RTO service dataset.")
    ap.add_argument("--dry-run", action="store_true", help="no DB writes")
    ap.add_argument("--reembed", action="store_true", help="force re-embed all chunks")
    ap.add_argument("--report", action="store_true", help="show indexed state and exit")
    args = ap.parse_args()

    if args.report:
        report()
        return 0

    result = run_ingest(dry_run=args.dry_run, reembed=args.reembed)
    print("\n" + json.dumps(result, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
