"""Ingest Parivahan form PDFs via Sarvam Vision into the retrieval index.

    python -m app.vision_ingest                 # digitise + index (capped)
    python -m app.vision_ingest --limit 5
    python -m app.vision_ingest --dry-run       # digitise, no DB writes
    python -m app.vision_ingest --report

Pipeline per document:
    split into <=10-page batches  ->  Sarvam Vision Digitise  ->  reassemble
    ->  chunk (recursive, page-aware)  ->  embed (sarvam-1)  ->  upsert

Form documents land in `vision_documents` and their chunks carry
`field_group='form_document'`. They are deliberately kept OUT of `services`:
the checklist tool must never source a "required document" from OCR'd form body
text — checklists come only from the curated `documents_required` arrays.
"""

from __future__ import annotations

import argparse
import datetime as dt
import hashlib
import json
import logging
import pathlib
import re
import sys

from sqlalchemy import text

from app.chunking import Chunk, estimate_tokens, recursive_split
from app.config import get_settings
from app.embeddings import get_embedder
from app.vision import DocumentResult, get_vision

logging.basicConfig(
    level=logging.INFO, format="%(asctime)s  %(levelname)-7s %(message)s"
)
logger = logging.getLogger("vision_ingest")

# Parivahan filenames encode category and form number, e.g.
#   "20_Vehicles Related_Form 20_40KB_pdf_FORM-20.pdf"
#   "Driving License_Form 5A_11KB_pdf_FORM-5A.pdf"
_FORM_NO_RE = re.compile(r"FORM[-_ ]?([0-9]{1,2}[A-G]?)", re.IGNORECASE)
_CATEGORIES = [
    "Driving License", "Vehicles Related", "Permit Related",
    "Motor vehicles Dealer Related", "Vehicle Recall",
]


def parse_filename(name: str) -> tuple[str | None, str | None]:
    """Extract (form_number, category) from a Parivahan filename."""
    m = _FORM_NO_RE.search(name)
    form_no = m.group(1).upper() if m else None

    flat = name.lower().replace(" ", "").replace("_", "")
    category = None
    for cat in _CATEGORIES:
        if cat.lower().replace(" ", "") in flat:
            category = cat
            break
    return form_no, category


def chunk_document(doc: DocumentResult, form_no: str | None, settings) -> list[Chunk]:
    """Chunk digitised form text, page by page.

    Page-scoped rather than whole-document: a form's pages are largely
    independent (page 1 = applicant details, page 2 = office endorsement), and
    page numbers give citations something concrete to point at.

    This is where recursive splitting finally does real work. On the curated
    9-service dataset every field was short enough to stay atomic; OCR'd form
    pages routinely exceed the 512-token ceiling, so the recursive splitter is
    load-bearing here rather than latent.
    """
    label = f"Form {form_no}" if form_no else doc.document_name
    chunks: list[Chunk] = []
    ordinal = 0

    for page in doc.pages:
        body = page.text.strip()
        if not body:
            continue
        header = f"Document: {label} | Section: Form page {page.page_number}"
        pieces = (
            [body]
            if estimate_tokens(body) <= settings.max_chunk_tokens
            else recursive_split(
                body, settings.max_chunk_tokens, settings.recursive_chunk_overlap
            )
        )
        for piece in pieces:
            chunk_text = f"{header}\n{piece.strip()}"
            chunks.append(Chunk(
                service_id="",  # form chunks have no owning service
                field_group="form_document",
                ordinal=ordinal,
                chunk_strategy="recursive" if len(pieces) > 1 else "atomic",
                body=piece.strip(),
                chunk_text=chunk_text,
                token_count=estimate_tokens(chunk_text),
                content_hash=hashlib.sha256(chunk_text.encode()).hexdigest(),
                meta={"page": page.page_number, "form_number": form_no,
                      "document": doc.document_name},
            ))
            ordinal += 1

    return chunks


UPSERT_DOC = text(
    """
    INSERT INTO vision_documents (
        document_name, source_path, form_number, category, state, source_type,
        source_url, source_date, page_count, batches_total, batches_failed,
        vision_model, is_mock, extracted_text, content_hash, ingest_warnings
    ) VALUES (
        :document_name, :source_path, :form_number, :category, :state,
        :source_type, :source_url, :source_date, :page_count, :batches_total,
        :batches_failed, :vision_model, :is_mock, :extracted_text,
        :content_hash, CAST(:ingest_warnings AS jsonb)
    )
    ON CONFLICT (document_name) DO UPDATE SET
        form_number     = EXCLUDED.form_number,
        category        = EXCLUDED.category,
        page_count      = EXCLUDED.page_count,
        batches_total   = EXCLUDED.batches_total,
        batches_failed  = EXCLUDED.batches_failed,
        vision_model    = EXCLUDED.vision_model,
        is_mock         = EXCLUDED.is_mock,
        extracted_text  = EXCLUDED.extracted_text,
        content_hash    = EXCLUDED.content_hash,
        ingest_warnings = EXCLUDED.ingest_warnings
    RETURNING id
    """
)

UPSERT_CHUNK = text(
    """
    INSERT INTO chunks (
        document_pk, service_id, state, applicant_type, vehicle_type,
        source_type, source_date, field_group, ordinal, chunk_strategy,
        chunk_text, token_count, embedding, embedding_model, content_hash
    ) VALUES (
        :document_pk, :service_id, :state, :applicant_type, :vehicle_type,
        :source_type, :source_date, :field_group, :ordinal, :chunk_strategy,
        :chunk_text, :token_count, CAST(:embedding AS vector), :embedding_model,
        :content_hash
    )
    ON CONFLICT (document_pk, field_group, ordinal) DO UPDATE SET
        chunk_strategy  = EXCLUDED.chunk_strategy,
        chunk_text      = EXCLUDED.chunk_text,
        token_count     = EXCLUDED.token_count,
        embedding       = EXCLUDED.embedding,
        embedding_model = EXCLUDED.embedding_model,
        content_hash    = EXCLUDED.content_hash
    """
)


def discover_pdfs(source_dir: pathlib.Path, limit: int = 0) -> list[pathlib.Path]:
    if not source_dir.exists():
        logger.warning("vision source dir not found: %s", source_dir)
        return []
    pdfs = sorted(source_dir.glob("*.pdf"))
    # Prefer the numbered core forms (1A, 2, 4, 20, 26, 28, 29, 30, 31...) —
    # those are the ones the service records actually reference, so they are
    # the ones worth spending page budget on first.
    def priority(p: pathlib.Path) -> tuple[int, str]:
        form_no, _ = parse_filename(p.name)
        core = {"1A", "2", "4", "9", "20", "26", "28", "29", "30", "31"}
        return (0 if form_no in core else 1, p.name)

    pdfs.sort(key=priority)
    return pdfs[:limit] if limit > 0 else pdfs


def run(*, limit: int | None = None, dry_run: bool = False) -> dict:
    settings = get_settings()
    vision = get_vision(settings)
    source_dir = pathlib.Path(settings.vision_source_dir)
    cap = settings.vision_max_documents if limit is None else limit

    pdfs = discover_pdfs(source_dir, cap)
    if not pdfs:
        return {"documents": 0, "chunks": 0, "note": f"no PDFs in {source_dir}"}

    logger.info(
        "Vision ingest: %d document(s) from %s (mode=%s, cap=%s)",
        len(pdfs), source_dir, "LIVE" if vision.is_live else "MOCK", cap or "none",
    )
    if not vision.is_live:
        logger.info(
            "No SARVAM_API_KEY — using mock digitisation. Text is filename-derived "
            "placeholder, not real form content."
        )

    embedder = get_embedder(settings)
    results: list[tuple[DocumentResult, list[Chunk], str | None, str | None]] = []
    total_pages = total_batches = failed_batches = 0

    for path in pdfs:
        doc = vision.digitise_document(path)
        form_no, category = parse_filename(path.name)
        total_pages += doc.page_count
        total_batches += doc.batches
        if doc.error and doc.error.startswith("partial"):
            failed_batches += 1

        if not doc.ok:
            logger.warning("  %-58s FAILED: %s", path.name[:58], doc.error)
            continue

        chunks = chunk_document(doc, form_no, settings)
        results.append((doc, chunks, form_no, category))
        logger.info(
            "  %-58s pages=%-3d batches=%-2d chunks=%-3d%s",
            path.name[:58], doc.page_count, doc.batches, len(chunks),
            f"  [{doc.error}]" if doc.error else "",
        )

    all_chunks = [c for _, cs, _, _ in results for c in cs]

    if dry_run:
        logger.info("--dry-run: no database writes.")
        return {
            "documents": len(results), "pages": total_pages,
            "batches": total_batches, "chunks": len(all_chunks),
            "is_mock": not vision.is_live, "dry_run": True,
        }

    from app.backend import get_backend

    backend = get_backend(settings)
    if not backend.name.startswith("postgres"):
        # The SQLite fallback has no vision_documents table; form ingest is a
        # Postgres-path feature. Say so rather than failing obscurely.
        return {
            "documents": 0, "chunks": 0,
            "error": (
                "vision ingest requires the Postgres backend (vision_documents "
                "table). Set DATABASE_URL and run python -m db.init_db first."
            ),
        }

    session = backend.session()
    embedded = 0

    for doc, chunks, form_no, category in results:
        warnings = []
        if doc.is_mock:
            warnings.append({
                "code": "MOCK_DIGITISATION",
                "detail": "Text is filename-derived placeholder, not real form "
                          "content. Set SARVAM_API_KEY and re-run to digitise.",
            })
        if doc.error:
            warnings.append({"code": "PARTIAL_DIGITISATION", "detail": doc.error})

        doc_pk = session.execute(UPSERT_DOC, {
            "document_name": doc.document_name,
            "source_path": doc.source_path,
            "form_number": form_no,
            "category": category,
            "state": "Odisha",
            "source_type": "mock" if doc.is_mock else "statute",
            "source_url": "https://parivahan.gov.in/en/forms-all",
            "source_date": dt.date.today(),
            "page_count": doc.page_count,
            "batches_total": doc.batches,
            "batches_failed": 1 if (doc.error and "partial" in doc.error) else 0,
            "vision_model": settings.vision_model,
            "is_mock": doc.is_mock,
            "extracted_text": doc.full_text()[:200_000],
            "content_hash": hashlib.sha256(doc.full_text().encode()).hexdigest(),
            "ingest_warnings": json.dumps(warnings, ensure_ascii=False),
        }).scalar_one()

        if chunks:
            vectors = embedder.embed_batch([c.chunk_text for c in chunks])
            embedded += len(chunks)
            for chunk, vec in zip(chunks, vectors):
                session.execute(UPSERT_CHUNK, {
                    "document_pk": doc_pk,
                    "service_id": form_no and f"FORM_{form_no}" or "FORM_UNKNOWN",
                    "state": "Odisha",
                    "applicant_type": "any",
                    "vehicle_type": "any",
                    "source_type": "mock" if doc.is_mock else "statute",
                    "source_date": dt.date.today(),
                    "field_group": chunk.field_group,
                    "ordinal": chunk.ordinal,
                    "chunk_strategy": chunk.chunk_strategy,
                    "chunk_text": chunk.chunk_text,
                    "token_count": chunk.token_count,
                    "embedding": "[" + ",".join(f"{v:.7f}" for v in vec) + "]",
                    "embedding_model": embedder.name,
                    "content_hash": chunk.content_hash,
                })

    session.commit()

    return {
        "documents": len(results), "pages": total_pages, "batches": total_batches,
        "chunks": len(all_chunks), "embedded": embedded,
        "embedder": embedder.name, "is_mock": not vision.is_live,
        "partial_documents": failed_batches,
    }


def report() -> None:
    from app.backend import get_backend

    backend = get_backend()
    if not backend.name.startswith("postgres"):
        print("vision_documents lives in the Postgres schema only.")
        return
    session = backend.session()
    rows = session.execute(text(
        """
        SELECT d.document_name, d.form_number, d.category, d.page_count,
               d.batches_total, d.batches_failed, d.is_mock,
               (SELECT count(*) FROM chunks c WHERE c.document_pk = d.id) AS chunks
        FROM vision_documents d ORDER BY d.form_number NULLS LAST, d.document_name
        """
    )).all()
    print(f"\n{'document':<48} {'form':<6} {'pages':>5} {'batch':>5} {'chunks':>6} mock")
    print("-" * 82)
    for r in rows:
        print(f"{r[0][:48]:<48} {str(r[1] or '-'):<6} {r[3]:>5} {r[4]:>5} "
              f"{r[7]:>6} {'yes' if r[6] else 'no'}")
    print(f"\n{len(rows)} document(s)")


def main() -> int:
    ap = argparse.ArgumentParser(description="Ingest Parivahan form PDFs via Sarvam Vision.")
    ap.add_argument("--limit", type=int, default=None, help="max documents (0 = all)")
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--report", action="store_true")
    args = ap.parse_args()

    if args.report:
        report()
        return 0

    result = run(limit=args.limit, dry_run=args.dry_run)
    print("\n" + json.dumps(result, indent=2))
    return 1 if result.get("error") else 0


if __name__ == "__main__":
    sys.exit(main())
