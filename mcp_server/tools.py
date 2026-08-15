"""MCP tool implementations.

Four tools, each independently callable and each with a single
responsibility:

    retrieve_service_chunks   hybrid retrieval with metadata pre-filtering
    build_document_checklist  extract documents verbatim from the record
    speech_to_text            Saaras STT
    text_to_speech            Bulbul TTS

These are the *implementations*. server.py exposes them over the MCP stdio
protocol as real tools with JSON schemas. The orchestrator calls this module
through an injected `tools` reference, so it can be pointed at either the
in-process functions (fast, used by the API) or an MCP client (used to prove
the protocol path works) without changing orchestration code.

The point of the indirection: voice vendor and retrieval backend are both
swappable at this boundary. Nothing above this layer imports httpx, the Sarvam
URL, or SQL.
"""

from __future__ import annotations

import logging

from sqlalchemy.orm import Session

from app.checklist import build_checklist
from app.config import Settings, get_settings
from app.models import DocumentChecklist, TranscriptionResult
from app.prompts import v2 as prompts_v2
from app.retrieval import (
    RetrievalFilters,
    RetrievalResult,
    get_service_record,
    hybrid_search,
    list_services,
)
from app.voice import get_stt, get_tts

logger = logging.getLogger(__name__)


# ===========================================================================
# Tool 1: retrieval
# ===========================================================================
def retrieve_service_chunks(
    session: Session,
    *,
    query: str,
    state: str | None = "Odisha",
    service_id: str | None = None,
    service_ids: list[str] | None = None,
    applicant_type: str | None = None,
    vehicle_type: str | None = None,
    field_groups: list[str] | None = None,
    top_k: int | None = None,
    mode: str = "hybrid_rrf",
    settings: Settings | None = None,
) -> RetrievalResult:
    """Hybrid dense+sparse retrieval with metadata pre-filtering.

    `mode` is exposed so the eval harness can request dense_only / sparse_only
    against the same filters — that comparison is the evidence behind the
    hybrid design claim.
    """
    settings = settings or get_settings()
    filters = RetrievalFilters(
        state=state,
        service_id=service_id,
        service_ids=service_ids if not service_id else None,
        applicant_type=applicant_type,
        vehicle_type=vehicle_type,
        field_groups=field_groups,
    )
    # Routed through the backend so the same tool works against Postgres+HNSW
    # or the local SQLite path without the caller knowing which.
    from app.backend import get_backend
    from app.embeddings import get_embedder

    backend = get_backend(settings)
    result = backend.search(
        session, query, filters, settings=settings,
        embedder=get_embedder(settings), top_k=top_k, mode=mode,
    )
    logger.info(
        "retrieve: q=%r filters=%s -> %d chunks (dense=%d sparse=%d top=%.5f)",
        query[:60], filters.as_audit_dict(), len(result.chunks),
        result.dense_hits, result.sparse_hits, result.top_score,
    )
    return result


# ===========================================================================
# Tool 2: checklist
# ===========================================================================
def build_document_checklist(
    session: Session,
    *,
    service_id: str,
    language: str = "en",
    annotate: bool = False,
    llm=None,
    settings: Settings | None = None,
) -> DocumentChecklist | None:
    """Extract the document checklist for a service.

    The documents come from `services.documents_required` — the structured
    record — not from retrieved chunks and not from the LLM. When `annotate` is
    on, the LLM may add short notes and conditional flags; build_checklist then
    validates every returned string against the source and drops anything that
    does not match. The output set always equals the source set.
    """
    settings = settings or get_settings()
    from app.backend import get_backend

    record = get_backend(settings).get_service_record(session, service_id)
    if not record:
        logger.warning("checklist requested for unknown service_id %r", service_id)
        return None
    if not record.get("documents_required"):
        logger.info("service %s has no documents_required", service_id)
        return None

    annotations: list[dict] | None = None
    if annotate and llm is not None and getattr(llm, "is_live", False):
        try:
            annotations = llm.annotate_checklist(
                system=prompts_v2.CHECKLIST_ANNOTATE_SYSTEM,
                user=prompts_v2.build_checklist_prompt(
                    service_name=record["service_name"],
                    documents=record["documents_required"],
                    language=language,
                ),
                documents=record["documents_required"],
            )
        except Exception as exc:  # noqa: BLE001
            # Annotation is a nicety. Its failure must not cost the citizen
            # their checklist.
            logger.warning("annotation failed for %s: %s", service_id, exc)
            annotations = None

    checklist, validation = build_checklist(record, annotations=annotations)
    if validation.dropped:
        logger.warning(
            "checklist %s: dropped %d non-source items: %s",
            service_id, len(validation.dropped),
            [d[:60] for d in validation.dropped],
        )
    return checklist


# ===========================================================================
# Tool 3: Saaras STT
# ===========================================================================
def speech_to_text(
    audio_bytes: bytes,
    *,
    language_hint: str | None = None,
    filename: str = "audio.wav",
    settings: Settings | None = None,
) -> TranscriptionResult:
    """Transcribe audio. Returns low_confidence=True rather than guessing."""
    result = get_stt(settings or get_settings()).transcribe(
        audio_bytes, language_hint=language_hint, filename=filename
    )
    logger.info(
        "stt: %d bytes hint=%s -> lang=%s conf=%.2f low=%s mock=%s",
        len(audio_bytes or b""), language_hint, result.detected_language,
        result.confidence, result.low_confidence, result.is_mock,
    )
    return result


# ===========================================================================
# Tool 4: Bulbul TTS
# ===========================================================================
def text_to_speech(
    text: str, *, language: str = "en", settings: Settings | None = None
) -> tuple[str, str, bool, str | None]:
    """Synthesize speech. Returns (audio_base64, mime_type, is_mock, message)."""
    result = get_tts(settings or get_settings()).synthesize(text, language=language)
    logger.info(
        "tts: %d chars lang=%s -> %d b64 chars mock=%s",
        len(text or ""), language, len(result[0]), result[2],
    )
    return result


# ===========================================================================
# Supporting reads (not MCP-exposed; used by the API and UI directly)
# ===========================================================================
# ===========================================================================
# Tool 5: Sarvam Vision document digitisation
# ===========================================================================
def digitise_document(
    file_bytes: bytes,
    *,
    filename: str,
    redact: bool = True,
    settings: Settings | None = None,
) -> dict:
    """Extract text from a PDF or image with Sarvam Vision.

    Splits PDFs into <=10-page batches first: Sarvam Document AI returns
    400 invalid_request_error above that, and the cap is not raised by plan
    tier. Batches are reassembled with page numbers preserved.

    `redact` runs PII redaction over the extracted text before returning it.
    Default True because a citizen's uploaded RC contains exactly the
    identifiers that must not propagate into logs or an LLM prompt.
    """
    settings = settings or get_settings()
    from app.guardrails import redact_pii
    from app.vision import get_vision

    result = get_vision(settings).digitise_upload(file_bytes, filename=filename)

    if not result.ok:
        return {
            "ok": False, "error": result.error or "digitisation produced no pages",
            "document_name": result.document_name,
        }

    pages = []
    pii_found: set[str] = set()
    for page in result.pages:
        text = page.text
        if redact:
            red = redact_pii(text)
            text = red.text
            pii_found.update(red.types_found)
        pages.append({
            "page_number": page.page_number,
            "text": text,
            "content_format": page.content_format,
        })

    logger.info(
        "vision: %s -> %d page(s) in %d batch(es) mock=%s pii=%s",
        filename, len(pages), result.batches, result.is_mock, sorted(pii_found),
    )
    return {
        "ok": True,
        "document_name": result.document_name,
        "page_count": result.page_count,
        "batches": result.batches,
        "is_mock": result.is_mock,
        "pii_redacted": sorted(pii_found),
        "partial_warning": result.error,
        "pages": pages,
    }


# ===========================================================================
# Supporting reads (not MCP-exposed; used by the API and UI directly)
# ===========================================================================
def get_available_services(session: Session) -> list[dict]:
    from app.backend import get_backend

    return get_backend().list_services(session)


def get_service_warnings(session: Session, service_ids: list[str]) -> list[str]:
    """Data-quality caveats for the services behind an answer.

    Surfaced to the citizen because the underlying dataset genuinely
    self-contradicts on DL validity. Hiding that would make the answer look
    more authoritative than the source supports.
    """
    if not service_ids:
        return []
    from app.backend import get_backend

    backend = get_backend()
    seen: set[str] = set()
    out: list[str] = []
    for sid in dict.fromkeys(service_ids):
        record = backend.get_service_record(session, sid)
        for warning in (record or {}).get("ingest_warnings") or []:
            code = warning.get("code")
            # One message per code, not per service: the DL validity conflict
            # is flagged on both records and would otherwise print twice.
            if code in ("VALIDITY_CONFLICT", "CONDITIONAL_STEPS") and code not in seen:
                seen.add(code)
                out.append(warning.get("detail", code))
    return out
