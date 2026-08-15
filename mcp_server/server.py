"""MCP server exposing the RTO Sahayak tools over stdio.

Run standalone:
    python -m mcp_server.server

Register with an MCP client (e.g. Claude Desktop):
    {"mcpServers": {"rto-sahayak": {
        "command": "python", "args": ["-m", "mcp_server.server"],
        "cwd": "C:/hackathon"}}}

Written against MCP SDK 2.x (`MCPServer` + `@server.tool()`), which derives
each tool's JSON input schema from the function signature and its docstring —
so the annotations below are the contract, not documentation about it.

The five tools are genuinely independent. An MCP client can call
`build_document_checklist` for a service without ever calling retrieval, and
`text_to_speech` needs no database at all. That independence is the point: it
is what makes the voice vendor swappable and lets each capability be tested in
isolation.
"""

from __future__ import annotations

import base64
import logging
import sys
from typing import Annotated, Literal

from mcp.server import MCPServer
from pydantic import Field

from app.config import get_settings
from mcp_server import tools as impl

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s  %(levelname)-7s [mcp] %(message)s",
    # stdout is the MCP transport; logging there would corrupt the protocol.
    stream=sys.stderr,
)
logger = logging.getLogger("mcp_server")

server = MCPServer(
    "rto-sahayak",
    version="1.0.0",
    instructions=(
        "Grounded guidance for Odisha (India) transport and RTO services. "
        "Retrieval is restricted to a prepared dataset of 9 services. This is "
        "a guidance prototype: it cannot approve applications, take payments, "
        "book real appointments, or check live application status. Always call "
        "build_document_checklist for document lists rather than composing one "
        "from retrieved text — checklists are extracted verbatim from the "
        "structured record, and an invented document sends a citizen to the "
        "RTO with the wrong paperwork."
    ),
)

ServiceId = Literal[
    "LL_NEW", "DL_NEW", "DL_RENEWAL", "DL_CHANGE_OF_ADDRESS",
    "VEHICLE_TRANSFER_OWNERSHIP", "VEHICLE_CHANGE_OF_ADDRESS",
    "DUPLICATE_RC", "VEHICLE_NOC", "FITNESS_RENEWAL",
]
FieldGroup = Literal[
    "description", "eligibility", "documents_required", "process_steps",
    "validity", "appointment_notes", "faq", "grievance",
]
VehicleType = Literal[
    "two_wheeler", "four_wheeler", "two_wheeler_or_four_wheeler",
    "commercial_or_transport", "any",
]
ApplicantType = Literal[
    "individual", "commercial", "individual_or_commercial", "any"
]
Language = Literal["en", "hi", "or"]


def _session():
    """Backend session. Resolved per call so the server works against either
    Postgres+pgvector or the local SQLite fallback."""
    from app.backend import get_backend

    return get_backend(get_settings()).session()


# ===========================================================================
@server.tool()
def retrieve_service_chunks(
    query: Annotated[str, Field(description="The citizen's question, in English, Hindi, Odia or Hinglish.")],
    service_id: Annotated[ServiceId | None, Field(description="Restrict to one service. Omit to search all 9.")] = None,
    field_groups: Annotated[list[FieldGroup] | None, Field(description="Restrict to these sections of the record. Use ['documents_required'] for a document question, ['process_steps'] for a how-to. This is the highest-value filter.")] = None,
    vehicle_type: Annotated[VehicleType | None, Field(description="Filter by vehicle category.")] = None,
    applicant_type: Annotated[ApplicantType | None, Field(description="Filter by applicant category.")] = None,
    top_k: Annotated[int, Field(ge=1, le=20, description="Number of chunks to return.")] = 8,
    mode: Annotated[Literal["hybrid_rrf", "dense_only", "sparse_only"], Field(description="Retrieval strategy. Leave as hybrid_rrf unless running an evaluation.")] = "hybrid_rrf",
) -> dict:
    """Retrieve relevant chunks from the Odisha RTO service knowledge base.

    Hybrid search: dense vector similarity (pgvector/HNSW) plus BM25 keyword
    search, fused by reciprocal rank fusion, with metadata filters applied
    inside the SQL query rather than as post-hoc re-ranking. Returns chunks
    with fused scores and full provenance (service, section, source URL,
    source date).
    """
    session = _session()
    result = impl.retrieve_service_chunks(
        session, query=query, service_id=service_id, field_groups=field_groups,
        vehicle_type=vehicle_type, applicant_type=applicant_type,
        top_k=top_k, mode=mode, settings=get_settings(),
    )
    return {
        "ok": True,
        "mode": result.mode,
        "filters_applied": result.filters_applied,
        "dense_hits": result.dense_hits,
        "sparse_hits": result.sparse_hits,
        "top_score": round(result.top_score, 6),
        "degraded": result.degraded,
        "degraded_reason": result.degraded_reason,
        "chunks": [
            {
                "chunk_id": c.chunk_id,
                "service_id": c.service_id,
                "service_name": c.service_name,
                "field_group": c.field_group,
                "text": c.body,
                "fused_score": round(c.fused_score, 6),
                "dense_rank": c.dense_rank,
                "sparse_rank": c.sparse_rank,
                "source_url": c.source_url,
                "source_date": str(c.source_date),
            }
            for c in result.chunks
        ],
    }


@server.tool()
def build_document_checklist(
    service_id: Annotated[ServiceId, Field(description="The service to build a checklist for.")],
    language: Annotated[Language, Field(description="Language for the practical notes. Document names always stay in English so they match the real forms at the RTO counter.")] = "en",
) -> dict:
    """Get the official document checklist for a service.

    Documents are extracted VERBATIM from the structured service record — never
    generated. Any item not byte-identical to a source entry is dropped by a
    validator, and any source document omitted is re-inserted. The returned set
    therefore always equals the official set.

    Use this instead of assembling a checklist from retrieved text: a wrong
    document list means a wasted trip to the RTO.
    """
    session = _session()
    checklist = impl.build_document_checklist(
        session, service_id=service_id, language=language, annotate=False,
        settings=get_settings(),
    )
    if checklist is None:
        return {"ok": False, "error": f"no checklist available for {service_id!r}"}
    return {
        "ok": True,
        "service_id": checklist.service_id,
        "service_name": checklist.service_name,
        "extraction_verified": checklist.extraction_verified,
        "source_url": checklist.source_url,
        "source_date": str(checklist.source_date),
        "source_type": checklist.source_type,
        "items": [
            {"document": i.document, "note": i.note, "conditional": i.conditional}
            for i in checklist.items
        ],
    }


@server.tool()
def speech_to_text(
    audio_base64: Annotated[str, Field(description="Base64-encoded audio (WAV or MP3).")],
    language_hint: Annotated[Literal["hi", "or", "en", "unknown"] | None, Field(description="Expected spoken language. Pass 'unknown' to exercise the low-confidence fallback path.")] = None,
) -> dict:
    """Transcribe spoken audio using Sarvam Saaras (Hindi, Odia, English).

    Returns the transcript, detected language, and a confidence score. If
    `low_confidence` is true the transcript MUST NOT be used — ask the user to
    retype or re-record instead. Answering a misheard question confidently is
    worse than asking again.
    """
    try:
        audio = base64.b64decode(audio_base64, validate=True)
    except Exception:
        return {"ok": False, "error": "audio_base64 is not valid base64"}

    result = impl.speech_to_text(
        audio, language_hint=language_hint, settings=get_settings()
    )
    return {
        "ok": True,
        "transcript": result.transcript,
        "detected_language": result.detected_language,
        "confidence": result.confidence,
        "low_confidence": result.low_confidence,
        "is_mock": result.is_mock,
        "message": result.message,
        "usage_note": (
            "low_confidence is true — do NOT use this transcript; ask the user "
            "to retype or re-record."
            if result.low_confidence else None
        ),
    }


@server.tool()
def text_to_speech(
    text: Annotated[str, Field(max_length=2500, description="Text to speak aloud.")],
    language: Annotated[Language, Field(description="Output speech language.")] = "en",
) -> dict:
    """Synthesize spoken audio from text using Sarvam Bulbul.

    Returns base64-encoded WAV. Use to read a grounded answer or a document
    checklist aloud for citizens who prefer or need audio. The written answer
    should always be shown as well — audio is additive, never a replacement.
    """
    audio_b64, mime, is_mock, message = impl.text_to_speech(
        text, language=language, settings=get_settings()
    )
    return {
        "ok": bool(audio_b64),
        "audio_base64": audio_b64,
        "mime_type": mime,
        "is_mock": is_mock,
        "message": message,
        "bytes": len(audio_b64) * 3 // 4,
    }


@server.tool()
def digitise_document(
    file_base64: Annotated[str, Field(description="Base64-encoded PDF, PNG or JPEG.")],
    filename: Annotated[str, Field(description="Original filename, used to detect type.")] = "document.pdf",
    redact_pii: Annotated[bool, Field(description="Redact identifiers (licence, Aadhaar, vehicle reg) from the extracted text before returning. Keep true unless you have a specific reason.")] = True,
) -> dict:
    """Extract text from a document using Sarvam Vision (Document AI).

    Handles the 10-page-per-request API cap automatically: PDFs are split into
    batches of <=10 pages, digitised, and reassembled with page numbers
    preserved. Sarvam rejects larger requests with 400 invalid_request_error and
    the cap is not raised by plan tier, so splitting is mandatory rather than an
    optimisation.

    Returns per-page text. If a document only partly succeeded,
    `partial_warning` says so — do not present partial output as complete.
    """
    try:
        data = base64.b64decode(file_base64, validate=True)
    except Exception:
        return {"ok": False, "error": "file_base64 is not valid base64"}

    return impl.digitise_document(
        data, filename=filename, redact=redact_pii, settings=get_settings()
    )


@server.tool()
def list_available_services() -> dict:
    """List the transport/RTO services in the knowledge base.

    Returns each service's id, name, applicant and vehicle categories, document
    and step counts, source provenance, and any data-quality warnings found at
    ingest. Call this first to discover what can be asked about.
    """
    session = _session()
    return {
        "ok": True,
        "state": "Odisha",
        "services": impl.get_available_services(session),
    }


def main() -> None:
    logger.info(
        "RTO Sahayak MCP server starting. Mode: %s", get_settings().mode_banner()
    )
    server.run(transport="stdio")


if __name__ == "__main__":
    main()
