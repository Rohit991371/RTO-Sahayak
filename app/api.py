"""FastAPI layer.

Endpoints:
    GET  /health              liveness + capability mode (LIVE vs MOCK per tool)
    GET  /services            catalogue for the UI service selector
    POST /ask                 text question -> grounded answer + checklist
    POST /ask/audio           audio question -> same pipeline
    POST /speak               answer text -> spoken audio (Bulbul)
    POST /feedback            thumbs up/down -> feedback table
    GET  /insights            helpdesk/admin analytics from audit views
    GET  /audit/recent        recent requests, for the Responsible AI panel

Security posture: rate limits per endpoint, request-size caps, optional API
key, schema validation on every boundary, and no PII in any persisted field.
Errors are returned as structured JSON without internal detail — stack traces
go to logs, not to callers.
"""

from __future__ import annotations

import logging
import time

from fastapi import Depends, FastAPI, File, Form, Header, HTTPException, Request, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from slowapi import Limiter, _rate_limit_exceeded_handler
from slowapi.errors import RateLimitExceeded
from slowapi.util import get_remote_address
from sqlalchemy import text as sql_text
from sqlalchemy.orm import Session

from app.config import get_settings
from app.guardrails import redact_pii
from app.models import (
    AskRequest,
    AskResponse,
    FeedbackRequest,
    FeedbackResponse,
    ServiceContext,
    SpeakRequest,
    SpeakResponse,
)
from app.orchestrator import Orchestrator
from db.session import healthcheck, session_factory
from mcp_server import tools as mcp_tools
from app.logging_setup import configure_logging

settings = get_settings()
configure_logging(settings.log_level)
logger = logging.getLogger("api")

limiter = Limiter(key_func=get_remote_address)

app = FastAPI(
    title="RTO Sahayak API",
    description=(
        "Grounded guidance for Odisha transport/RTO services. "
        "A guidance prototype — not an official government system."
    ),
    version="1.0.0",
)
app.state.limiter = limiter
app.add_exception_handler(RateLimitExceeded, _rate_limit_exceeded_handler)

# Streamlit runs on a different port, so CORS is required. Restricted to
# localhost origins: this is a demo app, and a wildcard would be a needless
# hole given the API has no auth by default.
app.add_middleware(
    CORSMiddleware,
    allow_origins=[
        "http://localhost:8501", "http://127.0.0.1:8501",
        "http://localhost:3000", "http://ui:8501",
    ],
    allow_credentials=False,
    allow_methods=["GET", "POST"],
    allow_headers=["*"],
)

_orchestrator: Orchestrator | None = None


def get_backend_():
    from app.backend import get_backend

    return get_backend(settings)


def get_orchestrator() -> Orchestrator:
    global _orchestrator
    if _orchestrator is None:
        _orchestrator = Orchestrator(settings, tools=mcp_tools, backend=get_backend_())
    return _orchestrator


def get_db() -> Session:
    """Yield a session from whichever backend is active.

    The SQLite backend returns a shared connection wrapper rather than a
    per-request session, so it must not be closed here.
    """
    backend = get_backend_()
    db = backend.session()
    try:
        yield db
    finally:
        if getattr(backend, "name", "").startswith("postgres"):
            db.close()


async def require_api_key(x_api_key: str | None = Header(default=None)) -> None:
    """Optional shared-secret auth.

    Off by default so the demo runs with zero setup; on when API_KEY_REQUIRED
    is set, which is what a deployed instance would do. Constant-time compare
    because a plain == on a secret is a timing oracle.
    """
    if not settings.api_key_required:
        return
    import secrets

    expected = settings.demo_api_key or ""
    if not expected or not x_api_key or not secrets.compare_digest(x_api_key, expected):
        raise HTTPException(status_code=401, detail="Invalid or missing X-API-Key")


@app.middleware("http")
async def add_timing_and_guard_size(request: Request, call_next):
    # Reject oversized bodies before FastAPI buffers them.
    length = request.headers.get("content-length")
    if length and length.isdigit():
        limit = settings.max_audio_bytes + 65536
        if int(length) > limit:
            return JSONResponse(
                status_code=413,
                content={"detail": f"Request body too large (limit {limit} bytes)"},
            )
    started = time.monotonic()
    response = await call_next(request)
    response.headers["X-Response-Time-ms"] = str(int((time.monotonic() - started) * 1000))
    return response


# ---------------------------------------------------------------------------
@app.get("/health", tags=["ops"])
def health() -> dict:
    backend = get_backend_()
    if backend.name.startswith("postgres"):
        db = healthcheck()
    else:
        try:
            db = {"database": "up", **backend.stats(backend.session())}
        except Exception as exc:  # noqa: BLE001 - health must never raise
            db = {"database": "down", "error": str(exc)[:200]}
    return {
        "status": "ok" if db.get("database") == "up" else "degraded",
        "backend": backend.name,
        "database": db,
        "mode": settings.mode_banner(),
        "prompt_version": settings.prompt_version,
        "models": {
            "primary": settings.primary_model,
            "fallback": settings.fallback_model,
            "embedding": settings.embedding_model if settings.embeddings_live
                         else "hash-ngram-v1 (offline)",
        },
        "disclaimer": (
            "Guidance prototype. Not an official government service. "
            "No approvals, payments, or appointment bookings."
        ),
    }


@app.get("/services", tags=["catalogue"])
@limiter.limit("30/minute")
def services(request: Request, db: Session = Depends(get_db)) -> dict:
    return {"state": "Odisha", "services": mcp_tools.get_available_services(db)}


@app.post("/ask", response_model=AskResponse, tags=["ask"])
@limiter.limit(settings.rate_limit_ask)
def ask(
    request: Request,
    payload: AskRequest,
    db: Session = Depends(get_db),
    _auth: None = Depends(require_api_key),
) -> AskResponse:
    return get_orchestrator().ask(
        db,
        query=payload.query,
        context=payload.context,
        language=payload.language,
        session_id=payload.session_id,
        want_checklist=payload.want_checklist,
        input_mode="text",
    )


@app.post("/ask/audio", response_model=AskResponse, tags=["ask"])
@limiter.limit(settings.rate_limit_audio)
async def ask_audio(
    request: Request,
    audio: UploadFile = File(..., description="WAV or MP3 recording"),
    language: str | None = Form(default=None),
    service_id: str | None = Form(default=None),
    applicant_type: str | None = Form(default=None),
    vehicle_type: str | None = Form(default=None),
    session_id: str | None = Form(default=None),
    want_checklist: bool = Form(default=True),
    db: Session = Depends(get_db),
    _auth: None = Depends(require_api_key),
) -> AskResponse:
    """Voice path. Audio -> Saaras STT -> the identical text pipeline."""
    raw = await audio.read()
    if not raw:
        raise HTTPException(status_code=400, detail="Empty audio upload")
    if len(raw) > settings.max_audio_bytes:
        raise HTTPException(
            status_code=413,
            detail=f"Audio too large ({len(raw) // 1024} KB); "
                   f"limit {settings.max_audio_bytes // 1024} KB",
        )

    ctx = ServiceContext(
        service_id=service_id or None,
        applicant_type=applicant_type or None,  # type: ignore[arg-type]
        vehicle_type=vehicle_type or None,  # type: ignore[arg-type]
    )
    return get_orchestrator().ask_from_audio(
        db, audio_bytes=raw,
        # "unknown" is accepted deliberately: it selects the low-confidence
        # mock fixture, which is how the retype-or-re-record fallback is
        # demonstrated without needing a genuinely unintelligible recording.
        language_hint=language if language in ("hi", "or", "en", "unknown") else None,
        context=ctx, session_id=session_id, want_checklist=want_checklist,
        filename=audio.filename or "audio.wav",
    )


@app.post("/speak", response_model=SpeakResponse, tags=["voice"])
@limiter.limit(settings.rate_limit_speak)
def speak(
    request: Request,
    payload: SpeakRequest,
    db: Session = Depends(get_db),
    _auth: None = Depends(require_api_key),
) -> SpeakResponse:
    audio_b64, mime, is_mock, message = get_orchestrator().speak(
        payload.text, language=payload.language, session=db,
        request_id=payload.request_id,
    )
    if not audio_b64:
        raise HTTPException(status_code=502, detail=message or "Speech synthesis failed")
    return SpeakResponse(
        audio_base64=audio_b64, mime_type=mime, language=payload.language,
        is_mock=is_mock, message=message,
    )


@app.post("/vision/read", tags=["vision"])
@limiter.limit(settings.rate_limit_vision)
async def vision_read(
    request: Request,
    document: UploadFile = File(..., description="PDF, PNG or JPEG"),
    redact: bool = Form(default=True),
    _auth: None = Depends(require_api_key),
) -> dict:
    """Digitise a document with Sarvam Vision.

    PDFs over 10 pages are split automatically — Sarvam Document AI returns
    400 invalid_request_error above that and the cap is not raised by plan tier.

    Rate-limited more tightly than other endpoints because digitisation is
    billed per page. Extracted text is PII-redacted by default: an uploaded RC
    or licence contains exactly the identifiers that must not reach logs.
    """
    raw = await document.read()
    if not raw:
        raise HTTPException(status_code=400, detail="Empty upload")
    if len(raw) > settings.vision_max_file_bytes:
        raise HTTPException(
            status_code=413,
            detail=(
                f"File is {len(raw) // (1024 * 1024)} MB; Sarvam Vision's limit "
                f"is {settings.vision_max_file_bytes // (1024 * 1024)} MB"
            ),
        )
    result = mcp_tools.digitise_document(
        raw, filename=document.filename or "document.pdf",
        redact=redact, settings=settings,
    )
    if not result.get("ok"):
        raise HTTPException(status_code=422, detail=result.get("error", "unreadable"))
    return result


@app.post("/feedback", response_model=FeedbackResponse, tags=["feedback"])
@limiter.limit(settings.rate_limit_feedback)
def feedback(
    request: Request,
    payload: FeedbackRequest,
    db: Session = Depends(get_db),
) -> FeedbackResponse:
    """Persist a thumbs up/down against the audit row.

    UPSERT on request_id so a citizen changing their mind updates the vote
    rather than double-counting. Free-text comments are PII-redacted before
    insert — a comment field is exactly where someone pastes a licence number.
    """
    comment = redact_pii(payload.comment).text if payload.comment else None

    ok = get_backend_().save_feedback(
        db, payload.request_id, payload.rating, payload.reason_code, comment
    )
    if not ok:
        raise HTTPException(status_code=404, detail="Unknown request_id")

    logger.info("feedback %s rating=%+d reason=%s",
                payload.request_id, payload.rating, payload.reason_code)
    return FeedbackResponse(
        ok=True, request_id=payload.request_id,
        message="Thank you — your feedback helps improve this service.",
    )


@app.get("/insights", tags=["insights"])
@limiter.limit("20/minute")
def insights(request: Request, db: Session = Depends(get_db)) -> dict:
    """Helpdesk/Admin Insights module, served from the SQL views (Postgres) or
    their equivalent queries (SQLite)."""
    return get_backend_().insights(db)


@app.get("/audit/recent", tags=["insights"])
@limiter.limit("20/minute")
def audit_recent(
    request: Request, limit: int = 20, db: Session = Depends(get_db)
) -> dict:
    limit = max(1, min(limit, 100))
    return {"requests": get_backend_().recent_audit(db, limit)}


@app.exception_handler(Exception)
async def unhandled(request: Request, exc: Exception) -> JSONResponse:
    # Internal detail stays in the log; callers get a stable shape.
    logger.exception("unhandled error on %s %s", request.method, request.url.path)
    return JSONResponse(
        status_code=500,
        content={
            "detail": "Internal error. Please try again.",
            "hint": "If this persists, use parivahan.gov.in directly.",
        },
    )
