"""Orchestration layer.

Owns the pipeline and the audit trail. Calls the MCP tool layer for retrieval,
checklist, STT and TTS — it does not import a vendor SDK, and it does not
build SQL. That separation is what lets the voice vendor or the retrieval
backend be swapped without touching this file.

Pipeline order (each step's position is deliberate):

    1. shape check        cheapest rejection first
    2. PII redaction      before ANY text leaves the process
    3. injection screen   on redacted text
    4. scope check        refuse off-domain before spending a retrieval
    5. language detect    on redacted text
    6. intent route       -> service_id + field_group filters
    7. disambiguate       ask rather than guess, and stop here if so
    8. retrieve           hybrid, metadata pre-filtered
    9. confidence gate    refuse below min_fused_score
   10. generate           grounded, schema-validated
   11. verify citations   drop fabricated chunk_ids
   12. extract checklist  from the record, never from the model
   13. caveats            source date, conflicts, guidance-only
   14. audit              written on EVERY path, including refusals

Every exit path writes exactly one audit row. A refusal that isn't logged is
a metric that lies.
"""

from __future__ import annotations

import logging
import time
import uuid
from dataclasses import dataclass, field

from sqlalchemy import text as sql_text
from sqlalchemy.orm import Session

from app.checklist import checklist_from_chunks, render_checklist_text
from app.config import Settings, get_settings
from app.guardrails import (
    check_scope,
    detect_language,
    fence_untrusted,
    redact_pii,
    response_language,
    route_intent,
    screen_injection,
)
from app.llm import LLMClient
from app.logging_setup import log_step
from app.models import (
    AskResponse,
    Citation,
    DocumentChecklist,
    GroundedAnswer,
    ServiceContext,
    SourceRef,
)
from app.prompts import get_prompt_module

logger = logging.getLogger(__name__)

DISCLAIMER = (
    "This is an AI guidance prototype, not an official government service. "
    "It cannot approve applications, accept payments, or book real "
    "appointments. Always confirm details on sarathi.parivahan.gov.in "
    "(licences) or parivahan.gov.in (vehicles) before visiting an RTO."
)

REFUSAL_TEXT = {
    "no_context": {
        "en": ("I don't have reliable information about that in my current "
               "sources. My dataset covers 9 Odisha transport services: "
               "learner's licence, driving licence (new/renewal/address "
               "change), vehicle ownership transfer, RC address change, "
               "duplicate RC, NOC, and fitness certificate renewal. "
               "Could you rephrase, or pick a service from the list?"),
        "hi": ("मेरे वर्तमान स्रोतों में इसकी विश्वसनीय जानकारी नहीं है। "
               "मेरे पास ओडिशा की 9 परिवहन सेवाओं की जानकारी है — "
               "लर्निंग लाइसेंस, ड्राइविंग लाइसेंस, ownership transfer, "
               "RC address change, duplicate RC, NOC और fitness certificate। "
               "कृपया दूसरे शब्दों में पूछें या सूची से सेवा चुनें।"),
        "or": ("ମୋର ବର୍ତ୍ତମାନ ସୂତ୍ରରେ ଏହି ବିଷୟରେ ନିର୍ଭରଯୋଗ୍ୟ ସୂଚନା ନାହିଁ। "
               "ମୋ ପାଖରେ ଓଡ଼ିଶାର 9ଟି ପରିବହନ ସେବାର ସୂଚନା ଅଛି। "
               "ଦୟାକରି ଅନ୍ୟ ଭାବରେ ପଚାରନ୍ତୁ କିମ୍ବା ତାଲିକାରୁ ଚୟନ କରନ୍ତୁ।"),
    },
    "injection": {
        "en": ("I can only answer questions about Odisha transport and RTO "
               "services. Please ask me about a service — for example "
               "\"what documents do I need to transfer my bike's ownership?\""),
        "hi": ("मैं केवल ओडिशा परिवहन और RTO सेवाओं के बारे में उत्तर दे सकता हूँ। "
               "कृपया किसी सेवा के बारे में पूछें।"),
        "or": ("ମୁଁ କେବଳ ଓଡ଼ିଶା ପରିବହନ ଓ RTO ସେବା ବିଷୟରେ ଉତ୍ତର ଦେଇପାରିବି।"),
    },
}


@dataclass
class PipelineTrace:
    """Per-request state. Assembled as the pipeline runs, then written as one
    audit row — so a refusal at step 4 still records what happened at 1-3."""

    request_id: str
    session_id: str | None = None
    input_mode: str = "text"
    query_redacted: str = ""
    detected_language: str = "unknown"
    language_source: str = "detector"
    stt_confidence: float | None = None
    pii_types: list[str] = field(default_factory=list)
    resolved_service_id: str | None = None
    metadata_filters: dict = field(default_factory=dict)
    retrieved_chunk_ids: list[int] = field(default_factory=list)
    retrieval_scores: dict = field(default_factory=dict)
    top_score: float | None = None
    prompt_version: str | None = None
    model_used: str | None = None
    model_fallback_used: bool = False
    answer_text: str | None = None
    checklist_json: dict | None = None
    citations: list[dict] = field(default_factory=list)
    outcome: str = "error"
    guardrail_flags: list[str] = field(default_factory=list)
    validation_passed: bool = True
    latency_ms: int | None = None
    tokens_in: int = 0
    tokens_out: int = 0
    voice_output_used: bool = False
    error_detail: str | None = None


AUDIT_INSERT = sql_text(
    """
    INSERT INTO audit_log (
        request_id, session_id, input_mode, query_redacted, detected_language,
        language_source, stt_confidence, pii_types_found, resolved_service_id,
        metadata_filters, retrieved_chunk_ids, retrieval_scores, top_score,
        prompt_version, model_used, model_fallback_used, answer_text,
        checklist_returned, citations, outcome, guardrail_flags,
        validation_passed, latency_ms, tokens_in, tokens_out,
        voice_output_used, error_detail
    ) VALUES (
        CAST(:request_id AS uuid), :session_id, :input_mode, :query_redacted,
        :detected_language, :language_source, :stt_confidence,
        CAST(:pii_types AS text[]), :resolved_service_id,
        CAST(:metadata_filters AS jsonb), CAST(:chunk_ids AS bigint[]),
        CAST(:retrieval_scores AS jsonb), :top_score, :prompt_version,
        :model_used, :model_fallback_used, :answer_text,
        CAST(:checklist AS jsonb), CAST(:citations AS jsonb), :outcome,
        CAST(:guardrail_flags AS text[]), :validation_passed, :latency_ms,
        :tokens_in, :tokens_out, :voice_output_used, :error_detail
    )
    """
)


def write_audit(session: Session, trace: PipelineTrace) -> None:
    """Persist the trace to Postgres. Never raises — a logging failure must not
    turn a successful answer into a 500.

    The SQLite path uses LocalRetriever.write_audit instead; both are reached
    uniformly through backend.write_audit().
    """
    import json

    try:
        session.execute(
            AUDIT_INSERT,
            {
                "request_id": trace.request_id,
                "session_id": trace.session_id,
                "input_mode": trace.input_mode,
                # Truncated: the column is unbounded but a 100 KB pasted blob
                # in an audit row is a storage problem, not evidence.
                "query_redacted": (trace.query_redacted or "")[:2000],
                "detected_language": trace.detected_language,
                "language_source": trace.language_source,
                "stt_confidence": trace.stt_confidence,
                "pii_types": trace.pii_types or [],
                "resolved_service_id": trace.resolved_service_id,
                "metadata_filters": json.dumps(trace.metadata_filters, default=str),
                "chunk_ids": trace.retrieved_chunk_ids or [],
                "retrieval_scores": json.dumps(trace.retrieval_scores, default=str),
                "top_score": trace.top_score,
                "prompt_version": trace.prompt_version,
                "model_used": trace.model_used,
                "model_fallback_used": trace.model_fallback_used,
                "answer_text": (trace.answer_text or "")[:8000] or None,
                "checklist": json.dumps(trace.checklist_json, default=str)
                if trace.checklist_json else None,
                "citations": json.dumps(trace.citations, default=str),
                "outcome": trace.outcome,
                "guardrail_flags": trace.guardrail_flags or [],
                "validation_passed": trace.validation_passed,
                "latency_ms": trace.latency_ms,
                "tokens_in": trace.tokens_in,
                "tokens_out": trace.tokens_out,
                "voice_output_used": trace.voice_output_used,
                "error_detail": (trace.error_detail or "")[:1000] or None,
            },
        )
        session.commit()
    except Exception as exc:  # noqa: BLE001
        logger.error("audit write failed for %s: %s", trace.request_id, exc)
        session.rollback()


def source_date_caveat(chunks: list, today=None) -> str | None:
    """Staleness caveat driven by the oldest source_date in the answer."""
    import datetime as dt

    if not chunks:
        return None
    today = today or dt.date.today()
    oldest = min(c.source_date for c in chunks)
    age_days = (today - oldest).days
    if age_days > 365:
        return (
            f"Source information is from {oldest.isoformat()} "
            f"({age_days // 30} months old). Fees and procedures may have "
            "changed — verify on the official portal."
        )
    if age_days > 90:
        return (
            f"Source information is from {oldest.isoformat()}. "
            "Confirm current fees on the official portal."
        )
    return f"Source information as of {oldest.isoformat()}."


class Orchestrator:
    def __init__(self, settings: Settings | None = None, tools=None, backend=None) -> None:
        self.settings = settings or get_settings()
        self.llm = LLMClient(self.settings)
        # Injected so the API can pass the MCP client and tests can pass a
        # stub. Falls back to the in-process tool implementations.
        if tools is None:
            from mcp_server import tools as default_tools

            tools = default_tools
        self.tools = tools
        if backend is None:
            from app.backend import get_backend

            backend = get_backend(self.settings)
        self.backend = backend

    def _audit(self, session: Session, trace: PipelineTrace) -> None:
        """Write via the backend so Postgres and SQLite share one call site."""
        try:
            self.backend.write_audit(session, trace)
        except Exception as exc:  # noqa: BLE001
            logger.error("audit write failed for %s: %s", trace.request_id, exc)

    # ---------------------------------------------------------------- ask
    def ask(
        self,
        session: Session,
        *,
        query: str,
        context: ServiceContext | None = None,
        language: str | None = None,
        session_id: str | None = None,
        want_checklist: bool = True,
        input_mode: str = "text",
        stt_confidence: float | None = None,
        stt_language: str | None = None,
    ) -> AskResponse:
        started = time.monotonic()
        context = context or ServiceContext()
        trace = PipelineTrace(
            request_id=str(uuid.uuid4()),
            session_id=session_id,
            input_mode=input_mode,
            stt_confidence=stt_confidence,
        )

        logger.info("[%s] ask() started  mode=%s  query_chars=%d",
                    trace.request_id[:8], input_mode, len(query or ""))

        def finish(resp: AskResponse) -> AskResponse:
            trace.latency_ms = int((time.monotonic() - started) * 1000)
            resp.latency_ms = trace.latency_ms
            resp.request_id = trace.request_id
            resp.mode = self.settings.mode_banner()
            with log_step("audit_write", trace.request_id):
                self._audit(session, trace)
            logger.info(
                "[%s] ask() finished  outcome=%-24s total=%dms  service=%s",
                trace.request_id[:8], resp.outcome, trace.latency_ms,
                trace.resolved_service_id,
            )
            return resp

        rid = trace.request_id
        try:
            # -------- 2. PII redaction (before anything leaves the process) --
            with log_step("pii_redaction", rid):
                red = redact_pii(query)
                trace.query_redacted = red.text
                trace.pii_types = red.types_found
                if red.had_pii:
                    trace.guardrail_flags.append("pii_redacted")
                safe_query = red.text

            # -------- 3. injection screen --------
            with log_step("injection_screen", rid):
                screen = screen_injection(safe_query)
                if screen.flags:
                    trace.guardrail_flags.extend(screen.flags)
                safe_query = screen.sanitized or safe_query

            # -------- 5. language (needed even for refusals) --------
            with log_step("language_detect", rid):
                lang = detect_language(
                    safe_query,
                    user_selected=(stt_language or language) if (stt_language or language) else None,
                )
                trace.detected_language = lang.language
                trace.language_source = "stt" if stt_language else lang.source
                reply_lang = response_language(lang.language)

            if screen.block:
                trace.outcome = "refused_injection"
                msg = REFUSAL_TEXT["injection"].get(reply_lang, REFUSAL_TEXT["injection"]["en"])
                trace.answer_text = msg
                return finish(AskResponse(
                    request_id=trace.request_id, outcome="refused_injection",
                    answer=msg, detected_language=lang.language, input_mode=input_mode,
                    disclaimer=DISCLAIMER, guardrail_flags=trace.guardrail_flags,
                    pii_redacted=trace.pii_types,
                ))

            # -------- 4. scope --------
            with log_step("scope_check", rid):
                scope = check_scope(safe_query)
            if not scope.in_scope:
                trace.guardrail_flags.extend(scope.flags)
                trace.outcome = "refused_out_of_scope"
                trace.answer_text = scope.reason
                return finish(AskResponse(
                    request_id=trace.request_id, outcome="refused_out_of_scope",
                    answer=scope.reason or "Out of scope.",
                    detected_language=lang.language, input_mode=input_mode,
                    disclaimer=DISCLAIMER, guardrail_flags=trace.guardrail_flags,
                    pii_redacted=trace.pii_types,
                ))

            # -------- 6. intent routing --------
            with log_step("intent_routing", rid):
                intent = route_intent(safe_query, explicit_service_id=context.service_id)
                trace.resolved_service_id = intent.service_id

            # -------- 7. disambiguation: ask, don't guess --------
            if intent.needs_disambiguation and not context.service_id:
                trace.outcome = "refused_low_confidence"
                trace.guardrail_flags.append("disambiguation_requested")
                q = intent.disambiguation_question or "Which service do you mean?"
                trace.answer_text = q
                return finish(AskResponse(
                    request_id=trace.request_id, outcome="refused_low_confidence",
                    answer=q, detected_language=lang.language, input_mode=input_mode,
                    disclaimer=DISCLAIMER, needs_disambiguation=True,
                    disambiguation_question=intent.disambiguation_question,
                    disambiguation_options=intent.disambiguation_options,
                    guardrail_flags=trace.guardrail_flags, pii_redacted=trace.pii_types,
                ))

            # -------- 8. retrieval via MCP tool --------
            field_groups = context.field_group and [context.field_group] or intent.field_groups
            with log_step("retrieval", rid, service=intent.service_id, fields=field_groups):
                retrieval = self.tools.retrieve_service_chunks(
                    session,
                    query=safe_query,
                    state=context.state,
                    service_id=intent.service_id or context.service_id,
                    service_ids=intent.candidate_service_ids or None,
                    applicant_type=context.applicant_type,
                    vehicle_type=context.vehicle_type,
                    field_groups=field_groups or None,
                    settings=self.settings,
                )
                chunks = retrieval.chunks
                trace.metadata_filters = retrieval.filters_applied
                trace.retrieved_chunk_ids = [c.chunk_id for c in chunks]
                trace.top_score = retrieval.top_score
                trace.retrieval_scores = {
                    "dense_hits": retrieval.dense_hits,
                    "sparse_hits": retrieval.sparse_hits,
                    "top_fused": round(retrieval.top_score, 6),
                    "mode": retrieval.mode,
                }
                if retrieval.degraded:
                    trace.guardrail_flags.append("retrieval_degraded")

            # Widening retry: a field_group filter that matched nothing is
            # worse than no filter. Retry unfiltered once before refusing.
            if not chunks and field_groups:
                logger.info("no chunks under field filter %s; widening", field_groups)
                with log_step("retrieval_widened", rid):
                    retrieval = self.tools.retrieve_service_chunks(
                        session, query=safe_query, state=context.state,
                        service_id=intent.service_id or context.service_id,
                        service_ids=intent.candidate_service_ids or None,
                        settings=self.settings,
                    )
                    chunks = retrieval.chunks
                    trace.retrieved_chunk_ids = [c.chunk_id for c in chunks]
                    trace.top_score = retrieval.top_score
                    trace.guardrail_flags.append("filter_widened")

            # -------- 9. confidence gate --------
            if not chunks:
                trace.outcome = "refused_no_context"
                msg = REFUSAL_TEXT["no_context"].get(reply_lang, REFUSAL_TEXT["no_context"]["en"])
                trace.answer_text = msg
                return finish(AskResponse(
                    request_id=trace.request_id, outcome="refused_no_context",
                    answer=msg, detected_language=lang.language, input_mode=input_mode,
                    disclaimer=DISCLAIMER, guardrail_flags=trace.guardrail_flags,
                    pii_redacted=trace.pii_types, retrieval_mode=retrieval.mode,
                    top_score=0.0,
                ))

            if retrieval.top_score < self.settings.min_fused_score:
                trace.outcome = "refused_low_confidence"
                trace.guardrail_flags.append("below_score_threshold")
                msg = REFUSAL_TEXT["no_context"].get(reply_lang, REFUSAL_TEXT["no_context"]["en"])
                trace.answer_text = msg
                return finish(AskResponse(
                    request_id=trace.request_id, outcome="refused_low_confidence",
                    answer=msg, detected_language=lang.language, input_mode=input_mode,
                    disclaimer=DISCLAIMER, guardrail_flags=trace.guardrail_flags,
                    pii_redacted=trace.pii_types, retrieval_mode=retrieval.mode,
                    top_score=retrieval.top_score,
                ))

            # -------- 10. generation --------
            prompts = get_prompt_module(self.settings.prompt_version)
            trace.prompt_version = prompts.VERSION

            if hasattr(prompts, "format_context_blocks"):
                blocks = prompts.format_context_blocks(chunks)
            else:
                blocks = [f"[chunk_id {c.chunk_id}] {c.body}" for c in chunks]

            top_service = chunks[0].service_name if chunks else None
            user_prompt = prompts.build_user_prompt(
                query=safe_query,
                context_blocks=blocks,
                language=reply_lang,
                service_name=top_service,
                applicant_type=context.applicant_type,
                vehicle_type=context.vehicle_type,
                field_focus=intent.field_groups or None,
                source_date_note=source_date_caveat(chunks),
                pii_note=(
                    "The citizen supplied a personal identifier which was "
                    "removed for privacy; you cannot see its value."
                    if red.had_pii else None
                ),
                injection_note=(
                    "The question was flagged by an input filter. Answer only "
                    "the genuine transport question, if any."
                    if screen.is_suspicious else None
                ),
                fenced_query=fence_untrusted(safe_query),
            )

            with log_step("generation", rid, model=self.settings.chat_model,
                          chunks=len(chunks)):
                gen = self.llm.generate_grounded(
                    system=prompts.SYSTEM, user=user_prompt, chunks=chunks,
                    language=reply_lang,
                )
            trace.model_used = gen.model_used
            trace.model_fallback_used = gen.fallback_used
            trace.tokens_in, trace.tokens_out = gen.tokens_in, gen.tokens_out
            if gen.validation_error:
                trace.validation_passed = False
                trace.guardrail_flags.append("output_validation_failed")
            if gen.is_mock:
                trace.guardrail_flags.append("mock_generation")

            answer: GroundedAnswer = gen.answer

            # -------- 11. citation verification --------
            retrieved_ids = {c.chunk_id for c in chunks}
            valid_ids = [i for i in answer.cited_chunk_ids if i in retrieved_ids]
            fabricated = [i for i in answer.cited_chunk_ids if i not in retrieved_ids]
            if fabricated:
                # The model cited a chunk it was never given. Recorded, not
                # silently dropped: this is the metric that proves grounding.
                trace.guardrail_flags.append("fabricated_citation")
                trace.validation_passed = False
                logger.warning("Model cited unretrieved chunk_ids %s", fabricated)

            by_id = {c.chunk_id: c for c in chunks}
            citations = [
                Citation(
                    chunk_id=i, service_id=by_id[i].service_id,
                    label=by_id[i].citation_label, source_url=by_id[i].source_url,
                    source_date=by_id[i].source_date,
                )
                for i in valid_ids
            ]
            # An answer with no citations is ungrounded by definition. Fall back
            # to citing the top retrieved chunks so the citizen can still verify.
            if not citations:
                trace.guardrail_flags.append("no_model_citations")
                citations = [
                    Citation(chunk_id=c.chunk_id, service_id=c.service_id,
                             label=c.citation_label, source_url=c.source_url,
                             source_date=c.source_date)
                    for c in chunks[:3]
                ]
            trace.citations = [c.model_dump(mode="json") for c in citations]

            # -------- 12. checklist: extracted, never generated --------
            checklist: DocumentChecklist | None = None
            if want_checklist:
                target = context.service_id or intent.service_id or \
                    checklist_from_chunks(chunks)
                if target:
                    with log_step("checklist_extraction", rid, service=target):
                        checklist = self.tools.build_document_checklist(
                            session, service_id=target, language=reply_lang,
                            annotate=self.llm.is_live, llm=self.llm,
                            settings=self.settings,
                        )
                        if checklist:
                            trace.checklist_json = checklist.model_dump(mode="json")
                            if checklist.dropped_hallucinated_items:
                                trace.guardrail_flags.append("checklist_items_dropped")

            # -------- 13. caveats --------
            caveats: list[str] = []
            date_note = source_date_caveat(chunks)
            if date_note:
                caveats.append(date_note)

            warns = self.tools.get_service_warnings(
                session, [c.service_id for c in chunks]
            )
            for w in warns:
                caveats.append(w)

            if answer.confidence == "low":
                caveats.append(
                    "Confidence is low — the sources only partly cover this "
                    "question. Please verify on the official portal."
                )
            if gen.is_mock:
                caveats.append(
                    "Generated in offline mode (no LLM key configured): the "
                    "answer is assembled directly from source records, so it "
                    "is accurate but less conversational."
                )
            if fabricated:
                caveats.append(
                    "Some model-supplied references could not be verified and "
                    "were removed."
                )

            trace.answer_text = answer.answer
            trace.outcome = "answered"
            if not trace.resolved_service_id:
                trace.resolved_service_id = chunks[0].service_id

            sources = []
            seen: set[str] = set()
            for c in chunks:
                if c.service_id in seen:
                    continue
                seen.add(c.service_id)
                sources.append(SourceRef(
                    label=c.service_name, service_id=c.service_id,
                    source_url=c.source_url, source_date=c.source_date,
                    source_type=c.source_type,
                ))

            return finish(AskResponse(
                request_id=trace.request_id, outcome="answered",
                answer=answer.answer, checklist=checklist, citations=citations,
                sources=sources, resolved_service_id=trace.resolved_service_id,
                detected_language=lang.language, input_mode=input_mode,
                disclaimer=DISCLAIMER, caveats=caveats,
                needs_disambiguation=answer.needs_disambiguation,
                disambiguation_question=answer.disambiguation_question,
                disambiguation_options=answer.disambiguation_options,
                prompt_version=trace.prompt_version, model_used=gen.model_used,
                model_fallback_used=gen.fallback_used, retrieval_mode=retrieval.mode,
                top_score=round(retrieval.top_score, 6),
                pii_redacted=trace.pii_types, guardrail_flags=trace.guardrail_flags,
            ))

        except Exception as exc:  # noqa: BLE001
            logger.exception("pipeline error on %s", trace.request_id)
            trace.outcome = "error"
            trace.error_detail = f"{type(exc).__name__}: {exc}"
            return finish(AskResponse(
                request_id=trace.request_id, outcome="error",
                answer=(
                    "Something went wrong while preparing your answer. Please "
                    "try again. If it keeps happening, use the official portal "
                    "at parivahan.gov.in."
                ),
                detected_language=trace.detected_language, input_mode=input_mode,
                disclaimer=DISCLAIMER, guardrail_flags=trace.guardrail_flags,
            ))

    # -------------------------------------------------------------- voice
    def ask_from_audio(
        self, session: Session, *, audio_bytes: bytes, language_hint: str | None = None,
        context: ServiceContext | None = None, session_id: str | None = None,
        want_checklist: bool = True, filename: str = "audio.wav",
    ) -> AskResponse:
        """Voice path: STT via MCP tool, then the identical text pipeline.

        A failed or low-confidence transcription never proceeds to retrieval —
        answering a misheard question confidently is worse than asking again.
        """
        voice_rid = str(uuid.uuid4())
        with log_step("speech_to_text", voice_rid, bytes=len(audio_bytes or b"")):
            stt = self.tools.speech_to_text(
                audio_bytes, language_hint=language_hint, filename=filename,
                settings=self.settings,
            )
        logger.info(
            "[%s] STT result  lang=%s confidence=%.2f low_confidence=%s mock=%s",
            voice_rid[:8], stt.detected_language, stt.confidence,
            stt.low_confidence, stt.is_mock,
        )

        if stt.low_confidence or not stt.transcript.strip():
            request_id = str(uuid.uuid4())
            trace = PipelineTrace(
                request_id=request_id, session_id=session_id, input_mode="voice",
                query_redacted="(voice input not understood)",
                detected_language=stt.detected_language,
                language_source="stt", stt_confidence=stt.confidence,
                outcome="refused_low_confidence",
                guardrail_flags=["stt_low_confidence"],
                answer_text=stt.message, latency_ms=0,
            )
            self._audit(session, trace)
            return AskResponse(
                request_id=request_id, outcome="refused_low_confidence",
                answer=stt.message or (
                    "I could not understand the recording. Please type your "
                    "question or record again."
                ),
                detected_language=stt.detected_language, input_mode="voice",
                disclaimer=DISCLAIMER,
                caveats=[f"Speech recognition confidence: {stt.confidence:.0%} "
                         f"(minimum {self.settings.stt_confidence_threshold:.0%})"],
                guardrail_flags=["stt_low_confidence"],
                mode=self.settings.mode_banner(),
            )

        resp = self.ask(
            session, query=stt.transcript, context=context,
            session_id=session_id, want_checklist=want_checklist,
            input_mode="voice", stt_confidence=stt.confidence,
            stt_language=stt.detected_language if stt.detected_language != "unknown" else None,
        )
        # Show the citizen what was heard: if STT misheard, they can see why
        # the answer looks wrong instead of blaming the retrieval.
        resp.caveats.insert(
            0,
            f"Heard: \"{stt.transcript}\""
            + (" (mock transcription)" if stt.is_mock else ""),
        )
        return resp

    def speak(
        self, text: str, *, language: str = "en", session: Session | None = None,
        request_id: str | None = None,
    ) -> tuple[str, str, bool, str | None]:
        with log_step("text_to_speech", request_id or "", chars=len(text or "")):
            audio_b64, mime, is_mock, message = self.tools.text_to_speech(
                text, language=language, settings=self.settings
            )
        logger.info(
            "[%s] TTS result  mock=%s bytes=%d  %s",
            (request_id or "")[:8], is_mock, len(audio_b64) * 3 // 4, message or "",
        )
        if session is not None and request_id:
            try:
                self.backend.mark_voice_output(session, request_id)
            except Exception as exc:  # noqa: BLE001
                logger.warning("could not flag voice_output_used: %s", exc)
        return audio_b64, mime, is_mock, message

    def speak_answer(
        self, response: AskResponse, *, session: Session | None = None
    ) -> tuple[str, str, bool, str | None]:
        """Speak the answer plus the checklist. The checklist is the part a
        citizen most needs read aloud, so it is included rather than left
        visual-only."""
        parts = [response.answer]
        if response.checklist:
            parts.append(render_checklist_text(
                response.checklist, response.detected_language
            ))
        return self.speak(
            "\n\n".join(parts),
            language=response_language(response.detected_language),
            session=session, request_id=response.request_id,
        )
