"""Pydantic contracts for every boundary in the system.

Three groups:
  1. Dataset ingest models  — validate the raw JSON before it reaches the DB.
  2. LLM output models      — validate what the model returns before a citizen
                              sees it. This is the anti-hallucination gate.
  3. API request/response   — validate HTTP I/O.

Nothing crosses a layer boundary as a bare dict.
"""

from __future__ import annotations

import datetime as _dt
import re
from typing import Annotated, Literal

from pydantic import BaseModel, ConfigDict, Field, StringConstraints, field_validator

# ---------------------------------------------------------------------------
# Shared literals — mirror the CHECK constraints in 001_init.sql
# ---------------------------------------------------------------------------
ApplicantType = Literal[
    "individual", "commercial", "individual_or_commercial", "any"
]
VehicleType = Literal[
    "two_wheeler",
    "four_wheeler",
    "two_wheeler_or_four_wheeler",
    "commercial_or_transport",
    "any",
]
SourceType = Literal["public_portal", "mock", "curated", "statute"]
FieldGroup = Literal[
    "description",
    "eligibility",
    "documents_required",
    "process_steps",
    "validity",
    "appointment_notes",
    "faq",
    "grievance",
]
LanguageCode = Literal["en", "hi", "or", "hinglish", "unknown"]
InputMode = Literal["text", "voice"]
Outcome = Literal[
    "answered",
    "refused_no_context",
    "refused_low_confidence",
    "refused_injection",
    "refused_out_of_scope",
    "error",
]
RetrievalMode = Literal["dense_only", "sparse_only", "hybrid_rrf"]

NonEmptyStr = Annotated[str, StringConstraints(strip_whitespace=True, min_length=1)]


# ---------------------------------------------------------------------------
# 1. Dataset ingest
# ---------------------------------------------------------------------------
class FaqPair(BaseModel):
    model_config = ConfigDict(extra="forbid")
    q: NonEmptyStr
    a: NonEmptyStr


class ServiceContent(BaseModel):
    model_config = ConfigDict(extra="forbid")
    description: NonEmptyStr
    eligibility: str | None = None
    documents_required: list[NonEmptyStr] = Field(default_factory=list)
    process_steps: list[NonEmptyStr] = Field(default_factory=list)
    validity: str | None = None
    appointment_notes: str | None = None
    faqs: list[FaqPair] = Field(default_factory=list)
    grievance_pointers: str | None = None


class ServiceRecord(BaseModel):
    model_config = ConfigDict(extra="forbid")
    service_id: NonEmptyStr
    service_name: NonEmptyStr
    state: NonEmptyStr
    applicant_type: ApplicantType
    vehicle_type: VehicleType
    source_type: SourceType
    source_url: str | None = None
    source_date: _dt.date
    content: ServiceContent

    @field_validator("service_id")
    @classmethod
    def _upper_snake(cls, v: str) -> str:
        if not re.fullmatch(r"[A-Z][A-Z0-9_]*", v):
            raise ValueError(f"service_id must be UPPER_SNAKE_CASE, got {v!r}")
        return v


class DatasetMeta(BaseModel):
    model_config = ConfigDict(extra="allow")
    domain: str
    state: str
    version: str
    source: str
    supported_languages: list[str] = Field(default_factory=list)
    note: str | None = None


class Dataset(BaseModel):
    model_config = ConfigDict(extra="forbid")
    dataset_meta: DatasetMeta
    services: list[ServiceRecord]

    @field_validator("services")
    @classmethod
    def _unique_ids(cls, v: list[ServiceRecord]) -> list[ServiceRecord]:
        seen: set[str] = set()
        for rec in v:
            key = f"{rec.service_id}|{rec.state}"
            if key in seen:
                raise ValueError(f"duplicate service record: {key}")
            seen.add(key)
        return v


# ---------------------------------------------------------------------------
# 2. Retrieval + LLM output
# ---------------------------------------------------------------------------
class RetrievedChunk(BaseModel):
    chunk_id: int
    service_id: str
    service_name: str
    field_group: FieldGroup
    ordinal: int
    chunk_text: str
    body: str
    source_url: str | None = None
    source_date: _dt.date
    source_type: SourceType
    dense_rank: int | None = None
    sparse_rank: int | None = None
    dense_score: float | None = None
    sparse_score: float | None = None
    fused_score: float = 0.0

    @property
    def citation_label(self) -> str:
        from app.chunking import FIELD_LABELS

        return f"{self.service_name} — {FIELD_LABELS.get(self.field_group, self.field_group)}"


class Citation(BaseModel):
    """A citation must point at a real retrieved chunk. The orchestrator
    rejects any citation whose chunk_id was not in the retrieved set."""

    model_config = ConfigDict(extra="forbid")
    chunk_id: int
    service_id: str
    label: str
    source_url: str | None = None
    source_date: _dt.date | None = None


class ChecklistItem(BaseModel):
    model_config = ConfigDict(extra="forbid")
    # Verbatim text from services.documents_required. Never model-authored.
    document: NonEmptyStr
    # Model-authored annotation only — safe because it cannot change the
    # document name itself.
    note: str | None = None
    conditional: bool = False
    source_service_id: str


class DocumentChecklist(BaseModel):
    model_config = ConfigDict(extra="forbid")
    service_id: str
    service_name: str
    items: list[ChecklistItem]
    source_url: str | None = None
    source_date: _dt.date
    source_type: SourceType
    # True only when every item is byte-identical to a source array entry.
    extraction_verified: bool = True
    dropped_hallucinated_items: list[str] = Field(default_factory=list)


class GroundedAnswer(BaseModel):
    """The strict schema the LLM must emit. Anything else is a validation
    failure, logged and surfaced — never silently patched."""

    model_config = ConfigDict(extra="forbid")
    answer: NonEmptyStr
    cited_chunk_ids: list[int] = Field(default_factory=list)
    # Model self-report; corroborated against retrieval scores, not trusted.
    confidence: Literal["high", "medium", "low"] = "medium"
    needs_disambiguation: bool = False
    disambiguation_question: str | None = None
    disambiguation_options: list[str] = Field(default_factory=list)
    out_of_scope: bool = False

    @field_validator("answer")
    @classmethod
    def _not_a_refusal_stub(cls, v: str) -> str:
        if len(v.strip()) < 15:
            raise ValueError("answer too short to be useful")
        return v


# ---------------------------------------------------------------------------
# 3. API contracts
# ---------------------------------------------------------------------------
class ServiceContext(BaseModel):
    """Service Need Capture module output — the structured query context."""

    model_config = ConfigDict(extra="forbid")
    service_id: str | None = None
    state: str = "Odisha"
    applicant_type: ApplicantType | None = None
    vehicle_type: VehicleType | None = None
    field_group: FieldGroup | None = None


class AskRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")
    query: Annotated[str, StringConstraints(strip_whitespace=True, min_length=2, max_length=800)]
    language: LanguageCode | None = None
    context: ServiceContext = Field(default_factory=ServiceContext)
    session_id: str | None = Field(default=None, max_length=64)
    want_checklist: bool = True


class SourceRef(BaseModel):
    label: str
    service_id: str
    source_url: str | None = None
    source_date: _dt.date | None = None
    source_type: SourceType | None = None


class AskResponse(BaseModel):
    request_id: str
    outcome: Outcome
    answer: str
    checklist: DocumentChecklist | None = None
    citations: list[Citation] = Field(default_factory=list)
    sources: list[SourceRef] = Field(default_factory=list)
    resolved_service_id: str | None = None
    detected_language: LanguageCode = "unknown"
    input_mode: InputMode = "text"
    # Non-optional in the UI. Every answer carries the guidance-only boundary.
    disclaimer: str
    caveats: list[str] = Field(default_factory=list)
    needs_disambiguation: bool = False
    disambiguation_question: str | None = None
    disambiguation_options: list[str] = Field(default_factory=list)
    # Transparency block — lets a judge see the pipeline without reading logs.
    prompt_version: str | None = None
    model_used: str | None = None
    model_fallback_used: bool = False
    retrieval_mode: RetrievalMode | None = None
    top_score: float | None = None
    pii_redacted: list[str] = Field(default_factory=list)
    guardrail_flags: list[str] = Field(default_factory=list)
    latency_ms: int | None = None
    mode: dict[str, str] = Field(default_factory=dict)


class TranscriptionResult(BaseModel):
    model_config = ConfigDict(extra="forbid")
    transcript: str
    detected_language: LanguageCode
    confidence: float
    is_mock: bool = False
    low_confidence: bool = False
    message: str | None = None


class SpeakRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")
    text: Annotated[str, StringConstraints(strip_whitespace=True, min_length=1, max_length=2500)]
    language: LanguageCode = "en"
    request_id: str | None = None


class SpeakResponse(BaseModel):
    audio_base64: str
    mime_type: str = "audio/wav"
    language: LanguageCode
    is_mock: bool = False
    message: str | None = None


class FeedbackRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")
    request_id: str
    rating: Literal[-1, 1]
    reason_code: (
        Literal[
            "wrong_service",
            "missing_document",
            "outdated_info",
            "unclear_language",
            "not_answered",
            "wrong_language",
            "other",
        ]
        | None
    ) = None
    comment: str | None = Field(default=None, max_length=1000)


class FeedbackResponse(BaseModel):
    ok: bool
    request_id: str
    message: str
