"""Chat generation via Sarvam-105B, with a fallback ladder and offline mock.

Endpoint: POST {base}/v2/chat/completions — OpenAI-compatible, so this is a
plain httpx call rather than a vendor SDK. That is deliberate: one fewer
dependency, and the request shape is inspectable in the code.

Resilience ladder, applied per request:

    1. sarvam-105b                    normal path
    2. sarvam-105b                    one retry, transient errors only
    3. sarvam-105b-conversations      different model, same family
    4. extractive mock                key absent, or every attempt failed

Step 4 is not a stub. MockGenerator composes a real answer from the retrieved
chunks by template, cites the actual chunk_ids, and honours the same JSON
contract. It is extractive rather than generative — blunter than a model, but
it cannot be ungrounded, which makes it a legitimate degraded mode rather than
a fake demo.

Structured Outputs: Sarvam-105B supports response_format json_schema, which
guarantees schema-matching output and removes a whole class of parse failures.
Enabled by default; the brace-matching JSON recovery below remains as a
belt-and-braces path for the fallback model and for older deployments.
"""

from __future__ import annotations

import json
import logging
import re
import time
from dataclasses import dataclass, field

import httpx

from app.config import Settings, get_settings
from app.models import GroundedAnswer

logger = logging.getLogger(__name__)


@dataclass
class GenerationResult:
    answer: GroundedAnswer
    model_used: str
    fallback_used: bool = False
    is_mock: bool = False
    tokens_in: int = 0
    tokens_out: int = 0
    latency_ms: int = 0
    attempts: list[str] = field(default_factory=list)
    validation_error: str | None = None


# ---------------------------------------------------------------------------
# JSON extraction
# ---------------------------------------------------------------------------
_FENCE_RE = re.compile(r"^\s*```(?:json)?\s*|\s*```\s*$", re.MULTILINE)


def extract_json(raw: str) -> dict:
    """Recover a JSON object from model output.

    Even with structured outputs, the fallback model may wrap JSON in fences or
    prepend a sentence. Tolerating that is cheaper than a retry; the strict
    Pydantic validation afterwards is what actually enforces the contract.
    """
    text = _FENCE_RE.sub("", raw.strip())
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        pass

    # Brace matching, string-aware so a '}' inside a value does not end it.
    start = text.find("{")
    if start == -1:
        raise ValueError("no JSON object found in model output")
    depth, in_str, escaped = 0, False, False
    for i, ch in enumerate(text[start:], start=start):
        if in_str:
            if escaped:
                escaped = False
            elif ch == "\\":
                escaped = True
            elif ch == '"':
                in_str = False
            continue
        if ch == '"':
            in_str = True
        elif ch == "{":
            depth += 1
        elif ch == "}":
            depth -= 1
            if depth == 0:
                return json.loads(text[start : i + 1])
    raise ValueError("unbalanced JSON in model output")


# JSON Schema handed to Sarvam's response_format. Mirrors GroundedAnswer so
# the model is constrained at generation time, not merely validated after.
GROUNDED_ANSWER_SCHEMA = {
    "type": "object",
    "properties": {
        "answer": {"type": "string"},
        "cited_chunk_ids": {"type": "array", "items": {"type": "integer"}},
        "confidence": {"type": "string", "enum": ["high", "medium", "low"]},
        "needs_disambiguation": {"type": "boolean"},
        "disambiguation_question": {"type": ["string", "null"]},
        "disambiguation_options": {"type": "array", "items": {"type": "string"}},
        "out_of_scope": {"type": "boolean"},
    },
    "required": ["answer", "cited_chunk_ids", "confidence"],
    "additionalProperties": False,
}


# ---------------------------------------------------------------------------
# Mock / degraded generator
# ---------------------------------------------------------------------------
class MockGenerator:
    """Extractive answer builder. Grounded by construction: it can only emit
    text that came from the retrieved chunks."""

    name = "mock-extractive-v1"

    _INTRO = {
        "en": "Based on the official Odisha transport service records:",
        "hi": "ओडिशा परिवहन सेवा के आधिकारिक रिकॉर्ड के अनुसार:",
        "or": "ଓଡ଼ିଶା ପରିବହନ ସେବାର ସରକାରୀ ରେକର୍ଡ ଅନୁସାରେ:",
    }
    _NOTHING = {
        "en": ("I don't have reliable information about that in my current "
               "sources. Please check sarathi.parivahan.gov.in for licence "
               "services or parivahan.gov.in for vehicle services."),
        "hi": ("मेरे वर्तमान स्रोतों में इसकी विश्वसनीय जानकारी नहीं है। "
               "कृपया sarathi.parivahan.gov.in या parivahan.gov.in देखें।"),
        "or": ("ମୋର ବର୍ତ୍ତମାନ ସୂତ୍ରରେ ଏହି ବିଷୟରେ ନିର୍ଭରଯୋଗ୍ୟ ସୂଚନା ନାହିଁ। "
               "ଦୟାକରି sarathi.parivahan.gov.in କିମ୍ବା parivahan.gov.in ଦେଖନ୍ତୁ।"),
    }
    _SECTION_LABEL = {
        "documents_required": "Documents required",
        "process_steps": "Process",
        "eligibility": "Eligibility",
        "validity": "Validity",
        "appointment_notes": "At the RTO",
        "faq": "Related question",
        "grievance": "If you face delays",
        "description": "About this service",
        "form_document": "From the official form",
    }

    def generate(self, chunks: list, language: str = "en") -> GroundedAnswer:
        if not chunks:
            return GroundedAnswer(
                answer=self._NOTHING.get(language, self._NOTHING["en"]),
                cited_chunk_ids=[], confidence="low",
            )

        by_group: dict[str, list] = {}
        for c in chunks:
            by_group.setdefault(c.field_group, []).append(c)

        parts = [self._INTRO.get(language, self._INTRO["en"]), ""]
        cited: list[int] = []

        order = ["description", "eligibility", "documents_required",
                 "process_steps", "validity", "appointment_notes", "faq",
                 "grievance", "form_document"]
        for group in order:
            items = by_group.get(group)
            if not items:
                continue
            parts.append(f"**{self._SECTION_LABEL.get(group, group)}**")
            if group == "process_steps":
                # Prefer atomic steps over window chunks; windows repeat text.
                atomic = [c for c in items if not c.body.count("\n")]
                chosen = atomic or items[:1]
                for c in sorted(chosen, key=lambda x: x.ordinal)[:10]:
                    parts.append(c.body)
                    cited.append(c.chunk_id)
            else:
                for c in items[:6]:
                    parts.append(f"- {c.body}" if group == "documents_required" else c.body)
                    cited.append(c.chunk_id)
            parts.append("")

        services = {c.service_id for c in chunks}
        needs_disambig = len(services) > 1 and {
            "DL_CHANGE_OF_ADDRESS", "VEHICLE_CHANGE_OF_ADDRESS"
        } <= services

        return GroundedAnswer(
            answer="\n".join(parts).strip(),
            cited_chunk_ids=sorted(set(cited)),
            # Never "high": this mode did not reason about the question, it
            # assembled sections. Overstating that would be dishonest.
            confidence="medium" if len(cited) >= 2 else "low",
            needs_disambiguation=needs_disambig,
            disambiguation_question=(
                "Do you mean the address on your driving licence, or on your "
                "vehicle's RC? They are separate procedures."
                if needs_disambig else None
            ),
            disambiguation_options=(
                ["Driving licence address", "Vehicle RC address"]
                if needs_disambig else []
            ),
        )


# ---------------------------------------------------------------------------
# Sarvam chat client
# ---------------------------------------------------------------------------
_TRANSIENT_STATUS = {408, 409, 425, 429, 500, 502, 503, 504, 529}


class LLMClient:
    def __init__(self, settings: Settings | None = None) -> None:
        self.settings = settings or get_settings()
        self.mock = MockGenerator()

    @property
    def is_live(self) -> bool:
        return self.settings.chat_live

    # ------------------------------------------------------------------
    def _call(
        self, model: str, system: str, user: str, *, structured: bool = True
    ) -> tuple[str, int, int]:
        s = self.settings
        url = f"{s.sarvam_base_url.rstrip('/')}{s.chat_completions_path}"

        payload: dict = {
            "model": model,
            "messages": [
                {"role": "system", "content": system},
                {"role": "user", "content": user},
            ],
            "max_tokens": s.max_output_tokens,
            "temperature": s.temperature,
        }
        if s.reasoning_effort:
            # Setting this at all enables Sarvam's thinking mode; left unset by
            # default because this task is constrained rewriting, not reasoning.
            payload["reasoning_effort"] = s.reasoning_effort
        if structured and s.use_structured_outputs:
            payload["response_format"] = {
                "type": "json_schema",
                "json_schema": {
                    "name": "grounded_answer",
                    "schema": GROUNDED_ANSWER_SCHEMA,
                    "strict": True,
                },
            }

        with httpx.Client(timeout=60.0) as client:
            resp = client.post(
                url,
                headers={
                    "api-subscription-key": s.sarvam_api_key or "",
                    "Content-Type": "application/json",
                },
                json=payload,
            )
            if resp.status_code >= 400:
                # Sarvam returns {"error": {message, code, request_id}}.
                detail = resp.text[:300]
                try:
                    err = resp.json().get("error", {})
                    detail = f"{err.get('code')}: {err.get('message')} " \
                             f"(request_id={err.get('request_id')})"
                except Exception:  # noqa: BLE001
                    pass
                raise httpx.HTTPStatusError(
                    f"HTTP {resp.status_code} {detail}",
                    request=resp.request, response=resp,
                )
            data = resp.json()

        text = (data["choices"][0]["message"].get("content") or "").strip()
        usage = data.get("usage") or {}
        return text, int(usage.get("prompt_tokens", 0)), int(usage.get("completion_tokens", 0))

    @staticmethod
    def _is_transient(exc: Exception) -> bool:
        if isinstance(exc, httpx.HTTPStatusError):
            return exc.response.status_code in _TRANSIENT_STATUS
        # Network-level failures are always worth one retry.
        return isinstance(exc, (httpx.TimeoutException, httpx.ConnectError,
                                httpx.ReadError, httpx.RemoteProtocolError))

    # ------------------------------------------------------------------
    def generate_grounded(
        self, *, system: str, user: str, chunks: list, language: str = "en",
        conversational: bool = False,
    ) -> GenerationResult:
        started = time.monotonic()
        attempts: list[str] = []

        if not self.is_live:
            answer = self.mock.generate(chunks, language)
            return GenerationResult(
                answer=answer, model_used=self.mock.name, is_mock=True,
                latency_ms=int((time.monotonic() - started) * 1000),
                attempts=["mock (no SARVAM_API_KEY)"],
            )

        s = self.settings
        primary = s.chat_model_conversational if conversational else s.chat_model
        # Primary appears twice: a single overload is common, and switching
        # models changes answer character, so retry the same one first.
        ladder = [
            (primary, "primary"),
            (primary, "primary-retry"),
            (
                s.chat_model if conversational else s.chat_model_conversational,
                "fallback",
            ),
        ]
        last_error: Exception | None = None

        for model, label in ladder:
            try:
                raw, tin, tout = self._call(model, system, user)
                attempts.append(f"{label}:{model}:ok")
                try:
                    answer = GroundedAnswer.model_validate(extract_json(raw))
                except Exception as verr:
                    # Schema violation is not transient — the same prompt
                    # usually reproduces it. Record and degrade so the citizen
                    # still gets the grounded extractive answer.
                    logger.warning("output validation failed on %s: %s", model, verr)
                    attempts.append(f"{label}:{model}:invalid_json")
                    return GenerationResult(
                        answer=self.mock.generate(chunks, language),
                        model_used=self.mock.name, fallback_used=True, is_mock=True,
                        tokens_in=tin, tokens_out=tout,
                        latency_ms=int((time.monotonic() - started) * 1000),
                        attempts=attempts, validation_error=str(verr)[:300],
                    )
                return GenerationResult(
                    answer=answer, model_used=model,
                    fallback_used=label != "primary", tokens_in=tin, tokens_out=tout,
                    latency_ms=int((time.monotonic() - started) * 1000),
                    attempts=attempts,
                )
            except Exception as exc:  # noqa: BLE001
                last_error = exc
                transient = self._is_transient(exc)
                attempts.append(
                    f"{label}:{model}:{type(exc).__name__}"
                    f"{'(transient)' if transient else '(permanent)'}"
                )
                logger.warning("%s call failed on %s: %s", label, model, exc)
                if not transient and label == "primary":
                    # Auth/bad-request will fail identically on retry; skip
                    # the retry and go straight to the other model.
                    continue

        logger.error(
            "All Sarvam chat attempts failed; degrading to extractive answer. "
            "Last error: %s", last_error,
        )
        return GenerationResult(
            answer=self.mock.generate(chunks, language), model_used=self.mock.name,
            fallback_used=True, is_mock=True,
            latency_ms=int((time.monotonic() - started) * 1000), attempts=attempts,
            validation_error=f"all models failed: {str(last_error)[:200]}",
        )

    # ------------------------------------------------------------------
    def annotate_checklist(
        self, *, system: str, user: str, documents: list[str]
    ) -> list[dict]:
        """Annotate a checklist. Returns [] on any failure — the caller then
        renders the unannotated source list, which is still correct."""
        if not self.is_live:
            return []
        try:
            # No strict schema here: the shape is a nested array and the
            # validator in app/checklist.py is the real guarantee anyway.
            raw, _, _ = self._call(
                self.settings.chat_model, system, user, structured=False
            )
            items = extract_json(raw).get("items", [])
            return items if isinstance(items, list) else []
        except Exception as exc:  # noqa: BLE001
            logger.warning("checklist annotation failed (%s); using plain list",
                           type(exc).__name__)
            return []
