"""Hybrid chunking: recursive base splitter + semantic breakpoints,
applied per field group.

Strategy per field (justified in docs/01_schema_and_chunking.md):

    documents_required  -> atomic, one chunk per list item
    process_steps       -> atomic, PLUS 3-step sliding windows for ordering
    faqs                -> atomic per Q&A pair, q prepended to a
    description         -> semantic (recursive as base splitter)
    eligibility         -> semantic (splits on genuine topic shifts)
    validity / appointment_notes / grievance -> atomic

Every chunk carries a provenance header:

    Service: {service_name} | Section: {label}
    {body}

Without it, "Original Registration Certificate (RC)" is a byte-identical
chunk across four different services — four indistinguishable vectors. The
header is what makes them separable, and it doubles as the citation label.
"""

from __future__ import annotations

import hashlib
import re
from dataclasses import dataclass, field
from typing import Callable

from app.config import Settings, get_settings
from app.embeddings import Embedder, cosine

# Field-group -> human label used in the provenance header and in citations.
FIELD_LABELS: dict[str, str] = {
    "description": "Overview",
    "eligibility": "Eligibility",
    "documents_required": "Documents required",
    "process_steps": "Process steps",
    "validity": "Validity",
    "appointment_notes": "Appointment notes",
    "faq": "FAQ",
    "grievance": "Grievance / escalation",
}

_SENTENCE_SPLIT = re.compile(r"(?<=[.!?;])\s+")
# Ordered coarse -> fine. Recursive splitting walks this list, only
# descending when a piece still exceeds the token ceiling.
_RECURSIVE_SEPARATORS = ["\n\n", "\n", ". ", "; ", ", ", " "]


def estimate_tokens(text: str) -> int:
    """Cheap token estimate.

    Deliberately not tiktoken: Claude does not use it, adding it would be a
    dependency that lies about the count anyway, and this value is only used
    for split thresholds and audit reporting — not billing. ~4 chars/token
    for Latin script, ~2.5 for Indic (denser codepoints per token).
    """
    if not text:
        return 0
    indic = sum(1 for ch in text if "ऀ" <= ch <= "ൿ")
    ratio = 2.5 if indic > len(text) * 0.3 else 4.0
    return max(1, int(len(text) / ratio))


@dataclass
class Chunk:
    """One retrieval unit, mapping 1:1 onto a row in the chunks table."""

    service_id: str
    field_group: str
    ordinal: int
    chunk_strategy: str  # atomic | recursive | semantic
    body: str  # text without the provenance header
    chunk_text: str  # header + body — this is what gets embedded
    token_count: int
    content_hash: str
    meta: dict = field(default_factory=dict)


def _header(service_name: str, field_group: str) -> str:
    return f"Service: {service_name} | Section: {FIELD_LABELS[field_group]}"


def _make_chunk(
    *,
    service_id: str,
    service_name: str,
    field_group: str,
    ordinal: int,
    strategy: str,
    body: str,
    meta: dict | None = None,
) -> Chunk:
    body = body.strip()
    chunk_text = f"{_header(service_name, field_group)}\n{body}"
    return Chunk(
        service_id=service_id,
        field_group=field_group,
        ordinal=ordinal,
        chunk_strategy=strategy,
        body=body,
        chunk_text=chunk_text,
        token_count=estimate_tokens(chunk_text),
        # Hash the full embedded text: if the header changes, the embedding
        # must be recomputed, so the header has to be inside the hash.
        content_hash=hashlib.sha256(chunk_text.encode("utf-8")).hexdigest(),
        meta=meta or {},
    )


# ---------------------------------------------------------------------------
# Base splitter: recursive character/token splitting
# ---------------------------------------------------------------------------
def recursive_split(
    text: str, max_tokens: int, overlap_tokens: int, separators: list[str] | None = None
) -> list[str]:
    """Split on progressively finer separators until every piece fits.

    This is the hard backstop under every other strategy. On the current
    corpus (short structured fields) it rarely fires; it becomes load-bearing
    when long statute prose is ingested.
    """
    text = text.strip()
    if not text or estimate_tokens(text) <= max_tokens:
        return [text] if text else []

    seps = separators if separators is not None else _RECURSIVE_SEPARATORS
    if not seps:
        # No separators left: hard character cut, sized by the token estimate.
        approx_chars = max_tokens * 4
        return [
            text[i : i + approx_chars] for i in range(0, len(text), approx_chars)
        ]

    sep, rest = seps[0], seps[1:]
    parts = [p for p in text.split(sep) if p.strip()]
    if len(parts) == 1:
        return recursive_split(text, max_tokens, overlap_tokens, rest)

    # Greedily pack parts into pieces up to the ceiling.
    pieces: list[str] = []
    current = ""
    for part in parts:
        candidate = f"{current}{sep}{part}" if current else part
        if estimate_tokens(candidate) <= max_tokens:
            current = candidate
        else:
            if current:
                pieces.append(current)
            if estimate_tokens(part) > max_tokens:
                pieces.extend(recursive_split(part, max_tokens, overlap_tokens, rest))
                current = ""
            else:
                current = part
    if current:
        pieces.append(current)

    # Character overlap between neighbours so a fact split across a boundary
    # is still fully present in at least one piece.
    if overlap_tokens > 0 and len(pieces) > 1:
        overlap_chars = overlap_tokens * 4
        stitched = [pieces[0]]
        for prev, nxt in zip(pieces, pieces[1:]):
            stitched.append((prev[-overlap_chars:] + " " + nxt).strip())
        pieces = stitched

    return [p.strip() for p in pieces if p.strip()]


# ---------------------------------------------------------------------------
# Semantic splitter
# ---------------------------------------------------------------------------
def semantic_split(
    text: str,
    embedder: Embedder,
    *,
    max_tokens: int,
    overlap_tokens: int,
    breakpoint_percentile: float,
) -> tuple[list[str], str]:
    """Split at embedding-similarity troughs between adjacent sentences.

    Returns (pieces, strategy_actually_used) — the strategy is reported
    honestly: if the text was too short to have a breakpoint, it says
    'atomic', not 'semantic'. Overstating which strategy ran would make the
    pipeline-transparency claim false.
    """
    text = text.strip()
    if not text:
        return [], "atomic"

    sentences = [s.strip() for s in _SENTENCE_SPLIT.split(text) if s.strip()]
    if len(sentences) < 3:
        # Fewer than 3 sentences: no interior boundary worth measuring.
        if estimate_tokens(text) <= max_tokens:
            return [text], "atomic"
        return recursive_split(text, max_tokens, overlap_tokens), "recursive"

    vectors = embedder.embed_batch(sentences)
    distances = [
        1.0 - cosine(vectors[i], vectors[i + 1]) for i in range(len(vectors) - 1)
    ]
    if not distances:
        return [text], "atomic"

    # Percentile threshold rather than an absolute cutoff: distance scales
    # differ wildly between embedders, and a fixed number that works for
    # Sarvam would split every sentence apart under the hash embedder.
    ordered = sorted(distances)
    idx = min(int(len(ordered) * breakpoint_percentile), len(ordered) - 1)
    threshold = ordered[idx]

    pieces: list[str] = []
    current = [sentences[0]]
    for i, dist in enumerate(distances):
        nxt = sentences[i + 1]
        joined = " ".join(current + [nxt])
        # Break on a genuine topic shift, or when the ceiling forces it.
        if dist >= threshold and len(current) >= 1 or estimate_tokens(joined) > max_tokens:
            pieces.append(" ".join(current))
            current = [nxt]
        else:
            current.append(nxt)
    if current:
        pieces.append(" ".join(current))

    final: list[str] = []
    for piece in pieces:
        if estimate_tokens(piece) > max_tokens:
            final.extend(recursive_split(piece, max_tokens, overlap_tokens))
        else:
            final.append(piece)

    return [p for p in final if p.strip()], ("semantic" if len(final) > 1 else "atomic")


# ---------------------------------------------------------------------------
# Per-service orchestration
# ---------------------------------------------------------------------------
def chunk_service(
    record: dict,
    embedder: Embedder,
    settings: Settings | None = None,
) -> list[Chunk]:
    """Turn one service record into its chunk set."""
    settings = settings or get_settings()
    sid = record["service_id"]
    sname = record["service_name"]
    content = record["content"]
    max_tok = settings.max_chunk_tokens
    overlap = settings.recursive_chunk_overlap

    chunks: list[Chunk] = []

    def add(field_group: str, ordinal: int, strategy: str, body: str, **meta) -> None:
        if body and body.strip():
            chunks.append(
                _make_chunk(
                    service_id=sid,
                    service_name=sname,
                    field_group=field_group,
                    ordinal=ordinal,
                    strategy=strategy,
                    body=body,
                    meta=meta,
                )
            )

    # --- semantic fields: description, eligibility ---
    for fg in ("description", "eligibility"):
        raw = (content.get(fg) or "").strip()
        if not raw:
            continue
        pieces, strategy = semantic_split(
            raw,
            embedder,
            max_tokens=max_tok,
            overlap_tokens=overlap,
            breakpoint_percentile=settings.semantic_breakpoint_percentile,
        )
        for i, piece in enumerate(pieces):
            add(fg, i, strategy, piece)

    # --- documents_required: atomic, one chunk per item ---
    # Atomic because each item is already a self-contained retrieval unit,
    # and because it makes the checklist tool's exact-match validation a
    # set comparison instead of a parse.
    for i, doc in enumerate(content.get("documents_required") or []):
        doc = str(doc).strip()
        if estimate_tokens(doc) > max_tok:
            for j, piece in enumerate(recursive_split(doc, max_tok, overlap)):
                add("documents_required", i * 100 + j, "recursive", piece,
                    doc_index=i, verbatim=False)
        else:
            # verbatim=True marks this chunk as byte-identical to a source
            # array item — the checklist validator relies on this flag.
            add("documents_required", i, "atomic", doc, doc_index=i, verbatim=True)

    # --- process_steps: atomic + sliding windows ---
    steps = [str(s).strip() for s in (content.get("process_steps") or []) if str(s).strip()]
    for i, step in enumerate(steps):
        add("process_steps", i, "atomic", f"Step {i + 1}: {step}",
            step_index=i, window=False)

    # Windows occupy ordinal 1000+ so they never collide with atomic steps
    # under the UNIQUE(service_pk, field_group, ordinal) constraint.
    win = settings.step_window_size
    if len(steps) > win:
        for start in range(0, len(steps) - win + 1):
            group = steps[start : start + win]
            body = "\n".join(
                f"Step {start + k + 1}: {s}" for k, s in enumerate(group)
            )
            if estimate_tokens(body) <= max_tok:
                add("process_steps", 1000 + start, "recursive", body,
                    step_index=start, window=True, window_size=win)

    # --- faqs: atomic per pair, question prepended ---
    for i, faq in enumerate(content.get("faqs") or []):
        q = str(faq.get("q", "")).strip()
        a = str(faq.get("a", "")).strip()
        if not (q or a):
            continue
        body = f"Q: {q}\nA: {a}"
        if estimate_tokens(body) > max_tok:
            for j, piece in enumerate(recursive_split(body, max_tok, overlap)):
                add("faq", i * 100 + j, "recursive", piece, faq_index=i)
        else:
            add("faq", i, "atomic", body, faq_index=i, question=q)

    # --- single short facts ---
    add("validity", 0, "atomic", (content.get("validity") or "").strip())
    add("appointment_notes", 0, "atomic", (content.get("appointment_notes") or "").strip())
    add("grievance", 0, "atomic", (content.get("grievance_pointers") or "").strip())

    return chunks


def chunk_dataset(
    services: list[dict],
    embedder: Embedder,
    settings: Settings | None = None,
    progress: Callable[[str], None] | None = None,
) -> list[Chunk]:
    out: list[Chunk] = []
    for rec in services:
        made = chunk_service(rec, embedder, settings)
        out.extend(made)
        if progress:
            progress(f"{rec['service_id']}: {len(made)} chunks")
    return out


def strategy_summary(chunks: list[Chunk]) -> dict[str, dict[str, int]]:
    """Chunk counts by field_group x strategy. Printed by the ingester so the
    'which strategy ran where' claim is verifiable, not asserted."""
    table: dict[str, dict[str, int]] = {}
    for c in chunks:
        table.setdefault(c.field_group, {}).setdefault(c.chunk_strategy, 0)
        table[c.field_group][c.chunk_strategy] += 1
    return table
