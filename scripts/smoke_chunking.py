"""Offline smoke test: validate the dataset, chunk it, print the strategy
table and a few sample chunks. No database, no API keys.

    python scripts/smoke_chunking.py
"""

from __future__ import annotations

import json
import pathlib
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent.parent))

from app.chunking import chunk_service, strategy_summary  # noqa: E402
from app.config import get_settings  # noqa: E402
from app.embeddings import get_embedder  # noqa: E402
from app.ingest import detect_warnings, load_dataset  # noqa: E402
from app.models import Dataset  # noqa: E402

ROOT = pathlib.Path(__file__).resolve().parent.parent


def main() -> int:
    settings = get_settings()
    ds_path = ROOT / settings.dataset_path

    print("=" * 72)
    print("1. VALIDATE")
    print("=" * 72)
    ds: Dataset = load_dataset(ds_path)
    print(f"  OK  {len(ds.services)} services, version {ds.dataset_meta.version}")
    print(f"      state={ds.dataset_meta.state}  languages={ds.dataset_meta.supported_languages}")

    print()
    print("=" * 72)
    print("2. DATA-QUALITY WARNINGS (surfaced, not corrected)")
    print("=" * 72)
    warnings = detect_warnings(ds.services)
    for w in warnings:
        print(f"  [{w.code}] {w.service_id}")
        print(f"      {w.detail}")
    print(f"  total: {len(warnings)}")

    print()
    print("=" * 72)
    print("3. CHUNK")
    print("=" * 72)
    embedder = get_embedder(settings)
    print(f"  embedder: {embedder.name} (dim={embedder.dim})")
    print()

    all_chunks = []
    for rec in ds.services:
        made = chunk_service(rec.model_dump(mode="python"), embedder, settings)
        all_chunks.extend(made)
        print(f"  {rec.service_id:<28} -> {len(made):>3} chunks")
    print(f"\n  TOTAL: {len(all_chunks)} chunks")

    print()
    print("=" * 72)
    print("4. STRATEGY BY FIELD GROUP")
    print("=" * 72)
    print(f"  {'field_group':<20} {'strategy':<12} {'count':>6} {'avg_tokens':>11}")
    print(f"  {'-'*20} {'-'*12} {'-'*6} {'-'*11}")
    for fg, strategies in sorted(strategy_summary(all_chunks).items()):
        for strat, n in sorted(strategies.items()):
            toks = [c.token_count for c in all_chunks
                    if c.field_group == fg and c.chunk_strategy == strat]
            avg = sum(toks) // len(toks) if toks else 0
            print(f"  {fg:<20} {strat:<12} {n:>6} {avg:>11}")

    print()
    print("=" * 72)
    print("5. SAMPLE CHUNKS")
    print("=" * 72)
    samples = [
        ("documents_required atomic",
         next(c for c in all_chunks
              if c.field_group == "documents_required"
              and c.service_id == "VEHICLE_TRANSFER_OWNERSHIP")),
        ("process_steps 3-window",
         next(c for c in all_chunks
              if c.field_group == "process_steps" and c.meta.get("window"))),
        ("faq pair",
         next(c for c in all_chunks if c.field_group == "faq")),
        ("eligibility semantic",
         next(c for c in all_chunks if c.field_group == "eligibility")),
    ]
    for label, c in samples:
        print(f"\n  --- {label} ({c.service_id}, ordinal={c.ordinal}, "
              f"strategy={c.chunk_strategy}, tokens={c.token_count}) ---")
        for line in c.chunk_text.splitlines():
            print(f"      {line}")

    print()
    print("=" * 72)
    print("6. THE AMBIGUITY CASE (why metadata filtering matters)")
    print("=" * 72)
    dl_docs = [c for c in all_chunks
               if c.service_id == "DL_CHANGE_OF_ADDRESS"
               and c.field_group == "documents_required"]
    rc_docs = [c for c in all_chunks
               if c.service_id == "VEHICLE_CHANGE_OF_ADDRESS"
               and c.field_group == "documents_required"]
    print(f"  DL_CHANGE_OF_ADDRESS      documents: {len(dl_docs)}")
    for c in dl_docs:
        print(f"      - {c.body}")
    print(f"  VEHICLE_CHANGE_OF_ADDRESS documents: {len(rc_docs)}")
    for c in rc_docs:
        print(f"      - {c.body}")
    print("\n  These two document sets are disjoint but semantically adjacent.")
    print("  A merged answer would send a citizen to the RTO with the wrong papers.")

    # Count how many chunk bodies are duplicated verbatim across services --
    # the concrete measure of why dense-only retrieval is insufficient here.
    bodies: dict[str, set[str]] = {}
    for c in all_chunks:
        bodies.setdefault(c.body.lower(), set()).add(c.service_id)
    shared = {b: s for b, s in bodies.items() if len(s) > 1}
    print(f"\n  Chunk bodies appearing verbatim in >1 service: {len(shared)}")
    for body, svcs in sorted(shared.items(), key=lambda kv: -len(kv[1]))[:5]:
        print(f"      {len(svcs)}x  {body[:64]!r}")
    print("  ^ identical text, different jurisdictional meaning: these are the")
    print("    vectors dense-only search cannot separate.")

    out = ROOT / "data" / "prepared" / "chunks_preview.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(
        json.dumps(
            [{"service_id": c.service_id, "field_group": c.field_group,
              "ordinal": c.ordinal, "chunk_strategy": c.chunk_strategy,
              "token_count": c.token_count, "chunk_text": c.chunk_text,
              "meta": c.meta} for c in all_chunks],
            indent=2, ensure_ascii=False),
        encoding="utf-8")
    print(f"\n  Wrote {out.relative_to(ROOT)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
