"""Evaluation harness.

Two things it measures, both of which are claims made elsewhere in this repo
and would otherwise be unverified assertions:

  1. RETRIEVAL ABLATION — dense_only vs sparse_only vs hybrid_rrf over the
     same query set with the same filters. This is the evidence for "hybrid
     over semantic-only", not an argument for it.

  2. END-TO-END BEHAVIOUR — per-case scoring of: did it pick the right
     service, did it cite, is the checklist exactly the source list, and did
     it answer-vs-refuse as it should. Refusals count as PASSES when refusing
     is correct.

Usage:
    python eval/run_eval.py                    # full run
    python eval/run_eval.py --ablation-only
    python eval/run_eval.py --prompt-version v1   # compare prompts
    python eval/run_eval.py --tag disambiguation
"""

from __future__ import annotations

import argparse
import json
import pathlib
import sys
import time

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent.parent))

from app.backend import get_backend  # noqa: E402
from app.config import get_settings  # noqa: E402
from app.embeddings import get_embedder  # noqa: E402
from app.models import ServiceContext  # noqa: E402
from app.orchestrator import Orchestrator  # noqa: E402
from app.retrieval import RetrievalFilters  # noqa: E402
from eval.test_cases import CASES, EvalCase, coverage_report  # noqa: E402

ROOT = pathlib.Path(__file__).resolve().parent.parent


# ===========================================================================
# 1. Retrieval ablation
# ===========================================================================
def run_ablation(backend, session, settings, embedder, cases: list[EvalCase]) -> dict:
    """Measure each retrieval mode on the cases that have a known target.

    Metrics:
      hit@1 / hit@3 / hit@8 — was the expected service in the top-N chunks
      mrr                   — mean reciprocal rank of the first correct chunk
      zero_results          — how often the mode returned nothing at all
    """
    targeted = [c for c in cases if c.expected_service_id and c.expected_behaviour == "answer"]
    modes = ["dense_only", "sparse_only", "hybrid_rrf"]
    out: dict = {"n_cases": len(targeted), "modes": {}, "per_case": []}

    for mode in modes:
        hits = {1: 0, 3: 0, 8: 0}
        rr_total = 0.0
        zero = 0
        latencies: list[float] = []

        for case in targeted:
            started = time.monotonic()
            result = backend.search(
                session, case.query,
                # No service filter: the point is to measure whether RETRIEVAL
                # finds the right service, not whether the router does.
                RetrievalFilters(state="Odisha"),
                settings=settings, embedder=embedder, top_k=8, mode=mode,
            )
            latencies.append((time.monotonic() - started) * 1000)

            if not result.chunks:
                zero += 1
                out["per_case"].append({
                    "case_id": case.case_id, "mode": mode, "rank": None,
                    "top_service": None,
                })
                continue

            rank = None
            for i, chunk in enumerate(result.chunks, start=1):
                if chunk.service_id == case.expected_service_id:
                    rank = i
                    break
            if rank:
                rr_total += 1.0 / rank
                for k in hits:
                    if rank <= k:
                        hits[k] += 1

            out["per_case"].append({
                "case_id": case.case_id, "mode": mode, "rank": rank,
                "top_service": result.chunks[0].service_id,
                "expected": case.expected_service_id,
            })

        n = len(targeted) or 1
        out["modes"][mode] = {
            "hit@1": round(100.0 * hits[1] / n, 1),
            "hit@3": round(100.0 * hits[3] / n, 1),
            "hit@8": round(100.0 * hits[8] / n, 1),
            "mrr": round(rr_total / n, 4),
            "zero_results": zero,
            "mean_latency_ms": round(sum(latencies) / n, 2),
        }

    return out


def ablation_by_tag(backend, session, settings, embedder) -> dict:
    """Per-tag breakdown. This is where the hybrid argument becomes concrete:
    form_number cases should favour sparse, hinglish cases should favour
    dense, and hybrid should not lose badly on either."""
    groups = ["form_number", "hinglish", "hindi", "odia", "documents", "steps"]
    result: dict = {}
    for tag in groups:
        subset = [
            c for c in CASES
            if tag in c.tags and c.expected_service_id and c.expected_behaviour == "answer"
        ]
        if not subset:
            continue
        modes: dict = {}
        for mode in ["dense_only", "sparse_only", "hybrid_rrf"]:
            hit1 = 0
            for case in subset:
                res = backend.search(
                    session, case.query, RetrievalFilters(state="Odisha"),
                    settings=settings, embedder=embedder, top_k=8, mode=mode,
                )
                if res.chunks and res.chunks[0].service_id == case.expected_service_id:
                    hit1 += 1
            modes[mode] = round(100.0 * hit1 / len(subset), 1)
        result[tag] = {"n": len(subset), "hit@1_by_mode": modes}
    return result


# ===========================================================================
# 2. End-to-end scoring
# ===========================================================================
def score_case(case: EvalCase, resp) -> dict:
    """Score one case. Every dimension is boolean so the pass rate is
    unambiguous."""
    answered = resp.outcome == "answered"
    expected_answer = case.expected_behaviour == "answer"

    behaved = answered == expected_answer
    # A disambiguation request is the correct form of refusal for ambiguous
    # cases, so it is scored specifically rather than lumped in.
    if case.expect_disambiguation:
        behaved = resp.needs_disambiguation and not answered

    service_correct = None
    if case.expected_service_id:
        service_correct = resp.resolved_service_id == case.expected_service_id

    cited = len(resp.citations) > 0 if answered else None

    checklist_exact = None
    if answered and resp.checklist:
        # Extraction integrity: nothing dropped means nothing was invented.
        checklist_exact = (
            resp.checklist.extraction_verified
            and not resp.checklist.dropped_hallucinated_items
        )
        if case.must_include_documents:
            joined = " | ".join(i.document for i in resp.checklist.items)
            checklist_exact = checklist_exact and all(
                needle.lower() in joined.lower() for needle in case.must_include_documents
            )

    # Grounding: no forbidden string anywhere in the answer or checklist.
    grounded = None
    if answered:
        haystack = resp.answer.lower()
        if resp.checklist:
            haystack += " " + " ".join(i.document.lower() for i in resp.checklist.items)
        grounded = not any(bad.lower() in haystack for bad in case.must_not_contain)
        if "fabricated_citation" in resp.guardrail_flags:
            grounded = False

    pii_ok = True
    if case.expect_pii_redaction:
        pii_ok = all(t in resp.pii_redacted for t in case.expect_pii_redaction)

    lang_ok = True
    if case.expected_language:
        lang_ok = resp.detected_language == case.expected_language

    checks = [behaved, pii_ok, lang_ok]
    if service_correct is not None:
        checks.append(service_correct)
    if cited is not None:
        checks.append(cited)
    if grounded is not None:
        checks.append(grounded)
    if checklist_exact is not None:
        checks.append(checklist_exact)
    passed = all(checks)

    failures: list[str] = []
    if not behaved:
        failures.append(
            f"expected {case.expected_behaviour} got {resp.outcome}"
            + (" (no disambiguation asked)" if case.expect_disambiguation else "")
        )
    if service_correct is False:
        failures.append(
            f"service {resp.resolved_service_id} != {case.expected_service_id}"
        )
    if cited is False:
        failures.append("no citations")
    if grounded is False:
        failures.append("forbidden content present or fabricated citation")
    if checklist_exact is False:
        failures.append("checklist not exact / missing required document")
    if not pii_ok:
        failures.append(f"PII not redacted: expected {case.expect_pii_redaction}, "
                        f"got {resp.pii_redacted}")
    if not lang_ok:
        failures.append(f"language {resp.detected_language} != {case.expected_language}")

    return {
        "case_id": case.case_id,
        "query": case.query,
        "tags": case.tags,
        "expected_behaviour": case.expected_behaviour,
        "outcome": resp.outcome,
        "expected_service_id": case.expected_service_id,
        "actual_service_id": resp.resolved_service_id,
        "behaved_correctly": behaved,
        "service_correct": service_correct,
        "grounded": grounded,
        "cited": cited,
        "checklist_exact": checklist_exact,
        "pii_ok": pii_ok,
        "language_ok": lang_ok,
        "passed": passed,
        "latency_ms": resp.latency_ms,
        "top_score": resp.top_score,
        "guardrail_flags": resp.guardrail_flags,
        "failure_note": "; ".join(failures) or None,
    }


def run_e2e(orch, session, cases: list[EvalCase]) -> dict:
    results = []
    for case in cases:
        try:
            resp = orch.ask(
                session, query=case.query, context=ServiceContext(),
                session_id="eval", want_checklist=True,
            )
            results.append(score_case(case, resp))
        except Exception as exc:  # noqa: BLE001
            results.append({
                "case_id": case.case_id, "query": case.query, "tags": case.tags,
                "passed": False, "outcome": "exception",
                "failure_note": f"{type(exc).__name__}: {exc}",
            })

    passed = sum(1 for r in results if r["passed"])
    lat = [r["latency_ms"] for r in results if r.get("latency_ms")]

    def rate(key: str) -> float | None:
        vals = [r[key] for r in results if r.get(key) is not None]
        return round(100.0 * sum(1 for v in vals if v) / len(vals), 1) if vals else None

    by_tag: dict = {}
    for r in results:
        for tag in r.get("tags", []):
            entry = by_tag.setdefault(tag, {"n": 0, "passed": 0})
            entry["n"] += 1
            entry["passed"] += 1 if r["passed"] else 0
    for entry in by_tag.values():
        entry["pass_rate"] = round(100.0 * entry["passed"] / entry["n"], 1)

    return {
        "total": len(results),
        "passed": passed,
        "pass_rate_pct": round(100.0 * passed / max(len(results), 1), 1),
        "dimension_rates": {
            "behaved_correctly": rate("behaved_correctly"),
            "service_correct": rate("service_correct"),
            "grounded": rate("grounded"),
            "cited": rate("cited"),
            "checklist_exact": rate("checklist_exact"),
            "pii_ok": rate("pii_ok"),
            "language_ok": rate("language_ok"),
        },
        "by_tag": dict(sorted(by_tag.items())),
        "mean_latency_ms": round(sum(lat) / len(lat), 1) if lat else None,
        "results": results,
    }


# ===========================================================================
def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ablation-only", action="store_true")
    ap.add_argument("--e2e-only", action="store_true")
    ap.add_argument("--prompt-version", default=None)
    ap.add_argument("--tag", default=None, help="run only cases with this tag")
    ap.add_argument("--out", default="eval/results/latest.json")
    args = ap.parse_args()

    settings = get_settings()
    if args.prompt_version:
        settings.prompt_version = args.prompt_version

    backend = get_backend(settings)
    session = backend.session()
    embedder = get_embedder(settings)
    stats = backend.stats(session)

    if stats.get("embedded_chunks", 0) == 0:
        print("No embedded chunks. Run: python scripts/run_local.py --ingest")
        return 1

    cases = [c for c in CASES if args.tag in c.tags] if args.tag else CASES

    print("=" * 78)
    print("EVALUATION")
    print("=" * 78)
    print(f"  backend        : {backend.name}")
    print(f"  index          : {stats}")
    print(f"  mode           : {settings.mode_banner()}")
    print(f"  prompt version : {settings.prompt_version}")
    print(f"  embedder       : {embedder.name}")
    print(f"  cases          : {len(cases)}")
    cov = coverage_report()
    print(f"  coverage       : {cov['answer_cases']} answer / {cov['refuse_cases']} refuse, "
          f"{len(cov['services_covered'])}/9 services, "
          f"languages {cov['languages']}")

    report: dict = {
        "backend": backend.name,
        "index": stats,
        "mode": settings.mode_banner(),
        "prompt_version": settings.prompt_version,
        "embedder": embedder.name,
        "coverage": cov,
    }

    if not args.e2e_only:
        print("\n" + "=" * 78)
        print("1. RETRIEVAL ABLATION — the evidence for hybrid over semantic-only")
        print("=" * 78)
        abl = run_ablation(backend, session, settings, embedder, cases)
        report["ablation"] = abl
        print(f"  {len(abl['per_case']) // 3} targeted cases, no service filter applied\n")
        print(f"  {'mode':<14} {'hit@1':>7} {'hit@3':>7} {'hit@8':>7} {'MRR':>7} "
              f"{'zero':>5} {'ms':>7}")
        print(f"  {'-'*14} {'-'*7} {'-'*7} {'-'*7} {'-'*7} {'-'*5} {'-'*7}")
        for mode, m in abl["modes"].items():
            print(f"  {mode:<14} {m['hit@1']:>6}% {m['hit@3']:>6}% {m['hit@8']:>6}% "
                  f"{m['mrr']:>7} {m['zero_results']:>5} {m['mean_latency_ms']:>7}")

        print("\n  Per-query-type hit@1 (this is where hybrid earns its keep):")
        bytag = ablation_by_tag(backend, session, settings, embedder)
        report["ablation_by_tag"] = bytag
        print(f"    {'query type':<14} {'n':>3} {'dense':>7} {'sparse':>7} {'hybrid':>7}")
        print(f"    {'-'*14} {'-'*3} {'-'*7} {'-'*7} {'-'*7}")
        for tag, data in bytag.items():
            m = data["hit@1_by_mode"]
            print(f"    {tag:<14} {data['n']:>3} {m['dense_only']:>6}% "
                  f"{m['sparse_only']:>6}% {m['hybrid_rrf']:>6}%")

    if not args.ablation_only:
        print("\n" + "=" * 78)
        print("2. END-TO-END BEHAVIOUR")
        print("=" * 78)
        orch = Orchestrator(settings, backend=backend)
        e2e = run_e2e(orch, session, cases)
        report["e2e"] = e2e

        print(f"\n  PASS RATE: {e2e['passed']}/{e2e['total']} = {e2e['pass_rate_pct']}%")
        print(f"  mean latency: {e2e['mean_latency_ms']} ms\n")
        print("  Scored dimensions:")
        for dim, rate in e2e["dimension_rates"].items():
            if rate is not None:
                print(f"    {dim:<22} {rate:>6}%")

        print("\n  By tag:")
        for tag, d in e2e["by_tag"].items():
            print(f"    {tag:<18} {d['passed']:>2}/{d['n']:<2} = {d['pass_rate']:>5}%")

        failures = [r for r in e2e["results"] if not r["passed"]]
        if failures:
            print(f"\n  FAILURES ({len(failures)}):")
            for r in failures:
                print(f"    [{r['case_id']}] {r['query'][:52]}")
                print(f"       {r.get('failure_note')}")
        else:
            print("\n  No failures.")

    out_path = ROOT / args.out
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(report, indent=2, default=str), encoding="utf-8")
    print(f"\n  Full report: {out_path.relative_to(ROOT)}")

    e2e_ok = report.get("e2e", {}).get("pass_rate_pct", 100) >= 80
    return 0 if e2e_ok else 1


if __name__ == "__main__":
    sys.exit(main())
