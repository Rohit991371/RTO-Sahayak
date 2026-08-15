"""Exercise the MCP server over the real stdio protocol.

This is not a unit test of tools.py — that would prove nothing about MCP. It
spawns `python -m mcp_server.server` as a subprocess, speaks JSON-RPC over
stdin/stdout, and calls each tool the way an MCP client would. If this passes,
the tools are genuinely callable over the protocol, independently of each
other.

    python scripts/test_mcp.py
"""

from __future__ import annotations

import asyncio
import base64
import json
import pathlib
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent.parent))

from mcp import ClientSession, StdioServerParameters  # noqa: E402
from mcp.client.stdio import stdio_client  # noqa: E402

ROOT = pathlib.Path(__file__).resolve().parent.parent


def show(title: str) -> None:
    print(f"\n{'-' * 72}\n{title}\n{'-' * 72}")


async def main() -> int:
    params = StdioServerParameters(
        command=sys.executable,
        args=["-m", "mcp_server.server"],
        cwd=str(ROOT),
        env=None,
    )

    failures = 0
    async with stdio_client(params) as (read, write):
        async with ClientSession(read, write) as session:
            await session.initialize()

            # ---------------------------------------------------- discovery
            show("1. tools/list")
            tools = await session.list_tools()
            for tool in tools.tools:
                # SDK 2.x renamed inputSchema -> input_schema on the model.
                schema = getattr(tool, "input_schema", None) or getattr(
                    tool, "inputSchema", {}
                )
                required = schema.get("required", [])
                props = list(schema.get("properties", {}))
                print(f"  {tool.name}")
                print(f"      required={required} properties={props}")
            names = {t.name for t in tools.tools}
            expected = {
                "retrieve_service_chunks", "build_document_checklist",
                "speech_to_text", "text_to_speech", "list_available_services",
            }
            missing = expected - names
            if missing:
                print(f"  MISSING TOOLS: {missing}")
                failures += 1

            async def call(name: str, args: dict) -> dict:
                result = await session.call_tool(name, args)
                text = result.content[0].text
                try:
                    return json.loads(text)
                except json.JSONDecodeError:
                    # Schema-rejected calls come back as a plain error string,
                    # not JSON. That is the SDK enforcing the input schema —
                    # surface it as structured data for the assertions below.
                    return {"ok": False, "schema_error": text[:200]}

            # ------------------------------------------------- catalogue
            show("2. list_available_services")
            data = await call("list_available_services", {})
            print(f"  ok={data['ok']} services={len(data.get('services', []))}")
            for s in data.get("services", [])[:3]:
                print(f"    {s['service_id']:<28} docs={s['doc_count']} "
                      f"steps={s['step_count']}")
            if not data.get("ok") or len(data.get("services", [])) != 9:
                failures += 1

            # ------------------------------------------------- retrieval
            show("3. retrieve_service_chunks — documents question, field-filtered")
            data = await call("retrieve_service_chunks", {
                "query": "what documents to transfer ownership of a bike",
                "field_groups": ["documents_required"],
                "top_k": 5,
            })
            print(f"  ok={data['ok']} mode={data['mode']} "
                  f"dense={data['dense_hits']} sparse={data['sparse_hits']} "
                  f"top={data['top_score']}")
            print(f"  filters_applied={data['filters_applied']}")
            for c in data["chunks"][:5]:
                print(f"    [{c['chunk_id']:>3}] {c['service_id']:<28} "
                      f"{c['field_group']:<19} {c['fused_score']:.5f}  "
                      f"{c['text'][:52]}")
            if not data["chunks"]:
                failures += 1
            # Field filter must be honoured, not advisory.
            if any(c["field_group"] != "documents_required" for c in data["chunks"]):
                print("  FAIL: field_groups filter leaked other sections")
                failures += 1

            show("4. retrieve_service_chunks — form-number precision (Form 28)")
            data = await call("retrieve_service_chunks",
                              {"query": "What is Form 28 used for?", "top_k": 5})
            for c in data["chunks"][:5]:
                print(f"    [{c['chunk_id']:>3}] {c['service_id']:<28} "
                      f"{c['fused_score']:.5f}  {c['text'][:56]}")
            if data["chunks"] and data["chunks"][0]["service_id"] != "VEHICLE_NOC":
                print(f"  NOTE: top hit is {data['chunks'][0]['service_id']}, "
                      "expected VEHICLE_NOC")

            show("5. retrieve_service_chunks — ablation modes on one query")
            for mode in ["dense_only", "sparse_only", "hybrid_rrf"]:
                data = await call("retrieve_service_chunks", {
                    "query": "gaadi apne naam karani hai", "mode": mode, "top_k": 3,
                })
                top = data["chunks"][0]["service_id"] if data["chunks"] else "NONE"
                print(f"    {mode:<14} -> {len(data['chunks'])} chunks, top={top}")

            # ------------------------------------------------- checklist
            show("6. build_document_checklist — called standalone, no retrieval")
            data = await call("build_document_checklist",
                              {"service_id": "VEHICLE_TRANSFER_OWNERSHIP"})
            print(f"  ok={data['ok']} verified={data['extraction_verified']} "
                  f"source={data['source_type']} as_of={data['source_date']}")
            for i, item in enumerate(data["items"], 1):
                flag = " [conditional]" if item["conditional"] else ""
                print(f"    {i}. {item['document']}{flag}")
            if len(data["items"]) != 7:
                print(f"  FAIL: expected 7 items, got {len(data['items'])}")
                failures += 1

            show("7. build_document_checklist — schema enforcement")
            data = await call("build_document_checklist", {"service_id": "LL_NEW"})
            print(f"  LL_NEW -> ok={data['ok']} items={len(data.get('items', []))}")
            # An invalid service_id must be rejected by the schema before the
            # tool body runs — that is the input-validation guarantee.
            data = await call("build_document_checklist",
                              {"service_id": "NOT_A_SERVICE"})
            rejected = not data.get("ok")
            print(f"  NOT_A_SERVICE -> rejected={rejected}")
            print(f"      {data.get('schema_error') or data.get('error')}")
            if not rejected:
                print("  FAIL: invalid enum value was accepted")
                failures += 1

            # ------------------------------------------------------ voice
            show("8. speech_to_text")
            from app.voice import _synth_wav

            audio = _synth_wav("mera driving licence renewal karna hai")
            data = await call("speech_to_text", {
                "audio_base64": base64.b64encode(audio).decode(),
                "language_hint": "hi",
            })
            print(f"  ok={data['ok']} lang={data['detected_language']} "
                  f"conf={data['confidence']} low={data['low_confidence']} "
                  f"mock={data['is_mock']}")
            print(f"  transcript: {data['transcript']}")

            show("9. speech_to_text — low confidence carries a usage warning")
            # language_hint='unknown' selects the deliberately low-confidence
            # fixture. Any other hint returns a normal transcript, because mock
            # selection is a deterministic hash of the audio bytes.
            data = await call("speech_to_text", {
                "audio_base64": base64.b64encode(b"garbled").decode(),
                "language_hint": "unknown",
            })
            print(f"  conf={data['confidence']} low={data['low_confidence']}")
            print(f"  transcript={data['transcript']!r} (empty by design)")
            print(f"  usage_note: {data['usage_note']}")
            if not data["low_confidence"]:
                print("  FAIL: 'unknown' hint must yield low confidence")
                failures += 1

            show("10. speech_to_text — invalid base64 is a clean error")
            data = await call("speech_to_text", {"audio_base64": "!!!not-base64!!!"})
            print(f"  ok={data['ok']} error={data.get('error')}")
            if data.get("ok"):
                failures += 1

            show("11. text_to_speech")
            data = await call("text_to_speech", {
                "text": "You need Form 29 and Form 30, signed by buyer and seller.",
                "language": "en",
            })
            print(f"  ok={data['ok']} bytes={data['bytes']} mime={data['mime_type']} "
                  f"mock={data['is_mock']}")
            print(f"  message: {data['message']}")
            out = ROOT / "data" / "local" / "mcp_tts.wav"
            out.parent.mkdir(parents=True, exist_ok=True)
            out.write_bytes(base64.b64decode(data["audio_base64"]))
            print(f"  wrote {out.relative_to(ROOT)}")
            if not data.get("ok") or data["bytes"] < 1000:
                failures += 1

    print(f"\n{'=' * 72}")
    print(f"MCP PROTOCOL TEST — {failures} failure(s)")
    print("=" * 72)
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(asyncio.run(main()))
