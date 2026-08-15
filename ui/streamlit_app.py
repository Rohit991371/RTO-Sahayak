"""RTO Sahayak - Streamlit UI.

Layout follows the request:

  SIDEBAR   Navigation + saved checklists, helpdesk & tracking, analytics,
            query context filters, and a LIVE/MOCK badge per capability.
  CENTRE    Parivahan-style service tiles ("what we do", "which forms exist")
            as the landing view, then the ask/answer flow.

Design decisions worth stating:

* The text answer is ALWAYS rendered, regardless of input mode. Audio is
  strictly additive - a citizen on a bad connection still gets everything.
* The checklist is a visually distinct panel with a "verbatim from source"
  badge. It is the artifact a citizen carries to the RTO, so it must not read
  as prose a model composed.
* Sources, source date and the guidance-only disclaimer are never collapsed
  behind an expander.
* A MOCK/LIVE badge per capability is always visible. Demoing a mock while
  implying it is live would be dishonest.
"""

from __future__ import annotations

import base64
import pathlib
import sys

import streamlit as st

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent.parent))

from app.config import get_settings  # noqa: E402
from app.logging_setup import configure_logging  # noqa: E402
from app.models import ServiceContext  # noqa: E402

configure_logging()

st.set_page_config(
    page_title="RTO Sahayak - Odisha Transport Guidance",
    page_icon="🛺",
    layout="wide",
    initial_sidebar_state="expanded",
)

LANG_LABELS = {
    "auto": "Auto-detect", "en": "English", "hi": "हिन्दी (Hindi)",
    "or": "ଓଡ଼ିଆ (Odia)",
}
LANG_DISPLAY = {
    "en": "English", "hi": "Hindi", "or": "Odia", "hinglish": "Hinglish",
    "unknown": "Unknown",
}
OUTCOME_STYLE = {
    "answered": ("✅", "Answered"),
    "refused_no_context": ("🔍", "Not in my sources"),
    "refused_low_confidence": ("❓", "Need clarification"),
    "refused_injection": ("🛡️", "Blocked by input filter"),
    "refused_out_of_scope": ("🚫", "Out of scope"),
    "error": ("⚠️", "Error"),
}

# Tile metadata. Icons and one-line descriptions are UI copy, not data claims;
# every factual field (documents, steps, source date) comes from the DB.
SERVICE_TILES = {
    "LL_NEW": ("📝", "Learner's Licence", "First step before a driving licence"),
    "DL_NEW": ("🚗", "Driving Licence", "Permanent licence after 30 days of LL"),
    "DL_RENEWAL": ("🔄", "Renew Licence", "Before or after expiry"),
    "DL_CHANGE_OF_ADDRESS": ("🏠", "Licence Address", "Update address on your DL"),
    "VEHICLE_TRANSFER_OWNERSHIP": ("🤝", "Transfer Ownership", "Sale, auction or succession"),
    "VEHICLE_CHANGE_OF_ADDRESS": ("📍", "RC Address", "Update address on vehicle RC"),
    "DUPLICATE_RC": ("📄", "Duplicate RC", "Lost, stolen or damaged RC"),
    "VEHICLE_NOC": ("🛣️", "NOC (Form 28)", "Moving your vehicle out of state"),
    "FITNESS_RENEWAL": ("🔧", "Fitness Certificate", "Commercial & transport vehicles"),
}

st.markdown(
    """
<style>
  .stApp { background:#0d1117; }
  .hero {
      background:linear-gradient(135deg,#0d3b66 0%,#144d7c 55%,#1b5e8f 100%);
      border-radius:10px; padding:1.3rem 1.6rem; margin-bottom:1.1rem;
      border:1px solid #1f6feb33;
  }
  .hero h1 { color:#fff; margin:0 0 .3rem 0; font-size:1.6rem; }
  .hero p  { color:#c9d9e8; margin:0; font-size:.92rem; }
  .tile {
      background:#161b22; border:1px solid #30363d; border-radius:9px;
      padding:.85rem .9rem; height:100%; transition:border-color .15s;
  }
  .tile:hover { border-color:#1f6feb; }
  .tile-icon { font-size:1.7rem; line-height:1; }
  .tile-title { color:#e6edf3; font-weight:650; font-size:.95rem; margin:.35rem 0 .2rem 0; }
  .tile-sub { color:#8b949e; font-size:.78rem; line-height:1.3; }
  .tile-meta { color:#58a6ff; font-size:.72rem; margin-top:.45rem; }
  .checklist-card {
      background:#12211a; border:1px solid #2d6a4f; border-left:5px solid #40916c;
      border-radius:8px; padding:1rem 1.2rem; margin:.5rem 0 1rem 0;
  }
  .answer-card {
      background:#161b22; border:1px solid #30363d; border-radius:8px;
      padding:1rem 1.2rem; margin:.5rem 0; color:#e6edf3; line-height:1.55;
  }
  .disclaimer {
      background:#2a1f0e; border-left:4px solid #d29922; border-radius:6px;
      padding:.7rem 1rem; font-size:.86rem; color:#e3b341; margin:.6rem 0;
  }
  .caveat {
      background:#1c2128; border-left:3px solid #6e7681; border-radius:4px;
      padding:.45rem .8rem; font-size:.82rem; color:#adbac7; margin:.3rem 0;
  }
  .badge {
      display:inline-block; padding:.12rem .5rem; border-radius:10px;
      font-size:.7rem; font-weight:600; margin-right:.3rem;
  }
  .badge-live { background:#0f5132; color:#75dfa0; }
  .badge-mock { background:#413a10; color:#e3b341; }
  .badge-src  { background:#0d3b66; color:#7cc4ff; }
  .badge-cond { background:#3d2c00; color:#e3b341; }
  .doc-item { padding:.3rem 0; border-bottom:1px solid #21262d; color:#e6edf3; }
  .stat { font-size:1.5rem; font-weight:700; color:#7cc4ff; }
  .sect { color:#8b949e; font-size:.74rem; letter-spacing:.06em;
          text-transform:uppercase; margin:.9rem 0 .35rem 0; }
</style>
""",
    unsafe_allow_html=True,
)


# ---------------------------------------------------------------------------
@st.cache_resource(show_spinner=False)
def bootstrap():
    """Backend + orchestrator, built once per Streamlit process."""
    from app.backend import get_backend
    from app.orchestrator import Orchestrator

    settings = get_settings()
    backend = get_backend(settings)
    session = backend.session()
    orch = Orchestrator(settings, backend=backend)
    return settings, backend, session, orch


try:
    SETTINGS, BACKEND, SESSION, ORCH = bootstrap()
    STATS = BACKEND.stats(SESSION)
    BOOT_ERROR = None
except Exception as exc:  # noqa: BLE001
    SETTINGS = get_settings()
    BACKEND = SESSION = ORCH = None
    STATS = {}
    BOOT_ERROR = f"{type(exc).__name__}: {exc}"


def badge(label: str, kind: str) -> str:
    return f'<span class="badge badge-{kind}">{label}</span>'


# Session state defaults
for key, default in [
    ("nav", "Ask"), ("saved_checklists", []), ("tracked", []),
    ("last_text_resp", None), ("last_voice_resp", None), ("pending_query", ""),
    ("forced_service", None), ("staff_view", False),
]:
    st.session_state.setdefault(key, default)


# ---------------------------------------------------------------------------
# SIDEBAR
# ---------------------------------------------------------------------------
with st.sidebar:
    st.markdown("### 🛺 RTO Sahayak")
    st.caption("Odisha transport & RTO guidance")

    if BOOT_ERROR:
        st.error(f"Startup failed: {BOOT_ERROR}")
        st.code("python scripts/run_local.py --ingest")
        st.stop()
    if STATS.get("embedded_chunks", 0) == 0:
        st.warning("No indexed content.")
        st.code("python scripts/run_local.py --ingest")
        st.stop()

    NAV_BASIC = ["Ask", "Services", "My Checklists", "About"]
    NAV_STAFF = ["Ask", "Services", "My Checklists", "Helpdesk & Tracking",
                 "Analytics", "About"]
    nav_options = NAV_STAFF if st.session_state["staff_view"] else NAV_BASIC
    if st.session_state["nav"] not in nav_options:
        st.session_state["nav"] = "Ask"
    nav = st.radio(
        "Go to", nav_options, key="nav", label_visibility="collapsed",
    )
    st.session_state["staff_view"] = st.checkbox(
        "Staff / helpdesk view", value=st.session_state["staff_view"],
        help="Shows helpdesk tracking and analytics. Citizens don't need this.",
    )

    st.markdown('<div class="sect">System mode</div>', unsafe_allow_html=True)
    mode = SETTINGS.mode_banner()
    st.markdown(
        " ".join(badge(f"{k.upper()}: {v}", "live" if v == "LIVE" else "mock")
                 for k, v in mode.items()),
        unsafe_allow_html=True,
    )
    models = SETTINGS.model_banner()
    st.caption(
        f"chat `{models['chat']}` · stt `{models['stt']}` · tts `{models['tts']}`\n\n"
        f"vision `{models['vision']}` · embed `{models['embeddings']}`"
    )
    if all(v == "MOCK" for v in mode.values()):
        st.caption(
            "No SARVAM_API_KEY set: answers are assembled directly from source "
            "records (accurate, less conversational); voice and vision return "
            "realistic mocks."
        )
    st.caption(f"Backend: {BACKEND.name}")
    st.caption(
        f"{STATS['services']} services · {STATS['chunks']} chunks · "
        f"{STATS['embedded_chunks']} embedded"
    )

    # ---- saved checklists ----
    st.markdown('<div class="sect">My checklists</div>', unsafe_allow_html=True)
    saved = st.session_state["saved_checklists"]
    if not saved:
        st.caption("None yet. Generate an answer and click **Save checklist**.")
    else:
        for i, cl in enumerate(saved):
            done = sum(1 for v in cl["checked"].values() if v)
            with st.expander(f"{cl['service_name'][:26]} · {done}/{len(cl['items'])}",
                             expanded=False):
                for j, item in enumerate(cl["items"]):
                    cl["checked"][str(j)] = st.checkbox(
                        item["document"][:70],
                        value=cl["checked"].get(str(j), False),
                        key=f"sv_{i}_{j}",
                    )
                if st.button("Remove", key=f"rm_{i}"):
                    saved.pop(i)
                    st.rerun()

    # ---- tracking ----
    st.markdown('<div class="sect">Tracking</div>', unsafe_allow_html=True)
    tracked = st.session_state["tracked"]
    if not tracked:
        st.caption("Track a service to keep a note of where you are.")
    else:
        for i, t in enumerate(tracked):
            st.caption(f"**{t['service_name'][:24]}** — {t['stage']}")
    st.caption(
        "Tracking is a local demo aid. It does **not** read live application "
        "status from Parivahan."
    )

    # ---- query context ----
    st.markdown('<div class="sect">Query context</div>', unsafe_allow_html=True)
    st.caption("Narrowing these improves retrieval precision.")
    services = BACKEND.list_services(SESSION)
    svc_options = ["(let the assistant decide)"] + [s["service_name"] for s in services]
    forced = st.session_state.get("forced_service")
    idx = 0
    if forced:
        for n, s in enumerate(services):
            if s["service_id"] == forced:
                idx = n + 1
                break
    svc_choice = st.selectbox("Service", svc_options, index=idx)
    selected_service_id = None
    if svc_choice != svc_options[0]:
        selected_service_id = next(
            s["service_id"] for s in services if s["service_name"] == svc_choice
        )

    lang_choice = st.selectbox(
        "Language", list(LANG_LABELS.keys()),
        format_func=lambda k: LANG_LABELS[k], index=0,
    )
    applicant = st.selectbox("Applicant type",
                             ["(any)", "individual", "commercial"], index=0)
    vehicle = st.selectbox(
        "Vehicle type",
        ["(any)", "two_wheeler", "four_wheeler", "commercial_or_transport"], index=0,
    )
    want_checklist = st.checkbox("Include document checklist", value=True)


def build_context() -> ServiceContext:
    return ServiceContext(
        service_id=selected_service_id,
        state="Odisha",
        applicant_type=None if applicant == "(any)" else applicant,  # type: ignore[arg-type]
        vehicle_type=None if vehicle == "(any)" else vehicle,  # type: ignore[arg-type]
    )


# ---------------------------------------------------------------------------
def render_response(resp, key_prefix: str) -> None:
    icon, label = OUTCOME_STYLE.get(resp.outcome, ("•", resp.outcome))

    cols = st.columns([2, 1, 1, 1])
    cols[0].markdown(f"**{icon} {label}**")
    cols[1].caption(f"Language: {LANG_DISPLAY.get(resp.detected_language, '?')}")
    cols[2].caption(f"Input: {resp.input_mode}")
    cols[3].caption(f"{resp.latency_ms} ms")

    st.markdown(
        f'<div class="answer-card">{resp.answer}</div>'.replace("\n", "<br>"),
        unsafe_allow_html=True,
    )

    # ---- disambiguation ----
    if resp.needs_disambiguation and resp.disambiguation_options:
        st.info("**Which do you mean?** Pick one for a precise answer.")
        mapping = {
            "Driving licence address": "DL_CHANGE_OF_ADDRESS",
            "Vehicle RC address": "VEHICLE_CHANGE_OF_ADDRESS",
            "Learner's licence": "LL_NEW",
            "Permanent driving licence": "DL_NEW",
            "Driving licence renewal": "DL_RENEWAL",
            "Vehicle fitness renewal": "FITNESS_RENEWAL",
        }
        ocols = st.columns(len(resp.disambiguation_options))
        for i, opt in enumerate(resp.disambiguation_options):
            if ocols[i].button(opt, key=f"{key_prefix}_dis_{i}", width="stretch"):
                st.session_state["forced_service"] = mapping.get(opt)
                st.session_state["pending_query"] = getattr(resp, "_query", "") or \
                    st.session_state.get("pending_query", "")
                st.rerun()

    # ---- checklist ----
    if resp.checklist:
        cl = resp.checklist
        st.markdown("#### 📋 Document checklist")
        badges = badge("EXTRACTED VERBATIM FROM SOURCE",
                       "live" if cl.extraction_verified else "mock")
        badges += badge(f"SOURCE: {cl.source_type}", "src")
        badges += badge(f"AS OF {cl.source_date}", "src")
        items_html = "".join(
            f'<div class="doc-item">{i + 1}. {item.document}'
            + (badge("IF APPLICABLE", "cond") if item.conditional else "")
            + (f'<br><span style="color:#8b949e;font-size:.82rem;">↳ {item.note}</span>'
               if item.note else "")
            + "</div>"
            for i, item in enumerate(cl.items)
        )
        st.markdown(
            f'<div class="checklist-card">{badges}'
            f'<div style="margin-top:.6rem;font-weight:600;color:#e6edf3;">'
            f'{cl.service_name}</div>{items_html}</div>',
            unsafe_allow_html=True,
        )
        if cl.dropped_hallucinated_items:
            st.warning(
                f"{len(cl.dropped_hallucinated_items)} model-suggested item(s) "
                "dropped - not present in the official source record: "
                + ", ".join(f'"{d[:70]}"' for d in cl.dropped_hallucinated_items)
            )

        bcols = st.columns([1, 1, 2])
        if bcols[0].button("💾 Save checklist", key=f"{key_prefix}_save",
                           width="stretch"):
            st.session_state["saved_checklists"].append({
                "service_id": cl.service_id, "service_name": cl.service_name,
                "items": [{"document": i.document, "conditional": i.conditional}
                          for i in cl.items],
                "checked": {},
            })
            st.success("Saved to the sidebar.")
        if bcols[1].button("📌 Track this", key=f"{key_prefix}_track",
                           width="stretch"):
            st.session_state["tracked"].append({
                "service_id": cl.service_id, "service_name": cl.service_name,
                "stage": "Preparing documents",
            })
            st.success("Tracking in the sidebar.")
        bcols[2].download_button(
            "⬇ Download",
            data="\n".join(
                [f"{cl.service_name} - document checklist",
                 f"Source: {cl.source_url or 'n/a'} (as of {cl.source_date})", ""]
                + [f"[ ] {i.document}" + (" (if applicable)" if i.conditional else "")
                   for i in cl.items]
                + ["", "Guidance only - verify on the official portal."]
            ),
            file_name=f"checklist_{cl.service_id}.txt",
            key=f"{key_prefix}_dl", width="stretch",
        )

    # ---- speak ----
    if resp.answer:
        scols = st.columns([1, 3])
        if scols[0].button("🔊 Speak this", key=f"{key_prefix}_speak",
                           width="stretch"):
            with st.spinner("Synthesising with Bulbul..."):
                audio_b64, mime, is_mock, msg = ORCH.speak_answer(resp, session=SESSION)
            if audio_b64:
                st.audio(base64.b64decode(audio_b64), format=mime)
                if msg:
                    st.caption(f"ℹ️ {msg}")
            else:
                st.error(msg or "Speech synthesis unavailable.")

    for c in resp.caveats:
        st.markdown(f'<div class="caveat">ℹ️ {c}</div>', unsafe_allow_html=True)
    st.markdown(f'<div class="disclaimer">⚖️ {resp.disclaimer}</div>',
                unsafe_allow_html=True)

    if resp.sources:
        st.markdown("**Sources**")
        for s in resp.sources:
            link = f"[{s.label}]({s.source_url})" if s.source_url else s.label
            st.caption(f"• {link} — {s.source_type}, as of {s.source_date}")

    # ---- feedback ----
    st.markdown("**Was this helpful?**")
    fb_key = f"fb_done_{resp.request_id}"
    if st.session_state.get(fb_key):
        st.success(st.session_state[fb_key])
    else:
        fcols = st.columns([1, 1, 3])
        if fcols[0].button("👍 Yes", key=f"{key_prefix}_up", width="stretch"):
            BACKEND.save_feedback(SESSION, resp.request_id, 1, None, None)
            st.session_state[fb_key] = "Thanks - recorded in the audit log."
            st.rerun()
        if fcols[1].button("👎 No", key=f"{key_prefix}_down", width="stretch"):
            st.session_state[f"show_reason_{resp.request_id}"] = True
        if st.session_state.get(f"show_reason_{resp.request_id}"):
            reason = st.selectbox(
                "What was wrong?",
                ["wrong_service", "missing_document", "outdated_info",
                 "unclear_language", "not_answered", "wrong_language", "other"],
                key=f"{key_prefix}_reason",
            )
            comment = st.text_input(
                "Anything else? (personal details are removed automatically)",
                key=f"{key_prefix}_comment",
            )
            if st.button("Submit feedback", key=f"{key_prefix}_submit"):
                from app.guardrails import redact_pii

                BACKEND.save_feedback(
                    SESSION, resp.request_id, -1, reason,
                    redact_pii(comment).text if comment else None,
                )
                st.session_state[fb_key] = "Thanks - this helps improve the service."
                st.rerun()

    with st.expander("🔬 Pipeline detail (retrieval, guardrails, model)"):
        c1, c2 = st.columns(2)
        c1.caption("**Routing & retrieval**")
        c1.write({
            "resolved_service_id": resp.resolved_service_id,
            "retrieval_mode": resp.retrieval_mode,
            "top_fused_score": resp.top_score,
            "citations": len(resp.citations),
            "outcome": resp.outcome,
        })
        c2.caption("**Generation & guardrails**")
        c2.write({
            "prompt_version": resp.prompt_version,
            "model_used": resp.model_used,
            "model_fallback_used": resp.model_fallback_used,
            "pii_redacted": resp.pii_redacted or "none",
            "guardrail_flags": resp.guardrail_flags or "none",
        })
        if resp.citations:
            st.caption("**Cited chunks** - every claim traces to one of these")
            for cit in resp.citations:
                st.caption(f"• chunk #{cit.chunk_id} — {cit.label} ({cit.source_date})")


def run_ask(query: str, *, voice: bool = False, audio: bytes | None = None,
            vlang: str | None = None) -> None:
    ctx = build_context()
    forced = st.session_state.pop("forced_service", None)
    if forced:
        ctx.service_id = forced
    if voice:
        with st.spinner("Transcribing with Saaras and retrieving..."):
            resp = ORCH.ask_from_audio(
                SESSION, audio_bytes=audio or b"", language_hint=vlang,
                context=ctx, session_id="ui-voice", want_checklist=want_checklist,
            )
        st.session_state["last_voice_resp"] = resp
    else:
        with st.spinner("Retrieving from official records..."):
            resp = ORCH.ask(
                SESSION, query=query, context=ctx,
                language=None if lang_choice == "auto" else lang_choice,
                session_id="ui", want_checklist=want_checklist,
            )
        st.session_state["last_text_resp"] = resp


# ===========================================================================
# CENTRE
# ===========================================================================
st.markdown(
    '<div class="hero"><h1>🛺 RTO Sahayak</h1>'
    "<p>Grounded guidance for Odisha transport &amp; RTO services - ask by typing "
    "or speaking, in English, Hindi, Odia or Hinglish. Every answer cites its "
    "source; every checklist is taken verbatim from official records. "
    "Guidance prototype, not an official service.</p></div>",
    unsafe_allow_html=True,
)

# ---------------------------------------------------------------- Services
if nav == "Services":
    st.markdown("#### What you can do here")
    st.caption(
        "Nine Odisha transport services, prepared from odishatransport.gov.in "
        "and parivahan.gov.in. Click a tile to scope your question to it."
    )
    rows = [services[i:i + 3] for i in range(0, len(services), 3)]
    for row in rows:
        cols = st.columns(3)
        for col, s in zip(cols, row):
            icon, title, sub = SERVICE_TILES.get(
                s["service_id"], ("📄", s["service_name"], "")
            )
            warn = " ⚠️" if s["ingest_warnings"] else ""
            with col:
                st.markdown(
                    f'<div class="tile"><div class="tile-icon">{icon}</div>'
                    f'<div class="tile-title">{title}{warn}</div>'
                    f'<div class="tile-sub">{sub}</div>'
                    f'<div class="tile-meta">{s["doc_count"]} documents · '
                    f'{s["step_count"]} steps</div></div>',
                    unsafe_allow_html=True,
                )
                if st.button("Open", key=f"tile_{s['service_id']}", width="stretch"):
                    st.session_state["forced_service"] = s["service_id"]
                    st.session_state["pending_query"] = (
                        f"What documents do I need for {s['service_name']}?"
                    )
                    st.session_state["nav"] = "Ask"
                    st.rerun()
                if s["ingest_warnings"]:
                    with st.expander("Data-quality notes"):
                        for w in s["ingest_warnings"]:
                            st.warning(f"**{w.get('code')}** — {w.get('detail','')[:230]}")

    st.divider()
    st.markdown("#### Official forms")
    st.caption(
        "Statutory forms referenced by these services. Form text is digitised "
        "with Sarvam Vision, which caps every request at 10 pages - longer PDFs "
        "are split client-side and reassembled."
    )
    FORMS = [
        ("Form 1 / 1A", "Self-declaration / medical certificate", "LL, DL >40yrs"),
        ("Form 2", "Application for learner's licence", "LL_NEW"),
        ("Form 4", "Application for permanent DL", "DL_NEW"),
        ("Form 9", "Application for renewal of DL", "DL_RENEWAL"),
        ("Form 26", "Application for duplicate RC", "DUPLICATE_RC"),
        ("Form 28", "No Objection Certificate", "VEHICLE_NOC"),
        ("Form 29", "Notice of transfer of ownership", "TRANSFER"),
        ("Form 30", "Application for transfer of ownership", "TRANSFER"),
        ("Form 31", "Transfer on death of owner", "TRANSFER (succession)"),
    ]
    for chunk_row in [FORMS[i:i + 3] for i in range(0, len(FORMS), 3)]:
        cols = st.columns(3)
        for col, (name, desc, used) in zip(cols, chunk_row):
            col.markdown(
                f'<div class="tile"><div class="tile-title">📑 {name}</div>'
                f'<div class="tile-sub">{desc}</div>'
                f'<div class="tile-meta">used in: {used}</div></div>',
                unsafe_allow_html=True,
            )

# ---------------------------------------------------------------- Ask
elif nav == "Ask":
    tab_text, tab_voice, tab_doc = st.tabs(
        ["💬 Type", "🎤 Speak", "📷 Read my document"]
    )

    with tab_text:
        EXAMPLES = [
            "What documents do I need to transfer ownership of my bike?",
            "gaadi apne naam karani hai, kya kagaz chahiye",
            "मुझे लर्निंग लाइसेंस के लिए क्या कागजात चाहिए?",
            "I need to change my address",
            "What is Form 28 used for?",
            "I am 17, can I apply for a scooter learner licence?",
        ]
        st.caption("Try an example:")
        ecols = st.columns(3)
        for i, ex in enumerate(EXAMPLES):
            if ecols[i % 3].button(ex[:42] + ("..." if len(ex) > 42 else ""),
                                   key=f"ex_{i}", width="stretch"):
                st.session_state["pending_query"] = ex
                st.rerun()

        query = st.text_area(
            "Your question", value=st.session_state.pop("pending_query", ""),
            height=90, key="ask_query",
            placeholder="e.g. What documents do I need for a duplicate RC?",
        )
        if st.button("Get guidance", type="primary", key="ask_go") and query.strip():
            run_ask(query)

        if st.session_state.get("last_text_resp"):
            st.divider()
            render_response(st.session_state["last_text_resp"], "text")

    with tab_voice:
        st.caption(
            "Audio → Saaras v3 → the same pipeline as typed text. The written "
            "answer is always shown; audio playback is additional."
        )
        if SETTINGS.mode_banner()["stt"] == "MOCK":
            st.info(
                "STT is mocked (no SARVAM_API_KEY): a realistic recorded-style "
                "transport question is returned instead of transcribing your audio."
            )
        audio_bytes: bytes | None = None
        try:
            from audio_recorder_streamlit import audio_recorder

            audio_bytes = audio_recorder(text="Click to record", icon_size="2x",
                                         key="rec")
        except ImportError:
            st.caption("Recorder component unavailable - upload a file instead.")
        up = st.file_uploader("...or upload a recording",
                              type=["wav", "mp3", "m4a", "ogg"])
        if up is not None:
            audio_bytes = up.read()
        vlang = st.selectbox(
            "Spoken language", ["auto", "hi", "or", "en", "unknown"],
            format_func=lambda k: {
                "auto": "Auto-detect", "hi": "हिन्दी", "or": "ଓଡ଼ିଆ",
                "en": "English", "unknown": "(demo: force low confidence)",
            }[k],
        )
        if audio_bytes:
            st.audio(audio_bytes)
            st.caption(f"{len(audio_bytes) // 1024} KB")
            if st.button("Transcribe & answer", type="primary", key="voice_go"):
                run_ask("", voice=True, audio=audio_bytes,
                        vlang=None if vlang == "auto" else vlang)
        if st.session_state.get("last_voice_resp"):
            st.divider()
            render_response(st.session_state["last_voice_resp"], "voice")

    with tab_doc:
        st.markdown("#### Read a document with Sarvam Vision")
        st.caption(
            "Upload an RC, licence or form (PDF or photo) and Sarvam Vision "
            "extracts the text. PDFs over 10 pages are split automatically - "
            "Sarvam's Document AI rejects larger requests, and the cap is not "
            "raised by plan tier."
        )
        if SETTINGS.mode_banner()["vision"] == "MOCK":
            st.info(
                "Vision is mocked (no SARVAM_API_KEY). Output is filename-derived "
                "placeholder text, clearly labelled - not real OCR."
            )
        st.warning(
            "Do not upload documents containing real licence or registration "
            "numbers. This is a prototype; extracted text is PII-redacted before "
            "any further processing, but the safest choice is a sample document."
        )
        doc = st.file_uploader("Document", type=["pdf", "png", "jpg", "jpeg"],
                               key="vis_up")
        if doc is not None and st.button("Read document", type="primary",
                                        key="vis_go"):
            from app.guardrails import redact_pii
            from app.vision import get_vision

            data = doc.read()
            with st.spinner("Digitising with Sarvam Vision..."):
                result = get_vision(SETTINGS).digitise_upload(
                    data, filename=doc.name
                )
            if not result.ok:
                st.error(f"Could not read that document: {result.error}")
            else:
                st.success(
                    f"Read {len(result.pages)} page(s) in {result.batches} batch(es)"
                    + (" (mock)" if result.is_mock else "")
                )
                if result.error:
                    st.warning(result.error)
                red = redact_pii(result.full_text())
                if red.had_pii:
                    st.info(
                        "Redacted before display: "
                        + ", ".join(red.types_found)
                    )
                for page in result.pages:
                    with st.expander(f"Page {page.page_number}", expanded=len(result.pages) == 1):
                        st.markdown(redact_pii(page.text).text)

# ---------------------------------------------------------------- Checklists
elif nav == "My Checklists":
    st.markdown("#### My checklists")
    saved = st.session_state["saved_checklists"]
    if not saved:
        st.info(
            "No saved checklists yet. Ask a question, then click "
            "**Save checklist** on the answer."
        )
    else:
        for i, cl in enumerate(saved):
            done = sum(1 for v in cl["checked"].values() if v)
            st.markdown(f"##### {cl['service_name']}  ·  {done}/{len(cl['items'])} ready")
            st.progress(done / max(len(cl["items"]), 1))
            for j, item in enumerate(cl["items"]):
                cl["checked"][str(j)] = st.checkbox(
                    item["document"] + (" *(if applicable)*" if item["conditional"] else ""),
                    value=cl["checked"].get(str(j), False), key=f"mc_{i}_{j}",
                )
            st.divider()

# ---------------------------------------------------------------- Helpdesk
elif nav == "Helpdesk & Tracking":
    st.markdown("#### Helpdesk & tracking")
    st.caption(
        "For CSC operators and helpdesk staff: what citizens are asking, what "
        "the assistant could not answer, and where each tracked application is."
    )
    st.warning(
        "Tracking here is a local demo aid only. It does not read live "
        "application status from Parivahan - use the official portal for that."
    )

    tracked = st.session_state["tracked"]
    st.markdown("##### Tracked applications")
    if not tracked:
        st.caption("Nothing tracked. Click **Track this** on an answer.")
    else:
        STAGES = ["Preparing documents", "Applied online", "Fee paid",
                  "Slot booked", "Visited RTO", "Completed"]
        for i, t in enumerate(tracked):
            c1, c2, c3 = st.columns([3, 3, 1])
            c1.markdown(f"**{t['service_name']}**")
            t["stage"] = c2.selectbox(
                "Stage", STAGES, index=STAGES.index(t["stage"]),
                key=f"tr_{i}", label_visibility="collapsed",
            )
            if c3.button("✕", key=f"untr_{i}"):
                tracked.pop(i)
                st.rerun()
            st.progress((STAGES.index(t["stage"]) + 1) / len(STAGES))

    st.divider()
    st.markdown("##### Escalation routes (from the source records)")
    for s in services:
        rec = BACKEND.get_service_record(SESSION, s["service_id"])
        if rec and rec.get("grievance_pointers"):
            with st.expander(s["service_name"]):
                st.write(rec["grievance_pointers"])

    st.divider()
    st.markdown("##### Unanswered questions - the queue to act on")
    ins = BACKEND.insights(SESSION)
    if ins["unanswered"]:
        st.dataframe(
            [{"when": r["created_at"], "query": r["query_redacted"][:70],
              "outcome": r["outcome"], "lang": r["detected_language"]}
             for r in ins["unanswered"]],
            width="stretch", hide_index=True,
        )
    else:
        st.caption("Nothing unanswered yet.")

# ---------------------------------------------------------------- Analytics
elif nav == "Analytics":
    st.markdown("#### Analytics")
    st.caption(
        "Live from the audit log. Every request is recorded, including refusals - "
        "a refusal that isn't logged is a metric that lies."
    )
    ins = BACKEND.insights(SESSION)
    m = ins.get("quality_metrics") or {}
    if not m.get("total_requests"):
        st.info("No requests logged yet. Ask a question first.")
    else:
        cols = st.columns(5)
        for col, (label, key, suffix) in zip(cols, [
            ("Requests", "total_requests", ""),
            ("Answer rate", "answer_rate_pct", "%"),
            ("Citation rate", "citation_rate_pct", "%"),
            ("Validation fails", "validation_failure_pct", "%"),
            ("PII redacted", "pii_redaction_rate_pct", "%"),
        ]):
            col.markdown(
                f'<div class="stat">{m.get(key, 0)}{suffix}</div>'
                f'<div style="color:#8b949e;font-size:.8rem;">{label}</div>',
                unsafe_allow_html=True,
            )
        st.caption(
            "Answer rate is deliberately **not** maximised: refusing correctly "
            "(ambiguous, off-domain, or unsupported by sources) is a success."
        )

        st.divider()
        c1, c2 = st.columns(2)
        with c1:
            st.markdown("##### Most-asked services")
            if ins["service_demand"]:
                st.bar_chart(
                    {r["service_id"]: r["request_count"] for r in ins["service_demand"]}
                )
                st.dataframe(ins["service_demand"], width="stretch", hide_index=True)
            st.markdown("##### Language & modality mix")
            if ins["language_mix"]:
                st.dataframe(ins["language_mix"], width="stretch", hide_index=True)
        with c2:
            st.markdown("##### Most-requested documents")
            st.caption("Derived from the checklists actually returned to citizens.")
            doc_counts: dict[str, int] = {}
            for row in ins["service_demand"]:
                rec = BACKEND.get_service_record(SESSION, row["service_id"])
                if not rec:
                    continue
                for d in rec.get("documents_required") or []:
                    key = str(d)[:44]
                    doc_counts[key] = doc_counts.get(key, 0) + row["request_count"]
            if doc_counts:
                top = dict(sorted(doc_counts.items(), key=lambda kv: -kv[1])[:10])
                st.bar_chart(top)
            else:
                st.caption("No checklists returned yet.")

            st.markdown("##### Feedback")
            if ins["feedback_summary"]:
                st.dataframe(ins["feedback_summary"], width="stretch",
                             hide_index=True)
            else:
                st.caption("No feedback yet.")

        st.divider()
        st.markdown("##### Recent requests (audit trail)")
        st.dataframe(
            [{k: v for k, v in r.items()
              if k in ("created_at", "input_mode", "query_redacted",
                       "detected_language", "resolved_service_id", "outcome",
                       "latency_ms", "rating")}
             for r in BACKEND.recent_audit(SESSION, 25)],
            width="stretch", hide_index=True,
        )

# ---------------------------------------------------------------- About
else:
    st.markdown(
        """
#### What this is
A **guidance prototype** for Odisha transport/RTO services, grounded in a
prepared dataset of 9 services from odishatransport.gov.in and parivahan.gov.in.

#### The model stack is entirely Sarvam
| Capability | Model |
|---|---|
| Chat / generation | **Sarvam-105B** (`/v2/chat/completions`, 128K context) |
| Speech to text | **Saaras v3** |
| Text to speech | **Bulbul v3** |
| Document OCR | **Sarvam Vision 1.5** (Document AI) |
| Embeddings | **sarvam-1**, run locally, mean-pooled to 2048 dims |

Two things about embeddings worth stating plainly, because they are
counter-intuitive: Sarvam publishes **no embeddings endpoint**, and `sarvam-1`
is a *base text-generation* model whose own card says it "cannot be used
directly as a chat or an instruction-following model". So embeddings come from
loading sarvam-1 locally and mean-pooling its last hidden states - genuinely
multilingual over 10 Indic languages, which is what a lexical embedder cannot do.

#### What it will not do
It cannot approve applications, issue licences, take payments, book real
appointments, cancel challans, or check live application status. It does not
give legal interpretations. Use
[sarathi.parivahan.gov.in](https://sarathi.parivahan.gov.in) (licences) or
[parivahan.gov.in](https://parivahan.gov.in) (vehicles) for those.

#### How an answer is produced
1. **PII redaction** - licence/vehicle/Aadhaar/phone numbers removed *before*
   any text leaves the process. Only redacted text is stored.
2. **Injection screen**, **scope check**, **language detection**.
3. **Intent routing** - resolves service and record section. Genuinely
   ambiguous queries are **asked about, not guessed at**.
4. **Hybrid retrieval** - sarvam-1 dense vectors (pgvector HNSW over a halfvec
   cast) + BM25 keyword search, fused by reciprocal rank fusion, with metadata
   filters applied *inside* the query.
5. **Grounded generation** - Sarvam-105B may use only retrieved text, must cite
   chunk IDs, and is constrained by a JSON schema. Citations pointing at chunks
   it was never given are dropped and flagged.
6. **Checklist extraction** - documents come **verbatim from the structured
   record**, never from the model. Any invented item is discarded by a validator.

#### Known limitations - stated plainly
* **The source data self-contradicts on DL validity.** `DL_NEW` says "20 years
  or until age 50"; `DL_RENEWAL` says "10 years or up to age 60". Both records
  are flagged and both values shown; the system does not pick a winner, because
  silently editing source data would void the grounding guarantee.
* **No fee amounts.** The dataset has no fee schedule, so the assistant will
  not state fees.
* **Odisha only**, 9 services. `state` is a constant in this dataset.
* **Vision is capped at 10 pages per request** by Sarvam's API. Longer PDFs are
  split and reassembled; a partially-failed document is reported as partial.
* **Mock modes are labelled, never disguised.** Without a key: answers are
  extractive from source records, voice returns recorded-style fixtures, and
  vision returns filename-derived placeholder text.
"""
    )
    st.divider()
    st.caption(f"Backend: {BACKEND.name} · Prompt version: {SETTINGS.prompt_version}")
    st.caption(f"Mode: {SETTINGS.mode_banner()}")
    st.caption(f"Models: {SETTINGS.model_banner()}")
