"""Verify the Streamlit script body actually executes.

Fetching http://localhost:8501 only returns Streamlit's shell HTML — the app
script runs over a websocket, so a NameError or bad API call would not show up
as an HTTP error. Streamlit's AppTest harness runs the script for real and
surfaces exceptions, so this catches render bugs that a syntax check and an
HTTP 200 both miss.

    python scripts/test_ui_render.py
"""

from __future__ import annotations

import pathlib
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent.parent))

ROOT = pathlib.Path(__file__).resolve().parent.parent


def main() -> int:
    from streamlit.testing.v1 import AppTest

    print("=" * 72)
    print("STREAMLIT RENDER TEST")
    print("=" * 72)

    app = AppTest.from_file(str(ROOT / "ui" / "streamlit_app.py"), default_timeout=120)
    app.run()

    if app.exception:
        print("\nEXCEPTIONS during initial render:")
        for exc in app.exception:
            print(f"  {exc.value}")
        return 1

    print("\n1. Initial render — no exceptions")
    print(f"   markdown blocks : {len(app.markdown)}")
    print(f"   buttons         : {len(app.button)}")
    print(f"   selectboxes     : {len(app.selectbox)}")
    print(f"   tabs            : {len(app.tabs)}")
    print(f"   text areas      : {len(app.text_area)}")

    # The sidebar stops the script when there is no index, so reaching the
    # widgets at all proves bootstrap + ingest state are healthy.
    if not app.selectbox:
        print("   FAIL: no selectboxes — sidebar likely called st.stop()")
        return 1

    headings = [m.value for m in app.markdown if m.value.startswith("#")]
    print("\n2. Headings rendered:")
    for h in headings[:6]:
        print(f"   {h.splitlines()[0][:64]}")

    # ---- exercise the real ask flow through the widget layer ----
    print("\n3. Submitting a question through the UI widgets")
    app.text_area[0].set_value(
        "What documents do I need to transfer ownership of my bike?"
    ).run()

    go = [b for b in app.button if b.label == "Get guidance"]
    if not go:
        print("   FAIL: 'Get guidance' button not found")
        return 1
    go[0].click().run()

    if app.exception:
        print("\nEXCEPTIONS after submitting a question:")
        for exc in app.exception:
            print(f"  {exc.value}")
        return 1

    body = "\n".join(m.value for m in app.markdown)
    checks = {
        "answer rendered": "answer-card" in body or "Documents required" in body,
        "checklist panel": "Document checklist" in body,
        "verbatim badge": "EXTRACTED VERBATIM FROM SOURCE" in body,
        "Form 29 present": "Form 29" in body,
        "disclaimer shown": "guidance prototype" in body.lower(),
    }
    print("   post-submit content:")
    for label, ok in checks.items():
        print(f"     {'OK  ' if ok else 'FAIL'} {label}")

    speak = [b for b in app.button if "Speak" in b.label]
    feedback = [b for b in app.button if b.label in ("👍 Yes", "👎 No")]
    print(f"   speak button    : {'present' if speak else 'MISSING'}")
    print(f"   feedback buttons: {len(feedback)}")

    dl = len(app.get("download_button")) if hasattr(app, "get") else 0
    print(f"   download button : {dl}")

    failures = sum(1 for ok in checks.values() if not ok)
    if not speak:
        failures += 1
    if len(feedback) < 2:
        failures += 1

    # ---- feedback click must not raise ----
    if feedback:
        print("\n4. Clicking thumbs-up (writes to the audit DB)")
        feedback[0].click().run()
        if app.exception:
            print("   EXCEPTIONS after feedback click:")
            for exc in app.exception:
                print(f"     {exc.value}")
            failures += 1
        else:
            after = "\n".join(m.value for m in app.markdown)
            recorded = "audit log" in after or "Thanks" in after
            print(f"   {'OK  ' if recorded else 'WARN'} confirmation shown")

    # ---- every sidebar view must render without raising ----
    # The default view is "Ask"; a NameError in Services/Analytics/Helpdesk
    # would otherwise go unnoticed until someone clicked it in a demo.
    print("\n5. Rendering every sidebar navigation view")
    VIEWS = ["Ask", "Services", "My Checklists", "Helpdesk & Tracking",
             "Analytics", "About"]
    for view in VIEWS:
        app_v = AppTest.from_file(
            str(ROOT / "ui" / "streamlit_app.py"), default_timeout=120
        )
        app_v.session_state["nav"] = view
        app_v.run()
        if app_v.exception:
            print(f"   FAIL {view}")
            for exc in app_v.exception:
                print(f"        {exc.value}")
            failures += 1
        else:
            body = "\n".join(m.value for m in app_v.markdown)
            print(f"   OK   {view:<22} "
                  f"{len(app_v.markdown):>3} markdown, {len(app_v.button):>2} buttons")
            # Spot-check that each view rendered its own distinctive content,
            # not just the shared hero banner.
            expected = {
                "Services": "What you can do here",
                "My Checklists": "My checklists",
                "Helpdesk & Tracking": "Helpdesk & tracking",
                "Analytics": "Analytics",
                "About": "model stack is entirely Sarvam",
            }.get(view)
            if expected and expected not in body:
                print(f"        WARN: expected content {expected!r} not found")

    print("\n" + "=" * 72)
    print(f"UI RENDER TEST — {failures} failure(s)")
    print("=" * 72)
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())
