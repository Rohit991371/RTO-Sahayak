"""One place that configures logging for every entrypoint.

Imported (and its configure() called) from app/api.py, ui/streamlit_app.py,
scripts/run_local.py and mcp_server/server.py, so a request made through any
of them prints the same shape of line to the terminal:

    16:42:03.114  INFO    orchestrator.step    [a1b2c3d4] pii_redaction        done in 0.4ms
    16:42:03.119  INFO    orchestrator.step    [a1b2c3d4] retrieval            done in 4.8ms  chunks=8 top_score=0.041
    16:42:03.402  INFO    orchestrator.step    [a1b2c3d4] generation           done in 283.1ms model=sarvam-105b

That request_id in [brackets] is what ties every step of one citizen's
question together in the terminal, and matches request_id in the audit_log
table / the response shown in the UI's "Pipeline detail" expander.
"""

from __future__ import annotations

import logging
import os
import time
from contextlib import contextmanager

_CONFIGURED = False


def configure_logging(level: str | None = None) -> None:
    """Idempotent: safe to call from every entrypoint without duplicating
    handlers (force=True replaces any handlers a library set up first)."""
    global _CONFIGURED
    lvl = (level or os.getenv("LOG_LEVEL", "INFO")).upper()
    logging.basicConfig(
        level=lvl,
        format="%(asctime)s.%(msecs)03d  %(levelname)-7s %(name)-22s %(message)s",
        datefmt="%H:%M:%S",
        force=True,
    )
    # These two are noisy at INFO and rarely useful for a citizen-facing demo.
    logging.getLogger("httpx").setLevel(max(logging.WARNING, logging.getLogger().level))
    logging.getLogger("watchdog").setLevel(logging.WARNING)
    _CONFIGURED = True


step_logger = logging.getLogger("orchestrator.step")


@contextmanager
def log_step(name: str, request_id: str = "", **fields):
    """Wraps one pipeline step, logging start, elapsed time, and outcome.

    Usage:
        with log_step("retrieval", request_id, service=intent.service_id):
            chunks = do_retrieval(...)

    On an exception inside the block, logs the step as FAILED with elapsed
    time and re-raises — nothing is swallowed.
    """
    tag = f"[{request_id[:8]}]" if request_id else ""
    extra = " ".join(f"{k}={v}" for k, v in fields.items() if v is not None)
    started = time.perf_counter()
    step_logger.info("%s %-22s started  %s", tag, name, extra)
    try:
        yield
    except Exception as exc:  # noqa: BLE001 - re-raised, just logged first
        elapsed = (time.perf_counter() - started) * 1000
        step_logger.error(
            "%s %-22s FAILED   in %7.1fms  %s: %s", tag, name, elapsed,
            type(exc).__name__, exc,
        )
        raise
    else:
        elapsed = (time.perf_counter() - started) * 1000
        step_logger.info("%s %-22s done    in %7.1fms  %s", tag, name, elapsed, extra)
