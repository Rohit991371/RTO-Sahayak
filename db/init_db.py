"""Database initialisation / migration runner.

Idempotent: every statement in db/migrations/*.sql is CREATE ... IF NOT
EXISTS or CREATE OR REPLACE, so running this repeatedly is safe. Applied
files are recorded in schema_migrations so a re-run is also cheap.

Usage:
    python -m db.init_db              # wait for DB, apply migrations
    python -m db.init_db --drop       # DESTRUCTIVE: drop then re-create
    python -m db.init_db --check      # report state, apply nothing
"""

from __future__ import annotations

import argparse
import logging
import pathlib
import sys
import time

from sqlalchemy import text

from db.session import build_engine, get_database_url, healthcheck

logging.basicConfig(
    level=logging.INFO, format="%(asctime)s  %(levelname)-7s %(message)s"
)
logger = logging.getLogger("init_db")

MIGRATIONS_DIR = pathlib.Path(__file__).parent / "migrations"

TRACKING_TABLE = """
CREATE TABLE IF NOT EXISTS schema_migrations (
    filename    TEXT PRIMARY KEY,
    applied_at  TIMESTAMPTZ NOT NULL DEFAULT now()
);
"""

# Ordered child-first so FK constraints do not block the drop.
DROP_SQL = """
DROP VIEW  IF EXISTS v_quality_metrics, v_language_mix,
                     v_unanswered_queries, v_service_demand CASCADE;
DROP TABLE IF EXISTS eval_results, eval_runs, feedback, audit_log,
                     chunks, services, schema_migrations CASCADE;
"""


def wait_for_db(max_wait_seconds: int = 60) -> None:
    """Poll until Postgres accepts connections.

    Needed because docker-compose starts the app as soon as the DB container
    exists, which is well before Postgres is actually listening.
    """
    deadline = time.monotonic() + max_wait_seconds
    attempt = 0
    while True:
        attempt += 1
        state = healthcheck()
        if state.get("database") == "up":
            logger.info("Database reachable (attempt %d).", attempt)
            return
        if time.monotonic() >= deadline:
            raise RuntimeError(
                f"Database unreachable after {max_wait_seconds}s: "
                f"{state.get('error', 'unknown error')}"
            )
        logger.info("Database not ready (attempt %d), retrying in 2s...", attempt)
        time.sleep(2)


def apply_migrations(*, drop: bool = False) -> list[str]:
    engine = build_engine()
    applied: list[str] = []

    with engine.begin() as conn:
        if drop:
            logger.warning("--drop given: destroying all RTO Sahayak objects.")
            conn.execute(text(DROP_SQL))
        conn.execute(text(TRACKING_TABLE))

    files = sorted(MIGRATIONS_DIR.glob("*.sql"))
    if not files:
        raise RuntimeError(f"No .sql files found in {MIGRATIONS_DIR}")

    for path in files:
        with engine.begin() as conn:
            already = conn.execute(
                text("SELECT 1 FROM schema_migrations WHERE filename = :f"),
                {"f": path.name},
            ).scalar()
            if already and not drop:
                logger.info("skip   %s (already applied)", path.name)
                continue

            logger.info("apply  %s", path.name)
            # Executed as one script so CREATE EXTENSION and the tables that
            # depend on it land in a single transaction.
            conn.exec_driver_sql(path.read_text(encoding="utf-8"))
            conn.execute(
                text(
                    "INSERT INTO schema_migrations (filename) VALUES (:f) "
                    "ON CONFLICT (filename) DO NOTHING"
                ),
                {"f": path.name},
            )
            applied.append(path.name)

    return applied


def report() -> None:
    engine = build_engine()
    with engine.connect() as conn:
        rows = conn.execute(
            text(
                """
                SELECT table_name,
                       (SELECT count(*) FROM information_schema.columns c
                         WHERE c.table_name = t.table_name) AS cols
                FROM information_schema.tables t
                WHERE table_schema = 'public' AND table_type = 'BASE TABLE'
                ORDER BY table_name
                """
            )
        ).all()
        idx = conn.execute(
            text(
                "SELECT indexname FROM pg_indexes "
                "WHERE schemaname='public' ORDER BY indexname"
            )
        ).scalars().all()
        exts = conn.execute(
            text("SELECT extname FROM pg_extension ORDER BY extname")
        ).scalars().all()

    print("\nExtensions :", ", ".join(exts) or "none")
    print("\nTables:")
    for name, cols in rows:
        print(f"  {name:<20} {cols:>3} columns")
    print("\nIndexes:")
    for name in idx:
        print(f"  {name}")
    hnsw = [i for i in idx if "hnsw" in i]
    print(f"\nHNSW indexes present: {hnsw or 'NONE — dense search will seq-scan'}")


def main() -> int:
    ap = argparse.ArgumentParser(description="Initialise the RTO Sahayak database.")
    ap.add_argument("--drop", action="store_true", help="DESTRUCTIVE: drop first")
    ap.add_argument("--check", action="store_true", help="report state only")
    ap.add_argument("--wait", type=int, default=60, help="seconds to wait for DB")
    args = ap.parse_args()

    logger.info("Target: %s", get_database_url().split("@")[-1])  # never log creds
    wait_for_db(args.wait)

    if args.check:
        report()
        return 0

    applied = apply_migrations(drop=args.drop)
    logger.info(
        "Migrations applied: %s", ", ".join(applied) if applied else "none (up to date)"
    )
    report()
    return 0


if __name__ == "__main__":
    sys.exit(main())
