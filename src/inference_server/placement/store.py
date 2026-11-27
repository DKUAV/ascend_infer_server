"""Persist placement revisions and ranked observations in SQLite."""

import sqlite3
from contextlib import closing
from pathlib import Path
from time import time_ns

from pydantic import TypeAdapter

from inference_server.placement.planner import Plan


class PlanStore:
    """Own the on-disk history for one deployment coordinator."""

    def __init__(self, path: Path) -> None:
        """Create version and active-pointer tables in the persistent database."""
        self.path = path
        self.codec = TypeAdapter(Plan)
        path.parent.mkdir(parents=True, exist_ok=True)
        with closing(sqlite3.connect(self.path)) as database, database:
            database.executescript("""
                CREATE TABLE IF NOT EXISTS revisions (
                    revision INTEGER PRIMARY KEY, deployment TEXT NOT NULL,
                    plan TEXT NOT NULL, reason TEXT NOT NULL,
                    created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP
                );
                CREATE TABLE IF NOT EXISTS active (
                    singleton INTEGER PRIMARY KEY CHECK (singleton = 1), revision INTEGER NOT NULL
                );
                CREATE TABLE IF NOT EXISTS evaluations (
                    revision INTEGER NOT NULL, workload TEXT NOT NULL,
                    misses REAL NOT NULL, tail REAL NOT NULL, cold REAL NOT NULL,
                    observed_at INTEGER NOT NULL,
                    PRIMARY KEY (revision, workload)
                );
            """)

    def activate(self, deployment: str, plan: Plan, reason: str) -> int:
        """Write the complete plan and its active pointer in one transaction."""
        with closing(sqlite3.connect(self.path)) as database, database:
            revision = database.execute(
                "INSERT INTO revisions (deployment, plan, reason) VALUES (?, ?, ?)",
                (deployment, self.codec.dump_json(plan).decode(), reason),
            ).lastrowid
            assert revision is not None
            database.execute(
                "INSERT INTO active VALUES (1, ?) ON CONFLICT(singleton) DO UPDATE SET revision = excluded.revision",
                (revision,),
            )
        return revision

    def evaluate(
        self, revision: int, workload: str, score: tuple[float, float, float]
    ) -> None:
        """Record a verified score for one revision and comparable workload."""
        with closing(sqlite3.connect(self.path)) as database, database:
            database.execute(
                "INSERT INTO evaluations VALUES (?, ?, ?, ?, ?, ?) ON CONFLICT(revision, workload) "
                "DO UPDATE SET misses=excluded.misses, tail=excluded.tail, cold=excluded.cold, "
                "observed_at=excluded.observed_at",
                (revision, workload, *score, time_ns()),
            )

    def best(self, deployment: str) -> Plan | None:
        """Retrieve the best verified plan for the latest observed workload class."""
        with closing(sqlite3.connect(self.path)) as database:
            row = database.execute(
                """
                SELECT r.plan FROM revisions r JOIN evaluations e USING (revision)
                WHERE r.deployment = ? AND e.workload = (
                    SELECT recent.workload FROM evaluations recent JOIN revisions rr USING (revision)
                    WHERE rr.deployment = ? ORDER BY recent.observed_at DESC LIMIT 1
                )
                ORDER BY e.misses, e.tail, e.cold, r.revision DESC LIMIT 1
            """,
                (deployment, deployment),
            ).fetchone()
        return None if row is None else self.codec.validate_json(row[0])

    def latest(self, deployment: str) -> Plan | None:
        """Read the last active plan to reconcile old instances after a restart."""
        with closing(sqlite3.connect(self.path)) as database:
            row = database.execute(
                "SELECT r.plan FROM revisions r JOIN active a USING (revision) WHERE r.deployment = ?",
                (deployment,),
            ).fetchone()
        return None if row is None else self.codec.validate_json(row[0])
