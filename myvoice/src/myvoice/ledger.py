"""Persistent, local SQLite consent ledger with revocation enforcement."""
from __future__ import annotations

import json
import sqlite3
from contextlib import closing
from datetime import datetime, timezone
from pathlib import Path

from .consent import ConsentError, ConsentGrant, ConsentScope, require_scope


class ConsentLedger:
    """Stores consent grants locally and checks revocation at use time.

    The database contains consent metadata only; it never stores audio or
    identity documents. Callers must still integrate a trusted identity
    verifier before issuing a grant.
    """

    def __init__(self, database_path: str | Path):
        self.database_path = Path(database_path).expanduser().resolve()
        self.database_path.parent.mkdir(parents=True, exist_ok=True)
        self._initialize()

    def _connect(self) -> sqlite3.Connection:
        connection = sqlite3.connect(self.database_path, timeout=10)
        connection.row_factory = sqlite3.Row
        connection.execute("PRAGMA foreign_keys = ON")
        return connection

    def _initialize(self) -> None:
        with closing(self._connect()) as db, db:
            db.execute("""
                CREATE TABLE IF NOT EXISTS consent_grants (
                    grant_id TEXT PRIMARY KEY,
                    subject_id TEXT NOT NULL,
                    scopes_json TEXT NOT NULL,
                    policy_version TEXT NOT NULL,
                    verified_at TEXT NOT NULL,
                    approved_at TEXT NOT NULL,
                    revoked_at TEXT
                )
            """)
            db.execute("""
                CREATE TABLE IF NOT EXISTS consent_events (
                    event_id INTEGER PRIMARY KEY AUTOINCREMENT,
                    grant_id TEXT NOT NULL,
                    event_type TEXT NOT NULL CHECK(event_type IN ('issued', 'revoked')),
                    occurred_at TEXT NOT NULL,
                    FOREIGN KEY(grant_id) REFERENCES consent_grants(grant_id)
                )
            """)

    def issue(self, grant: ConsentGrant) -> ConsentGrant:
        if not grant.active:
            raise ConsentError("cannot persist an already-revoked grant")
        with self._connect() as db:
            db.execute(
                """INSERT INTO consent_grants
                   (grant_id, subject_id, scopes_json, policy_version,
                    verified_at, approved_at, revoked_at)
                   VALUES (?, ?, ?, ?, ?, ?, NULL)""",
                (grant.grant_id, grant.subject_id,
                 json.dumps(sorted(scope.value for scope in grant.scopes)),
                 grant.policy_version, grant.verified_at.isoformat(),
                 grant.approved_at.isoformat()),
            )
            db.execute(
                "INSERT INTO consent_events (grant_id, event_type, occurred_at) VALUES (?, 'issued', ?)",
                (grant.grant_id, datetime.now(timezone.utc).isoformat()),
            )
        return grant

    def get_active(self, grant_id: str) -> ConsentGrant:
        with self._connect() as db:
            row = db.execute(
                "SELECT * FROM consent_grants WHERE grant_id = ? AND revoked_at IS NULL",
                (grant_id,),
            ).fetchone()
        if row is None:
            raise ConsentError("consent grant is missing or has been revoked")
        return self._grant(row)

    @staticmethod
    def _grant(row: sqlite3.Row) -> ConsentGrant:
        return ConsentGrant(
            grant_id=row["grant_id"],
            subject_id=row["subject_id"],
            scopes=frozenset(ConsentScope(value) for value in json.loads(row["scopes_json"])),
            policy_version=row["policy_version"],
            verified_at=datetime.fromisoformat(row["verified_at"]),
            approved_at=datetime.fromisoformat(row["approved_at"]),
            revoked_at=datetime.fromisoformat(row["revoked_at"]) if row["revoked_at"] else None,
        )

    def grants(self, subject_id: str) -> list[ConsentGrant]:
        """Every grant of a subject, oldest first, revoked ones included."""
        with closing(self._connect()) as db:
            rows = db.execute(
                "SELECT * FROM consent_grants WHERE subject_id = ? ORDER BY approved_at, rowid",
                (subject_id,),
            ).fetchall()
        return [self._grant(row) for row in rows]

    def require(self, grant_id: str, scope: ConsentScope) -> ConsentGrant:
        grant = self.get_active(grant_id)
        require_scope(grant, scope)
        return grant

    def revoke(self, grant_id: str) -> datetime:
        revoked_at = datetime.now(timezone.utc)
        with self._connect() as db:
            cursor = db.execute(
                """UPDATE consent_grants SET revoked_at = ?
                   WHERE grant_id = ? AND revoked_at IS NULL""",
                (revoked_at.isoformat(), grant_id),
            )
            if cursor.rowcount != 1:
                raise ConsentError("active consent grant not found")
            db.execute(
                "INSERT INTO consent_events (grant_id, event_type, occurred_at) VALUES (?, 'revoked', ?)",
                (grant_id, revoked_at.isoformat()),
            )
        return revoked_at

    def events(self, grant_id: str) -> list[dict[str, str]]:
        with self._connect() as db:
            rows = db.execute(
                """SELECT event_type, occurred_at FROM consent_events
                   WHERE grant_id = ? ORDER BY event_id""",
                (grant_id,),
            ).fetchall()
        return [dict(row) for row in rows]
