"""Forward-only SQLite schema migration runner with checksum verification."""

from __future__ import annotations

import hashlib
import sqlite3


def apply_sql_migrations(conn: sqlite3.Connection, migrations: list[tuple[str, str]]) -> list[str]:
    """Execute unapplied (version, sql) migrations inside transactions and verify checksums."""
    conn.execute(
        "CREATE TABLE IF NOT EXISTS schema_migrations (version TEXT PRIMARY KEY, sha256 TEXT NOT NULL)"
    )
    applied_rows = {
        row[0]: row[1] for row in conn.execute("SELECT version, sha256 FROM schema_migrations")
    }
    newly_applied: list[str] = []
    for version, sql in migrations:
        digest = hashlib.sha256(sql.encode("utf-8")).hexdigest()
        if version in applied_rows:
            if applied_rows[version] != digest:
                raise RuntimeError(f"Checksum mismatch for applied migration {version}")
            continue
        with conn:
            conn.executescript(sql)
            conn.execute(
                "INSERT INTO schema_migrations (version, sha256) VALUES (?, ?)",
                (version, digest),
            )
        newly_applied.append(version)
    return newly_applied
