"""Versioned SQLite log schema foundation; independent of legacy writers."""
import argparse
import hashlib
import sqlite3
from contextlib import closing
from datetime import datetime, timezone
from pathlib import Path

SCHEMA_DIR = Path(__file__).resolve().parents[1] / "log_schema"
MIGRATION_TABLE = """CREATE TABLE IF NOT EXISTS log_schema_migrations (
version INTEGER PRIMARY KEY, name TEXT NOT NULL, sha256 TEXT NOT NULL,
applied_at_utc TEXT NOT NULL)"""


def connect(path):
    connection = sqlite3.connect(path, timeout=30, isolation_level=None)
    connection.row_factory = sqlite3.Row
    connection.execute("PRAGMA foreign_keys=ON")
    connection.execute("PRAGMA busy_timeout=30000")
    return connection


def initialize_database(path, schema_dir=SCHEMA_DIR):
    """Apply checked migrations atomically without rewriting existing tables."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    migrations = sorted(Path(schema_dir).glob("[0-9][0-9][0-9]_*.sql"))
    if not migrations:
        raise ValueError("No log schema migrations found")
    with closing(connect(path)) as connection:
        try:
            connection.execute("BEGIN IMMEDIATE")
            connection.execute(MIGRATION_TABLE)
            applied = {row["version"]: row for row in connection.execute("SELECT * FROM log_schema_migrations")}
            known = {int(p.name.split("_", 1)[0]) for p in migrations}
            if set(applied) - known:
                raise ValueError("Database contains migrations newer than this code")
            for migration in migrations:
                version = int(migration.name.split("_", 1)[0])
                content = migration.read_text(encoding="utf-8")
                digest = hashlib.sha256(content.encode("utf-8")).hexdigest()
                if version in applied:
                    if applied[version]["sha256"] != digest:
                        raise ValueError(f"Applied migration {version} checksum mismatch")
                    continue
                statement = ""
                for line in content.splitlines(keepends=True):
                    statement += line
                    if sqlite3.complete_statement(statement):
                        connection.execute(statement)
                        statement = ""
                if statement.strip():
                    raise ValueError(f"Incomplete SQL in {migration.name}")
                connection.execute("INSERT INTO log_schema_migrations VALUES (?, ?, ?, ?)",
                                   (version, migration.name, digest, datetime.now(timezone.utc).isoformat()))
            connection.execute("COMMIT")
        except BaseException:
            if connection.in_transaction:
                connection.execute("ROLLBACK")
            raise
        mode = connection.execute("PRAGMA journal_mode=WAL").fetchone()[0]
        if mode != "wal":
            raise RuntimeError(f"Could not enable WAL: {mode}")
        return [row["name"] for row in connection.execute(
            "SELECT name FROM sqlite_master WHERE type='table' AND name LIKE 'log_%' ORDER BY name")]


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--database", type=Path, required=True)
    args = parser.parse_args()
    tables = initialize_database(args.database)
    print(f"Initialized {args.database.resolve()} ({len(tables)} log tables)")
    print("\n".join(tables))
