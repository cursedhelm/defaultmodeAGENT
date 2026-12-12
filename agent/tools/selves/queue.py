"""Durable, per-agent outbox for evidence selected before DMN memory insertion."""
from __future__ import annotations

import sqlite3
from contextlib import closing
from pathlib import Path
from uuid import uuid4

from pydantic import BaseModel, Field


class SelfEvidence(BaseModel):
    text: str
    score: float
    owners: list[str]


class SelfEpisode(BaseModel):
    id: str = Field(default_factory=lambda: uuid4().hex)
    reflection: str
    owner_key: str
    scores: dict[str, float]
    raw_owners: dict[str, list[str]]
    evidence: list[SelfEvidence]
    api_overrides: dict[str, str] = Field(default_factory=dict)
    memory_owner: str | None = None
    memory_text: str | None = None


class SelfQueue:
    def __init__(self, path):
        self.path = Path(path)

    def put(self, episode: SelfEpisode):
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with closing(sqlite3.connect(self.path)) as connection, connection:
            connection.execute('CREATE TABLE IF NOT EXISTS pending (sequence INTEGER PRIMARY KEY, id TEXT UNIQUE NOT NULL, payload TEXT NOT NULL)')
            connection.execute('INSERT OR IGNORE INTO pending(id,payload) VALUES (?,?)',
                               (episode.id, episode.model_dump_json()))

    def pending(self):
        if not self.path.exists():
            return []
        with closing(sqlite3.connect(self.path)) as connection:
            return [SelfEpisode.model_validate_json(row[0]) for row in
                    connection.execute('SELECT payload FROM pending ORDER BY sequence')]

    def complete(self, episode_id):
        if self.path.exists():
            with closing(sqlite3.connect(self.path)) as connection, connection:
                connection.execute('DELETE FROM pending WHERE id=?', (episode_id,))
