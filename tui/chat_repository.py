"""Canonical local-room history. Agent memories and logs remain separate stores."""
from __future__ import annotations

import hashlib
import mimetypes
import sqlite3
import threading
import uuid
from contextlib import closing
from datetime import datetime, timezone
from pathlib import Path


def now():
    return datetime.now(timezone.utc).isoformat()


class ChatRepository:
    def __init__(self, path):
        self.path = Path(path).resolve()
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.RLock()
        with closing(self._connect()) as db:
            db.execute("PRAGMA journal_mode=WAL")
            db.executescript('''
                CREATE TABLE IF NOT EXISTS participants (
                    id TEXT PRIMARY KEY, name TEXT NOT NULL, handle TEXT NOT NULL UNIQUE COLLATE NOCASE,
                    kind TEXT NOT NULL CHECK(kind IN ('human','agent')), profile TEXT,
                    principal_key TEXT NOT NULL, created_at TEXT NOT NULL);
                CREATE TABLE IF NOT EXISTS rooms (
                    id TEXT PRIMARY KEY, name TEXT NOT NULL UNIQUE COLLATE NOCASE,
                    kind TEXT NOT NULL CHECK(kind IN ('group','dm')), created_at TEXT NOT NULL);
                CREATE TABLE IF NOT EXISTS memberships (
                    room_id TEXT REFERENCES rooms(id), participant_id TEXT REFERENCES participants(id),
                    PRIMARY KEY(room_id, participant_id));
                CREATE TABLE IF NOT EXISTS messages (
                    id TEXT PRIMARY KEY, room_id TEXT NOT NULL REFERENCES rooms(id), seq INTEGER NOT NULL,
                    author_id TEXT REFERENCES participants(id), author_name TEXT NOT NULL,
                    content TEXT NOT NULL, kind TEXT NOT NULL, created_at TEXT NOT NULL,
                    reply_id TEXT REFERENCES messages(id), root_id TEXT NOT NULL, depth INTEGER NOT NULL,
                    UNIQUE(room_id,seq));
                CREATE INDEX IF NOT EXISTS room_history ON messages(room_id,seq DESC);
                CREATE TABLE IF NOT EXISTS mentions (
                    message_id TEXT REFERENCES messages(id), participant_id TEXT REFERENCES participants(id),
                    PRIMARY KEY(message_id,participant_id));
                CREATE TABLE IF NOT EXISTS attachments (
                    id TEXT PRIMARY KEY, filename TEXT NOT NULL, content_type TEXT NOT NULL,
                    size INTEGER NOT NULL, local_name TEXT NOT NULL, source_url TEXT);
                CREATE TABLE IF NOT EXISTS message_attachments (
                    message_id TEXT REFERENCES messages(id), attachment_id TEXT REFERENCES attachments(id),
                    PRIMARY KEY(message_id,attachment_id));
                CREATE TABLE IF NOT EXISTS deliveries (
                    message_id TEXT REFERENCES messages(id), recipient_id TEXT REFERENCES participants(id),
                    status TEXT NOT NULL, error TEXT, started_at TEXT, ended_at TEXT,
                    PRIMARY KEY(message_id,recipient_id));
                CREATE TABLE IF NOT EXISTS command_results (
                    id TEXT PRIMARY KEY, room_id TEXT REFERENCES rooms(id), actor_id TEXT,
                    agent_id TEXT, command TEXT NOT NULL, content TEXT NOT NULL, created_at TEXT NOT NULL);
                CREATE TABLE IF NOT EXISTS message_origins (
                    message_id TEXT PRIMARY KEY REFERENCES messages(id),
                    source_platform TEXT NOT NULL, source_message_id TEXT NOT NULL);
            ''')
            db.execute("UPDATE deliveries SET status='interrupted',ended_at=? WHERE status IN ('queued','running')", (now(),))
            db.commit()

    def _connect(self):
        db = sqlite3.connect(self.path, timeout=30)
        db.row_factory = sqlite3.Row
        db.execute("PRAGMA foreign_keys=ON")
        return db

    def query(self, sql, args=()):
        with self._lock, closing(self._connect()) as db:
            return [dict(row) for row in db.execute(sql, args)]

    def execute(self, sql, args=()):
        with self._lock, closing(self._connect()) as db:
            cursor = db.execute(sql, args)
            db.commit()
            return cursor.rowcount

    def participant(self, participant_id):
        rows = self.query("SELECT * FROM participants WHERE id=?", (participant_id,))
        return rows[0] if rows else None

    def ensure_participant(self, participant_id, name, kind="human", profile=None):
        if not participant_id or len(participant_id) > 140 or any(c in participant_id for c in '\\/\0'):
            raise ValueError('participant ID must contain 1–140 characters without path separators')
        if not name or len(name) > 128:
            raise ValueError('display name must contain 1–128 characters')
        existing = self.participant(participant_id)
        if existing:
            if existing["kind"] != kind or existing["profile"] != profile:
                raise ValueError("participant identity is already used by a different actor")
            self.execute("UPDATE participants SET name=? WHERE id=?", (name, participant_id))
            return self.participant(participant_id)
        from adapters.user_names import discord_user_id
        import re
        handle = re.sub(r"[^\w.-]", "_", name).strip("_.-") or "user"
        base, suffix = handle, 1
        while self.query("SELECT id FROM participants WHERE handle=? COLLATE NOCASE", (handle,)):
            suffix += 1
            handle = f"{base}_{suffix}"
        discord_id = discord_user_id(participant_id)
        principal = (f"tui:{profile}" if kind == "agent" else
                     f"discord:{discord_id}" if discord_id else
                     f"tui-user:{participant_id.replace(':', '_')}")
        if self.query("SELECT id FROM participants WHERE principal_key=? AND id!=?", (principal, participant_id)):
            principal = "tui-user:" + uuid.uuid5(uuid.NAMESPACE_URL, participant_id).hex
        self.execute("INSERT INTO participants VALUES(?,?,?,?,?,?,?)",
                     (participant_id, name, handle, kind, profile, principal, now()))
        return self.participant(participant_id)

    def create_room(self, name, kind="group"):
        name = name.strip()
        if not name or len(name) > 100:
            raise ValueError("room name must contain 1–100 characters")
        existing = self.query("SELECT * FROM rooms WHERE name=? COLLATE NOCASE", (name,))
        if existing:
            if existing[0]["kind"] != kind:
                raise ValueError("a room with that name has a different kind")
            return existing[0]
        room_id = "tui:room:" + str(uuid.uuid4())
        self.execute("INSERT INTO rooms VALUES(?,?,?,?)", (room_id, name, kind, now()))
        return self.room(room_id)

    def room(self, room_id):
        rows = self.query("SELECT * FROM rooms WHERE id=?", (room_id,))
        if not rows:
            raise ValueError("unknown room")
        return rows[0]

    def rooms(self):
        return self.query("SELECT * FROM rooms ORDER BY created_at,id")

    def members(self, room_id):
        return self.query("SELECT p.* FROM participants p JOIN memberships m ON p.id=m.participant_id WHERE m.room_id=? ORDER BY p.handle COLLATE NOCASE", (room_id,))

    def join(self, room_id, participant_id):
        room = self.room(room_id)
        members = self.members(room_id)
        if room["kind"] == "dm" and participant_id not in {p["id"] for p in members}:
            participant = self.participant(participant_id)
            if len(members) >= 2 or any(p["kind"] == participant["kind"] for p in members):
                raise ValueError("a DM has one human and one agent; use a group room for more members")
        self.execute("INSERT OR IGNORE INTO memberships VALUES(?,?)", (room_id, participant_id))

    def leave(self, room_id, participant_id):
        self.execute("DELETE FROM memberships WHERE room_id=? AND participant_id=?", (room_id, participant_id))

    def message(self, message_id):
        rows = self.query("SELECT m.*,o.source_platform,o.source_message_id FROM messages m LEFT JOIN message_origins o ON o.message_id=m.id WHERE m.id=?", (message_id,))
        return rows[0] if rows else None

    def append(self, room_id, author_id, content, *, kind="utterance", mentions=(), reply_id=None,
               root_id=None, depth=0, attachment_ids=(), source_platform=None, source_message_id=None):
        author = self.participant(author_id) if author_id else None
        if author_id and author_id not in {p["id"] for p in self.members(room_id)}:
            raise PermissionError("author is not a room member")
        if reply_id and (not self.message(reply_id) or self.message(reply_id)["room_id"] != room_id):
            raise ValueError("reply must reference a message in this room")
        message_id = str(uuid.uuid4())
        with self._lock, closing(self._connect()) as db:
            db.execute("BEGIN IMMEDIATE")
            seq = db.execute("SELECT COALESCE(MAX(seq),0)+1 FROM messages WHERE room_id=?", (room_id,)).fetchone()[0]
            db.execute("INSERT INTO messages VALUES(?,?,?,?,?,?,?,?,?,?,?)", (
                message_id, room_id, seq, author_id, author["name"] if author else "System",
                content, kind, now(), reply_id, root_id or message_id, depth))
            db.executemany("INSERT INTO mentions VALUES(?,?)", [(message_id, p) for p in set(mentions)])
            db.executemany("INSERT INTO message_attachments VALUES(?,?)", [(message_id, a) for a in attachment_ids])
            if source_platform and source_message_id:
                db.execute('INSERT INTO message_origins VALUES(?,?,?)', (message_id,source_platform,source_message_id))
            db.commit()
        return self.message(message_id)

    def history(self, room_id, limit=100, before=None):
        return self.query("SELECT * FROM messages WHERE room_id=? AND seq<? AND kind='utterance' ORDER BY seq DESC LIMIT ?",
                          (room_id, before if before is not None else 2**63-1, limit))

    def timeline(self, room_id, limit=100, before=None):
        return self.query("SELECT * FROM messages WHERE room_id=? AND seq<? ORDER BY seq DESC LIMIT ?",
                          (room_id, before if before is not None else 2**63-1, limit))

    def mention_ids(self, message_id):
        return [row["participant_id"] for row in self.query("SELECT participant_id FROM mentions WHERE message_id=?", (message_id,))]

    def add_attachment(self, path, max_bytes, source_url=None):
        source = Path(path)
        if not source.is_file() or source.stat().st_size > max_bytes:
            raise ValueError("attachment missing or exceeds the configured size limit")
        with source.open('rb') as stream:
            data = stream.read(max_bytes + 1)
        if len(data) > max_bytes:
            raise ValueError("attachment exceeds the configured size limit")
        return self.add_attachment_bytes(source.name, data, max_bytes,
            mimetypes.guess_type(source.name)[0] or '', source_url)

    def add_attachment_bytes(self, filename, data, max_bytes, content_type='', source_url=None):
        if len(data) > max_bytes:
            raise ValueError('attachment exceeds the configured size limit')
        filename = Path(filename).name
        attachment_id = str(uuid.uuid4())
        local_name = hashlib.sha256(data).hexdigest()
        root = self.path.parent / "attachments"
        root.mkdir(exist_ok=True)
        (root / local_name).write_bytes(data)
        self.execute("INSERT INTO attachments VALUES(?,?,?,?,?,?)", (
            attachment_id, filename, content_type or mimetypes.guess_type(filename)[0] or "",
            len(data), local_name, source_url))
        return attachment_id

    def attachments(self, message_id):
        return self.query("SELECT a.* FROM attachments a JOIN message_attachments m ON m.attachment_id=a.id WHERE m.message_id=?", (message_id,))

    def read_attachment(self, attachment):
        root = (self.path.parent / "attachments").resolve()
        path = (root / attachment["local_name"]).resolve()
        if path.parent != root:
            raise PermissionError("attachment escaped managed storage")
        return path.read_bytes()
