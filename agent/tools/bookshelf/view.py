"""Read-only projection of one agent's bookshelf for the operator surfaces.

The TUI and web GUI read the library through this module instead of
``BookshelfService``: it needs no embedder, never writes to SQLite, and is safe
to use while the agent's READER loop is committing sections in another process.
"""
from __future__ import annotations

import hashlib
import json
import re
import sqlite3
import statistics
from datetime import datetime
from pathlib import Path
from typing import Callable
from urllib.parse import quote, unquote

from pydantic import BaseModel, Field

from .formatting import truncate_at_boundary

BOOK_SUFFIXES = {".pdf", ".epub"}
_COMMENT = re.compile(r"<!--.*?-->", re.DOTALL)
_IMAGE = re.compile(r"!\[([^\]]*)\]\(([^)\s]+)(?:\s+\"[^\"]*\")?\)")
_SCHEME = re.compile(r"^[a-z][a-z0-9+.-]*:", re.IGNORECASE)
# Gaps longer than this are the agent being offline, not its reading pace.
_PACE_GAP_CEILING = 6 * 3600
_PACE_WINDOW = 24

# (path, mtime_ns, size) -> sha256, so inbox polling never rehashes unchanged files.
_hash_cache: dict[tuple[str, int, int], str] = {}


class ReflectionEntry(BaseModel):
    book_id: str
    title: str
    ordinal: int
    chunk_count: int
    locator: str
    read_at: str
    created_at: str
    reflection: str
    excerpt: str = ""


class ShelfBook(BaseModel):
    id: str
    title: str
    author: str | None = None
    format: str
    status: str
    error: str | None = None
    chunk_count: int = 0
    embedding_status: str | None = None
    cover: str | None = None
    reader_status: str = "unread"
    next_ordinal: int = 0
    percent: float = 0.0
    started_at: str | None = None
    completed_at: str | None = None
    reflections: int = 0
    current: bool = False


class ShelfOverview(BaseModel):
    available: bool
    reader: str | None = None
    readers: list[str] = Field(default_factory=list)
    current: ShelfBook | None = None
    next_locator: str | None = None
    last_read: ReflectionEntry | None = None
    pace_seconds: float | None = None
    eta_seconds: float | None = None
    books: list[ShelfBook] = Field(default_factory=list)
    inbox: list[str] = Field(default_factory=list)
    signature: str = ""


class ChunkMeta(BaseModel):
    ordinal: int
    locator: str
    heading: str | None = None
    read: bool = False
    reflected: bool = False


class ChunkView(BaseModel):
    book_id: str
    title: str
    author: str | None = None
    ordinal: int
    chunk_count: int
    locator: str
    heading: str | None = None
    text: str
    read: bool
    is_cursor: bool
    cursor: int
    reflection: ReflectionEntry | None = None
    prev: int | None = None
    next: int | None = None


def clean_markdown(text: str) -> str:
    """Remove conversion markers that are bookkeeping, not reading text."""
    return re.sub(r"\n{3,}", "\n\n", _COMMENT.sub("", text)).strip()


def terminal_markdown(text: str) -> str:
    """Markdown for terminals, where images become a quiet placeholder."""
    return _IMAGE.sub(lambda m: f"*[image{': ' + m.group(1) if m.group(1) and m.group(1) != 'image' else ''}]*",
                      clean_markdown(text))


def render_html(text: str, media_url: Callable[[str], str]) -> str:
    """Render reading Markdown to HTML with raw HTML disabled.

    Relative image paths are rewritten through ``media_url`` (which receives
    the decoded path and is responsible for URL-encoding it); links open
    outside the operator page.
    """
    from markdown_it import MarkdownIt

    md = MarkdownIt("commonmark", {"html": False, "linkify": False}).enable(["table", "strikethrough"])
    tokens = md.parse(clean_markdown(text))
    for token in tokens:
        for child in token.children or []:
            if child.type == "image":
                src = str(child.attrGet("src") or "")
                child.attrSet("src", src if _SCHEME.match(src) else media_url(unquote(src)))
                child.attrSet("loading", "lazy")
            elif child.type == "link_open":
                child.attrSet("target", "_blank")
                child.attrSet("rel", "noopener noreferrer")
    return md.renderer.render(tokens, md.options, {})


def _iso(value: str | None) -> datetime | None:
    try:
        return datetime.fromisoformat(value) if value else None
    except ValueError:
        return None


class BookshelfView:
    """Read-only queries over ``cache/<agent>/bookshelf``."""

    def __init__(self, root: str | Path, database_filename: str = "bookshelf.sqlite3"):
        self.root = Path(root).resolve()
        self.books_dir = self.root / "books"
        self.database = self.root / database_filename

    @classmethod
    def for_agent(cls, cache_dir: str | Path, agent: str, database_filename: str = "bookshelf.sqlite3") -> "BookshelfView":
        """Locate ``cache/<agent>/bookshelf``; profile and cache folder case may differ."""
        cache_dir = Path(cache_dir)
        folder = cache_dir / agent
        if not (folder / "bookshelf").is_dir() and cache_dir.is_dir():
            folder = next((p for p in cache_dir.iterdir()
                           if p.name.casefold() == agent.casefold() and (p / "bookshelf").is_dir()), folder)
        return cls(folder / "bookshelf", database_filename)

    @staticmethod
    def agents(cache_dir: str | Path) -> list[str]:
        cache_dir = Path(cache_dir)
        if not cache_dir.is_dir():
            return []
        return sorted((p.name for p in cache_dir.iterdir() if (p / "bookshelf").is_dir()), key=str.casefold)

    # -- plumbing ----------------------------------------------------------
    @property
    def available(self) -> bool:
        return self.database.is_file()

    def _connect(self) -> sqlite3.Connection:
        if not self.available:
            raise FileNotFoundError("This agent has no bookshelf yet")
        uri = "file:" + quote(self.database.as_posix(), safe="/:") + "?mode=ro"
        connection = sqlite3.connect(uri, uri=True, timeout=10.0)
        connection.row_factory = sqlite3.Row
        connection.execute("PRAGMA busy_timeout = 10000")
        return connection

    def _query(self, sql: str, args: tuple = ()) -> list[sqlite3.Row]:
        connection = self._connect()
        try:
            return connection.execute(sql, args).fetchall()
        finally:
            connection.close()

    def signature(self) -> str:
        """Cheap change token: every committed section touches the db or its WAL."""
        parts = []
        for path in (self.database, self.database.with_name(self.database.name + "-wal"), self.inbox_dir):
            try:
                stat = path.stat()
                parts.append(f"{stat.st_mtime_ns}:{stat.st_size}")
            except OSError:
                parts.append("-")
        return "|".join(parts)

    @property
    def inbox_dir(self) -> Path:
        return self.root / "inbox"

    def book_dir(self, book_id: str, markdown_path: str | None = None) -> Path:
        if markdown_path is None:
            rows = self._query("SELECT markdown_path FROM books WHERE id=?", (book_id,))
            if not rows:
                raise FileNotFoundError("Unknown book")
            markdown_path = rows[0]["markdown_path"]
        stored = Path(markdown_path).parent
        # Cache folders move (renames, synced drives); the folder name is stable.
        local = self.books_dir / stored.name
        return (local if local.is_dir() or not stored.is_dir() else stored).resolve()

    # -- readers -----------------------------------------------------------
    def readers(self) -> list[str]:
        rows = self._query(
            """SELECT reader_id FROM reader_progress UNION SELECT reader_id FROM reader_current
               UNION SELECT reader_id FROM reading_events""")
        return sorted({row["reader_id"] for row in rows}, key=str.casefold)

    def resolve_reader(self, agent: str, requested: str | None = None) -> str:
        """``reader_id`` is the launch ``--bot-name``, whose case may differ from the folder."""
        readers = self.readers() if self.available else []
        if requested and requested in readers:
            return requested
        for reader in readers:
            if reader.casefold() == agent.casefold():
                return reader
        return readers[0] if len(readers) == 1 else agent

    # -- overview ----------------------------------------------------------
    def overview(self, agent: str, reader: str | None = None) -> ShelfOverview:
        if not self.available:
            return ShelfOverview(available=False, signature=self.signature())
        readers = self.readers()
        reader = self.resolve_reader(agent, reader)
        connection = self._connect()
        try:
            books = connection.execute("SELECT * FROM books ORDER BY created_at, title").fetchall()
            progress = {row["book_id"]: row for row in connection.execute(
                "SELECT * FROM reader_progress WHERE reader_id=?", (reader,))}
            current_row = connection.execute(
                "SELECT book_id FROM reader_current WHERE reader_id=?", (reader,)).fetchone()
            current_id = current_row["book_id"] if current_row else None
            counts = {row["book_id"]: row["n"] for row in connection.execute(
                "SELECT book_id, COUNT(*) AS n FROM reading_events WHERE reader_id=? GROUP BY book_id", (reader,))}
            covers = {row["book_id"]: row["relative_path"] for row in connection.execute(
                """SELECT book_id, relative_path, MIN(ordinal) FROM book_assets
                   WHERE media_type LIKE 'image/%' GROUP BY book_id""")}
            shelf = [self._shelf_book(row, progress.get(row["id"]), counts.get(row["id"], 0),
                                      covers.get(row["id"]), row["id"] == current_id) for row in books]
            current = next((book for book in shelf if book.current), None)
            next_locator = None
            if current:
                row = connection.execute("SELECT locator FROM book_chunks WHERE book_id=? AND ordinal=?",
                                         (current.id, current.next_ordinal)).fetchone()
                next_locator = row["locator"] if row else None
            last = connection.execute(
                """SELECT e.*, c.ordinal, c.locator, c.text, b.title, b.chunk_count
                   FROM reading_events e JOIN book_chunks c ON c.id=e.chunk_id JOIN books b ON b.id=e.book_id
                   WHERE e.reader_id=? ORDER BY e.created_at DESC, e.rowid DESC LIMIT 1""", (reader,)).fetchone()
            stamps = [row["created_at"] for row in connection.execute(
                "SELECT created_at FROM reading_events WHERE reader_id=? ORDER BY created_at DESC LIMIT ?",
                (reader, _PACE_WINDOW + 1))]
        finally:
            connection.close()
        pace = self._pace(stamps)
        eta = pace * (current.chunk_count - current.next_ordinal) if pace and current else None
        return ShelfOverview(
            available=True, reader=reader, readers=readers, current=current, next_locator=next_locator,
            last_read=self._entry(last, excerpt=True) if last else None, pace_seconds=pace, eta_seconds=eta,
            books=shelf, inbox=self.unregistered_inbox([book["source_hash"] for book in books]),
            signature=self.signature(),
        )

    @staticmethod
    def _shelf_book(row, progress, reflections: int, cover: str | None, current: bool) -> ShelfBook:
        metadata = json.loads(row["metadata_json"] or "{}")
        next_ordinal = progress["next_ordinal"] if progress else 0
        return ShelfBook(
            id=row["id"], title=row["title"], author=row["author"], format=row["source_format"],
            status=row["status"], error=row["error"], chunk_count=row["chunk_count"],
            embedding_status=metadata.get("embedding_status"), cover=cover,
            reader_status=progress["status"] if progress else "unread", next_ordinal=next_ordinal,
            percent=min(100.0, 100.0 * next_ordinal / max(1, row["chunk_count"])),
            started_at=progress["started_at"] if progress else None,
            completed_at=progress["completed_at"] if progress else None,
            reflections=reflections, current=current,
        )

    @staticmethod
    def _pace(stamps: list[str]) -> float | None:
        times = [t for t in (_iso(s) for s in stamps) if t]
        gaps = [(a - b).total_seconds() for a, b in zip(times, times[1:])]
        gaps = [gap for gap in gaps if 0 < gap <= _PACE_GAP_CEILING]
        return float(statistics.median(gaps)) if gaps else None

    @staticmethod
    def _entry(row, excerpt: bool = False) -> ReflectionEntry:
        text = ""
        if excerpt:
            paragraphs = [p.strip() for p in re.split(r"\n\s*\n", clean_markdown(row["text"])) if p.strip()]
            prose = [p for p in paragraphs if not p.startswith(("#", "![", "```", "|"))]
            text = truncate_at_boundary((prose or paragraphs or [""])[-1], 150)
        return ReflectionEntry(
            book_id=row["book_id"], title=row["title"], ordinal=row["ordinal"], chunk_count=row["chunk_count"],
            locator=row["locator"], read_at=row["raw_timestamp"], created_at=row["created_at"],
            reflection=row["reflection"], excerpt=text,
        )

    def unregistered_inbox(self, known_hashes: list[str]) -> list[str]:
        """Loose PDF/EPUB files the agent will register on its next launch."""
        known, result = set(known_hashes), []
        for path in sorted(self.root.rglob("*")):
            if not path.is_file() or path.suffix.casefold() not in BOOK_SUFFIXES:
                continue
            resolved = path.resolve()
            if self.books_dir == resolved.parent or self.books_dir in resolved.parents:
                continue
            try:
                stat = resolved.stat()
                key = (str(resolved), stat.st_mtime_ns, stat.st_size)
                if key not in _hash_cache:
                    _hash_cache[key] = hashlib.sha256(resolved.read_bytes()).hexdigest()
            except OSError:
                continue
            if _hash_cache[key] not in known:
                result.append(resolved.relative_to(self.root).as_posix())
        return result

    # -- reading -----------------------------------------------------------
    def _book_row(self, connection, book_id: str):
        row = connection.execute("SELECT * FROM books WHERE id=?", (book_id,)).fetchone()
        if row is None:
            raise FileNotFoundError("Unknown book")
        return row

    def _cursor(self, connection, reader: str, book_id: str) -> int:
        row = connection.execute("SELECT next_ordinal FROM reader_progress WHERE reader_id=? AND book_id=?",
                                 (reader, book_id)).fetchone()
        return row["next_ordinal"] if row else 0

    def outline(self, book_id: str, reader: str) -> list[ChunkMeta]:
        connection = self._connect()
        try:
            self._book_row(connection, book_id)
            cursor = self._cursor(connection, reader, book_id)
            reflected = {row["chunk_id"] for row in connection.execute(
                "SELECT chunk_id FROM reading_events WHERE reader_id=? AND book_id=?", (reader, book_id))}
            rows = connection.execute(
                "SELECT id, ordinal, locator, heading FROM book_chunks WHERE book_id=? ORDER BY ordinal",
                (book_id,)).fetchall()
        finally:
            connection.close()
        return [ChunkMeta(ordinal=r["ordinal"], locator=r["locator"], heading=r["heading"],
                          read=r["ordinal"] < cursor, reflected=r["id"] in reflected) for r in rows]

    def chunk(self, book_id: str, ordinal: int, reader: str) -> ChunkView:
        connection = self._connect()
        try:
            book = self._book_row(connection, book_id)
            row = connection.execute("SELECT * FROM book_chunks WHERE book_id=? AND ordinal=?",
                                     (book_id, ordinal)).fetchone()
            if row is None:
                raise FileNotFoundError("No such section")
            cursor = self._cursor(connection, reader, book_id)
            event = connection.execute(
                "SELECT * FROM reading_events WHERE reader_id=? AND book_id=? AND chunk_id=?",
                (reader, book_id, row["id"])).fetchone()
        finally:
            connection.close()
        reflection = None
        if event:
            reflection = ReflectionEntry(
                book_id=book_id, title=book["title"], ordinal=ordinal, chunk_count=book["chunk_count"],
                locator=row["locator"], read_at=event["raw_timestamp"], created_at=event["created_at"],
                reflection=event["reflection"])
        count = book["chunk_count"]
        return ChunkView(
            book_id=book_id, title=book["title"], author=book["author"], ordinal=ordinal, chunk_count=count,
            locator=row["locator"], heading=row["heading"], text=row["text"], read=ordinal < cursor,
            is_cursor=ordinal == cursor, cursor=cursor, reflection=reflection,
            prev=ordinal - 1 if ordinal > 0 else None, next=ordinal + 1 if ordinal + 1 < count else None,
        )

    def journal(self, reader: str, book_id: str | None = None, limit: int = 50, offset: int = 0) -> list[ReflectionEntry]:
        sql = """SELECT e.*, c.ordinal, c.locator, b.title, b.chunk_count
                 FROM reading_events e JOIN book_chunks c ON c.id=e.chunk_id JOIN books b ON b.id=e.book_id
                 WHERE e.reader_id=?"""
        args: tuple = (reader,)
        if book_id:
            sql += " AND e.book_id=?"
            args += (book_id,)
        sql += " ORDER BY e.created_at DESC, e.rowid DESC LIMIT ? OFFSET ?"
        return [self._entry(row) for row in self._query(sql, args + (limit, offset))]

    def media_path(self, book_id: str, relative: str) -> Path:
        """Resolve a book's media file, refusing anything outside its folder."""
        folder = self.book_dir(book_id)
        candidate = (folder / relative).resolve()
        if folder not in candidate.parents or not candidate.is_file():
            raise FileNotFoundError("No such media file")
        return candidate
