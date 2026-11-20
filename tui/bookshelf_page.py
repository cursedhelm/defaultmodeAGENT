"""Bookshelf page: what each agent is reading, its library, and a section reader with reflections."""

import asyncio
from datetime import datetime, timezone
from typing import Optional

from rich.markup import escape
from textual import on
from textual.app import ComposeResult
from textual.binding import Binding
from textual.containers import Horizontal, Vertical, VerticalScroll
from textual.widgets import Button, DataTable, Markdown, ProgressBar, Select, Static

from tui.shared import PATHS, discover_bots

STATUS_MARK = {"completed": "✓", "reading": "●", "unread": "○"}
INGEST_LABEL = {"pending": "queued", "processing": "converting", "failed": "failed"}


def duration(seconds: float) -> str:
    seconds = max(0, int(seconds))
    days, rest = divmod(seconds, 86400)
    hours, rest = divmod(rest, 3600)
    minutes = rest // 60
    return f"{days}d {hours}h" if days else f"{hours}h {minutes}m" if hours else f"{minutes}m" if minutes else f"{seconds}s"


def since(iso: str) -> str:
    try:
        return duration((datetime.now(timezone.utc) - datetime.fromisoformat(iso)).total_seconds()) + " ago"
    except (TypeError, ValueError):
        return ""


class BookshelfPage(Vertical):
    DEFAULT_CSS = """
    BookshelfPage .shelf-row { height: 3; }
    BookshelfPage .shelf-row Select { width: 24; }
    BookshelfPage .shelf-row Button { min-width: 8; }
    BookshelfPage #shelf-now { height: auto; max-height: 9; padding: 0 1; }
    BookshelfPage #shelf-progress { padding: 0 1; height: 1; }
    BookshelfPage #shelf-body { height: 1fr; }
    BookshelfPage #shelf-books { width: 40; height: 1fr; }
    BookshelfPage #shelf-reader { width: 1fr; height: 1fr; }
    BookshelfPage #shelf-position { height: 1; padding: 0 1; background: $boost; }
    BookshelfPage #shelf-text-scroll { height: 2fr; }
    BookshelfPage #shelf-journal { height: 2fr; }
    BookshelfPage #shelf-reflection-scroll { height: 1fr; min-height: 6; border-top: solid $primary; }
    BookshelfPage #shelf-reflection { padding: 0 1; }
    """
    BINDINGS = [
        Binding("left_square_bracket", "prev", "[ prev"),
        Binding("right_square_bracket", "next", "] next"),
        Binding("c", "cursor", "cursor"),
        Binding("j", "journal", "journal"),
    ]
    REFRESH_SECONDS = 5

    def __init__(self, *a, **k):
        super().__init__(*a, **k)
        self.agent: Optional[str] = None
        self.reader: Optional[str] = None
        self.overview = None
        self.book_id: Optional[str] = None
        self.ordinal: Optional[int] = None
        self.chunk = None
        self.signature = ""
        self.journal_mode = False
        self.journal_rows: list = []
        self.generation = 0

    @staticmethod
    def agent_names() -> list[str]:
        from tools.bookshelf.view import BookshelfView
        names = {name.casefold(): name for name in discover_bots()}
        for name in BookshelfView.agents(PATHS.cache_dir):
            names.setdefault(name.casefold(), name)
        return sorted(names.values(), key=str.casefold)

    def compose(self) -> ComposeResult:
        yield Horizontal(
            Select([(b, b) for b in self.agent_names()], id="shelf-agent", prompt="select agent"),
            Select([], id="shelf-reader", prompt="reader"),
            Button("◀ Prev", id="shelf-prev"),
            Button("Next ▶", id="shelf-next"),
            Button("Cursor", id="shelf-cursor"),
            Button("Journal", id="shelf-journal-toggle"),
            Button("Refresh", id="shelf-refresh"),
            classes="shelf-row",
        )
        yield Static("[dim]select an agent[/dim]", id="shelf-now")
        yield ProgressBar(total=100, show_eta=False, id="shelf-progress")
        with Horizontal(id="shelf-body"):
            yield DataTable(id="shelf-books", cursor_type="row", zebra_stripes=True)
            with Vertical(id="shelf-reader"):
                yield Static("", id="shelf-position")
                with VerticalScroll(id="shelf-text-scroll"):
                    yield Markdown("", id="shelf-text")
                yield DataTable(id="shelf-journal", cursor_type="row")
                with VerticalScroll(id="shelf-reflection-scroll"):
                    yield Static("", id="shelf-reflection")

    def on_mount(self):
        self.query_one("#shelf-books", DataTable).add_columns("", "Title", "Progress")
        self.query_one("#shelf-journal", DataTable).add_columns("When", "Book", "Section", "Reflection")
        self.query_one("#shelf-journal").display = False
        self.query_one("#shelf-reader", Select).display = False
        from tools.bookshelf.view import BookshelfView
        names = self.agent_names()
        with_shelf = {name.casefold() for name in BookshelfView.agents(PATHS.cache_dir)}

        def reading(name):
            try:
                view = BookshelfView.for_agent(PATHS.cache_dir, name)
                return view.available and bool(view.readers())
            except Exception:
                return False
        default = next((n for n in names if n.casefold() in with_shelf and reading(n)),
                       next((n for n in names if n.casefold() in with_shelf), names[0] if names else None))
        if default:
            self.query_one("#shelf-agent", Select).value = default
        self.set_interval(self.REFRESH_SECONDS, self._tick)

    # -- data ----------------------------------------------------------------
    def view(self):
        from bot_config import config
        from tools.bookshelf.view import BookshelfView
        return BookshelfView.for_agent(PATHS.cache_dir, self.agent, config.bookshelf.database_filename)

    async def refresh_shelf(self):
        if not self.agent:
            return
        self.generation += 1
        generation, view, agent, reader = self.generation, self.view(), self.agent, self.reader
        try:
            overview = await asyncio.to_thread(view.overview, agent, reader)
        except Exception as error:
            if generation == self.generation:
                self.query_one("#shelf-now", Static).update(f"[red]{escape(str(error))}[/red]")
            return
        if generation != self.generation:
            return
        self.overview, self.signature, self.reader = overview, overview.signature, overview.reader
        self.render_overview()
        if not overview.available:
            return
        if self.book_id is None or not any(b.id == self.book_id for b in overview.books):
            first = overview.current or next((b for b in overview.books if b.status == "ready"), None)
            if first:
                await self.open(first.id, min(first.next_ordinal, first.chunk_count - 1))
            else:
                self.book_id = None
                await self.query_one("#shelf-text", Markdown).update("*Nothing to read yet.*")
        elif self.ordinal is not None:
            await self.open(self.book_id, self.ordinal)
        if self.journal_mode:
            await self.load_journal()

    async def _tick(self):
        if not self.agent or not self.display:
            return
        signature = await asyncio.to_thread(self.view().signature)
        if signature != self.signature:
            await self.refresh_shelf()

    async def open(self, book_id: str, ordinal: int):
        if ordinal is None or ordinal < 0:
            return
        view, reader = self.view(), self.reader
        try:
            chunk = await asyncio.to_thread(view.chunk, book_id, ordinal, reader)
        except Exception as error:
            self.app.notify(str(error), severity="error")
            return
        changed_book = book_id != self.book_id
        scroll_top = changed_book or ordinal != self.ordinal
        self.book_id, self.ordinal, self.chunk = book_id, chunk.ordinal, chunk
        if changed_book:
            self.render_books()
        self.render_chunk(chunk)
        from tools.bookshelf.view import terminal_markdown
        await self.query_one("#shelf-text", Markdown).update(terminal_markdown(chunk.text))
        if scroll_top:
            self.query_one("#shelf-text-scroll", VerticalScroll).scroll_home(animate=False)

    async def load_journal(self):
        view, reader, book = self.view(), self.reader, self.book_id
        entries = await asyncio.to_thread(view.journal, reader, book, 200)
        self.journal_rows = entries
        table = self.query_one("#shelf-journal", DataTable)
        table.clear()
        for entry in entries:
            first_line = " ".join(entry.reflection.split())
            table.add_row(entry.read_at, entry.title[:24], f"{entry.ordinal + 1} · {entry.locator}"[:28],
                          first_line[:120] + ("…" if len(first_line) > 120 else ""))

    # -- rendering ---------------------------------------------------------
    def render_overview(self):
        o = self.overview
        now = self.query_one("#shelf-now", Static)
        progress = self.query_one("#shelf-progress", ProgressBar)
        readers = self.query_one("#shelf-reader", Select)
        if not o.available:
            now.update(f"[dim]No bookshelf yet. Drop PDF or EPUB files into cache/{escape(self.agent)}/bookshelf/inbox "
                       f"and launch the agent.[/dim]")
            progress.update(progress=0)
            self.query_one("#shelf-books", DataTable).clear()
            return
        readers.display = len(o.readers) > 1
        if readers.display:
            readers.set_options([(r, r) for r in o.readers])
            with readers.prevent(Select.Changed):
                readers.value = o.reader
        lines = []
        current = o.current
        if current:
            facts = [f"section {current.next_ordinal}/{current.chunk_count} read ({current.percent:.1f}%)"]
            if o.next_locator:
                facts.append(f"next: {escape(o.next_locator)}")
            if o.pace_seconds:
                facts.append(f"~{duration(o.pace_seconds)}/section")
            if o.eta_seconds:
                facts.append(f"~{duration(o.eta_seconds)} to finish")
            author = f" [dim]· {escape(current.author)}[/dim]" if current.author else ""
            lines.append(f"[b]Now reading[/b] {escape(current.title)}{author}")
            lines.append("[dim]" + " · ".join(facts) + "[/dim]")
            progress.update(progress=current.percent)
        else:
            lines.append("[b]Between books[/b] [dim]· the READER chooses on its next tick[/dim]")
            progress.update(progress=0)
        last = o.last_read
        if last:
            reflection = " ".join(last.reflection.split())
            lines.append(f"[b]Last read[/b] {escape(last.title)} · {escape(last.locator)} · {escape(last.read_at)} "
                         f"[dim]{since(last.created_at)}[/dim]")
            lines.append(f"[i]{escape(reflection[:300])}{'…' if len(reflection) > 300 else ''}[/i]")
        if o.inbox:
            lines.append(f"[yellow]{len(o.inbox)} file(s) in inbox, registered on next launch:[/yellow] "
                         f"{escape(', '.join(o.inbox))}")
        now.update("\n".join(lines))
        self.render_books()

    def render_books(self):
        if not self.overview:
            return
        table = self.query_one("#shelf-books", DataTable)
        table.clear()
        selected = None
        for index, book in enumerate(self.overview.books):
            if book.status == "ready":
                mark = STATUS_MARK.get(book.reader_status, "")
                state = f"{book.percent:.0f}% · {book.chunk_count}" if book.reader_status == "reading" else \
                    f"{book.reader_status} · {book.chunk_count}"
            else:
                mark, state = "!", INGEST_LABEL.get(book.status, book.status)
            title = ("▸ " if book.current else "") + book.title
            table.add_row(mark, title[:28], state, key=book.id)
            if book.id == self.book_id:
                selected = index
        if selected is not None:
            table.move_cursor(row=selected, animate=False)

    def render_chunk(self, chunk):
        status = "agent's next section" if chunk.is_cursor else "read" if chunk.read else "not yet reached by the agent"
        self.query_one("#shelf-position", Static).update(
            f"[b]{escape(chunk.title)}[/b] · section {chunk.ordinal + 1}/{chunk.chunk_count} · "
            f"{escape(chunk.locator)} · [dim]{status}[/dim]")
        reflection = self.query_one("#shelf-reflection", Static)
        if chunk.reflection:
            r = chunk.reflection
            reflection.update(f"[b]Reflection[/b] [dim]{escape(r.read_at)} · {since(r.created_at)}[/dim]\n"
                              f"{escape(r.reflection)}")
        else:
            reflection.update("[dim]No reflection for this section"
                              + (" was stored." if chunk.read else " yet.") + "[/dim]")
        self.query_one("#shelf-prev", Button).disabled = chunk.prev is None
        self.query_one("#shelf-next", Button).disabled = chunk.next is None

    # -- events ------------------------------------------------------------
    @on(Select.Changed, "#shelf-agent")
    async def agent_changed(self, event: Select.Changed):
        self.agent = None if event.value is Select.BLANK else str(event.value)
        self.reader = self.book_id = self.ordinal = self.overview = None
        self.signature = ""
        await self.refresh_shelf()

    @on(Select.Changed, "#shelf-reader")
    async def reader_changed(self, event: Select.Changed):
        if event.value is Select.BLANK or event.value == self.reader:
            return
        self.reader, self.book_id, self.ordinal = str(event.value), None, None
        await self.refresh_shelf()

    @on(DataTable.RowSelected, "#shelf-books")
    async def book_selected(self, event: DataTable.RowSelected):
        book = next((b for b in self.overview.books if b.id == event.row_key.value), None) if self.overview else None
        if not book or book.id == self.book_id:
            return
        if book.status != "ready":
            self.app.notify(book.error or f"{book.title} is {INGEST_LABEL.get(book.status, book.status)}",
                            severity="warning")
            return
        target = 0 if book.reader_status == "completed" or not book.next_ordinal else min(book.next_ordinal, book.chunk_count - 1)
        await self.open(book.id, target)
        if self.journal_mode:
            await self.load_journal()

    @on(DataTable.RowSelected, "#shelf-journal")
    async def journal_selected(self, event: DataTable.RowSelected):
        if 0 <= event.cursor_row < len(self.journal_rows):
            entry = self.journal_rows[event.cursor_row]
            await self.action_journal()
            await self.open(entry.book_id, entry.ordinal)

    @on(Button.Pressed, "#shelf-prev")
    async def _prev(self):
        await self.action_prev()

    @on(Button.Pressed, "#shelf-next")
    async def _next(self):
        await self.action_next()

    @on(Button.Pressed, "#shelf-cursor")
    async def _cursor(self):
        await self.action_cursor()

    @on(Button.Pressed, "#shelf-journal-toggle")
    async def _journal(self):
        await self.action_journal()

    @on(Button.Pressed, "#shelf-refresh")
    async def _refresh(self):
        await self.refresh_shelf()

    async def action_prev(self):
        if self.chunk and self.chunk.prev is not None:
            await self.open(self.book_id, self.chunk.prev)

    async def action_next(self):
        if self.chunk and self.chunk.next is not None:
            await self.open(self.book_id, self.chunk.next)

    async def action_cursor(self):
        if self.chunk:
            await self.open(self.book_id, min(self.chunk.cursor, self.chunk.chunk_count - 1))

    async def action_journal(self):
        self.journal_mode = not self.journal_mode
        self.query_one("#shelf-journal").display = self.journal_mode
        self.query_one("#shelf-text-scroll").display = not self.journal_mode
        self.query_one("#shelf-journal-toggle", Button).label = "Reader" if self.journal_mode else "Journal"
        if self.journal_mode:
            await self.load_journal()
            self.query_one("#shelf-journal", DataTable).focus()
