"""Logs page for the Agent Manager TUI."""

from typing import Optional

from textual import on, work
from textual.app import ComposeResult
from textual.containers import Horizontal, Vertical
from textual.widgets import Label, Input, Button, TextArea, Select, Static

from tui.shared import PATHS, config


class LogsPage(Vertical):
    PAGE_SIZE = 25
    DEFAULT_CSS = """
    LogsPage #log-controls { height: 3; }
    LogsPage #log-controls Select { width: 1fr; }
    LogsPage #log-controls Input { width: 2fr; }
    LogsPage #log-controls Button { width: 10; min-width: 8; }
    LogsPage #log-status-bar { height: 1; }
    LogsPage #log-viewer { height: 2fr; }
    LogsPage #log-detail-controls { height: 3; }
    LogsPage #log-details { height: 1fr; }
    """
    REFRESH_INTERVALS = [("Off", 0), ("5s", 5), ("10s", 10), ("30s", 30)]

    def __init__(self, *a, **k):
        super().__init__(*a, **k)
        self.current_bot: Optional[str] = None
        self.last_id: int = 0
        self.query_generation = 0
        self.follow_tail = True
        self.all_entries: list[dict] = []
        self.auto_refresh_timer = None

    def compose(self) -> ComposeResult:
        yield Horizontal(
            Select([], id="log-bot-select", prompt="select bot"),
            Select([("All events", "all"), ("Runtime events", "bot"), ("API calls", "api")],
                   id="log-source", value="all", allow_blank=False),
            Input(placeholder="search event metadata", id="log-search"),
            Select(self.REFRESH_INTERVALS, id="log-refresh-interval", value=config.tui.log_refresh_seconds),
            Button("Refresh", id="log-refresh-btn"),
            Button("Older", id="log-older-btn"),
            id="log-controls",
        )
        yield Horizontal(
            Label("", id="log-status"),
            id="log-status-bar",
        )
        yield TextArea(id="log-viewer", read_only=True, soft_wrap=True)
        yield Horizontal(Input(placeholder="event number", id="log-event-number"),
                         Button("Details", id="log-details-btn"), id="log-detail-controls")
        yield TextArea(id="log-details", read_only=True, soft_wrap=True)

    def on_mount(self):
        self._refresh_bot_list()

    def _refresh_bot_list(self):
        bots = []
        if PATHS.cache_dir.exists():
            for d in PATHS.cache_dir.iterdir():
                if d.is_dir() and PATHS.bot_log(d.name).is_file():
                    bots.append((d.name, d.name))
        sel = self.query_one("#log-bot-select", Select)
        sel.set_options(bots)
        if bots:
            value = sel.value if isinstance(sel.value, str) else bots[0][1]
            sel.value = value
            self._load_logs(value, full=True)

    @on(Select.Changed, "#log-bot-select")
    def on_bot_change(self, event: Select.Changed):
        if isinstance(event.value, str) and event.value:
            self.current_bot = event.value
            self._load_logs(event.value, full=True)

    @on(Select.Changed, "#log-refresh-interval")
    def on_interval_change(self, event: Select.Changed):
        if self.auto_refresh_timer:
            self.auto_refresh_timer.stop()
            self.auto_refresh_timer = None
        interval = event.value
        if isinstance(interval, int) and interval > 0:
            self.auto_refresh_timer = self.set_interval(interval, self._auto_refresh)

    def _auto_refresh(self):
        if self.current_bot and self.follow_tail:
            self._load_logs(self.current_bot, full=False)

    @on(Button.Pressed, "#log-refresh-btn")
    def on_refresh(self):
        sel = self.query_one("#log-bot-select", Select)
        if isinstance(sel.value, str) and sel.value:
            self._load_logs(sel.value, full=True)

    @on(Input.Changed, "#log-search")
    def on_search(self, event: Input.Changed):
        if self.current_bot:
            self._load_logs(self.current_bot, full=True)

    @on(Select.Changed, "#log-source")
    def on_source_change(self, event: Select.Changed):
        if self.current_bot and isinstance(event.value, str):
            self._load_logs(self.current_bot, full=True)

    @on(Button.Pressed, "#log-older-btn")
    async def on_older(self):
        import asyncio
        from logger.log_store import query_records
        if not self.current_bot or not self.all_entries:
            return
        bot = self.current_bot
        generation = self.query_generation
        rows = await asyncio.to_thread(query_records, PATHS.bot_log(bot), bot,
            before_id=min(row['id'] for row in self.all_entries),
            search=self.query_one('#log-search', Input).value.strip(),
            source=self.query_one('#log-source', Select).value,
            include_payloads=True, limit=self.PAGE_SIZE)
        if generation == self.query_generation and rows:
            self.follow_tail = False
            self.all_entries = list(reversed(rows))
            self.query_one("#log-status", Label).update(f"{len(rows)} older events · full I/O · follow paused")
            self._render_logs()

    @on(Button.Pressed, "#log-details-btn")
    async def on_details(self):
        import asyncio
        import json
        from logger.log_store import query_records
        try:
            number = int(self.query_one('#log-event-number', Input).value)
            bot = self.current_bot
            if not bot:
                return
            rows = await asyncio.to_thread(query_records, PATHS.bot_log(bot), bot,
                                          event_number=number, include_payloads=True, limit=1)
            if bot == self.current_bot:
                text = json.dumps(rows[0], ensure_ascii=False, indent=2) if rows else 'Event not found.'
                self.query_one('#log-details', TextArea).text = text
        except ValueError:
            self.query_one('#log-details', TextArea).text = 'Enter an event number.'

    def _load_logs(self, bot_name: str, full: bool = True):
        self.current_bot = bot_name
        if full:
            self.follow_tail = True
        self.query_generation += 1
        generation = self.query_generation
        search = self.query_one("#log-search", Input).value.strip()
        source = self.query_one('#log-source', Select).value
        self._query_logs(bot_name, full, search, source, generation)

    @work(exclusive=True)
    async def _query_logs(self, bot_name, full, search, source, generation):
        import asyncio
        from logger.log_store import query_records
        try:
            rows = await asyncio.to_thread(query_records, PATHS.bot_log(bot_name), bot_name,
                                          after_id=None if full else self.last_id,
                                          search=search, source=source, include_payloads=True,
                                          limit=self.PAGE_SIZE)
            if generation != self.query_generation:
                return
            if not full and not rows:
                return
            if full:
                self.all_entries = list(reversed(rows))
                self.last_id = max((row['id'] for row in rows), default=0)
            else:
                self.all_entries = (self.all_entries + rows)[-self.PAGE_SIZE:]
                self.last_id = max([self.last_id] + [row['id'] for row in rows])
            self.query_one("#log-status", Label).update(f"{len(self.all_entries)} {source} events · full I/O · cursor {self.last_id}")
            self._render_logs()
        except Exception as error:
            self.query_one("#log-status", Label).update(f"SQL log query failed: {error}")

    def _render_logs(self):
        import json
        viewer = self.query_one("#log-viewer", TextArea)
        blocks = []

        SKIP = {"timestamp", "event", "level", "created_at", "event_type", "id"}
        PREFIXES = {
            "user_message": ">>> ",
            "ai_response": "<<< ",
            "response": "<<< ",
            "ai_output": "<<< ",
            "user_content": ">>> ",
            "system_prompt": ">>> ",
            "supplemental_system_context": ">>> ",
            "error": "!!! ",
        }

        for e in self.all_entries:
            ts = e.get("timestamp", "")[:19] if e.get("timestamp") else ""
            evt = e.get("event", "?")
            level = e.get("level", "")

            lines = [f"[#{e['id']} {ts}] {evt.upper()}" + (f" ({level})" if level else "")]

            for key, val in e.items():
                if key in SKIP or val is None:
                    continue

                if isinstance(val, (dict, list)):
                    val = json.dumps(val, ensure_ascii=False, indent=2)
                else:
                    val = str(val)

                prefix = PREFIXES.get(key, "")
                label = key.replace("_", " ").title()
                lines.append(f"  {label}: {prefix}{val}")

            block = "\n".join(lines)

            blocks.append(block)

        viewer.text = "\n\n".join(blocks)
        viewer.scroll_end(animate=False)
