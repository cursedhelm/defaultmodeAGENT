#!/usr/bin/env python3
"DefaultMODE Agent Manager TUI"

import io, logging, threading
import os, sys, asyncio, subprocess

if sys.platform == "win32":
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    sys.stderr.reconfigure(encoding="utf-8", errors="replace")
    os.environ.setdefault("PYTHONIOENCODING", "utf-8")

# Silence HTTP client loggers that corrupt the TUI via StreamHandler
for _logger_name in (
    "httpx", "httpcore", "openai", "anthropic", "urllib3",
    "google", "google.auth", "google.genai",
    "requests", "urllib3.connectionpool",
):
    logging.getLogger(_logger_name).setLevel(logging.CRITICAL)
# Prevent any future basicConfig from adding a StreamHandler
logging.getLogger().addHandler(logging.NullHandler())

from textual.app import ComposeResult
from textual.binding import Binding
from textual.containers import Horizontal
from pydantic import BaseModel
from textual.widgets import Footer, Input, Label, TabbedContent, TabPane, TextArea

from tui import LaunchPage, LogsPage, PromptsPage, MemoryPage, VizPage, ConfigPage, ChatPage, SleepPage, BookshelfPage
from tui.shared import STATE
from tui.theme import ThemedApp, ThemeToggle


class _TextRedirector(io.TextIOBase):
    """Captures writes to stdout/stderr and routes them to a TUI label."""

    def __init__(self, app: "AgentManagerApp", original: io.TextIOBase):
        self._app = app
        self._original = original
        self._main_thread = threading.current_thread()

    def write(self, text: str) -> int:
        if text and text.strip():
            try:
                if threading.current_thread() is self._main_thread:
                    self._app.push_console(text.strip())
                else:
                    self._app.call_from_thread(self._app.push_console, text.strip())
            except Exception:
                pass
        return len(text)

    def flush(self):
        pass

    def writable(self):
        return True

    @property
    def encoding(self):
        return getattr(self._original, "encoding", "utf-8")


class TabSpec(BaseModel):
    """One tab: its key, pane id, title and page. Bindings and panes are generated from TABS."""
    key: str
    pane: str
    title: str
    page: str  # Attribute name exported by the tui package.


TABS = [
    TabSpec(key="1", pane="tab-launch", title="Launch", page="LaunchPage"),
    TabSpec(key="2", pane="tab-logs", title="Logs", page="LogsPage"),
    TabSpec(key="3", pane="tab-prompts", title="Prompts", page="PromptsPage"),
    TabSpec(key="4", pane="tab-memory", title="Memory", page="MemoryPage"),
    TabSpec(key="5", pane="tab-viz", title="Viz", page="VizPage"),
    TabSpec(key="6", pane="tab-config", title="Config", page="ConfigPage"),
    TabSpec(key="7", pane="tab-chat", title="Chat", page="ChatPage"),
    TabSpec(key="8", pane="tab-sleep", title="Sleep", page="SleepPage"),
    TabSpec(key="9", pane="tab-bookshelf", title="Bookshelf", page="BookshelfPage"),
]


class AgentManagerApp(ThemedApp):
    TITLE = "defaultMODE Manager"
    CSS_PATH = "tui/run_bot.css"
    BINDINGS = [
        Binding("q", "quit", "Quit"),
        # Leave a text field; the number keys are typed into text fields.
        Binding("escape", "leave_field", "Esc:leave field", show=False),
        Binding("ctrl+t", "toggle_theme", "theme", show=False),  # Shown as the top-right glyph.
        # Priority so a focused dropdown's type-to-search cannot swallow tab keys.
        *[Binding(tab.key, f"tab('{tab.pane}')", f"{tab.key}:{tab.title}", priority=True) for tab in TABS],
    ]

    def __init__(self):
        super().__init__()
        self._original_stdout = sys.stdout
        self._original_stderr = sys.stderr

    def compose(self) -> ComposeResult:
        import tui
        yield Horizontal(
            Label("[dim]no synth selected[/dim]", id="status-config"),
            Label("", id="status-indicator"),
            ThemeToggle(id="theme-toggle"),
            id="status-bar",
        )
        with TabbedContent():
            for tab in TABS:
                with TabPane(tab.title, id=tab.pane):
                    yield getattr(tui, tab.page)()
        yield Label("", id="console-bar")
        yield Footer(show_command_palette=False)  # ctrl+p still opens it.

    def on_mount(self):
        sys.stdout = _TextRedirector(self, self._original_stdout)
        sys.stderr = _TextRedirector(self, self._original_stderr)

    def push_console(self, text: str):
        """Push a message to the console bar."""
        label = self.query_one("#console-bar", Label)
        # Show the last message on one line without a character limit.
        clean = text.replace("\n", " ").strip()
        label.update(f"[dim]{clean}[/dim]")

    def update_global_status(self):
        config = self.query_one("#status-config", Label)
        indicator = self.query_one("#status-indicator", Label)
        if STATE.selected_bot and STATE.selected_api:
            parts = [f"[bold]{STATE.selected_bot}[/bold]", STATE.selected_api]
            if STATE.selected_model:
                parts.append(STATE.selected_model)
            config.update(" / ".join(parts))
        else:
            config.update("[dim]no synth selected[/dim]")
        count = STATE.running_count
        if count > 0:
            indicator.update(f"[bold]● {count} BOT{'S' if count > 1 else ''} RUNNING[/bold]")
        else:
            indicator.update("")

    async def action_quit(self):
        """Override quit to stop all running instances before exiting."""
        for page in self.query(ChatPage):
            await page.shutdown()
        # Restore streams before exit
        sys.stdout = self._original_stdout
        sys.stderr = self._original_stderr
        from tui.instances import MANAGER
        await MANAGER.stop_all(owned_only=True)  # Leave bots this session did not start running.
        for page in self.query(LaunchPage):
            await page.shutdown_embedding()
        self.exit()

    def check_action(self, action: str, parameters: tuple) -> bool | None:
        # A number typed into a text field is text, not a tab switch.
        if action == "tab" and isinstance(self.focused, (Input, TextArea)):
            return False
        return True

    def action_leave_field(self):
        self.set_focus(None)

    def action_tab(self, pane: str):
        # Clear focus first: a focused widget left in the hidden pane would hand focus to a
        # sibling there, and TabbedContent brings the pane holding focus back to the front.
        self.set_focus(None)
        self.query_one(TabbedContent).active = pane


def main():
    AgentManagerApp().run()


if __name__ == "__main__":
    main()
