"""Chat page — talk to a bot in-process via the PlatformAdapter/AgentRuntime hooks."""

import io, contextlib, os, time, uuid, yaml, asyncio
from typing import Optional

from textual import on, work
from textual.app import ComposeResult
from textual.containers import Horizontal, Vertical, VerticalScroll
from textual.widgets import Button, Checkbox, Input, Label, ListView, RichLog, Select

from tui.widgets import SelectableItem
from tui.shared import (
    PATHS, STATE, SUPPORTED_APIS,
    check_api_available,
    discover_bots,
    get_default_model,
    get_models_for_api,
    load_memory_cache,
    load_tui_names,
    save_tui_names,
)
from rich.text import Text
from adapters.user_names import discord_user_id, indexed_user_names

_NEW_USER = "__new__"
_CHANNEL_ID = "tui-chat"  # compatibility for callers of the legacy direct dispatch hook


def _discord_lookup(user_id: str, token: str) -> Optional[str]:
    """
    Fetch the display name for a single Discord user ID via the REST API.
    Returns global_name → username → None in preference order.
    Called from a thread; uses httpx sync client.
    """
    try:
        import httpx
        url = f"https://discord.com/api/v10/users/{user_id}"
        with httpx.Client(timeout=5) as client:
            resp = client.get(url, headers={"Authorization": f"Bot {token}"})
        if resp.status_code == 200:
            data = resp.json()
            return data.get("global_name") or data.get("username")
    except Exception:
        pass
    return None


class ChatPage(Vertical):
    """
    In-process chat interface.

    Selects a bot, API, model, and user-id then routes messages through
    agent_core.process_message using TUIAdapter + TUIRuntime.

    Names come from indexed owner headers and the platform name cache.
    "Resolve Names" optionally refreshes Discord identities via REST.
    The original index key always remains the memory ownership key.
    """

    def compose(self) -> ComposeResult:
        yield Horizontal(
            # ── Left sidebar ────────────────────────────────────────────────
            VerticalScroll(
                Label("[bold]Bot[/bold]"),
                ListView(id="chat-bot-list"),
                Label("[bold]API[/bold]"),
                ListView(id="chat-api-list"),
                Label("[bold]Model[/bold]"),
                ListView(id="chat-model-list"),
                Input(placeholder="or type model...", id="chat-model-input"),
                Label("[bold]User[/bold]"),
                ListView(id="chat-user-list"),
                Input(placeholder="new user id...", id="chat-user-input"),
                Button("Resolve Names", id="chat-resolve-btn", disabled=True),
                Checkbox("Use display names", value=True, id="chat-use-names"),
                Button("Add bot to room", variant="success", id="chat-connect-btn", disabled=True),
                id="chat-sidebar",
            ),
            # ── Right panel ─────────────────────────────────────────────────
            Vertical(
                Horizontal(
                    Select([], prompt="Room", id="chat-room"),
                    Input(placeholder="new room name", id="chat-room-name"),
                    Button("Create", id="chat-room-create"),
                    id="chat-room-row",
                ),
                Horizontal(
                    Button("Remove", id="chat-room-remove"),
                    Button("Disconnect", id="chat-disconnect"),
                    Button("Stop", id="chat-stop"),
                    Button("Older", id="chat-older"),
                    id="chat-room-controls",
                ),
                Label("Room members", id="chat-members"),
                Label(
                    "[dim]select bot + api + user, then connect[/dim]",
                    id="chat-status",
                ),
                RichLog(id="chat-log", markup=False, wrap=True),
                Horizontal(Input(placeholder="reply message id (optional)", id="chat-reply"),
                    Input(placeholder="attachment path (optional)", id="chat-attachment"), id="chat-media-row"),
                Horizontal(
                    Input(
                        placeholder="@BOT message, /help, or /agent BOT command...",
                        id="chat-input",
                        disabled=True,
                    ),
                    Button("Send", id="chat-send-btn", disabled=True),
                    id="chat-input-row",
                ),
                id="chat-panel",
            ),
            id="chat-root",
        )

    def on_mount(self) -> None:
        self._selected_bot: Optional[str] = None
        self._selected_api: Optional[str] = None
        self._selected_model: Optional[str] = None
        self._selected_user: Optional[str] = None
        self._tui_names: dict = {}      # user_id → display name (cached from Discord)
        self._cached_users: list = []   # last-loaded user list, for list refresh
        self._cached_counts: dict = {}  # user_id → memory count

        self._runtime = None
        self._adapter = None
        self._memory_index = None
        self._prompt_formats: Optional[dict] = None
        self._system_prompts: Optional[dict] = None
        self._connected = False
        self._connected_bot: Optional[str] = None

        self.query_one("#chat-user-input", Input).display = False

        from tui.chat_repository import ChatRepository
        from tui.chat_environment import ChatEnvironment
        from bot_config import config
        from runtime_lease import RuntimeLease
        self._environment = None
        self._environment_lease = None
        try:
            self._environment_lease = RuntimeLease(PATHS.cache_dir / 'tui_environment' / 'host.lock')
        except RuntimeError:
            self._set_status('Local rooms are hosted by another TUI or web session. Close that host before using Chat here.')
            for button in self.query(Button):
                button.disabled = True
            return
        self._environment = ChatEnvironment(ChatRepository(PATHS.cache_dir / "tui_environment" / "chat.sqlite3"), self._room_event,
            max_chain_turns=config.tui.max_chain_turns, max_depth=config.tui.max_chain_depth,
            max_pending=config.tui.max_pending_turns, turn_timeout=config.tui.turn_timeout_seconds)
        self._room_id = self._environment.repository.create_room("general")["id"]
        self._pending_connections = {}
        self._initializers = set()
        self._history_limit = 100
        self._refresh_rooms()
        self._show_room()
        self._populate_bots()
        self._populate_apis()

    # ── Sidebar population ─────────────────────────────────────────────────────

    def _populate_bots(self) -> None:
        lv = self.query_one("#chat-bot-list", ListView)
        lv.clear()
        for bot in discover_bots():
            has_cfg = PATHS.bot_system_prompts(bot).exists()
            lv.append(SelectableItem(bot, bot, "ready" if has_cfg else "no config", has_cfg))

    def _populate_apis(self) -> None:
        lv = self.query_one("#chat-api-list", ListView)
        lv.clear()
        for api in SUPPORTED_APIS:
            avail = check_api_available(api)
            lv.append(SelectableItem(api.upper(), api, get_default_model(api), avail))

    @work(thread=True)
    def _fetch_models(self, api: str) -> list:
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf), contextlib.redirect_stderr(buf):
            result = get_models_for_api(api)
        captured = buf.getvalue().strip()
        if captured and hasattr(self.app, "push_console"):
            try:
                self.app.call_from_thread(self.app.push_console, captured)
            except Exception:
                pass
        return result

    async def _populate_models(self, api: str) -> None:
        lv = self.query_one("#chat-model-list", ListView)
        lv.clear()
        lv.loading = True
        models = await self._fetch_models(api).wait()
        lv.loading = False
        if api in {'llama-server', 'unsloth'} and not models:
            self.app.notify(f'Could not discover {api} models. Check providers.{api.replace("-", "_")}.api_base and model_list_timeout_seconds in bot_config.py, then reselect the API to retry. Showing the configured default.', severity='warning', timeout=10)
        d = get_default_model(api)
        for m in models or ([d] if d else []):
            subtitle = '(configured default; discovery unavailable)' if api in {'llama-server', 'unsloth'} and not models else '(default)' if m == d else ''
            lv.append(SelectableItem(m, m, subtitle, True))
        self.query_one("#chat-model-input", Input).value = d or ""

    @work(thread=True)
    def _populate_users(self, bot_name: str) -> None:
        """Load memory cache + name cache in one background thread."""
        try:
            cache = load_memory_cache(bot_name)
            users = sorted(cache.get("user_memories", {}).keys())
            counts = {uid: len(cache["user_memories"][uid]) for uid in users}
        except Exception:
            cache = {}
            users = []
            counts = {}
        try:
            tui_names = load_tui_names(bot_name)
        except Exception:
            tui_names = {}
        names = indexed_user_names(cache, tui_names)
        self.app.call_from_thread(self._apply_users, users, counts, names, bot_name)

    def _apply_users(self, users: list, counts: dict, tui_names: dict, bot_name: str) -> None:
        if bot_name != self._selected_bot:
            return
        self._tui_names = tui_names
        self._sync_user_names()
        self._cached_users = users
        self._cached_counts = counts
        lv = self.query_one("#chat-user-list", ListView)
        lv.clear()
        lv.append(SelectableItem("(+ new)", _NEW_USER, "enter id below", True))
        for uid in users:
            display = tui_names.get(uid, "")
            subtitle = f"{uid} • {counts.get(uid, 0)} mem" if display else f"{counts.get(uid, 0)} mem"
            lv.append(SelectableItem(display or uid, uid, subtitle, True))
        inp = self.query_one("#chat-user-input", Input)
        if not users:
            inp.display = True
            self._selected_user = None
        else:
            inp.display = False
        # Enable resolve button when a bot with a token is selected
        self._refresh_resolve_btn()

    # ── Name resolution via Discord REST API ──────────────────────────────────

    def _refresh_resolve_btn(self) -> None:
        """Enable "Resolve Names" only when a bot token exists in env."""
        btn = self.query_one("#chat-resolve-btn", Button)
        if not self._selected_bot:
            btn.disabled = True
            return
        token_key = f"DISCORD_TOKEN_{self._selected_bot.upper()}"
        btn.disabled = not bool(os.environ.get(token_key) or os.environ.get("DISCORD_TOKEN"))

    @on(Button.Pressed, "#chat-resolve-btn")
    def on_resolve_pressed(self) -> None:
        if not self._selected_bot:
            return
        self._set_status("resolving names from Discord...")
        self.query_one("#chat-resolve-btn", Button).disabled = True
        self._resolve_discord_names(self._selected_bot, list(self._cached_users), dict(self._tui_names))

    @work(thread=True)
    def _resolve_discord_names(self, bot_name: str, users: list, names: dict) -> None:
        """
        Refresh indexed Discord identities with the bot token.
        Saves results to tui_names.json; no network needed after this.
        """
        token_key = f"DISCORD_TOKEN_{bot_name.upper()}"
        token = os.environ.get(token_key) or os.environ.get("DISCORD_TOKEN")
        if not token:
            self.app.call_from_thread(
                self._set_status,
                f"no token: {token_key} not found in .env",
            )
            self.app.call_from_thread(self._refresh_resolve_btn)
            return

        uncached = [uid for uid in users if discord_user_id(uid) is not None]
        if not uncached:
            self.app.call_from_thread(self._set_status, "no Discord identities to resolve")
            self.app.call_from_thread(self._refresh_resolve_btn)
            return

        updated = dict(names)
        resolved = 0
        for uid in uncached:
            name = _discord_lookup(discord_user_id(uid), token)
            if name:
                updated[uid] = name
                resolved += 1
            time.sleep(0.1)  # respect Discord rate limits

        save_tui_names(bot_name, updated)
        self.app.call_from_thread(self._on_names_resolved, updated, resolved, len(uncached), bot_name)

    def _on_names_resolved(self, names: dict, resolved: int, total: int, bot_name: str) -> None:
        if bot_name != self._selected_bot:
            return
        self._apply_users(self._cached_users, self._cached_counts, names, bot_name)
        self._set_status(
            f"resolved {resolved}/{total} names from Discord"
            + (" (non-Discord IDs skipped)" if resolved < total else "")
        )
        self._refresh_resolve_btn()

    # ── Selection handlers ─────────────────────────────────────────────────────

    @on(ListView.Selected, "#chat-bot-list")
    def on_bot_selected(self, event: ListView.Selected) -> None:
        if not isinstance(event.item, SelectableItem):
            return
        self._selected_bot = event.item.value
        self._selected_user = None
        self._tui_names = {}
        session = self._environment.sessions.get(self._selected_bot.casefold())
        if session:
            self._runtime, self._memory_index = session.runtime, session.memory_index
            self._connected_bot = session.runtime.agent_name
        self._refresh_room_controls()
        self._populate_users(self._selected_bot)
        self._refresh_resolve_btn()
        self._refresh_connect()

    @on(ListView.Selected, "#chat-api-list")
    async def on_api_selected(self, event: ListView.Selected) -> None:
        if not isinstance(event.item, SelectableItem):
            return
        self._selected_api = event.item.value
        self._selected_model = get_default_model(self._selected_api)
        await self._populate_models(self._selected_api)
        self._refresh_connect()

    @on(ListView.Selected, "#chat-model-list")
    def on_model_selected(self, event: ListView.Selected) -> None:
        if not isinstance(event.item, SelectableItem):
            return
        self._selected_model = event.item.value
        self.query_one("#chat-model-input", Input).value = event.item.value
        self._refresh_connect()

    @on(Input.Changed, "#chat-model-input")
    def on_model_input_changed(self, event: Input.Changed) -> None:
        v = event.value.strip()
        self._selected_model = v if v else (
            get_default_model(self._selected_api) if self._selected_api else None
        )
        self._refresh_connect()

    @on(Input.Submitted, "#chat-model-input")
    def on_model_input_submitted(self, event: Input.Submitted) -> None:
        v = event.value.strip()
        if v:
            self._selected_model = v
        self._refresh_connect()

    @on(ListView.Selected, "#chat-user-list")
    def on_user_selected(self, event: ListView.Selected) -> None:
        if not isinstance(event.item, SelectableItem):
            return
        val = event.item.value
        inp = self.query_one("#chat-user-input", Input)
        if val == _NEW_USER:
            self._selected_user = inp.value.strip() or None
            inp.display = True
            inp.focus()
        else:
            self._selected_user = val
            inp.display = False
        if self._connected_bot and self._selected_bot == self._connected_bot:
            STATE.update_live_user(self._connected_bot, self._selected_user)
        self._refresh_connect()

    @on(Input.Changed, "#chat-user-input")
    def on_user_input_changed(self, event: Input.Changed) -> None:
        v = event.value.strip()
        self._selected_user = v if v else None
        if self._connected_bot and self._selected_bot == self._connected_bot:
            STATE.update_live_user(self._connected_bot, self._selected_user)
        self._refresh_connect()

    @on(Input.Submitted, "#chat-user-input")
    def on_user_input_submitted(self, event: Input.Submitted) -> None:
        v = event.value.strip()
        self._selected_user = v if v else None
        self._refresh_connect()
        if self._can_connect():
            self.query_one("#chat-connect-btn", Button).focus()

    # ── Connect readiness ──────────────────────────────────────────────────────

    def _can_connect(self) -> bool:
        existing = hasattr(self, '_environment') and (self._selected_bot or '').casefold() in self._environment.sessions
        return bool(self._selected_bot and self._selected_user and (self._selected_api or existing))

    def _refresh_connect(self) -> None:
        self._refresh_room_controls()
        self.query_one("#chat-connect-btn", Button).disabled = not self._can_connect()

    def _resolved_name(self) -> str:
        """Return the name the agent will see: cached display name or raw user_id."""
        use = self.query_one("#chat-use-names", Checkbox).value
        if use and self._selected_user:
            return self._tui_names.get(self._selected_user, self._selected_user)
        return self._selected_user or ""

    def _sync_user_names(self) -> None:
        if self._runtime is not None and self._connected_bot == self._selected_bot:
            use = self.query_one("#chat-use-names", Checkbox).value
            names = self._tui_names if use else {}
            self._runtime.set_user_names(names)
            self._adapter.user_names = dict(names)

    @on(Checkbox.Changed, "#chat-use-names")
    def on_use_names_changed(self) -> None:
        if hasattr(self, "_runtime"):
            self._sync_user_names()

    # ── Connect flow ───────────────────────────────────────────────────────────

    @on(Button.Pressed, "#chat-connect-btn")
    def on_connect_pressed(self) -> None:
        if not self._can_connect():
            return
        key = self._selected_bot.casefold()
        session = self._environment.sessions.get(key)
        if session:
            try:
                self._environment.repository.join(self._room_id, session.participant["id"])
                self._show_room()
                self._set_status(Text(f"@{session.participant['handle']} added using its existing API/model. Disconnect before changing its connection settings."))
            except Exception as exc:
                self._set_status(Text(str(exc)))
            return
        if key in self._pending_connections:
            return
        if not STATE.reserve_chat(self._selected_bot):
            self._set_status("Stop this profile in Launch before connecting its writable memory to Chat.")
            return
        self._pending_connections[key] = self._room_id
        self._set_status("connecting...")
        model = self._selected_model or get_default_model(self._selected_api)
        self._load_runtime(self._selected_bot, self._selected_api, model, self._selected_user)

    @work(thread=True)
    def _load_runtime(self, bot_name: str, api_type: str, model: str, user_id: str) -> None:
        from adapters.tui_runtime import TUIRuntime
        from logger.logger import BotLogger
        from dmn.memory import UserMemoryIndex

        lease = None
        try:
            from tui.shared import check_pid_running
            pid_path = PATHS.bot_pid(bot_name)
            from tui.process_service import read_pid
            if pid_path.exists() and check_pid_running(read_pid(pid_path)['pid']):
                raise RuntimeError("This agent profile is already running outside Chat; stop it before connecting.")
            from runtime_lease import RuntimeLease
            lease = RuntimeLease(PATHS.cache_dir / bot_name / 'runtime.lock')
            runtime = TUIRuntime(bot_name, api_type, model)
            runtime.lease = lease
            memory_index = UserMemoryIndex(
                f"{bot_name}/memory_index",
                logger=BotLogger(bot_name),
                max_tokens=runtime.settings.search.max_tokens,
                context_chunks=runtime.settings.search.context_chunks,
            )
            prompt_path = PATHS.bot_prompts(bot_name)
            with open(prompt_path / "prompt_formats.yaml", "r", encoding="utf-8") as fh:
                prompt_formats = yaml.safe_load(fh)
            with open(prompt_path / "system_prompts.yaml", "r", encoding="utf-8") as fh:
                system_prompts = yaml.safe_load(fh)
            if self._environment._closing:
                asyncio.run(runtime.close())
                memory_index.close()
                lease.close()
                return
        except Exception as exc:
            if lease:
                lease.close()
            self.app.call_from_thread(self._on_connect_failed, str(exc), bot_name)
            return

        self.app.call_from_thread(
            self._on_connect_ready,
            runtime,
            memory_index,
            prompt_formats,
            system_prompts,
        )

    def _on_connect_failed(self, err: str, bot_name=None) -> None:
        if bot_name:
            self._pending_connections.pop(bot_name.casefold(), None)
            STATE.release_chat_reservation(bot_name)
        self._set_status(f"connect failed: {err}")
        self.query_one("#chat-connect-btn", Button).disabled = False

    def _on_connect_ready(self, runtime, memory_index, prompt_formats, system_prompts) -> None:
        from adapters.tui_adapter import TUIAdapter
        from dmn.attention import snapshot_theme_cache

        room_id = self._pending_connections.pop(runtime.agent_name.casefold(), self._room_id)
        session = self._environment.register(runtime, memory_index, prompt_formats, system_prompts)
        session.ready.clear()
        session.state = 'initializing'
        self._runtime, self._memory_index = runtime, memory_index
        self._adapter = TUIAdapter(lambda *_: None)
        self._prompt_formats, self._system_prompts = prompt_formats, system_prompts
        self._connected, self._connected_bot = True, runtime.agent_name
        self._sync_user_names()
        try:
            self._environment.repository.join(room_id, session.participant["id"])
        except Exception as exc:
            self._set_status(Text(str(exc)))
        STATE.register_live_context(runtime.agent_name, memory_index, runtime=runtime,
            user_id=self._selected_user, theme_provider=lambda: snapshot_theme_cache(memory_index))
        STATE.release_chat_reservation(runtime.agent_name)
        self._initialize_session(session)
        self._show_room()
        self.query_one("#chat-connect-btn", Button).disabled = False

    @work()
    async def _initialize_session(self, session):
        task = asyncio.current_task()
        self._initializers.add(task)
        try:
            await session.runtime.initialize_processors(session.memory_index, session.prompt_formats, session.system_prompts)
            self._set_status(Text(f"@{session.participant['handle']} ready. Background controls: /agent {session.participant['handle']} dmn|reader start"))
        except Exception as exc:
            self._set_status(Text(f"Background initialization failed: {exc}"))
        finally:
            self._initializers.discard(task)
            session.ready.set()
            session.state = 'idle'
            self._refresh_room_controls()

    @on(Button.Pressed, '#chat-disconnect')
    @work()
    async def _disconnect_bot(self):
        session = self._environment.sessions.get((self._selected_bot or '').casefold())
        if session:
            await session.ready.wait()
            await self._environment.disconnect(session.runtime.agent_name)
            STATE.unregister_live_context(session.runtime.agent_name, session.memory_index)
            self._runtime = self._memory_index = self._adapter = None
            self._connected_bot = None
            self._show_room()

    async def shutdown(self):
        if self._environment is None:
            return
        for task in tuple(self._initializers):
            task.cancel()
        if self._initializers:
            await asyncio.gather(*tuple(self._initializers), return_exceptions=True)
        await self._environment.close()
        if self._environment_lease:
            self._environment_lease.close()
        for profile in self._pending_connections:
            STATE.release_chat_reservation(profile)
        for session in self._environment.sessions.values():
            STATE.unregister_live_context(session.runtime.agent_name, session.memory_index)

    async def on_unmount(self):
        await self.shutdown()

    def _refresh_rooms(self):
        rooms = self._environment.repository.rooms()
        widget = self.query_one("#chat-room", Select)
        widget.set_options([(f"#{r['name']} ({r['kind']})",r['id']) for r in rooms])
        widget.value = self._room_id

    @on(Select.Changed, "#chat-room")
    def _room_selected(self, event):
        if not hasattr(self, "_environment") or event.value is Select.BLANK:
            return
        self._room_id = str(event.value)
        self._history_limit = 100
        self._show_room()

    @on(Button.Pressed, "#chat-room-create")
    def _create_room(self):
        try:
            self._room_id = self._environment.repository.create_room(self.query_one("#chat-room-name", Input).value)['id']
            self.query_one("#chat-room-name", Input).value = ""
            self._refresh_rooms()
            self._show_room()
        except Exception as exc:
            self._set_status(Text(str(exc)))

    @on(Button.Pressed, "#chat-room-remove")
    def _remove_from_room(self):
        session = self._environment.sessions.get((self._selected_bot or "").casefold())
        if session:
            self._environment.repository.leave(self._room_id, session.participant['id'])
            self._show_room()

    @on(Button.Pressed, "#chat-stop")
    def _stop_room(self):
        self._environment.stop(self._room_id)

    @on(Button.Pressed, "#chat-older")
    def _older_history(self):
        self._history_limit += 100
        self._show_room()

    def _refresh_room_controls(self):
        if not hasattr(self, "_environment"):
            return
        members = self._environment.repository.members(self._room_id)
        status = []
        for participant in members:
            session = self._environment.sessions.get((participant['profile'] or '').casefold())
            state = session.state if session else 'offline' if participant['kind'] == 'agent' else 'human'
            status.append(f"@{participant['handle']} ({state})")
        self.query_one("#chat-members", Label).update(Text('Members: ' + ', '.join(status)))
        self._connected = bool(self._environment.connected_members(self._room_id))
        self.query_one("#chat-input", Input).disabled = not bool(self._selected_user)
        self.query_one("#chat-send-btn", Button).disabled = not bool(self._selected_user)

    def _render_event(self, event):
        label = event.get('author_name', 'System')
        prefix = f"[{event['id'][:8]}] " if event.get('id') else ''
        kind = ' (private command result)' if event['kind'] == 'command_result' else ''
        self.query_one("#chat-log", RichLog).write(Text(f"{prefix}{label}{kind}: {event['content']}\n"))

    def _show_room(self):
        if not hasattr(self, "_environment"):
            return
        log = self.query_one("#chat-log", RichLog)
        log.clear()
        for event in reversed(self._environment.repository.timeline(self._room_id,self._history_limit)):
            self._render_event(event)
        self._refresh_room_controls()

    def _room_event(self, event):
        if event['kind'] == 'membership':
            if hasattr(self, '_room_id'):
                self._refresh_rooms()
                self._refresh_room_controls()
        elif event.get('room_id') == self._room_id:
            self._render_event(event)

    # ── Send flow ──────────────────────────────────────────────────────────────

    @on(Button.Pressed, "#chat-send-btn")
    def on_send_pressed(self) -> None:
        self._do_send()

    @on(Input.Submitted, "#chat-input")
    def on_chat_input_submitted(self, event: Input.Submitted) -> None:
        self._do_send()

    def _do_send(self) -> None:
        if not self._selected_user:
            return
        inp = self.query_one("#chat-input", Input)
        text = inp.value.strip()
        if not text:
            return
        inp.value = ""
        reply = self.query_one("#chat-reply", Input).value.strip() or None
        attachment = self.query_one("#chat-attachment", Input).value.strip() or None
        self.query_one("#chat-reply", Input).value = ""
        self.query_one("#chat-attachment", Input).value = ""
        self._send_to_room(self._room_id, self._selected_user, self._resolved_name(), text, reply, attachment)

    @work()
    async def _send_to_room(self, room_id, user_id, display, text, reply, attachment):
        try:
            repo = self._environment.repository
            repo.ensure_participant(user_id, display)
            repo.join(room_id, user_id)
            if reply:
                matches = repo.query("SELECT id FROM messages WHERE room_id=? AND substr(id,1,?)=?", (room_id,len(reply),reply))
                if len(matches) != 1:
                    raise ValueError("reply ID must identify one message in this room")
                reply = matches[0]['id']
            attachments = []
            if attachment:
                from bot_config import config
                attachments.append(await asyncio.to_thread(repo.add_attachment, attachment, config.tui.max_attachment_bytes))
            await self._environment.publish(room_id,user_id,text,reply_id=reply,attachment_ids=attachments)
            self._refresh_room_controls()
        except Exception as exc:
            self._set_status(Text(str(exc)))

    @work()
    async def _dispatch(self, text: str, user_id: str, display: str, adapter, runtime,
                        memory_index, prompt_formats, system_prompts) -> None:
        from adapters.base import NormalizedMessage
        from agent_core import process_message

        msg = NormalizedMessage(
            id=str(uuid.uuid4()),
            content=text,
            author_id=user_id,
            author_name=display,
            channel_id=_CHANNEL_ID,
            channel_name="tui",
            guild_name=None,
            is_dm=True,
            mentions_bot=True,
        )

        try:
            await process_message(
                msg=msg,
                adapter=adapter,
                runtime=runtime,
                memory_index=memory_index,
                prompt_formats=prompt_formats,
                system_prompts=system_prompts,
                github_repo=None,
            )
        except Exception as exc:
            self.query_one("#chat-log", RichLog).write(f"[bold]error:[/bold] {exc}\n")
        finally:
            inp = self.query_one("#chat-input", Input)
            inp.disabled = not self._connected
            inp.focus()
            self.query_one("#chat-send-btn", Button).disabled = not self._connected

    # ── Helpers ────────────────────────────────────────────────────────────────

    def _set_status(self, text: str | Text) -> None:
        self.query_one("#chat-status", Label).update(Text(text) if isinstance(text, str) else text)
