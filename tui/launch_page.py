"""Launch tab: pick an agent, give each role a model, start or stop it.

Layers: LaunchText (wording) · LaunchView (what the tab renders) · LaunchSelection
(tui.launch_profile, the saved choices) · AgentOverrides (the one config writer)
· MANAGER (processes). Rows are RowSpec data built by tui.widgets.
"""

import asyncio

from pydantic import BaseModel
from textual import on, work
from textual.app import ComposeResult
from textual.containers import Grid, Horizontal, Vertical, VerticalScroll
from textual.widgets import Button, Input, Select

# tui.shared puts agent/ on sys.path, so it must be imported before bot_config.
from tui.shared import STATE, PATHS, SUPPORTED_APIS, check_api_available, check_model, get_default_model, models_for
from bot_config import EmbeddingConfig, ModelChoice
from config_edits import AgentOverrides, default_settings
from tui.embedding_service import (
    preferred_profile, provider_profile, load_profile, save_profile,
    list_embedding_models, check_profile, EmbeddingServer,
)
from tui.instances import MANAGER, stream_lines
from tui.launch_profile import CHRONPRESSION, EMBEDDING_PROVIDERS, GENERATION_ROLES, LaunchSelection
from tui.theme import THEME
from tui.widgets import AgentPicker, FieldSpec, ModelRoleCard, RoleSource, RowSpec, StatusLine, styled_line


class LaunchText(BaseModel):
    chat: str = "Chat"
    embedding: str = "Embedding"
    dmn: str = "DMN"
    reader: str = "Reader"
    launch: str = "Launch"
    stop: str = "Stop"
    save: str = "Save"
    stop_all: str = "Stop all"
    serve: str = "Serve"
    stop_serving: str = "Stop serving"
    max_output: str = "max output"
    server_default: str = "server default"
    hf_repo: str = "hf repo:quant"
    launcher: str = "launcher"
    max_input: str = "max input"
    passage: str = "passage"
    provider_off: str = "{api} (off)"
    choose_agent: str = "choose an agent"
    select_agent: str = "select an agent"
    saved: str = "saved"
    embedding_saved: str = "saved · restart running agents to apply"
    embedding_loaded: str = "loaded"
    load_failed: str = "load failed: {error}"
    serve_llama_only: str = "serving is for llama-server profiles"
    server_starting: str = "starting (first run downloads weights) · log {path}"
    server_exited: str = "server exited · log {path}"
    server_still_starting: str = "still starting · Check when ready · log {path}"
    server_stopped: str = "stopped (servers started elsewhere are left running)"
    enter_embedding_model: str = "enter an embedding model"


TEXT = LaunchText()


class LaunchView(BaseModel):
    """Everything the tab renders, read from the cards."""
    agent: str | None = None
    selection: LaunchSelection | None = None
    embedding: str = ""
    running: bool = False

    def summary(self) -> str:
        parts = [self.agent or TEXT.choose_agent]
        if self.selection:
            parts.append(self.selection.describe())
        if self.embedding:
            parts.append(f"embedding {self.embedding}")
        return " · ".join(part for part in parts if part)


# Kept for callers and tests that stream into any object with write(Text).
async def _stream_process_log(stream, log, keep_running=lambda: True):
    await stream_lines(stream, lambda line: log.write(styled_line(line)), keep_running)


class LaunchPage(Vertical):
    def compose(self) -> ComposeResult:
        self._settings = default_settings()  # Until an agent is chosen.
        self._embedding_profile = preferred_profile()
        profile = self._embedding_profile
        yield VerticalScroll(
            StatusLine(id="config-summary"),
            Horizontal(
                AgentPicker(id="launch-agent"),
                *(spec.build() for spec in (
                    FieldSpec(kind="button", id="launch-btn", text=TEXT.launch, variant="success"),
                    FieldSpec(kind="button", id="launch-save", text=TEXT.save),
                    FieldSpec(kind="button", id="stop-all-btn", text=TEXT.stop_all, variant="error"),
                )),
                id="launch-buttons"),
            Grid(
                ModelRoleCard("chat", TEXT.chat, "chat", self._generation_source(), rows=[
                    RowSpec(fields=[FieldSpec(kind="input", id="chat-max-output", title=TEXT.max_output,
                                              placeholder=TEXT.server_default, integer=True)]),
                ]),
                ModelRoleCard("embedding", TEXT.embedding, "embed", self._embedding_source(), rows=[
                    RowSpec(fields=[
                        FieldSpec(kind="input", id="embed-hf", title=TEXT.hf_repo, value=profile.hf_repo),
                        FieldSpec(kind="input", id="embed-executable", title=TEXT.launcher, value=profile.executable),
                    ]),
                    RowSpec(fields=[
                        FieldSpec(kind="input", id="embed-tokens", title=TEXT.max_input,
                                  value=str(profile.max_embed_tokens), integer=True),
                        FieldSpec(kind="input", id="embed-passages", title=TEXT.passage,
                                  value=str(profile.passage_tokens), integer=True),
                    ]),
                ], actions=[
                    FieldSpec(kind="button", id="embed-start", text=TEXT.serve, classes="role-action"),
                    FieldSpec(kind="button", id="embed-stop", text=TEXT.stop_serving, classes="role-action"),
                ]),
                ModelRoleCard("dmn", TEXT.dmn, "dmn", self._generation_source(
                    follows_chat=True, extra_models=[(CHRONPRESSION, CHRONPRESSION)])),
                ModelRoleCard("reader", TEXT.reader, "reader", self._generation_source(follows_chat=True)),
                id="role-grid"),
            id="config-panel")

    # ── role sources ─────────────────────────────────────────────────────────
    def _generation_source(self, follows_chat=False, extra_models=()):
        def providers():
            return [(api if check_api_available(api) else TEXT.provider_off.format(api=api), api) for api in SUPPORTED_APIS]
        return RoleSource(
            providers=providers,
            defaults=lambda provider: (get_default_model(provider),
                                       self._settings.providers.for_provider(provider).api_base or ""),
            discover=lambda provider, base, model: models_for(self._settings, provider, base),
            check=lambda provider, model, base: check_model(self._settings, provider, model, base),
            extra_models=list(extra_models), follows_chat=follows_chat)

    def _embedding_source(self):
        async def discover(provider, base, model):
            profile = self._embedding_profile.model_copy(update={"provider": provider, "api_base": base, "model": model})
            return await list_embedding_models(profile)

        async def check(provider, model, base):
            profile = self._read_embedding_profile()
            result = await check_profile(profile)
            if result.get("available") and self._read_embedding_profile() == profile:
                profile.dimensions = result["dimensions"]
                self._embedding_profile = profile
            return result

        def defaults(provider):
            profile = provider_profile(provider)
            return profile.model, profile.api_base

        return RoleSource(providers=lambda: list(EMBEDDING_PROVIDERS), defaults=defaults, discover=discover,
                          check=check, on_defaults=self._embedding_defaults)

    def _embedding_defaults(self, provider):
        self.query_one("#embed-tokens", Input).value = str(provider_profile(provider).max_embed_tokens)

    def card(self, role) -> ModelRoleCard:
        return self.query_one(f"#role-{role}", ModelRoleCard)

    # ── lifecycle ────────────────────────────────────────────────────────────
    def on_mount(self):
        self._embedding_server = EmbeddingServer()
        self._unsubscribe = MANAGER.subscribe(self._on_instances)
        self._populate_bots()
        self._show_selection(LaunchSelection.load("", self._settings, SUPPORTED_APIS[0]))
        self._set_embedding_profile(self._embedding_profile, announce=False)
        self._scan_existing_pids()

    def on_unmount(self):
        if getattr(self, "_unsubscribe", None):
            self._unsubscribe()

    def on_resize(self, event):
        columns = 2 if event.size.width >= THEME.layout.two_column_min_width else 1
        self.query_one("#role-grid", Grid).styles.grid_size_columns = columns

    def _populate_bots(self):
        self.query_one("#launch-agent", AgentPicker).refresh_agents()

    @work()
    async def _scan_existing_pids(self):
        await MANAGER.scan_existing()

    @on(Select.Changed, "#launch-agent")
    def on_agent_selected(self, event: Select.Changed):
        if isinstance(event.value, str):
            self._load_agent(event.value)

    def _load_agent(self, agent):
        STATE.selected_bot = agent
        try:
            self._settings = AgentOverrides(agent, PATHS.cache_dir).settings()
            self._show_selection(LaunchSelection.load(agent, self._settings, SUPPORTED_APIS[0]))
            self._set_embedding_profile(load_profile(PATHS.cache_dir, agent))
        except Exception as exc:
            self.card("chat").status(TEXT.load_failed.format(error=exc))
        self._show_view()

    def _show_selection(self, selection: LaunchSelection):
        for role in GENERATION_ROLES:
            choice = selection.role(role)
            model = choice.model or (get_default_model(choice.provider) if choice.provider else "")
            self.card(role).set_value(choice.provider or None, model,
                                      selection.endpoints.get(role) if choice.provider else None)
        cap = selection.max_output_tokens
        self.query_one("#chat-max-output", Input).value = "" if cap is None else str(cap)

    def selection(self) -> LaunchSelection | None:
        if not STATE.selected_bot:
            return None
        cap = self.query_one("#chat-max-output", Input).value.strip()
        roles = {role: ModelChoice(provider=self.card(role).provider or None, model=self.card(role).model or None)
                 for role in GENERATION_ROLES}
        return LaunchSelection(agent=STATE.selected_bot, **roles,
                               endpoints={role: self.card(role).endpoint for role in GENERATION_ROLES},
                               max_output_tokens=int(cap) if cap else None)

    def view(self) -> LaunchView:
        embed = self.card("embedding")
        agent = STATE.selected_bot
        return LaunchView(agent=agent, selection=self.selection(),
                          embedding="/".join(v for v in (embed.provider, embed.model) if v),
                          running=bool(agent and STATE.is_bot_running(agent)))

    @on(ModelRoleCard.Changed)
    def _on_role_changed(self, event: ModelRoleCard.Changed):
        self._show_view()

    def _show_view(self):
        view = self.view()
        if view.selection:
            chat, dmn, reader = (view.selection.role(role) for role in GENERATION_ROLES)
            STATE.selected_api, STATE.selected_model = chat.provider, chat.model
            STATE.dmn_api, STATE.dmn_model = dmn.provider, dmn.model
            STATE.reader_api, STATE.reader_model = reader.provider, reader.model
        self.query_one("#config-summary", StatusLine).show(view.summary())
        button = self.query_one("#launch-btn", Button)
        button.label, button.variant = (TEXT.stop, "error") if view.running else (TEXT.launch, "success")
        if hasattr(self.app, "update_global_status"):
            self.app.update_global_status()

    # ── saving ───────────────────────────────────────────────────────────────
    def _save_all(self) -> LaunchSelection:
        selection = self.selection()
        if selection is None:
            raise ValueError(TEXT.select_agent)
        store = AgentOverrides(selection.agent, PATHS.cache_dir)
        store.apply(selection.change(store.settings()))
        self._save_embedding()
        self._settings = store.settings()
        return selection

    @on(Button.Pressed, "#launch-save")
    def on_save(self):
        try:
            self._save_all()
            self.card("chat").status(TEXT.saved)
        except Exception as exc:
            self.card("chat").status(str(exc))

    # ── embedding profile (more fields than a generation role) ───────────────
    def _embedding_status(self, value):
        self.card("embedding").status(value)

    def _set_embedding_profile(self, profile, announce=True):
        self._embedding_profile = profile
        for key, value in (("hf", profile.hf_repo), ("executable", profile.executable),
                           ("tokens", str(profile.max_embed_tokens)), ("passages", str(profile.passage_tokens))):
            self.query_one("#embed-" + key, Input).value = value
        self.card("embedding").set_value(profile.provider, profile.model, profile.api_base)
        if announce:
            self._embedding_status(TEXT.embedding_loaded)

    def _read_embedding_profile(self):
        card = self.card("embedding")
        values = self._embedding_profile.model_dump()
        values.update(enabled=True, provider=card.provider, model=card.model, api_base=card.endpoint,
                      hf_repo=self.query_one("#embed-hf", Input).value.strip(),
                      max_embed_tokens=int(self.query_one("#embed-tokens", Input).value),
                      passage_tokens=int(self.query_one("#embed-passages", Input).value),
                      executable=self.query_one("#embed-executable", Input).value.strip())
        if not values["model"]:
            raise ValueError(TEXT.enter_embedding_model)
        if any(values[key] != getattr(self._embedding_profile, key) for key in ("model", "provider", "api_base", "hf_repo")):
            values["dimensions"] = None
        return EmbeddingConfig.model_validate(values)

    def _save_embedding(self):
        if not STATE.selected_bot:
            raise ValueError(TEXT.select_agent)
        profile = self._read_embedding_profile()
        save_profile(PATHS.cache_dir, STATE.selected_bot, profile)
        self._embedding_profile = profile
        self._embedding_status(TEXT.embedding_saved)

    def on_embedding_save(self):
        try:
            self._save_embedding()
        except Exception as exc:
            self._embedding_status(str(exc))

    @work()
    async def on_embedding_check(self):
        await self.card("embedding").run_check()

    @on(Button.Pressed, "#embed-start")
    @work()
    async def on_embedding_start(self):
        if self.card("embedding").provider != "llama-server":
            self._embedding_status(TEXT.serve_llama_only)
            return
        try:
            profile = self._read_embedding_profile()
            path = PATHS.cache_dir / "tui_environment" / "embedding_server.log"
            await self._embedding_server.start(profile, path)
            self._embedding_status(TEXT.server_starting.format(path=path))
            for _ in range(60):
                if self._embedding_server.process.returncode is not None:
                    raise RuntimeError(TEXT.server_exited.format(path=path))
                try:
                    result = await check_profile(profile)
                    if result["available"]:
                        if self._read_embedding_profile() == profile:
                            profile.dimensions = result["dimensions"]
                            self._embedding_profile = profile
                        self._embedding_status(result["message"])
                        return
                except (OSError, asyncio.TimeoutError, RuntimeError):
                    pass
                await asyncio.sleep(1)
            self._embedding_status(TEXT.server_still_starting.format(path=path))
        except Exception as exc:
            self._embedding_status(str(exc))

    @on(Button.Pressed, "#embed-stop")
    async def on_embedding_stop(self):
        await self._embedding_server.stop()
        self._embedding_status(TEXT.server_stopped)

    async def shutdown_embedding(self):
        if hasattr(self, "_embedding_server"):
            await self._embedding_server.stop()

    # ── start / stop ─────────────────────────────────────────────────────────
    @on(Button.Pressed, "#launch-btn")
    async def on_launch(self):
        agent = STATE.selected_bot
        if not agent:
            self.card("chat").status(TEXT.select_agent)
            return
        if STATE.is_bot_running(agent):
            await MANAGER.stop(agent)
            return
        try:
            selection = self._save_all()
            await MANAGER.start(selection.instance(get_default_model))
        except Exception as exc:
            self.card("chat").status(str(exc))
            if hasattr(self.app, "notify"):
                self.app.notify(str(exc), severity="warning")

    @on(Button.Pressed, "#stop-all-btn")
    async def on_stop_all(self):
        await MANAGER.stop_all()

    def _on_instances(self, event, instance, line):
        # Running agents are listed on the Logs tab; here only Launch/Stop follows them.
        if event in ("started", "stopped"):
            self._show_view()
