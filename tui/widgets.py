"""Shared TUI widgets, and the Pydantic specs they are built from.

Pages describe control rows as RowSpec/FieldSpec data and build them here, so
every tab's controls share one look and one set of rules:

* fields are named by short border titles (TEXT), never by sentence labels;
* nothing is disabled during background work: a disabled focused widget hands
  focus to a sibling in its (possibly hidden) pane, and TabbedContent then
  brings that pane back to the front.
"""
from __future__ import annotations

from typing import Awaitable, Callable, Literal

from pydantic import BaseModel, ConfigDict, Field
from rich.markup import escape
from rich.text import Text
from textual import on, work
from textual.app import ComposeResult
from textual.containers import Horizontal, Vertical
from textual.message import Message
from textual.widget import Widget
from textual.widgets import Button, Checkbox, Input, Label, ListItem, RichLog, Select
from textual.widgets._select import SelectCurrent

from tui.instances import MANAGER, InstanceManager
from tui.shared import PATHS, STATE, BotInstance, discover_bots


class WidgetText(BaseModel):
    """Wording shared by every page's controls."""
    provider: str = "provider"
    model: str = "model"
    model_id: str = "model id"
    endpoint: str = "endpoint"
    endpoint_default: str = "default"
    discovered: str = "discovered"
    agent: str = "agent"
    no_config: str = "(no config)"
    same_as_chat: str = "same as chat"
    check: str = "Check"
    follows_chat: str = "follows chat"
    checking: str = "checking…"
    none_listed: str = "none listed; typed model is sent as-is"
    discovery_failed: str = "discovery failed: {error}"
    unavailable: str = "unavailable: {error}"
    start: str = "Start"
    stop: str = "Stop"
    restart: str = "Restart"
    log: str = "Log"
    running: str = "● RUNNING"
    stopped: str = "● STOPPED"
    running_title: str = "running"
    none_running: str = "none"

    def models_found(self, count: int) -> str:
        return f"{count} model{'s' if count != 1 else ''}" if count else self.none_listed


TEXT = WidgetText()


# ── specs ────────────────────────────────────────────────────────────────────
class FieldSpec(BaseModel):
    """One control in a row."""
    kind: Literal["input", "select", "button", "check"]
    id: str
    title: str | None = None            # Border title for inputs and dropdowns.
    text: str = ""                      # Button or checkbox text.
    placeholder: str = ""
    value: str | None = None
    integer: bool = False
    options: list[tuple[str, str]] = Field(default_factory=list)
    allow_blank: bool = True
    classes: str = ""
    variant: Literal["default", "primary", "success", "warning", "error"] = "default"

    def build(self) -> Widget:
        if self.kind == "input":
            widget = Input(value=self.value or "", placeholder=self.placeholder, id=self.id, classes=self.classes,
                           type="integer" if self.integer else "text")
        elif self.kind == "select":
            first = self.options[0][1] if self.options and not self.allow_blank else Select.NULL
            widget = TitledSelect(self.options, value=self.value if self.value is not None else first,
                                  allow_blank=self.allow_blank, prompt=self.placeholder or "select",
                                  id=self.id, classes=self.classes)
        elif self.kind == "button":
            return Button(self.text, id=self.id, classes=self.classes, variant=self.variant)
        else:
            return Checkbox(self.text, value=self.value == "true", id=self.id, classes=self.classes)
        if self.title:
            widget.border_title = self.title
        return widget


class RowSpec(BaseModel):
    """One horizontal row of controls."""
    fields: list[FieldSpec]
    classes: str = "control-row"

    def build(self) -> Horizontal:
        return Horizontal(*(field.build() for field in self.fields), classes=self.classes)


def titled(widget: Widget, title: str) -> Widget:
    widget.border_title = title
    return widget


# ── basic widgets ────────────────────────────────────────────────────────────
class TitledSelect(Select):
    """A dropdown whose border shows what it chooses (Select draws its border on SelectCurrent)."""

    def on_mount(self) -> None:
        if self.border_title:
            self.query_one(SelectCurrent).border_title = self.border_title


class StatusLine(Label):
    """One line of status; longer text is cut with an ellipsis rather than growing the layout."""

    def __init__(self, text: str = "", **kwargs):
        super().__init__(Text(text), **kwargs)  # Literal: process output may contain [brackets].
        self.add_class("status-line")

    def show(self, text: str) -> None:
        self.update(Text(text))


class SelectableItem(ListItem):
    def __init__(self, label: str, value: str, subtitle: str = "", available: bool = True):
        super().__init__()
        self.label, self.value, self.subtitle, self.available = label, value, subtitle, available

    def compose(self) -> ComposeResult:
        status = "✓" if self.available else "✗"
        marker = f"[bold]{status}[/bold]" if self.available else f"[dim]{status}[/dim]"
        text = f"{marker} [bold]{escape(self.label)}[/bold]"
        if self.subtitle:
            text += f"  [dim]{escape(self.subtitle)}[/dim]"
        yield Label(text)


class AgentPicker(TitledSelect):
    """The agent dropdown every tab uses. Choosing one sets the shared selection (STATE.selected_bot)."""

    def __init__(self, id: str, **kwargs):
        super().__init__([], prompt=TEXT.agent, id=id, **kwargs)
        self.border_title = TEXT.agent

    def refresh_agents(self) -> None:
        options = []
        for agent in discover_bots():
            ready = PATHS.bot_system_prompts(agent).exists()
            options.append((agent if ready else f"{agent} {TEXT.no_config}", agent))
        self.set_options(options)
        if STATE.selected_bot in {value for _, value in options}:
            self.value = STATE.selected_bot

    @on(Select.Changed)
    def _remember(self, event: Select.Changed) -> None:
        if isinstance(event.value, str) and event.value != STATE.selected_bot:
            STATE.selected_bot = event.value
            if hasattr(self.app, "update_global_status"):
                self.app.update_global_status()


# ── running agent ────────────────────────────────────────────────────────────
def styled_line(text: str) -> Text:
    rendered = Text.from_ansi(text)
    if "ERROR" in text or "WARNING" in text:
        rendered.stylize("bold")
    elif "INFO" not in text:
        rendered.stylize("dim")
    return rendered


class AgentCard(Vertical):
    """Status, Start/Stop/Restart and output of one launched agent, read from the instance manager."""

    def __init__(self, instance: BotInstance, manager: InstanceManager | None = None):
        super().__init__(id=f"card-{instance.instance_id}", classes="agent-card")
        self.instance, self.manager = instance, manager or MANAGER
        self._unsubscribe = None

    def compose(self) -> ComposeResult:
        i = self.instance.instance_id
        yield Horizontal(
            Label("", id=f"title-{i}", classes="card-title"),
            Label("", id=f"status-{i}", classes="card-status"),
            Button(TEXT.stop, id=f"run-{i}", classes="card-btn card-run"),
            Button(TEXT.restart, id=f"restart-{i}", classes="card-btn card-restart"),
            Button(TEXT.log, id=f"toggle-log-{i}", classes="card-btn card-log-toggle"),
            classes="card-header")
        yield StatusLine(self._last_line(), id=f"ticker-{i}", classes="card-ticker")
        yield RichLog(max_lines=2000, id=f"log-{i}", highlight=True, markup=False, wrap=True, classes="card-log")

    def on_mount(self) -> None:
        log = self.get_log()
        for line in list(self.instance.output):
            log.write(styled_line(line))
        self._unsubscribe = self.manager.subscribe(self._on_manager)
        self._render_state()

    def on_unmount(self) -> None:
        if self._unsubscribe:
            self._unsubscribe()

    def get_log(self) -> RichLog:
        return self.query_one(f"#log-{self.instance.instance_id}", RichLog)

    def _last_line(self) -> str:
        return self.instance.output[-1] if self.instance.output else ""

    def _on_manager(self, event: str, instance: BotInstance, line: str | None) -> None:
        if instance.bot_name != self.instance.bot_name:
            return
        self.instance = instance  # A restart replaces the instance object.
        if event == "log" and line is not None:
            self.get_log().write(styled_line(line))
            self.query_one(f"#ticker-{instance.instance_id}", StatusLine).update(styled_line(line))
        else:
            self._render_state()

    def _render_state(self) -> None:
        inst, i = self.instance, self.instance.instance_id
        roles = [f"{inst.api}/{inst.model}"]
        if inst.dmn_api or inst.dmn_model:
            roles.append("DMN " + "/".join(v for v in (inst.dmn_api, inst.dmn_model) if v))
        if inst.reader_api or inst.reader_model:
            roles.append("Reader " + "/".join(v for v in (inst.reader_api, inst.reader_model) if v))
        self.query_one(f"#title-{i}", Label).update(Text.assemble((inst.bot_name, "bold"), "  ", (" · ".join(roles), "dim")))
        self.query_one(f"#status-{i}", Label).update(Text(TEXT.running, "bold") if inst.running else Text(TEXT.stopped, "dim"))
        self.query_one(f"#run-{i}", Button).label = TEXT.stop if inst.running else TEXT.start

    def toggle_log_visibility(self) -> None:
        self.toggle_class("expanded")

    @on(Button.Pressed, ".card-log-toggle")
    def _toggle(self, event: Button.Pressed) -> None:
        event.stop()
        self.toggle_log_visibility()

    @on(Button.Pressed, ".card-run")
    def _run(self, event: Button.Pressed) -> None:
        event.stop()
        self._lifecycle("stop" if self.instance.running else "start")

    @on(Button.Pressed, ".card-restart")
    def _restart(self, event: Button.Pressed) -> None:
        event.stop()
        if self.instance.external_pid is not None and self.instance.running:
            return  # A process from an earlier session can be stopped here, not restarted.
        self._lifecycle("restart")

    @work(exclusive=True, group="agent-lifecycle")
    async def _lifecycle(self, action: str) -> None:
        name = self.instance.bot_name
        try:
            if action == "stop":
                await self.manager.stop(name)
            else:
                await self.manager.restart(name)  # Runs again with the settings it last ran with.
        except Exception as exc:
            self.manager.log(self.instance, f"ERROR {exc}")


class RunningAgents(Vertical):
    """A column of AgentCards for every launched agent, following the instance manager."""

    def __init__(self, manager: InstanceManager | None = None, **kwargs):
        super().__init__(**kwargs)
        self.add_class("running-agents")
        self.border_title = TEXT.running_title
        self.manager = manager or MANAGER
        self._unsubscribe = None

    def compose(self) -> ComposeResult:
        yield Label(f"[dim]{TEXT.none_running}[/dim]", classes="running-none")

    def on_mount(self) -> None:
        self._unsubscribe = self.manager.subscribe(self._on_manager)
        for instance in self.manager.instances:
            self.call_later(self._add, instance)

    def on_unmount(self) -> None:
        if self._unsubscribe:
            self._unsubscribe()

    def _on_manager(self, event: str, instance: BotInstance, line: str | None) -> None:
        if event == "started":
            self.call_later(self._add, instance)

    async def _add(self, instance: BotInstance) -> None:
        if self.query(f"#card-{instance.instance_id}"):
            return  # One card per agent; it follows restarts itself.
        self.query_one(".running-none", Label).display = False
        await self.mount(AgentCard(instance, self.manager))


# ── model role ───────────────────────────────────────────────────────────────
SAME_AS_CHAT = ""


class RoleSource(BaseModel):
    """What a role card needs from its host; nothing here touches widgets."""
    model_config = ConfigDict(arbitrary_types_allowed=True)
    providers: Callable[[], list[tuple[str, str]]]
    defaults: Callable[[str], tuple[str, str]]                    # provider -> (model, endpoint)
    discover: Callable[[str, str, str], Awaitable[list[str]]]     # provider, endpoint, model
    check: Callable[[str, str, str], Awaitable[dict]]             # provider, model, endpoint
    extra_models: list[tuple[str, str]] = Field(default_factory=list)  # Always offered, e.g. chronpression.
    follows_chat: bool = False                                    # Offers "same as chat".
    on_defaults: Callable[[str], None] | None = None              # Host fills its role-specific fields.


class ModelRoleCard(Vertical):
    """One role's model: provider and model, typed model and endpoint, role rows, Check and status.

    Ids are ``{prefix}-provider``, ``-model-select``, ``-model``, ``-base``, ``-check``, ``-status``.
    """

    class Changed(Message):
        def __init__(self, card: "ModelRoleCard"):
            super().__init__()
            self.card = card

    def __init__(self, role: str, title: str, prefix: str, source: RoleSource,
                 rows: list[RowSpec] | None = None, actions: list[FieldSpec] | None = None, **kwargs):
        super().__init__(id=f"role-{role}", classes="role-card", **kwargs)
        self.role, self.prefix, self.source = role, prefix, source
        self.border_title = title
        self._rows, self._actions = rows or [], actions or []
        self._form_provider: str | None = None
        self._models_source: tuple[str, str] | None = None
        self._generation = 0
        self._timer = None

    def compose(self) -> ComposeResult:
        p = self.prefix
        providers = self._provider_options()
        first = providers[0][1] if providers else SAME_AS_CHAT
        self._form_provider = first  # The initial value is not a user choice.
        yield RowSpec(classes="role-row", fields=[
            FieldSpec(kind="select", id=f"{p}-provider", title=TEXT.provider, options=providers, value=first,
                      allow_blank=False, classes="role-provider"),
            FieldSpec(kind="select", id=f"{p}-model-select", title=TEXT.model, placeholder=TEXT.discovered,
                      classes="role-model-select"),
        ]).build()
        yield RowSpec(classes="role-row", fields=[
            FieldSpec(kind="input", id=f"{p}-model", title=TEXT.model_id, classes="role-model"),
            FieldSpec(kind="input", id=f"{p}-base", title=TEXT.endpoint, placeholder=TEXT.endpoint_default,
                      classes="role-base"),
        ]).build()
        for row in self._rows:
            yield row.model_copy(update={"classes": "role-row"}).build()
        yield RowSpec(classes="role-row role-actions", fields=[
            FieldSpec(kind="button", id=f"{p}-check", text=TEXT.check, classes="role-check"), *self._actions,
        ]).build()
        yield StatusLine(id=f"{p}-status", classes="role-status")

    def _provider_options(self) -> list[tuple[str, str]]:
        options = list(self.source.providers())
        return ([(TEXT.same_as_chat, SAME_AS_CHAT)] + options) if self.source.follows_chat else options

    # values
    @property
    def provider(self) -> str:
        value = self.query_one(f"#{self.prefix}-provider", Select).value
        return value if isinstance(value, str) else SAME_AS_CHAT

    @property
    def model(self) -> str:
        return self.query_one(f"#{self.prefix}-model", Input).value.strip()

    @property
    def endpoint(self) -> str:
        return self.query_one(f"#{self.prefix}-base", Input).value.strip()

    def set_value(self, provider: str | None, model: str | None, endpoint: str | None = None) -> None:
        """Show a saved choice without replacing it by provider defaults."""
        provider = provider or (SAME_AS_CHAT if self.source.follows_chat else self._provider_options()[0][1])
        self._form_provider = provider
        self.query_one(f"#{self.prefix}-provider", Select).value = provider
        if endpoint is None and provider:
            endpoint = self.source.defaults(provider)[1]
        self.query_one(f"#{self.prefix}-model", Input).value = model or ""
        self.query_one(f"#{self.prefix}-base", Input).value = endpoint or ""
        self.schedule_models()

    def status(self, value: str) -> None:
        self.query_one(f"#{self.prefix}-status", StatusLine).show(value)

    def _changed(self) -> None:
        self.post_message(self.Changed(self))

    # discovery
    def schedule_models(self, delay: float = 0, select_first: bool = False) -> None:
        provider, base = self.provider, self.endpoint
        self._models_source = (provider, base)
        self._generation += 1
        generation = self._generation
        if self._timer:
            self._timer.stop()
        choice = self.query_one(f"#{self.prefix}-model-select", Select)
        model = self.model
        if self.source.follows_chat and provider == SAME_AS_CHAT:
            extras = [(TEXT.same_as_chat, SAME_AS_CHAT)] + self.source.extra_models
            choice.set_options(extras)
            choice.value = model if model in {value for _, value in extras} else SAME_AS_CHAT
            self.status(TEXT.follows_chat)
            return
        choice.set_options([])
        if delay:
            self._timer = self.set_timer(delay, lambda: self._load_models(provider, base, model, generation, select_first))
        else:
            self._load_models(provider, base, model, generation, select_first)

    @work(exclusive=True, group="role-models")
    async def _load_models(self, provider, base, model, generation, select_first):
        choice = self.query_one(f"#{self.prefix}-model-select", Select)
        try:
            models = await self.source.discover(provider, base, model)
            if generation != self._generation:
                return  # A newer provider or endpoint was chosen meanwhile.
            choice.set_options(list(self.source.extra_models) + [(value, value) for value in models])
            current = self.model
            if current in models or current in {value for _, value in self.source.extra_models}:
                choice.value = current
            elif models and current == model and (not current or select_first):
                choice.value = models[0]
            self.status(TEXT.models_found(len(models)))
        except Exception as exc:
            if generation == self._generation:
                self.status(TEXT.discovery_failed.format(error=exc))

    async def run_check(self) -> dict | None:
        if self.source.follows_chat and self.provider == SAME_AS_CHAT:
            self.status(TEXT.follows_chat)
            return None
        provider, model, base = self.provider, self.model, self.endpoint
        try:
            self.status(TEXT.checking)
            result = await self.source.check(provider, model, base)
        except Exception as exc:
            self.status(TEXT.unavailable.format(error=exc))
            return None
        if (self.provider, self.model, self.endpoint) != (provider, model, base):
            return None  # The form changed while checking; that result no longer applies.
        if result.get("models"):
            choice = self.query_one(f"#{self.prefix}-model-select", Select)
            choice.set_options(list(self.source.extra_models) + [(value, value) for value in result["models"]])
            if model in result["models"]:
                choice.value = model
        self.status(result.get("message", ""))
        return result

    # events
    @on(Select.Changed, ".role-provider")
    def _on_provider(self, event: Select.Changed) -> None:
        event.stop()
        if event.value != event.select.value or not isinstance(event.value, str) or event.value == self._form_provider:
            return
        if event.value != SAME_AS_CHAT:
            model, endpoint = self.source.defaults(event.value)
            self.query_one(f"#{self.prefix}-model", Input).value = model
            self.query_one(f"#{self.prefix}-base", Input).value = endpoint
            if self.source.on_defaults:
                self.source.on_defaults(event.value)
        else:
            self.query_one(f"#{self.prefix}-model", Input).value = ""
        self._form_provider = event.value
        self.schedule_models(select_first=True)
        self._changed()

    @on(Select.Changed, ".role-model-select")
    def _on_model_choice(self, event: Select.Changed) -> None:
        event.stop()
        if isinstance(event.value, str) and event.value == event.select.value:
            self.query_one(f"#{self.prefix}-model", Input).value = event.value

    @on(Input.Changed, ".role-model")
    def _on_model_typed(self, event: Input.Changed) -> None:
        event.stop()
        self._changed()

    @on(Input.Changed, ".role-base")
    def _on_endpoint(self, event: Input.Changed) -> None:
        event.stop()
        if event.value != event.input.value:
            return
        if (self.provider, event.value.strip()) != self._models_source:
            selected = self.query_one(f"#{self.prefix}-model-select", Select).value
            model = self.query_one(f"#{self.prefix}-model", Input)
            if isinstance(selected, str) and selected and model.value.strip() == selected:
                model.value = ""
            self.schedule_models(delay=0.4)
        self._changed()

    @on(Button.Pressed, ".role-check")
    def _on_check(self, event: Button.Pressed) -> None:
        event.stop()
        self._check_worker()

    @work(exclusive=True, group="role-check")
    async def _check_worker(self) -> None:
        await self.run_check()
