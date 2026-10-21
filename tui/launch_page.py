"""Launch page for the Agent Manager TUI."""

import io, json, os, sys, asyncio, subprocess, contextlib
from typing import Optional, Any
from rich.text import Text

from textual import on, work
from textual.app import ComposeResult
from textual.containers import Horizontal, Vertical, VerticalScroll, ScrollableContainer
from textual.widgets import Label, ListView, Input, Button, RichLog, Select, Collapsible

from tui.shared import (
    SCRIPT_DIR, STATE, PATHS, SUPPORTED_APIS, BotInstance,
    discover_bots, check_api_available, get_default_model,
    get_api_env_key, get_models_for_api, SelectableItem,
    check_pid_running,
)
from tui.embedding_service import (
    preferred_profile, provider_profile, load_profile, save_profile,
    list_embedding_models, check_profile, EmbeddingServer,
)

LOG_READ_BYTES = 4096
def _write_process_log(log: RichLog, text: str) -> None:
    text = text.rstrip("\r")
    s = "bold" if "ERROR" in text else "bold" if "WARNING" in text else "" if "INFO" in text else "dim"
    rendered = Text.from_ansi(text)
    if s:
        rendered.stylize(s)
    log.write(rendered)


async def _stream_process_log(stream, log, keep_running=lambda: True):
    """Preserve complete lines and split UTF-8 characters through process EOF."""
    import codecs
    decoder = codecs.getincrementaldecoder("utf-8")(errors="replace")
    pending = []
    while keep_running():
        try:
            chunk = await asyncio.wait_for(stream.read(LOG_READ_BYTES), timeout=0.1)
        except asyncio.TimeoutError:
            continue
        if not chunk:
            pending.append(decoder.decode(b"", final=True))
            break
        lines = decoder.decode(chunk).split("\n")
        pending.append(lines[0])
        if len(lines) > 1:
            _write_process_log(log, "".join(pending))
            for line in lines[1:-1]:
                _write_process_log(log, line)
            pending = [lines[-1]]
    remainder = "".join(pending)
    if remainder:
        _write_process_log(log, remainder)


class BotInstanceCard(Vertical):
    """Widget representing a running bot instance with controls and log output."""

    def __init__(self, instance: BotInstance):
        super().__init__(id=f"card-{instance.instance_id}")
        self.instance = instance

    def compose(self) -> ComposeResult:
        inst = self.instance
        yield Horizontal(
            Label(f"[bold]{inst.bot_name}[/bold] [dim]{inst.api}/{inst.model}[/dim]", classes="card-title"),
            Label("[bold]● RUNNING[/bold]", id=f"status-{inst.instance_id}", classes="card-status"),
            Button("Stop", variant="error", id=f"stop-{inst.instance_id}", classes="card-btn"),
            Button("Log", id=f"toggle-log-{inst.instance_id}", classes="card-btn"),
            classes="card-header",
        )
        yield RichLog(max_lines=None, id=f"log-{inst.instance_id}", highlight=True, markup=True, wrap=True, classes="card-log")

    def get_log(self) -> RichLog:
        return self.query_one(f"#log-{self.instance.instance_id}", RichLog)

    def update_status(self, running: bool):
        status = self.query_one(f"#status-{self.instance.instance_id}", Label)
        status.update("[bold]● RUNNING[/bold]" if running else "[dim]● STOPPED[/dim]")

    def toggle_log_visibility(self):
        self.toggle_class("expanded")


class LaunchPage(Vertical):
    def compose(self) -> ComposeResult:
        yield Horizontal(
            VerticalScroll(
                Horizontal(
                    Vertical(
                        Label("[bold]Bot[/bold]"),
                        ListView(id="bot-list"),
                        classes="launch-col",
                    ),
                    Vertical(
                        Label("[bold]API[/bold]"),
                        ListView(id="api-list"),
                        #Label("[bold]Model[/bold]", classes="section-label"),
                        ListView(id="model-list"),
                        Input(placeholder="or type model", id="model-input"),
                        classes="launch-col",
                    ),
                    Vertical(
                        Label("[bold]DMN[/bold] [dim](optional)[/dim]"),
                        ListView(id="dmn-api-list"),
                        ListView(id="dmn-model-list"),
                        Input(placeholder="or type dmn model", id="dmn-model-input"),
                        classes="launch-col",
                    ),
                    Vertical(
                        Label("[bold]READER[/bold] [dim](optional)[/dim]"),
                        ListView(id="reader-api-list"),
                        ListView(id="reader-model-list"),
                        Input(placeholder="or type reader model", id="reader-model-input"),
                        classes="launch-col",
                    ),
                    id="launch-selectors",
                ),
                Label("", id="config-summary"),
                Horizontal(
                    Button("Launch Bot", variant="success", id="launch-btn"),
                    Button("Stop All", variant="error", id="stop-all-btn"),
                    id="launch-buttons",
                ),
                Collapsible(
                    Horizontal(
                        Vertical(Label('Provider'),
                            Select([('llama.cpp', 'llama-server'), ('Ollama', 'ollama'), ('OpenAI', 'openai'),
                            ('OpenRouter', 'openrouter'), ('vLLM', 'vllm'), ('Unsloth', 'unsloth')],
                            value='llama-server', allow_blank=False, id='embed-provider'), classes='embedding-provider'),
                        Vertical(Label('Model'),
                            Select([], prompt='embedding model', id='embed-model-select'), classes='embedding-model'),
                        classes='embedding-field-row'),
                    Input(value=preferred_profile().model, placeholder='or type embedding model', id='embed-model'),
                    Label('Endpoint'),
                    Input(value=preferred_profile().api_base, placeholder='Embedding endpoint (separate from chat)', id='embed-base'),
                    Horizontal(Button('Check', id='embed-check'), Button('Save', id='embed-save'), id='embed-buttons', classes='embedding-buttons'),
                    Horizontal(Button('Start server', id='embed-start'), Button('Stop server', id='embed-stop'), id='embed-server-buttons', classes='embedding-buttons'),
                    Label('Choose a bot; saved profiles apply to new Chat and Discord connections.', id='embed-status'),
                    Collapsible(
                        Label('Hugging Face repository:quantization'),
                        Input(value=preferred_profile().hf_repo, placeholder='Model to download', id='embed-hf'),
                        Label('Launcher executable'),
                        Input(value='llama', placeholder='llama executable or full path', id='embed-executable'),
                        Label('Maximum embedding input tokens'),
                        Input(value=str(preferred_profile().max_embed_tokens), type='integer', id='embed-tokens'),
                        Label('Embedding passage tokens (reading chunks stay larger)'),
                        Input(value=str(preferred_profile().passage_tokens), type='integer', id='embed-passages'),
                        title='Server settings', collapsed=True, id='embed-advanced', classes='embedding-collapse'),
                    title='Embedding model', collapsed=True, id='embed-panel', classes='embedding-collapse'),
                id="config-panel",
            ),
            Vertical(
                Label("[bold]Running Instances[/bold]"),
                Label("[dim]No bots running[/dim]", id="no-instances-label"),
                ScrollableContainer(id="instances-container"),
                id="instances-panel",
            ),
            id="launch-root",
        )

    def on_mount(self):
        self._embedding_profile = preferred_profile()
        self._embedding_form_provider = self._embedding_profile.provider
        self._embedding_server = EmbeddingServer()
        self._populate_bots()
        self._populate_apis()
        self._populate_dmn_apis()
        self._populate_reader_apis()
        self.query_one("#dmn-model-list", ListView).append(
            SelectableItem("chronpression", "chronpression", "no LLM required", True)
        )
        self._scan_existing_pids()
        self._schedule_embedding_models()

    def _populate_bots(self):
        lv = self.query_one("#bot-list", ListView)
        lv.clear()
        for bot in discover_bots():
            has_cfg = PATHS.bot_system_prompts(bot).exists()
            lv.append(SelectableItem(bot, bot, "ready" if has_cfg else "no config", has_cfg))

    def _populate_apis(self):
        lv = self.query_one("#api-list", ListView)
        lv.clear()
        for api in SUPPORTED_APIS:
            avail = check_api_available(api)
            lv.append(SelectableItem(api.upper(), api, get_default_model(api), avail))

    def _populate_dmn_apis(self):
        lv = self.query_one("#dmn-api-list", ListView)
        lv.clear()
        lv.append(SelectableItem("(same)", "", "use main api", True))
        for api in SUPPORTED_APIS:
            avail = check_api_available(api)
            lv.append(SelectableItem(api.upper(), api, "", avail))

    def _populate_reader_apis(self):
        lv = self.query_one("#reader-api-list", ListView)
        lv.clear()
        lv.append(SelectableItem("(same)", "", "use main api", True))
        for api in SUPPORTED_APIS:
            lv.append(SelectableItem(api.upper(), api, "", check_api_available(api)))

    @work(thread=True)
    def _fetch_models(self, api: str) -> list[str]:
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

    async def _populate_models(self, api: str, target: str = "#model-list"):
        lv = self.query_one(target, ListView)
        lv.clear()
        lv.loading = True
        models = await self._fetch_models(api).wait()
        lv.loading = False
        if api in {'llama-server', 'unsloth'} and not models:
            self.app.notify(f'Could not discover {api} models. Check providers.{api.replace("-", "_")}.api_base and model_list_timeout_seconds in bot_config.py, then reselect the API to retry. Showing the configured default.', severity='warning', timeout=10)
        d = get_default_model(api)
        if target in {"#dmn-model-list", "#reader-model-list"}:
            lv.append(SelectableItem("(same)", "", "use main model", True))
        if target == "#dmn-model-list":
            lv.append(SelectableItem("chronpression", "chronpression", "no LLM required", True))
        for m in models or ([d] if d else []):
            subtitle = '(configured default; discovery unavailable)' if api in {'llama-server', 'unsloth'} and not models else '(default)' if m == d else ''
            lv.append(SelectableItem(m, m, subtitle, True))
        if target == "#model-list":
            self.query_one("#model-input", Input).value = d or ""

    @on(ListView.Selected, "#bot-list")
    async def on_bot_selected(self, event: ListView.Selected):
        if isinstance(event.item, SelectableItem):
            STATE.selected_bot = event.item.value
            try:
                self._set_embedding_profile(load_profile(PATHS.cache_dir, STATE.selected_bot))
            except Exception as exc:
                self._embedding_status(f'Cannot load embedding profile: {exc}')
            self._update_summary()
            self.app.update_global_status()

    def _embedding_status(self, value):
        self.query_one('#embed-status', Label).update(Text(value))

    def _set_embedding_profile(self, profile):
        self._embedding_profile = profile
        self._embedding_form_provider = profile.provider
        self.query_one('#embed-provider', Select).value = profile.provider
        for key, value in (('model', profile.model), ('base', profile.api_base),
                           ('hf', profile.hf_repo), ('executable', profile.executable),
                           ('tokens', str(profile.max_embed_tokens)), ('passages', str(profile.passage_tokens))):
            self.query_one('#embed-' + key, Input).value = value
        self._embedding_status('Profile loaded. Check verifies actual batch embeddings. Save or Launch Bot applies it.')
        self._schedule_embedding_models()

    def _read_embedding_profile(self):
        from bot_config import EmbeddingConfig
        values = self._embedding_profile.model_dump()
        values.update(enabled=True, provider=self.query_one('#embed-provider', Select).value,
                      model=self.query_one('#embed-model', Input).value.strip(),
                      api_base=self.query_one('#embed-base', Input).value.strip(),
                      hf_repo=self.query_one('#embed-hf', Input).value.strip(),
                      max_embed_tokens=int(self.query_one('#embed-tokens', Input).value),
                      passage_tokens=int(self.query_one('#embed-passages', Input).value),
                      executable=self.query_one('#embed-executable', Input).value.strip())
        if not values['model']:
            raise ValueError('Enter an embedding model')
        if any(values[key] != getattr(self._embedding_profile, key) for key in ('model', 'provider', 'api_base', 'hf_repo')):
            values['dimensions'] = None
        return EmbeddingConfig.model_validate(values)

    @on(Select.Changed, '#embed-model-select')
    def on_embedding_model(self, event):
        if isinstance(event.value, str) and event.value == event.select.value:
            self.query_one('#embed-model', Input).value = str(event.value)

    def _schedule_embedding_models(self, delay=0, select_first=False):
        provider = self.query_one('#embed-provider', Select).value
        base = self.query_one('#embed-base', Input).value.strip()
        self._embedding_models_source = (provider, base)
        self._embedding_models_generation = getattr(self, '_embedding_models_generation', 0) + 1
        generation = self._embedding_models_generation
        timer = getattr(self, '_embedding_models_timer', None)
        if timer:
            timer.stop()
        choice = self.query_one('#embed-model-select', Select)
        choice.set_options([])
        choice.disabled = True
        model = self.query_one('#embed-model', Input).value.strip()
        if delay:
            self._embedding_models_timer = self.set_timer(delay,
                lambda: self._load_embedding_models(provider, base, model, generation, select_first))
        else:
            self._load_embedding_models(provider, base, model, generation, select_first)

    @work(exclusive=True, group='embedding-models')
    async def _load_embedding_models(self, provider, base, model, generation, select_first):
        choice = self.query_one('#embed-model-select', Select)
        try:
            profile = self._embedding_profile.model_copy(update={'provider': provider, 'api_base': base, 'model': model})
            models = await list_embedding_models(profile)
            if generation != self._embedding_models_generation:
                return
            choice.set_options([(value, value) for value in models])
            current = self.query_one('#embed-model', Input).value.strip()
            if current in models:
                choice.value = current
            elif models and current == model and (not current or select_first):
                choice.value = models[0]
            self._embedding_status(f'{len(models)} embedding models found. Check verifies batch embeddings.'
                if models else 'No embedding models identified here. Enter a model alias and use Check to verify it.')
        except Exception as exc:
            if generation == self._embedding_models_generation:
                self._embedding_status(f'Embedding model discovery unavailable: {exc}')
        finally:
            if generation == self._embedding_models_generation:
                choice.disabled = False

    @on(Input.Changed, '#embed-base')
    def on_embedding_endpoint(self, event):
        if not hasattr(self, '_embedding_profile') or event.value != event.input.value:
            return
        source = (self.query_one('#embed-provider', Select).value, event.value.strip())
        if source != getattr(self, '_embedding_models_source', None):
            selected = self.query_one('#embed-model-select', Select).value
            model = self.query_one('#embed-model', Input)
            if isinstance(selected, str) and model.value.strip() == selected:
                model.value = ''
            self._schedule_embedding_models(delay=0.4)

    @on(Select.Changed, '#embed-provider')
    def on_embedding_provider(self, event):
        if not hasattr(self, '_embedding_profile') or event.value != event.select.value:
            return
        self.query_one('#embed-start', Button).disabled = event.value != 'llama-server'
        if event.value != getattr(self, '_embedding_form_provider', self._embedding_profile.provider):
            profile = provider_profile(event.value)
            self.query_one('#embed-model', Input).value = profile.model
            self.query_one('#embed-base', Input).value = profile.api_base
            self.query_one('#embed-tokens', Input).value = str(profile.max_embed_tokens)
            self._schedule_embedding_models(select_first=True)
        self._embedding_form_provider = event.value

    def _save_embedding(self):
        if not STATE.selected_bot:
            raise ValueError('Select a bot first')
        profile = self._read_embedding_profile()
        save_profile(PATHS.cache_dir, STATE.selected_bot, profile)
        self._embedding_profile = profile
        self._embedding_status('Saved for new connections. Restart existing bots to apply; shared todos use the selected embedding profile.')

    @on(Button.Pressed, '#embed-save')
    def on_embedding_save(self):
        try:
            self._save_embedding()
        except Exception as exc:
            self._embedding_status(str(exc))

    @on(Button.Pressed, '#embed-check')
    @work()
    async def on_embedding_check(self):
        button = self.query_one('#embed-check', Button)
        button.disabled = True
        try:
            profile = self._read_embedding_profile()
            self._embedding_status('Checking embedding endpoint...')
            result = await check_profile(profile)
            if self._read_embedding_profile() != profile:
                return
            choice = self.query_one('#embed-model-select', Select)
            choice.set_options([(model, model) for model in result['models']])
            if profile.model in result['models']:
                choice.value = profile.model
            if result['available']:
                profile.dimensions = result['dimensions']
                self._embedding_profile = profile
            self._embedding_status(result['message'])
        except Exception as exc:
            self._embedding_status(f'Unavailable: {exc}')
        finally:
            button.disabled = False

    @on(Button.Pressed, '#embed-start')
    @work()
    async def on_embedding_start(self):
        button = self.query_one('#embed-start', Button)
        button.disabled = True
        try:
            profile = self._read_embedding_profile()
            path = PATHS.cache_dir / 'tui_environment' / 'embedding_server.log'
            await self._embedding_server.start(profile, path)
            self._embedding_status(f'Server starting; first use can download model weights. Output: {path}')
            for _ in range(60):
                if self._embedding_server.process.returncode is not None:
                    raise RuntimeError(f'Server exited; inspect {path}')
                try:
                    result = await check_profile(profile)
                    if result['available']:
                        if self._read_embedding_profile() == profile:
                            profile.dimensions = result['dimensions']
                            self._embedding_profile = profile
                        self._embedding_status(result['message'])
                        return
                except (OSError, asyncio.TimeoutError, RuntimeError):
                    pass
                await asyncio.sleep(1)
            self._embedding_status(f'Server still starting. Use Check when ready; output: {path}')
        except Exception as exc:
            self._embedding_status(str(exc))
        finally:
            button.disabled = False

    @on(Button.Pressed, '#embed-stop')
    async def on_embedding_stop(self):
        await self._embedding_server.stop()
        self._embedding_status('Stopped the server started by this TUI. External servers are managed separately.')

    async def shutdown_embedding(self):
        if hasattr(self, '_embedding_server'):
            await self._embedding_server.stop()

    @on(ListView.Selected, "#api-list")
    async def on_api_selected(self, event: ListView.Selected):
        if isinstance(event.item, SelectableItem):
            STATE.selected_api = event.item.value
            STATE.selected_model = get_default_model(STATE.selected_api)
            await self._populate_models(STATE.selected_api)
            self._update_summary()
            self.app.update_global_status()

    @on(ListView.Selected, "#model-list")
    def on_model_selected(self, event: ListView.Selected):
        if isinstance(event.item, SelectableItem):
            STATE.selected_model = event.item.value
            self.query_one("#model-input", Input).value = event.item.value
            self._update_summary()
            self.app.update_global_status()

    @on(Input.Changed, "#model-input")
    def on_model_input(self, event: Input.Changed):
        v = event.value.strip()
        if v:
            STATE.selected_model = v
            self._update_summary()
            self.app.update_global_status()

    @on(ListView.Selected, "#dmn-api-list")
    async def on_dmn_api_selected(self, event: ListView.Selected):
        if isinstance(event.item, SelectableItem):
            val = event.item.value
            if val:
                STATE.dmn_api = val
                await self._populate_models(val, "#dmn-model-list")
            else:
                STATE.dmn_api = None
                self.query_one("#dmn-model-list", ListView).clear()
            self._update_summary()

    @on(ListView.Selected, "#dmn-model-list")
    def on_dmn_model_selected(self, event: ListView.Selected):
        if isinstance(event.item, SelectableItem):
            val = event.item.value
            STATE.dmn_model = val if val else None
            if val:
                self.query_one("#dmn-model-input", Input).value = val
            self._update_summary()

    @on(Input.Changed, "#dmn-model-input")
    def on_dmn_model_input(self, event: Input.Changed):
        v = event.value.strip()
        STATE.dmn_model = v if v else None
        self._update_summary()

    @on(ListView.Selected, "#reader-api-list")
    async def on_reader_api_selected(self, event: ListView.Selected):
        if isinstance(event.item, SelectableItem):
            value = event.item.value
            STATE.reader_api = value or None
            if value:
                await self._populate_models(value, "#reader-model-list")
            else:
                STATE.reader_model = None
                self.query_one("#reader-model-list", ListView).clear()
            self._update_summary()

    @on(ListView.Selected, "#reader-model-list")
    def on_reader_model_selected(self, event: ListView.Selected):
        if isinstance(event.item, SelectableItem):
            STATE.reader_model = event.item.value or None
            if event.item.value:
                self.query_one("#reader-model-input", Input).value = event.item.value
            self._update_summary()

    @on(Input.Changed, "#reader-model-input")
    def on_reader_model_input(self, event: Input.Changed):
        STATE.reader_model = event.value.strip() or None
        self._update_summary()

    def _update_summary(self):
        parts = []
        if STATE.selected_bot:
            parts.append(STATE.selected_bot)
        if STATE.selected_api:
            parts.append(STATE.selected_api)
        if STATE.selected_model:
            parts.append(STATE.selected_model)
        if STATE.dmn_api or STATE.dmn_model:
            dmn_parts = []
            if STATE.dmn_api:
                dmn_parts.append(STATE.dmn_api)
            if STATE.dmn_model:
                dmn_parts.append(STATE.dmn_model)
            parts.append(f"DMN:{'/'.join(dmn_parts)}")
        if STATE.reader_api or STATE.reader_model:
            reader_parts = [value for value in (STATE.reader_api, STATE.reader_model) if value]
            parts.append(f"READER:{'/'.join(reader_parts)}")
        self.query_one("#config-summary", Label).update(" / ".join(parts))

    @on(Button.Pressed, "#launch-btn")
    async def on_launch(self):
        if not STATE.selected_bot or not STATE.selected_api:
            return
        if STATE.is_bot_running(STATE.selected_bot):
            return
        if STATE.is_chat_hosted(STATE.selected_bot):
            self.app.notify("This profile is connected in Chat. Close its local runtime before launching Discord.", severity="warning")
            return
        try:
            self._save_embedding()
        except Exception as exc:
            self._embedding_status(str(exc))
            return
        instance = BotInstance(
            bot_name=STATE.selected_bot,
            api=STATE.selected_api,
            model=STATE.selected_model or get_default_model(STATE.selected_api),
            dmn_api=STATE.dmn_api,
            dmn_model=STATE.dmn_model,
            reader_api=STATE.reader_api,
            reader_model=STATE.reader_model,
        )
        STATE.instances[instance.bot_name] = instance
        await self._add_instance_card(instance)
        self.app.update_global_status()
        self._run_bot(instance)

    @work()
    async def _run_bot(self, instance: BotInstance):
        try:
            card = self.query_one(f"#card-{instance.instance_id}", BotInstanceCard)
            log = card.get_log()
        except Exception:
            return

        cmd = [sys.executable, str(PATHS.discord_bot), "--api", instance.api, "--bot-name", instance.bot_name]
        if instance.model and instance.model != get_default_model(instance.api):
            cmd.extend(["--model", instance.model])
        if instance.dmn_model == "chronpression":
            cmd.append("--use-chronpression")
        else:
            if instance.dmn_api:
                cmd.extend(["--dmn-api", instance.dmn_api])
            if instance.dmn_model:
                cmd.extend(["--dmn-model", instance.dmn_model])
        if instance.reader_api:
            cmd.extend(["--reader-api", instance.reader_api])
        if instance.reader_model:
            cmd.extend(["--reader-model", instance.reader_model])

        log.write(f"[bold]$ {' '.join(cmd)}[/bold]\n")

        env = os.environ.copy()
        env["PYTHONIOENCODING"] = "utf-8"

        kwargs = {
            "stdout": asyncio.subprocess.PIPE,
            "stderr": asyncio.subprocess.STDOUT,
            "cwd": str(SCRIPT_DIR),
            "env": env,
        }
        if sys.platform == "win32":
            kwargs["creationflags"] = subprocess.CREATE_NEW_PROCESS_GROUP

        instance.process = await asyncio.create_subprocess_exec(*cmd, **kwargs)
        instance.running = True
        log.write(f"[dim]pid={instance.process.pid}[/dim]\n")

        # Write PID file so a future TUI session can reattach to this process
        try:
            pid_file = PATHS.bot_pid(instance.bot_name)
            pid_file.parent.mkdir(parents=True, exist_ok=True)
            pid_file.write_text(json.dumps({
                "pid": instance.process.pid,
                "bot_name": instance.bot_name,
                "api": instance.api,
                "model": instance.model,
                "reader_api": instance.reader_api,
                "reader_model": instance.reader_model,
            }), encoding="utf-8")
        except Exception:
            pass

        # Drain stdout through EOF even if the process has already exited.
        await _stream_process_log(instance.process.stdout, log, lambda: instance.running)
        if instance.running:
            await instance.process.wait()

        if instance.process.returncode is None:
            await self._kill_instance(instance, log)

        instance.running = False
        PATHS.bot_pid(instance.bot_name).unlink(missing_ok=True)
        log.write(f"\n[bold]exited code={instance.process.returncode}[/bold]")
        card.update_status(False)
        self.app.update_global_status()

    async def _kill_instance(self, instance: BotInstance, log: RichLog = None):
        """Gracefully terminate a bot instance via CTRL+C / SIGINT."""
        # Determine active PID — launched instances use process.pid, detected
        # instances use external_pid (process is None in that case).
        if instance.process is not None and instance.process.returncode is not None:
            return  # subprocess already finished
        pid = instance.pid
        if pid is None:
            return

        if log:
            log.write(f"[bold]sending interrupt to pid={pid}...[/bold]\n")

        import signal
        try:
            if sys.platform == "win32":
                os.kill(pid, signal.CTRL_BREAK_EVENT)
            else:
                os.killpg(os.getpgid(pid), signal.SIGINT)
        except Exception as e:
            if log:
                log.write(f"[bold]signal error: {e}[/bold]\n")

        if instance.process is not None:
            # Launched this session — we have an asyncio subprocess to wait on
            try:
                await asyncio.wait_for(instance.process.wait(), timeout=10)
                if log:
                    log.write("graceful shutdown complete\n")
                PATHS.bot_pid(instance.bot_name).unlink(missing_ok=True)
                return
            except asyncio.TimeoutError:
                if log:
                    log.write("[bold]graceful shutdown timeout, forcing...[/bold]\n")
            try:
                if sys.platform == "win32":
                    subprocess.run(["taskkill", "/F", "/T", "/PID", str(pid)], capture_output=True, timeout=5)
                else:
                    instance.process.kill()
                await asyncio.wait_for(instance.process.wait(), timeout=3)
            except Exception:
                pass
        else:
            # Detected pre-existing process — poll until it dies
            for _ in range(10):
                await asyncio.sleep(1)
                alive = await asyncio.to_thread(check_pid_running, pid)
                if not alive:
                    if log:
                        log.write("graceful shutdown complete\n")
                    PATHS.bot_pid(instance.bot_name).unlink(missing_ok=True)
                    return
            if log:
                log.write("[bold]graceful shutdown timeout, forcing...[/bold]\n")
            try:
                if sys.platform == "win32":
                    subprocess.run(["taskkill", "/F", "/T", "/PID", str(pid)], capture_output=True, timeout=5)
                else:
                    os.kill(pid, signal.SIGKILL)
            except Exception:
                pass

        PATHS.bot_pid(instance.bot_name).unlink(missing_ok=True)
        if log:
            log.write("process terminated\n")

    @work()
    async def _scan_existing_pids(self):
        """Detect bot.pid files left by processes that outlived a previous TUI session."""
        if not PATHS.cache_dir.exists():
            return
        for pid_file in PATHS.cache_dir.glob("*/bot.pid"):
            try:
                data = json.loads(pid_file.read_text(encoding="utf-8"))
                pid = int(data["pid"])
                bot_name = data.get("bot_name", pid_file.parent.name)
                api = data.get("api", "?")
                model = data.get("model", "?")
                reader_api = data.get("reader_api")
                reader_model = data.get("reader_model")
            except Exception:
                continue

            if STATE.is_bot_running(bot_name):
                continue  # already tracked this session

            alive = await asyncio.to_thread(check_pid_running, pid)
            if not alive:
                pid_file.unlink(missing_ok=True)
                continue

            instance = BotInstance(
                bot_name=bot_name, api=api, model=model,
                reader_api=reader_api, reader_model=reader_model,
                running=True, external_pid=pid,
            )
            STATE.instances[bot_name] = instance
            await self._add_instance_card(instance)

            try:
                card = self.query_one(f"#card-{instance.instance_id}", BotInstanceCard)
                log = card.get_log()
                log.write(f"[dim]detected existing process pid={pid}[/dim]\n")
                log.write(f"[dim]log streaming unavailable for pre-existing processes[/dim]\n")
            except Exception:
                pass

            self._watch_external_pid(instance)
            self.app.update_global_status()

    @work()
    async def _watch_external_pid(self, instance: BotInstance):
        """Poll a detected-but-not-launched process until it exits."""
        pid = instance.external_pid
        while instance.running:
            await asyncio.sleep(3)
            alive = await asyncio.to_thread(check_pid_running, pid)
            if not alive:
                instance.running = False
                PATHS.bot_pid(instance.bot_name).unlink(missing_ok=True)
                try:
                    card = self.query_one(f"#card-{instance.instance_id}", BotInstanceCard)
                    card.get_log().write(f"\n[bold]process pid={pid} exited[/bold]")
                    card.update_status(False)
                except Exception:
                    pass
                self.app.update_global_status()
                break

    async def _add_instance_card(self, instance: BotInstance):
        """Add a new instance card to the instances panel."""
        container = self.query_one("#instances-container", ScrollableContainer)
        # Evict any stale card from a previous run of the same bot
        try:
            await self.query_one(f"#card-{instance.instance_id}", BotInstanceCard).remove()
        except Exception:
            pass
        self.query_one("#no-instances-label", Label).display = False
        await container.mount(BotInstanceCard(instance))

    def _remove_instance_card(self, bot_name: str):
        """Remove an instance card from the instances panel."""
        instance = STATE.instances.get(bot_name)
        if not instance:
            return
        inst_id = instance.instance_id
        try:
            card = self.query_one(f"#card-{inst_id}", BotInstanceCard)
            card.remove()
        except Exception:
            pass
        del STATE.instances[bot_name]
        if not STATE.instances:
            self.query_one("#no-instances-label", Label).display = True

    @on(Button.Pressed, "#stop-all-btn")
    async def on_stop_all(self):
        """Stop all running bot instances."""
        for bot_name, instance in list(STATE.instances.items()):
            if instance.running:
                instance.running = False
                try:
                    card = self.query_one(f"#card-{instance.instance_id}", BotInstanceCard)
                    log = card.get_log()
                    await self._kill_instance(instance, log)
                    card.update_status(False)
                except Exception:
                    pass
        self.app.update_global_status()

    @on(Button.Pressed)
    async def on_button_pressed(self, event: Button.Pressed):
        """Handle button presses for instance cards."""
        bid = event.button.id or ""

        if bid.startswith("stop-"):
            inst_id = bid[5:]
            for bot_name, instance in STATE.instances.items():
                if instance.instance_id == inst_id and instance.running:
                    instance.running = False
                    try:
                        card = self.query_one(f"#card-{inst_id}", BotInstanceCard)
                        log = card.get_log()
                        await self._kill_instance(instance, log)
                        card.update_status(False)
                    except Exception:
                        pass
                    self.app.update_global_status()
                    break

        elif bid.startswith("toggle-log-"):
            inst_id = bid[11:]
            try:
                card = self.query_one(f"#card-{inst_id}", BotInstanceCard)
                card.toggle_log_visibility()
            except Exception:
                pass
