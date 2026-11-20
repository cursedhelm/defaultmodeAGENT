"""Terminal interaction layer over the existing local room/runtime hooks."""
from __future__ import annotations

import argparse
import asyncio
from contextlib import asynccontextmanager
from dataclasses import replace
import importlib.util
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import uuid

import yaml

from bot_config import CLIConfig, config_scope
from api_schema import PROVIDERS, SamplingConfig
from runtime_lease import RuntimeLease
from scheduling import scheduler_for
from tui import shared
from tui.chat_repository import ChatRepository, now
from tui.chat_environment import ChatEnvironment, mentioned_participants
from agent_commands import COMMANDS, execute_command
from interactions import CommandRequest, Output, SurfaceRef
from turns import coordinator_for, identity_for

from cli.storage import ConfigEdits, Sessions, public, words
from cli.observations import configure_console_logging, observe_api, ObservedLogger
from cli.users import directory, name_map, resolve
from cli.status import StatusBar, COMMANDS as STATUS_COMMANDS, QUIET_COMMANDS

HOST_HELP = {
    'help': 'Show commands', 'providers': 'List providers and endpoints',
    'provider': '[PROVIDER] · select provider and its default model',
    'models': '[PROVIDER] · discover available models', 'model': '[MODEL_ID] · select model',
    'use': 'PROVIDER MODEL_ID · select both', 'reconnect': 'Reload saved settings and reconnect',
    'settings': 'Show staged defaults and current runtime sampling',
    'set': 'FIELD JSON · stage config; sampling names apply live',
    'config': 'save|reload|diff · persist or discard staged defaults',
    'status': 'Show connection and session', 'queue': 'Show scheduler and delivery queue',
    'stop': 'Cancel foreground replies and queued CLI operations',
    'recall': '[on|off] · display full selected memories',
    'thinking': '[on|off] · display model thinking traces',
    'progress': '[on|off] · show one updating progress line',
    'background': '[on|off] · show a quiet background activity suffix',
    'verbosity': '[WARNING|INFO|DEBUG|ERROR|CRITICAL] · terminal log threshold',
    'tools': 'Show tools bound to the current identity and pending files',
    'attach': 'PATH · attach file to next message', 'attachments': 'List pending files',
    'detach': 'ID|all · remove pending file', 'artifacts': 'List managed session files',
    'save': 'ID PATH [--force] · export original bytes', 'open': 'ID · open a managed file',
    'history': '[COUNT] · show session messages', 'reply': 'MESSAGE_ID|off · reply on next send',
    'sessions': 'List sessions for this agent and identity', 'new': 'Start a new transcript',
    'resume-session': 'ID · resume transcript', 'user': '[ID|@USERNAME [NAME]] · use an existing or new identity',
    'users': 'List existing users, linked platforms and memory counts',
    'pwd': 'Show logical working directory', 'cd': 'PATH · set logical working directory',
    'logs': '[arguments] · shared get_logs command', 'doctor': 'Check local setup',
    'sleep': 'Show sleep-time training status; runs start with dmn AGENT --sleep start once agents stop',
    'exit': 'Close and flush runtime', 'quit': 'Close and flush runtime',
}


class Host:
    def __init__(self, agent, home, invocation, terminal, *, actor=None, name=None):
        self.agent, self.home, self.workspace = agent, Path(home), Path(invocation)
        self.terminal = terminal
        self.edits = ConfigEdits(agent, home)
        self.settings = self.edits.settings
        cli = self.settings.cli
        self.actor = actor or cli.actor_id
        self.name = name or cli.actor_name
        CLIConfig.model_validate({**cli.model_dump(), 'actor_id': self.actor, 'actor_name': self.name})
        self.store = Sessions(shared.PATHS.cache_dir, cli.session_directory)
        self.info = self.environment = self.session = self.host_lease = None
        self.pending = []
        self.reply_id = None
        self.operations = set()
        self.operation_lock = asyncio.Lock()
        self.failed = False
        self.closing = False
        self.activity = StatusBar(self)

    async def users(self):
        def load():
            cached = shared.load_tui_names(self.agent)
            if self.session:
                memory = self.session.memory_index
                lock = getattr(memory, '_mut', None)
                def snapshot():
                    return {'memories': list(getattr(memory, 'memories', ())),
                        'user_memories': {str(uid): list(mids) for uid, mids in memory.user_memories.items()}}
                if lock is not None:
                    with lock:
                        cache = snapshot()
                else:
                    cache = snapshot()
            else:
                cache = shared.load_memory_cache(self.agent)
            return directory(cache, cached)
        return await asyncio.to_thread(load)

    async def resolve_actor(self, value, *, name=None, fallback=None):
        # The default local operator needs no extra read of the entire memory file.
        if value == 'tui:user:local':
            cached = shared.load_tui_names(self.agent)
            self.actor, self.name = value, name or cached.get(value) or fallback or self.settings.cli.actor_name
        else:
            user = resolve(value, await self.users(), name=name, fallback=fallback)
            self.actor, self.name = user.id, user.name
        self.name = self.name.lstrip('@')
        CLIConfig.model_validate({**self.settings.cli.model_dump(), 'actor_id': self.actor, 'actor_name': self.name})

    def recalled(self, memories):
        if self.settings.cli.show_recalled_memories and self.session:
            context = self.session.runtime.turn_metadata
            # Background work can inherit metadata; only an active delivered turn is eligible.
            source = context.get('source_message_id')
            if source and self.repository.query("SELECT 1 FROM deliveries WHERE message_id=? AND recipient_id=? AND status='running'",
                    (source, self.session.participant['id'])):
                self.terminal.recalled(memories, context)

    @property
    def repository(self):
        return self.environment.repository

    def event(self, event):
        if self.environment:
            if event.get('kind') == 'utterance' and event.get('author_id') == self.actor:
                self.activity.message(event)
            elif event.get('kind') == 'membership':
                self.activity.sync_deliveries()
            self.terminal.event(event, self.repository, self.actor)

    def open_session(self, *, identifier=None, new=False):
        info = self.store.select(self.agent, self.actor, self.name, self.workspace, identifier=identifier,
            new=new, resume=self.settings.cli.resume_last)
        root = self.store.path(info.id)
        lease = RuntimeLease(root / 'host.lock')
        try:
            repository = ChatRepository(root / 'chat.sqlite3')
            repository.ensure_participant(self.actor, self.name)
            room = repository.create_room(f'DM {self.agent} · {self.actor}', 'dm')
            repository.join(room['id'], self.actor)
            environment = ChatEnvironment(repository, self.event,
                max_chain_turns=self.settings.tui.max_chain_turns, max_depth=self.settings.tui.max_chain_depth,
                max_pending=self.settings.tui.max_pending_turns, turn_timeout=self.settings.tui.turn_timeout_seconds)
            self.store.save(info)
        except BaseException:
            lease.close()
            raise
        self.info, self.environment, self.host_lease, self.room_id = info, environment, lease, room['id']
        self.pending, self.reply_id = [], None

    async def connect(self, provider, model=None):
        self.settings.providers.for_provider(provider)
        runtime = memory = lease = None
        session = None
        try:
            from adapters.tui_runtime import TUIRuntime
            from dmn.memory import UserMemoryIndex
            lease = RuntimeLease(shared.PATHS.cache_dir / self.agent / 'runtime.lock')
            loading = asyncio.create_task(asyncio.to_thread(TUIRuntime, self.agent, provider, model))
            try:
                runtime = await asyncio.shield(loading)
            except asyncio.CancelledError:
                runtime = await loading
                raise
            runtime.lease = lease
            runtime._log = ObservedLogger(runtime.logger, self.activity)
            # Only handler thresholds are changed, so SQL diagnostics still receive INFO.
            runtime.settings.logging.enable_console = True
            configure_console_logging(self.settings.cli.console_log_level)
            # Only this runtime's preview callback changes; authoritative SQL I/O logging stays on.
            runtime._api._console_preview = lambda *args, **kwargs: None
            observe_api(runtime, self)
            runtime.on_memories_recalled = self.recalled
            runtime.on_progress = self.activity.observe
            runtime.user_names.update(shared.load_tui_names(self.agent))
            runtime.user_names.update({p['id']: p['name'] for p in self.repository.query('SELECT id,name FROM participants')})
            system = yaml.safe_load(shared.PATHS.bot_system_prompts(self.agent).read_text(encoding='utf-8'))
            formats = yaml.safe_load(shared.PATHS.bot_prompt_formats(self.agent).read_text(encoding='utf-8'))
            if not isinstance(system, dict) or not isinstance(formats, dict):
                raise ValueError('Agent prompt files must contain YAML mappings')
            def load_memory():
                with config_scope(runtime.settings):
                    return UserMemoryIndex(f'{self.agent}/memory_index', logger=runtime.logger,
                        max_tokens=runtime.settings.search.max_tokens, context_chunks=runtime.settings.search.context_chunks)
            loading = asyncio.create_task(asyncio.to_thread(load_memory))
            try:
                memory = await asyncio.shield(loading)
            except asyncio.CancelledError:
                memory = await loading
                raise
            session = self.environment.register(runtime, memory, formats, system)
            self.session = session
            runtime.user_names.update(name_map(await self.users()))
            runtime.user_names[self.actor] = self.name
            session.ready.clear()
            session.state = 'initializing'
            self.repository.join(self.room_id, session.participant['id'])
            with config_scope(runtime.settings):
                await runtime.initialize_processors(memory, formats, system)
            configure_console_logging(self.settings.cli.console_log_level)
            shared.STATE.register_live_context(self.agent, memory, runtime=runtime, user_id=self.actor)
            session.state = 'idle'
            session.ready.set()
        except BaseException:
            if session:
                session.ready.set()
                await self.environment.disconnect(self.agent)
                self.session = None
            else:
                if runtime:
                    await runtime.close()
                if memory:
                    await asyncio.to_thread(memory.close)
                if lease:
                    lease.close()
            raise

    @asynccontextmanager
    async def control(self):
        if not self.session:
            raise RuntimeError('Choose /provider PROVIDER or /use PROVIDER MODEL first')
        session = self.session
        identifier = 'cli:' + uuid.uuid4().hex
        metadata = {'platform': 'tui', 'channel_id': self.room_id, 'turn_id': identifier, 'source': 'cli'}
        # Same lock order as ChatEnvironment, including foreground admission.
        metadata['operation_id'] = self.activity.operation_id
        with self.activity.phase('waiting', 'for current reply') as admitted_status:
            async with coordinator_for(session.runtime).turn(identifier, metadata) as admitted, session.lock:
                if not admitted:
                    raise RuntimeError('Runtime is closing')
                await session.ready.wait()
                admitted_status()
                with config_scope(session.runtime.settings):
                    session.runtime.turn_metadata = metadata
                    yield session.runtime

    async def choose(self, provider, model=None):
        self.settings.providers.for_provider(provider)
        if not self.session:
            await self.connect(provider, model)
        else:
            async with self.control() as runtime:
                # Finish active inference before mutating the existing APIState.
                async with scheduler_for(runtime).inference():
                    runtime._api.initialize_api_client(argparse.Namespace(api=provider, model=model, bot_name=self.agent))
        state = self.session.runtime._api.api
        self.edits.set('cli.provider', provider)
        self.edits.set('cli.model', state.model_name)
        self.settings = self.edits.settings
        self.terminal.note(f'{provider} / {state.model_name}; /config save to remember')

    async def disconnect(self):
        if self.environment and self.session:
            runtime = self.session.runtime
            try:
                with config_scope(runtime.settings):
                    await self.environment.disconnect(self.agent)
            finally:
                runtime.lease.close()
                shared.STATE.unregister_live_context(self.agent)
                self.session = None

    async def change_session(self, *, identifier=None, new=False, actor=None, name=None):
        # Reconnect through existing ownership hooks after foreground turns finish.
        await self.environment.wait_idle()
        if self.session:
            state = self.session.runtime._api.api
            provider, model = state.api_type, state.model_name
        else:
            provider = model = None
        if set(self.edits.patch) - {'cli'}:
            raise RuntimeError('Use /config save or /config reload before changing session/identity')
        old_actor, old_name = self.actor, self.name
        next_actor, next_name = actor or self.actor, name or self.name
        CLIConfig.model_validate({**self.settings.cli.model_dump(), 'actor_id': next_actor, 'actor_name': next_name})
        # Validate target before releasing the current session.
        self.store.select(self.agent, next_actor, next_name, self.workspace, identifier=identifier, new=new,
            resume=self.settings.cli.resume_last)
        await self.disconnect()
        await self.environment.close()
        self.host_lease.close()
        self.actor, self.name = next_actor, next_name
        try:
            self.open_session(identifier=identifier, new=new)
        except BaseException:
            self.actor, self.name = old_actor, old_name
            self.open_session(identifier=self.info.id)
            if provider:
                await self.connect(provider, model)
            raise
        if provider:
            await self.connect(provider, model)
        self.terminal.note(f'session {self.info.id} · {self.actor}')

    def path(self, text):
        value = Path(text).expanduser()
        return (self.workspace / value).resolve() if not value.is_absolute() else value.resolve()

    def attachment(self, identifier):
        rows = self.repository.query('SELECT * FROM attachments WHERE id=?', (identifier,))
        if not rows:
            raise ValueError('Unknown file ID; use /artifacts or /attachments')
        return rows[0]

    async def attach(self, path):
        source = self.path(path)
        allowed = self.settings.files
        extensions = (allowed.allowed_extensions | allowed.allowed_document_extensions |
            allowed.allowed_image_extensions | allowed.allowed_audio_extensions | allowed.allowed_video_extensions)
        if source.suffix.lower() not in extensions:
            raise ValueError(f'File extension is not enabled by files config: {source.suffix}')
        identifier = await asyncio.to_thread(self.repository.add_attachment, source, self.settings.tui.max_attachment_bytes)
        self.pending.append(identifier)
        self.terminal.note(f'attached {identifier} · {source.name}')

    def trigger(self, content=''):
        return {'id': 'cli:' + uuid.uuid4().hex, 'author_id': self.actor, 'author_name': self.name,
            'room_id': self.room_id, 'reply_id': self.reply_id, 'root_id': uuid.uuid4().hex,
            'depth': 0, 'seq': 2**63-1, 'content': content}

    async def domain_command(self, name, tail):
        async with self.control() as runtime:
            targets = tuple(runtime.identity_for_participant(pid) for pid in
                mentioned_participants(tail, self.repository.members(self.room_id)))
            request = CommandRequest(name, tail, runtime.identity_for_participant(self.actor), identity_for(runtime),
                SurfaceRef(self.room_id, self.repository.room(self.room_id)['name'], 'tui', True),
                targets, operator=True, source='cli')
            result = await execute_command(runtime, request)
            self.repository.execute('INSERT INTO command_results VALUES(?,?,?,?,?,?,?)',
                (uuid.uuid4().hex, self.room_id, self.actor, runtime.agent_id, name + ' ' + tail, result.text, now()))
            await runtime.surface_gateway.deliver(Output(self.room_id, result.text, kind='command',
                visibility='private', recipient_id=self.actor, artifacts=result.artifacts))
            runtime.logger.log({'event': 'cli_command', 'platform': 'tui', 'channel_id': self.room_id,
                'user_id': self.actor, 'command': name + ' ' + tail, 'response': result.text})

    def status(self):
        state = self.session.runtime._api.api if self.session else None
        return {'agent': self.agent, 'session': self.info.id, 'actor': self.actor, 'name': self.name,
            'workspace': str(self.workspace), 'state': self.session.state if self.session else 'disconnected',
            'provider': state.api_type if state else None, 'model': state.model_name if state else None,
            'pending_files': list(self.pending), 'unsaved_config': bool(self.edits.patch),
            'activity': self.activity.snapshot()}

    def queue(self):
        return {'scheduler': scheduler_for(self.session.runtime).state if self.session else {},
            'deliveries': self.repository.query("SELECT message_id,status,error FROM deliveries WHERE status IN ('queued','running')"),
            'cli_operations': len(self.operations)}

    def stop(self):
        self.activity.request_stop()
        current = asyncio.current_task()
        for task in tuple(self.operations):
            if task is not current:
                task.cancel()
        self.environment.stop(self.room_id)

    def dispatch(self, text):
        async def operation():
            try:
                await self.handle(text)
            except asyncio.CancelledError:
                pass
            except Exception as error:
                self.failed = True
                self.terminal.error(error)
        if len(self.operations) >= self.settings.tui.max_pending_turns:
            raise RuntimeError('CLI operation queue is full')
        task = asyncio.create_task(operation())
        self.operations.add(task)
        task.add_done_callback(self.operations.discard)
        return task

    async def handle(self, text):
        stripped = text.strip()
        if not stripped and not self.pending:
            return
        is_command = stripped.startswith('/') and not stripped.startswith('//')
        command = stripped[1:].split(None, 1)[0].lower() if is_command and stripped[1:].strip() else 'help'
        if is_command and command in QUIET_COMMANDS:
            return await self._handle(text)
        with self.activity.operation('command' if is_command else 'message'):
            return await self._handle(text)

    async def _handle(self, text):
        text = text.strip()
        if text.startswith('/') and not text.startswith('//'):
            parts = text[1:].split(None, 1)
            command = parts[0].casefold() if parts else 'help'
            tail = parts[1] if len(parts) > 1 else ''
            # These controls remain available while another operation awaits a model.
            if command in {'stop', 'status', 'queue', 'help', 'doctor', 'recall', 'thinking', 'progress', 'verbosity', 'background'}:
                await self.command(command, tail)
                return
            async with self.operation_lock:
                phase, subject = STATUS_COMMANDS.get(command, ('updating', ''))
                if command == 'config' and tail.strip() != 'save':
                    phase, subject = 'reading', 'settings'
                with self.activity.phase(phase, subject):
                    await self.command(command, tail)
        elif text or self.pending:
            async with self.operation_lock:
                if not self.session:
                    raise RuntimeError('Choose /provider PROVIDER or /use PROVIDER MODEL first')
                if not self.session.runtime.processing_enabled:
                    raise RuntimeError('Foreground processing is paused; use /resume')
                with self.activity.phase('preparing'):
                    await self.environment.publish(self.room_id, self.actor, text,
                        reply_id=self.reply_id, attachment_ids=tuple(self.pending))
                self.pending, self.reply_id = [], None
                # Queue details remain available through /queue and JSON event IDs.

    async def command(self, command, tail):
        def show(value):
            self.terminal.result(json.dumps(public(value), indent=2, ensure_ascii=False, default=str) if not isinstance(value, str) else value)
        args = words(tail) if command in {'attach', 'cd', 'save', 'open', 'user', 'use', 'detach', 'reply'} else tail.split()
        if command == 'help':
            show('\n'.join('/' + key + ' · ' + value for key, value in HOST_HELP.items()) +
                '\nShared agent commands: ' + ', '.join('/' + key for key in sorted(COMMANDS - {'help'})) +
                '\nEnter sends · Alt+Enter adds a line · // sends a literal slash · Ctrl+C stops replies')
        elif command == 'status':
            show(self.status())
        elif command == 'sleep':
            from cli.sleep import render_status
            from sleeptime.service import SleepService
            service = SleepService(self.home, self.agent)
            # This session holds the agent's lease, so the gate check would only report itself.
            show(render_status(await asyncio.to_thread(service.status, False)))
        elif command == 'queue':
            show(self.queue())
        elif command == 'stop':
            self.stop()
        elif command in {'recall', 'thinking', 'progress', 'background'}:
            field = {'recall': 'show_recalled_memories', 'thinking': 'show_thinking_traces', 'progress': 'show_progress',
                'background': 'show_background_activity'}[command]
            if args:
                if len(args) != 1 or args[0].lower() not in {'on', 'off'}:
                    raise ValueError(f'Use /{command} [on|off]')
                self.settings = self.edits.set('cli.' + field, args[0].lower() == 'on')
                if command == 'progress' and not self.settings.cli.show_progress:
                    self.terminal.progress('')
            show(f"{command}: {'on' if getattr(self.settings.cli, field) else 'off'}")
        elif command == 'verbosity':
            if args:
                if len(args) != 1:
                    raise ValueError('Use /verbosity WARNING|INFO|DEBUG|ERROR|CRITICAL')
                self.settings = self.edits.set('cli.console_log_level', args[0].upper())
                configure_console_logging(self.settings.cli.console_log_level)
            show('verbosity: ' + self.settings.cli.console_log_level)
        elif command == 'providers':
            with config_scope(self.settings):
                show([{'provider': p, 'available': shared.check_api_available(p),
                    'endpoint': self.settings.providers.for_provider(p).api_base} for p in PROVIDERS])
        elif command == 'models':
            provider = tail.strip() or (self.session.runtime._api.api.api_type if self.session else self.settings.cli.provider)
            if not provider:
                raise ValueError('Use /models PROVIDER')
            self.settings.providers.for_provider(provider)
            with config_scope(self.settings):
                models = await asyncio.to_thread(shared.get_models_for_api, provider)
            show(models or 'No models returned; manual model IDs are accepted')
        elif command in {'provider', 'model', 'use'}:
            state = self.session.runtime._api.api if self.session else None
            if not args:
                show(self.status())
            elif command == 'provider' and len(args) == 1:
                await self.choose(args[0])
            elif command == 'model':
                provider = state.api_type if state else self.settings.cli.provider
                if not provider:
                    raise ValueError('Choose /provider first')
                await self.choose(provider, tail.strip().strip('"\''))
            elif command == 'use' and len(args) == 2:
                await self.choose(*args)
            else:
                raise ValueError('Use /provider PROVIDER, /model MODEL_ID or /use PROVIDER MODEL_ID')
        elif command == 'reconnect':
            if self.edits.patch:
                raise RuntimeError('Use /config save or /config reload before reconnecting')
            provider = self.session.runtime._api.api.api_type if self.session else self.settings.cli.provider
            model = self.session.runtime._api.api.model_name if self.session else self.settings.cli.model
            if not provider:
                raise ValueError('Choose /provider first')
            await self.environment.wait_idle()
            await self.disconnect()
            self.edits.reload()
            self.settings = self.edits.settings
            await self.connect(provider, model)
            show(self.status())
        elif command == 'settings':
            show({'staged_defaults': self.settings.model_dump(mode='json'),
                'runtime_sampling': self.session.runtime._api.api.sampling.model_dump() if self.session else None,
                'sampling_policy': 'Framework/DMN can update or derive request values; these are defaults.'})
        elif command == 'set':
            field, separator, raw = tail.partition(' ')
            if not separator:
                raise ValueError('Use /set FIELD JSON (quote strings)')
            value = json.loads(raw)
            sampling = field in SamplingConfig.model_fields
            provider = self.session.runtime._api.api.api_type if self.session else self.settings.cli.provider
            if sampling:
                if not provider:
                    raise ValueError('Choose a provider before setting sampling defaults')
                field = f"providers.{provider.replace('-', '_')}.sampling.{field}"
            self.settings = self.edits.set(field, value)
            if sampling and self.session:
                async with self.control() as runtime:
                    async with scheduler_for(runtime).inference():
                        runtime._api.api.sampling = SamplingConfig.model_validate({**runtime._api.api.sampling.model_dump(), field.rsplit('.', 1)[1]: value})
                show(f'{field} = {value}; applied as runtime default. Framework updates may replace it. /config save to persist.')
            else:
                if field == 'cli.console_log_level':
                    configure_console_logging(self.settings.cli.console_log_level)
                if field == 'cli.show_progress' and not value:
                    self.terminal.progress('')
                show(f'{field} = {value}; staged. /config save, then /reconnect to apply runtime settings.')
        elif command == 'config':
            if tail.strip() == 'save':
                show(f'Saved {self.edits.save()}')
            elif tail.strip() == 'reload':
                self.edits.reload()
                self.settings = self.edits.settings
                configure_console_logging(self.settings.cli.console_log_level)
                if not self.settings.cli.show_progress:
                    self.terminal.progress('')
                show('Reloaded saved defaults. /reconnect applies them to the runtime.')
            elif tail.strip() in {'', 'diff'}:
                show(public(self.edits.patch))
            else:
                raise ValueError('Use /config save|reload|diff')
        elif command == 'attach' and len(args) == 1:
            await self.attach(args[0])
        elif command in {'attachments', 'artifacts'}:
            rows = [self.attachment(i) for i in self.pending] if command == 'attachments' else self.repository.query('SELECT * FROM attachments')
            show([{k: row[k] for k in ('id', 'filename', 'content_type', 'size')} for row in rows])
        elif command == 'detach' and len(args) == 1:
            if args[0] == 'all':
                self.pending.clear()
            else:
                self.pending.remove(args[0])
            show('Detached')
        elif command == 'save' and 2 <= len(args) <= 3:
            if len(args) == 3 and args[2] != '--force':
                raise ValueError('Use /save ID PATH [--force]')
            row, path = self.attachment(args[0]), self.path(args[1])
            data = self.repository.read_attachment(row)
            if len(args) == 3:
                from cli.storage import atomic_write
                atomic_write(path, data)
            else:
                with path.open('xb') as stream:
                    stream.write(data)
            show(f'Saved {path} ({len(data)} bytes)')
        elif command == 'open' and len(args) == 1:
            row = self.attachment(args[0])
            export = self.repository.path.parent / 'exports' / row['id'] / Path(row['filename']).name
            from cli.storage import atomic_write
            atomic_write(export, self.repository.read_attachment(row))
            if os.name == 'nt':
                os.startfile(export)
            else:
                subprocess.Popen(['open' if sys.platform == 'darwin' else 'xdg-open', str(export)])
            show(f'Opened {row["filename"]}')
        elif command == 'tools':
            async with self.control() as runtime:
                # Pending attachments are bound exactly as they will be for the next turn.
                from adapters.base import NormalizedAttachment
                trigger = self.trigger()
                message = self.environment.normalized(trigger, self.session)
                pending = [self.attachment(i) for i in self.pending]
                message = replace(message, attachments=[NormalizedAttachment(a['filename'], a['content_type'], a['size'],
                    lambda row=a: asyncio.to_thread(self.repository.read_attachment, row)) for a in pending])
                bundle = await runtime.build_tools_for_message(message)
                show([spec.model_dump(mode='json') for spec in bundle.specs] if bundle else [])
        elif command == 'history':
            count = int(tail) if tail.strip() else self.settings.cli.history_lines
            if not 1 <= count <= self.settings.cli.history_lines:
                raise ValueError(f'History count must be 1–{self.settings.cli.history_lines}')
            for event in reversed(self.repository.timeline(self.room_id, count)):
                self.terminal.result(event['content'], kind='history', id=event['id'], author=event['author_name'])
        elif command == 'reply' and len(args) == 1:
            event = self.repository.message(args[0]) if args[0] != 'off' else None
            if args[0] != 'off' and (not event or event['room_id'] != self.room_id):
                raise ValueError('Reply ID must belong to the current conversation')
            self.reply_id = event['id'] if event else None
            show(f'Reply: {self.reply_id or "off"}')
        elif command == 'sessions':
            show([info.model_dump() for info in self.store.list(self.agent, self.actor)])
        elif command == 'new' and not args:
            await self.change_session(new=True)
        elif command == 'resume-session' and len(args) == 1:
            await self.change_session(identifier=args[0])
        elif command == 'users':
            users = await self.users()
            if self.terminal.json_output:
                show([user.model_dump() for user in users])
            else:
                show('\n'.join(f'{user.label} · {user.id} · {user.platform} · {user.memories} memories' for user in users)
                    or 'No existing users found. /user ID NAME creates a local identity.')
        elif command == 'user' and not args:
            show({'id': self.actor, 'username': '@' + self.name.lstrip('@')})
        elif command == 'user' and 1 <= len(args) <= 2:
            user = resolve(args[0], await self.users(), name=args[1] if len(args) == 2 else None)
            await self.change_session(actor=user.id, name=user.name)
            self.settings = self.edits.set('cli.actor_id', self.actor)
            self.settings = self.edits.set('cli.actor_name', self.name)
            show(f'Using @{self.name.lstrip("@")} ({self.actor}); /config save to remember')
        elif command == 'pwd':
            show(str(self.workspace))
        elif command == 'cd' and len(args) == 1:
            path = self.path(args[0])
            if not path.is_dir():
                raise ValueError('Working directory does not exist')
            self.workspace = path
            show(str(path))
        elif command == 'doctor':
            show(self.doctor())
        elif command in COMMANDS or command == 'logs':
            await self.domain_command('get_logs' if command == 'logs' else command, tail)
        elif command in {'exit', 'quit'}:
            self.closing = True
        else:
            raise ValueError(f'Unknown command or arguments: /{command}; /help lists usage')

    def doctor(self):
        return {'python': sys.executable, 'home': str(self.home), 'working_directory': str(self.workspace),
            'prompts': {str(path): path.is_file() for path in (shared.PATHS.bot_system_prompts(self.agent), shared.PATHS.bot_prompt_formats(self.agent))},
            'ffmpeg': shutil.which('ffmpeg'), 'ffprobe': shutil.which('ffprobe'),
            'dependencies': {name: importlib.util.find_spec(name) is not None for name in
                ('prompt_toolkit', 'rich', 'pydantic', 'textual', 'fitz', 'docling')},
            'cli': self.settings.cli.model_dump(), 'connection': self.status() if self.info else None}

    async def close(self):
        self.closing = True
        for task in tuple(self.operations):
            task.cancel()
        await asyncio.gather(*tuple(self.operations), return_exceptions=True)
        try:
            if self.environment:
                with config_scope(self.session.runtime.settings if self.session else self.settings):
                    await self.environment.close()
        finally:
            if self.session:
                self.session.runtime.lease.close()
            shared.STATE.unregister_live_context(self.agent)
            if self.host_lease:
                self.host_lease.close()
            self.session = None
