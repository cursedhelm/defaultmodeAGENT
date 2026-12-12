"""Application lifetime and orchestration using existing local-host hooks."""
from __future__ import annotations

import asyncio
import hashlib
import time
import uuid
from collections import OrderedDict, defaultdict

from bot_config import config, config_scope
from runtime_lease import RuntimeLease
from scheduling import scheduler_for
from tui import shared
from tui.instances import InstanceManager
from tui.embedding_service import EmbeddingServer
from gui.web_editors import Conflict, Editors


class Events:
    def __init__(self, settings):
        self.settings = settings
        self.sequence = 0
        self.epoch = uuid.uuid4().hex
        self.subscribers = set()

    def emit(self, topic, **payload):
        self.sequence += 1
        event = {'id': f'{self.epoch}:{self.sequence}', 'topic': topic, **payload}
        for queue in tuple(self.subscribers):
            if queue.full():
                while not queue.empty():
                    queue.get_nowait()
                queue.put_nowait({'id': event['id'], 'topic': 'resync'})
            else:
                queue.put_nowait(event)


class Manager:
    def __init__(self, paths=None):
        self.editors = Editors(paths)
        self.paths = self.editors.paths
        self.settings = config.web
        self.events = Events(self.settings)
        self.operations = OrderedDict()
        self.tasks = set()
        # The same process owner as the TUI; this app's events follow it.
        self.instances = InstanceManager(state=shared.STATE, paths=self.paths)
        self.instances.subscribe(self._process_event)
        self.embedding = EmbeddingServer()
        self.embedding_owner = None
        self.environment = None
        self.environment_lease = None
        self.connecting = set()
        self.lifecycle_locks = defaultdict(asyncio.Lock)
        self.closing = False
        self._room_commands = {}

    def track(self, coroutine):
        task = asyncio.create_task(coroutine)
        self.tasks.add(task)
        task.add_done_callback(self.tasks.discard)
        return task

    def operation(self, label, work, *, key=None):
        if self.closing:
            raise Conflict('Application is shutting down')
        if sum(op['status'] in {'queued', 'running'} for op in self.operations.values()) >= self.settings.operation_history:
            raise Conflict('Operation queue is full')
        identifier = key or uuid.uuid4().hex
        if identifier in self.operations:
            return self.operations[identifier]
        record = {'id': identifier, 'label': label, 'status': 'queued', 'started': None, 'elapsed': 0}
        self.operations[identifier] = record
        async def run():
            record.update(status='running', started=time.time())
            self.events.emit('operation', operation=dict(record))
            try:
                record['result'] = await work()
                record['status'] = 'succeeded'
            except asyncio.CancelledError:
                record['status'] = 'cancelled'
                raise
            except Exception as error:
                record.update(status='failed', error=str(error))
            finally:
                record['elapsed'] = round(time.time() - record['started'], 3)
                # Results can contain full graphs or logs: emit a receipt, fetch data separately.
                self.events.emit('operation', operation={k: v for k, v in record.items() if k != 'result'})
                while len(self.operations) > self.settings.operation_history:
                    completed = next((k for k, op in self.operations.items() if op['status'] not in {'queued', 'running'}), None)
                    if completed is None:
                        break
                    del self.operations[completed]
        self.track(run())
        return dict(record)

    def ensure_chat(self):
        if self.environment is None:
            from tui.chat_environment import ChatEnvironment
            from tui.chat_repository import ChatRepository
            root = self.paths.cache_dir / 'tui_environment'
            self.environment_lease = RuntimeLease(root / 'host.lock')
            try:
                repository = ChatRepository(root / 'chat.sqlite3')
                self.environment = ChatEnvironment(repository, self._room_event,
                    max_chain_turns=config.tui.max_chain_turns, max_depth=config.tui.max_chain_depth,
                    max_pending=config.tui.max_pending_turns, turn_timeout=config.tui.turn_timeout_seconds)
                repository.execute('''CREATE TABLE IF NOT EXISTS web_requests (
                    id TEXT PRIMARY KEY, fingerprint TEXT NOT NULL, status TEXT NOT NULL,
                    operation_id TEXT NOT NULL, message_id TEXT)''')
                repository.execute("UPDATE web_requests SET status='interrupted' WHERE status='accepted'")
                if not repository.rooms():
                    repository.create_room('general')
            except BaseException:
                self.environment = None
                self.environment_lease.close()
                self.environment_lease = None
                raise
        return self.environment

    def _room_event(self, event):
        # Private command bodies stay in actor-scoped queries, never room broadcasts.
        self.events.emit('chat', room_id=event.get('room_id'), kind=event.get('kind'))

    def providers(self, agent):
        settings = self.editors.settings(agent)
        with config_scope(settings):
            return [{'id': api, 'available': shared.check_api_available(api),
                     'default_model': shared.get_default_model(api),
                     'endpoint': settings.providers.for_provider(api).api_base}
                    for api in shared.SUPPORTED_APIS]

    async def models(self, agent, provider):
        settings = self.editors.settings(agent)
        models = await shared.models_for(settings, provider)
        return {'models': models, 'provider': provider,
                'endpoint': settings.providers.for_provider(provider).api_base}

    async def scan_processes(self):
        await self.instances.scan_existing()

    def _process_event(self, event, instance, line):
        self.events.emit('process' if event == 'log' else 'runtime', agent=instance.bot_name)

    def process_record(self, agent):
        instance = self.instances.get(agent)
        if instance is None:
            return None
        return {'agent': agent, 'pid': instance.pid, 'provider': instance.api, 'model': instance.model,
                'owned': instance.external_pid is None, 'running': instance.running}

    def runtime(self, agent):
        session = self.environment.sessions.get(agent.casefold()) if self.environment else None
        process = self.process_record(agent)
        if session:
            runtime = session.runtime
            return {'state': session.state, 'host': 'local', 'connected': True,
                    'provider': runtime._api.api.api_type, 'model': runtime._api.api.model_name,
                    'queue': scheduler_for(runtime).state,
                    'dmn': bool(runtime.dmn_processor and runtime.dmn_processor.enabled),
                    'reader': bool(runtime.reading_processor and runtime.reading_processor.enabled),
                    'processing': runtime.processing_enabled}
        if agent.casefold() in self.connecting:
            return {'state': 'initializing', 'host': 'local', 'connected': False}
        if process and process['running']:
            return process | {'state': 'running', 'host': 'discord'}
        return {'state': 'offline', 'host': None, 'connected': False}

    async def launch(self, agent, request):
        async with self.lifecycle_locks[agent.casefold()]:
            return await self._launch(agent, request)

    async def _launch(self, agent, request):
        self.editors.agent(agent)
        if self.runtime(agent)['state'] != 'offline':
            raise Conflict('Stop or disconnect this profile before launching')
        settings = self.editors.settings(agent)
        for provider in (request.provider, request.dmn_provider, request.reader_provider):
            if provider:
                settings.providers.for_provider(provider)
        # Check ownership without retaining the lease needed by the child process.
        with_lease = RuntimeLease(self.paths.cache_dir / agent / 'runtime.lock')
        with_lease.close()
        instance = shared.BotInstance(agent, request.provider, request.model or settings.providers.for_provider(request.provider).model_name,
            dmn_api=request.dmn_provider, dmn_model='chronpression' if request.chronpression else request.dmn_model,
            reader_api=request.reader_provider, reader_model=request.reader_model)
        await self.instances.start(instance, settings=settings)
        self.events.emit('runtime', agent=agent)
        return self.runtime(agent)

    async def stop_process(self, agent):
        await self.instances.stop(agent)
        self.events.emit('runtime', agent=agent)
        return self.runtime(agent)

    def process_output(self, agent):
        instance = self.instances.get(agent)
        return list(instance.output) if instance else []

    async def connect(self, agent, request):
        async with self.lifecycle_locks[agent.casefold()]:
            return await self._connect(agent, request)

    async def _connect(self, agent, request):
        environment = self.ensure_chat()
        session = environment.sessions.get(agent.casefold())
        if session:
            environment.repository.join(request.room_id, session.participant['id'])
            self._room_event({'kind': 'membership'})
            return self.runtime(agent)
        if self.runtime(agent)['state'] != 'offline':
            raise Conflict('This profile is already hosted or connecting')
        self.editors.agent(agent)
        self.connecting.add(agent.casefold())
        runtime = memory = lease = None
        try:
            from adapters.tui_runtime import TUIRuntime
            from dmn.memory import UserMemoryIndex
            lease = RuntimeLease(self.paths.cache_dir / agent / 'runtime.lock')
            loading_runtime = asyncio.create_task(asyncio.to_thread(TUIRuntime, agent, request.provider, request.model or None))
            try:
                runtime = await asyncio.shield(loading_runtime)
            except asyncio.CancelledError:
                runtime = await loading_runtime
                raise
            runtime.lease = lease
            runtime.user_names.update(shared.load_tui_names(agent))
            runtime.user_names.update({person['id']: person['name'] for person in environment.repository.query('SELECT id,name FROM participants')})
            prompts = self.editors.prompts(agent)
            def load_memory():
                with config_scope(runtime.settings):
                    return UserMemoryIndex(f'{agent}/memory_index', logger=runtime.logger,
                        max_tokens=runtime.settings.search.max_tokens, context_chunks=runtime.settings.search.context_chunks)
            loading_memory = asyncio.create_task(asyncio.to_thread(load_memory))
            try:
                memory = await asyncio.shield(loading_memory)
            except asyncio.CancelledError:
                memory = await loading_memory
                raise
            import yaml
            formats, system = yaml.safe_load(prompts['formats']), yaml.safe_load(prompts['system'])
            session = environment.register(runtime, memory, formats, system)
            session.ready.clear()
            session.state = 'initializing'
            environment.repository.join(request.room_id, session.participant['id'])
            from dmn.attention import snapshot_theme_cache
            shared.STATE.register_live_context(agent, memory, runtime=runtime,
                theme_provider=lambda: snapshot_theme_cache(memory))
            with config_scope(runtime.settings):
                await runtime.initialize_processors(memory, formats, system)
            session.state = 'idle'
            session.ready.set()
            self._room_event({'kind': 'membership'})
            return self.runtime(agent)
        except BaseException:
            if session:
                session.ready.set()
                await environment.disconnect(agent)
                shared.STATE.unregister_live_context(agent)
            else:
                if runtime:
                    await runtime.close()
                if memory:
                    await asyncio.to_thread(memory.close)
                if lease:
                    lease.close()
            raise
        finally:
            self.connecting.discard(agent.casefold())

    async def disconnect(self, agent):
        if agent.casefold() in self.connecting:
            raise Conflict('Initialization is still running')
        if self.environment:
            await self.environment.disconnect(agent)
            shared.STATE.unregister_live_context(agent)
        return self.runtime(agent)

    def message(self, room_id, request):
        environment = self.ensure_chat()
        repo = environment.repository
        actor = repo.participant(request.actor_id)
        if not actor or actor['kind'] != 'human' or actor['id'] not in {p['id'] for p in repo.members(room_id)}:
            raise PermissionError('Select a human room member')
        if not request.text.strip() and not request.attachments:
            raise ValueError('Enter a message or attach a file')
        for attachment in request.attachments:
            if not repo.query('SELECT id FROM attachments WHERE id=?', (attachment,)):
                raise ValueError('Unknown attachment')
        fingerprint = hashlib.sha256((room_id + request.model_dump_json()).encode()).hexdigest()
        inserted = repo.execute('INSERT OR IGNORE INTO web_requests VALUES(?,?,?, ?,NULL)',
            (request.request_id, fingerprint, 'accepted', request.request_id))
        existing = repo.query('SELECT * FROM web_requests WHERE id=?', (request.request_id,))[0]
        if existing['fingerprint'] != fingerprint:
            raise Conflict('Request ID already used with different content')
        if not inserted:
            if request.request_id in self.operations:
                return self.operations[request.request_id]
            if existing['status'] == 'completed':
                return {'id': request.request_id, 'label': 'Send message', 'status': 'succeeded',
                        'result': repo.message(existing['message_id']) if existing['message_id'] else None}
            return existing
        async def publish():
            try:
                event = await environment.publish(room_id, actor['id'], request.text,
                    reply_id=request.reply_id, attachment_ids=request.attachments)
                repo.execute("UPDATE web_requests SET status='completed',message_id=? WHERE id=?",
                    (event['id'] if event else None, request.request_id))
                return event
            except BaseException:
                repo.execute("UPDATE web_requests SET status='failed' WHERE id=?", (request.request_id,))
                raise
        return self.operation('Send message', publish, key=request.request_id)

    async def close(self):
        self.closing = True
        pending = tuple(self.tasks)
        for task in pending:
            # Stream readers are drained after the owned processes stop below.
            if task.get_coro().__name__ != 'observe':
                task.cancel()
        await asyncio.gather(*(task for task in pending if task.get_coro().__name__ != 'observe'), return_exceptions=True)
        if self.environment:
            for session in self.environment.sessions.values():
                shared.STATE.unregister_live_context(session.runtime.agent_name)
            await self.environment.close()
        await self.instances.stop_all(owned_only=True)  # Never stop a bot this app did not start.
        await self.embedding.stop()
        if pending:
            await asyncio.gather(*pending, return_exceptions=True)
        if self.environment_lease:
            self.environment_lease.close()
