"""One local web application over the existing operator and agent hooks."""
from __future__ import annotations

import asyncio
import json
import secrets
from contextlib import asynccontextmanager
from pathlib import Path
from urllib.parse import urlsplit

from fastapi import FastAPI, HTTPException, Query, Request
from fastapi.encoders import jsonable_encoder
from fastapi.responses import FileResponse, JSONResponse, Response, StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import ValidationError

from bot_config import EmbeddingConfig, config, config_scope
from gui.web_editors import Conflict, public_schema
from gui.web_manager import Manager
from gui.web_models import (ConfigUpdate, ConnectRequest, LaunchRequest, MemoryCommit,
    Membership, MessageRequest, Persona, ProfileCreate, PromptUpdate, RoomCreate)
from gui.web_viz import Visualization
from tui import shared

STATIC = Path(__file__).parent / 'static' / 'app'


def create_app(paths=None):
    @asynccontextmanager
    async def lifespan(app):
        manager = Manager(paths)
        app.state.manager = manager
        app.state.viz = Visualization(manager.editors, manager.settings)
        app.state.token = secrets.token_urlsafe(32)
        await manager.scan_processes()
        async def watch():
            while True:
                await asyncio.sleep(5)
                for agent, process in list(manager.processes.items()):
                    if process['running'] and not process['owned']:
                        process['running'] = await asyncio.to_thread(shared.check_pid_running, process['pid'])
                await manager.scan_processes()
                manager.events.emit('status')
        monitor = asyncio.create_task(watch())
        try:
            yield
        finally:
            monitor.cancel()
            await asyncio.gather(monitor, return_exceptions=True)
            await manager.close()

    app = FastAPI(title='defaultMODE', lifespan=lifespan, docs_url=None, redoc_url=None)

    @app.middleware('http')
    async def local_boundary(request, call_next):
        host = urlsplit(str(request.url)).hostname
        origin = request.headers.get('origin')
        if host not in {'localhost', '127.0.0.1', '::1', 'testserver'}:
            return JSONResponse({'detail': 'Local operator interface only'}, status_code=403)
        if origin and origin.rstrip('/') != str(request.base_url).rstrip('/'):
            return JSONResponse({'detail': 'Same-origin requests required'}, status_code=403)
        if request.method not in {'GET', 'HEAD', 'OPTIONS'}:
            if not secrets.compare_digest(request.headers.get('x-web-token', ''), getattr(app.state, 'token', 'uninitialized')):
                return JSONResponse({'detail': 'Reload the application session'}, status_code=403)
        response = await call_next(request)
        response.headers['X-Content-Type-Options'] = 'nosniff'
        response.headers['Referrer-Policy'] = 'same-origin'
        response.headers['Content-Security-Policy'] = "default-src 'self'; style-src 'self'; script-src 'self'; img-src 'self' blob: data:; connect-src 'self'; frame-ancestors 'none'; base-uri 'self'"
        if request.url.path.startswith('/api/'):
            response.headers['Cache-Control'] = 'no-store'
        return response

    @app.exception_handler(Conflict)
    async def conflict(request, error):
        return JSONResponse({'detail': str(error)}, status_code=409)

    @app.exception_handler(FileNotFoundError)
    async def not_found(request, error):
        return JSONResponse({'detail': str(error)}, status_code=404)

    @app.exception_handler(PermissionError)
    async def forbidden(request, error):
        return JSONResponse({'detail': str(error)}, status_code=403)

    @app.exception_handler(ValueError)
    async def invalid(request, error):
        detail = error.errors(include_input=False, include_context=False) if isinstance(error, ValidationError) else str(error)
        return JSONResponse({'detail': jsonable_encoder(detail)}, status_code=422)

    @app.exception_handler(RuntimeError)
    async def unavailable(request, error):
        return JSONResponse({'detail': str(error)}, status_code=409)

    def manager():
        return app.state.manager

    def page_size(value):
        return min(value or manager().settings.page_size, manager().settings.max_page_size)

    def names():
        paths = manager().paths
        candidates = {p.name for p in paths.prompts_dir.iterdir() if p.is_dir() and not p.name.startswith(('.', '__', 'archive'))} if paths.prompts_dir.exists() else set()
        candidates.update(p.name for p in paths.cache_dir.iterdir() if p.is_dir() and paths.bot_memory(p.name).exists()) if paths.cache_dir.exists() else None
        return sorted(candidates, key=str.casefold)

    @app.get('/')
    async def index():
        return FileResponse(STATIC / 'index.html')

    @app.get('/api/bootstrap')
    async def bootstrap():
        from agent_commands import COMMANDS
        return {'token': app.state.token, 'agents': names(), 'theme': manager().settings.default_theme,
                'page_size': manager().settings.page_size, 'commands': sorted(COMMANDS),
                'attachment_bytes': config.tui.max_attachment_bytes}

    @app.get('/api/agents')
    async def agents():
        return [{'name': name, 'runtime': manager().runtime(name)} for name in names()]

    @app.post('/api/agents', status_code=201)
    async def create_profile(body: ProfileCreate):
        return await asyncio.to_thread(manager().editors.create_profile, body.name)

    @app.get('/api/providers')
    async def providers(agent: str):
        return await asyncio.to_thread(manager().providers, agent)

    @app.get('/api/agents/{agent}/models')
    async def models(agent: str, provider: str):
        return await manager().models(agent, provider)

    @app.get('/api/agents/{agent}/runtime')
    async def runtime(agent: str):
        manager().editors.agent(agent)
        return manager().runtime(agent)

    @app.get('/api/agents/{agent}/process-output')
    async def process_output(agent: str):
        manager().editors.agent(agent)
        return {'lines': list(manager().outputs.get(agent, []))}

    @app.post('/api/agents/{agent}/launch', status_code=202)
    async def launch(agent: str, body: LaunchRequest):
        manager().editors.agent(agent)
        return manager().operation(f'Launch {agent}', lambda: manager().launch(agent, body))

    @app.post('/api/agents/{agent}/stop', status_code=202)
    async def stop(agent: str):
        manager().editors.agent(agent)
        return manager().operation(f'Stop {agent}', lambda: manager().stop_process(agent))

    @app.post('/api/stop-all', status_code=202)
    async def stop_all():
        async def stop():
            return await asyncio.gather(*(manager().stop_process(agent) for agent in list(manager().processes)))
        return manager().operation('Stop all processes', stop)

    @app.post('/api/agents/{agent}/connect', status_code=202)
    async def connect(agent: str, body: ConnectRequest):
        manager().editors.agent(agent)
        return manager().operation(f'Connect {agent}', lambda: manager().connect(agent, body))

    @app.post('/api/agents/{agent}/disconnect', status_code=202)
    async def disconnect(agent: str):
        manager().editors.agent(agent)
        return manager().operation(f'Disconnect {agent}', lambda: manager().disconnect(agent))

    @app.get('/api/config/schema')
    async def schema():
        return public_schema()

    @app.get('/api/agents/{agent}/config')
    async def settings(agent: str):
        return await asyncio.to_thread(manager().editors.config, agent)

    @app.patch('/api/agents/{agent}/config')
    async def update_settings(agent: str, body: ConfigUpdate):
        result = await asyncio.to_thread(manager().editors.update_config, agent, body)
        manager().events.emit('config', agent=agent)
        return result

    @app.get('/api/agents/{agent}/prompts')
    async def prompts(agent: str):
        return await asyncio.to_thread(manager().editors.prompts, agent)

    @app.post('/api/agents/{agent}/prompts/validate')
    async def validate_prompts(agent: str, body: PromptUpdate):
        manager().editors.agent(agent)
        return await asyncio.to_thread(manager().editors.validate_prompts, body.system, body.formats)

    @app.put('/api/agents/{agent}/prompts')
    async def save_prompts(agent: str, body: PromptUpdate):
        return await asyncio.to_thread(manager().editors.save_prompts, agent, body)

    @app.get('/api/agents/{agent}/memories')
    async def memories(agent: str, q: str = '', owner: str | None = None, page: int = Query(1, ge=1), limit: int | None = Query(None, ge=1)):
        return await asyncio.to_thread(manager().editors.memories, agent, q, owner, page, page_size(limit))

    @app.post('/api/agents/{agent}/memories/commit')
    async def memory_commit(agent: str, body: MemoryCommit):
        if manager().runtime(agent)['state'] != 'offline':
            raise Conflict('Disconnect or stop this profile before editing its checkpoint')
        result = await asyncio.to_thread(manager().editors.commit_memory, agent, body)
        manager().events.emit('memory', agent=agent)
        return result

    @app.post('/api/agents/{agent}/memories/preview')
    async def memory_preview(agent: str, body: MemoryCommit):
        return await asyncio.to_thread(manager().editors.preview_memory, agent, body)

    @app.get('/api/agents/{agent}/selves')
    async def selves(agent: str):
        return await asyncio.to_thread(manager().editors.selves, agent)

    @app.get('/api/agents/{agent}/logs')
    async def logs(agent: str, source: str = 'all', search: str = '', before: int | None = None, after: int | None = None,
                   event: int | None = None, limit: int | None = Query(None, ge=1)):
        from logger.log_store import query_records
        manager().editors.agent(agent)
        rows = await asyncio.to_thread(query_records, manager().paths.bot_log(agent), agent,
            source=source, search=search, before_id=before, after_id=after, event_number=event,
            limit=page_size(limit), include_payloads=event is not None)
        return {'records': rows}

    @app.get('/api/agents/{agent}/logs/export')
    async def export_logs(agent: str, source: str = 'all'):
        from logger.log_export import export_sql_logs
        manager().editors.agent(agent)
        export = await asyncio.to_thread(export_sql_logs, manager().paths.bot_log(agent), agent,
            config.tui.max_attachment_bytes, source)
        return Response(export.payload, media_type='application/x-ndjson',
            headers={'Content-Disposition': f'attachment; filename="{agent}_{source}.jsonl"'})

    @app.get('/api/agents/{agent}/embedding')
    async def embedding(agent: str):
        from tui.embedding_service import load_profile
        manager().editors.agent(agent)
        return {'profile': load_profile(manager().paths.cache_dir, agent).model_dump(mode='json'),
                'owned': manager().embedding_owner == agent and manager().embedding.process is not None
                    and manager().embedding.process.returncode is None}

    @app.get('/api/agents/{agent}/embedding/defaults')
    async def embedding_defaults(agent: str, provider: str):
        from tui.embedding_service import provider_profile
        with config_scope(manager().editors.settings(agent)):
            return {'profile': provider_profile(provider).model_dump(mode='json')}

    @app.post('/api/agents/{agent}/embedding/{action}', status_code=202)
    async def embedding_action(agent: str, action: str, body: EmbeddingConfig):
        from tui.embedding_service import check_profile, list_embedding_models
        settings = manager().editors.settings(agent)
        if action not in {'models', 'check', 'start', 'stop'}:
            raise ValueError('Unknown embedding operation')
        async def execute():
            with config_scope(settings):
                if action == 'models':
                    return {'models': await list_embedding_models(body)}
                if action == 'check':
                    return await check_profile(body)
                if action == 'start':
                    await manager().embedding.start(body, manager().paths.cache_dir / agent / 'web_embedding.log')
                    manager().embedding_owner = agent
                    return {'started': True}
                if manager().embedding_owner != agent:
                    raise Conflict('This application does not own a server for this profile')
                await manager().embedding.stop()
                manager().embedding_owner = None
                return {'stopped': True}
        return manager().operation(f'Embedding {action}', execute)

    @app.post('/api/agents/{agent}/viz/build', status_code=202)
    async def build_viz(agent: str, method: str = 'lsa', refresh: bool = False, rebuild: bool = False):
        return manager().operation(f'Project {agent}', lambda: app.state.viz.build(agent, method, refresh, rebuild))

    @app.get('/api/agents/{agent}/viz')
    async def viz(agent: str, method: str = 'lsa', owner: str | None = None, context: bool = False):
        return await asyncio.to_thread(app.state.viz.payload, agent, method, owner, context)

    @app.get('/api/agents/{agent}/viz/search')
    async def search_viz(agent: str, q: str, owner: str | None = None):
        return await asyncio.to_thread(app.state.viz.search, agent, q, owner)

    @app.get('/api/agents/{agent}/viz/nodes/{mid}')
    async def node_viz(agent: str, mid: int, owner: str | None = None, extended: bool = False, method: str = 'lsa'):
        return await asyncio.to_thread(app.state.viz.node, agent, mid, owner, extended, method)

    @app.get('/api/rooms')
    async def rooms():
        repo = manager().ensure_chat().repository
        return {'rooms': repo.rooms(), 'participants': repo.query("SELECT * FROM participants WHERE kind='human' ORDER BY name")}

    @app.post('/api/rooms', status_code=201)
    async def create_room(body: RoomCreate):
        room = manager().ensure_chat().repository.create_room(body.name, body.kind)
        manager().events.emit('chat', kind='membership')
        return room

    @app.post('/api/personas')
    async def persona(body: Persona):
        environment = manager().ensure_chat()
        person = environment.repository.ensure_participant(body.id, body.name)
        for session in environment.sessions.values():
            session.runtime.user_names[body.id] = body.name
        return person

    @app.get('/api/agents/{agent}/personas')
    async def personas(agent: str):
        data, _, _ = await asyncio.to_thread(manager().editors.memory_snapshot, agent)
        names = shared.load_tui_names(agent)
        return [{'id': str(owner), 'name': names.get(str(owner), str(owner))} for owner in data['user_memories']]

    @app.post('/api/agents/{agent}/personas/resolve', status_code=202)
    async def resolve_names(agent: str):
        async def resolve():
            from tui.chat_page import _discord_lookup
            data, _, _ = await asyncio.to_thread(manager().editors.memory_snapshot, agent)
            names = shared.load_tui_names(agent)
            token = os.getenv(f'DISCORD_TOKEN_{agent.upper()}') or os.getenv('DISCORD_TOKEN')
            if not token:
                raise ValueError('No Discord token configured for name resolution')
            for owner in map(str, data['user_memories']):
                if owner.isdigit() and owner not in names:
                    resolved = await asyncio.to_thread(_discord_lookup, owner, token)
                    if resolved:
                        names[owner] = resolved
            shared.save_tui_names(agent, names)
            session = manager().environment.sessions.get(agent.casefold()) if manager().environment else None
            if session:
                session.runtime.user_names.update(names)
            return names
        import os
        return manager().operation('Resolve names', resolve)

    @app.post('/api/rooms/{room_id}/members')
    async def join(room_id: str, body: Membership):
        repo = manager().ensure_chat().repository
        if not repo.participant(body.participant_id):
            raise ValueError('Unknown participant')
        repo.join(room_id, body.participant_id)
        manager().events.emit('chat', room_id=room_id, kind='membership')
        return {'joined': True}

    @app.delete('/api/rooms/{room_id}/members/{participant}')
    async def leave(room_id: str, participant: str):
        manager().ensure_chat().repository.leave(room_id, participant)
        manager().events.emit('chat', room_id=room_id, kind='membership')
        return {'removed': True}

    @app.get('/api/rooms/{room_id}/messages')
    async def messages(room_id: str, actor: str | None = None, before: int | None = None):
        repo = manager().ensure_chat().repository
        repo.room(room_id)
        rows = list(reversed(repo.timeline(room_id, page_size(None), before)))
        for row in rows:
            row['attachments'] = repo.attachments(row['id'])
        commands = repo.query('SELECT * FROM command_results WHERE room_id=? AND actor_id=? ORDER BY created_at DESC LIMIT ?',
            (room_id, actor, page_size(None))) if actor else []
        return {'messages': rows, 'members': repo.members(room_id), 'commands': commands,
                'runtimes': {session.participant['id']: manager().runtime(session.runtime.agent_name)
                    for session in manager().environment.connected_members(room_id)}}

    @app.post('/api/rooms/{room_id}/messages', status_code=202)
    async def send(room_id: str, body: MessageRequest):
        return manager().message(room_id, body)

    @app.post('/api/rooms/{room_id}/stop')
    async def stop_room(room_id: str):
        manager().ensure_chat().stop(room_id)
        return {'stopped': True}

    @app.post('/api/attachments', status_code=201)
    async def upload(request: Request, filename: str):
        data = bytearray()
        async for chunk in request.stream():
            data.extend(chunk)
            if len(data) > config.tui.max_attachment_bytes:
                raise HTTPException(413, 'Attachment exceeds the configured limit')
        identifier = await asyncio.to_thread(manager().ensure_chat().repository.add_attachment_bytes,
            filename.replace('\\', '/').split('/')[-1], bytes(data), config.tui.max_attachment_bytes,
            request.headers.get('content-type', ''))
        return {'id': identifier, 'filename': filename}

    @app.get('/api/attachments/{identifier}')
    async def attachment(identifier: str):
        repo = manager().ensure_chat().repository
        rows = repo.query('SELECT * FROM attachments WHERE id=?', (identifier,))
        if not rows:
            raise FileNotFoundError('Unknown attachment')
        data = await asyncio.to_thread(repo.read_attachment, rows[0])
        # Always download: uploaded HTML/SVG must never execute on this origin.
        return Response(data, media_type='application/octet-stream',
            headers={'Content-Disposition': 'attachment'})

    @app.get('/api/operations/{identifier}')
    async def operation(identifier: str):
        if identifier not in manager().operations:
            raise FileNotFoundError('Operation is no longer in this application session')
        return manager().operations[identifier]

    @app.get('/api/events')
    async def events(request: Request):
        bus = manager().events
        queue = asyncio.Queue(maxsize=manager().settings.event_buffer)
        bus.subscribers.add(queue)
        async def stream():
            try:
                yield 'event: update\ndata: {"topic":"resync"}\n\n'
                while not await request.is_disconnected():
                    try:
                        event = await asyncio.wait_for(queue.get(), manager().settings.event_keepalive_seconds)
                        yield f'id: {event["id"]}\nevent: update\ndata: {json.dumps(jsonable_encoder(event))}\n\n'
                    except asyncio.TimeoutError:
                        yield ': keepalive\n\n'
            finally:
                bus.subscribers.discard(queue)
        return StreamingResponse(stream(), media_type='text/event-stream', headers={'X-Accel-Buffering': 'no'})

    app.mount('/static/app', StaticFiles(directory=STATIC), name='web-static')
    return app


app = create_app()
