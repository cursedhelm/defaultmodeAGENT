"""Shared command catalog, authority and domain execution for every host."""
from __future__ import annotations
import asyncio
import json
import shlex

from interactions import Artifact, CommandRequest, CommandResult
from tools.factory import todo_context


COMMANDS = frozenset({
    'help', 'persona', 'think', 'attention', 'mentions', 'reranking', 'spike', 'kill', 'resume',
    'dmn', 'reader', 'add_memory', 'clear_memories', 'search_memories', 'summarize',
    'get_logs', 'todo', 'goal', 'todont', 'clear_todos', 'index_repo', 'ask_repo', 'repo_file_chat',
})


def command_allowed(request: CommandRequest, policy) -> bool:
    if request.name not in COMMANDS:
        return False
    if request.self_action or request.actor.is_bot:
        return request.name in policy.bot_action_commands
    if request.operator:
        return True
    permissions = request.actor.permissions
    if request.name == 'ask_repo':
        return request.surface.is_dm or bool({'admin', 'manage_messages'} & permissions)
    if request.name in {'help', 'todo', 'goal', 'todont', 'clear_todos'}:
        return True  # TODO ownership/grants are checked by its domain service.
    if request.name in policy.general_commands:
        return True
    if request.name in policy.system_commands:
        return 'admin' in permissions
    if request.name in policy.management_commands:
        return bool({'admin', 'manager'} & permissions)
    return False


async def execute_command(runtime, request: CommandRequest) -> CommandResult:
    """No chat/UI access: adapters render the returned value and artifacts."""
    if not command_allowed(request, runtime.settings.commands):
        raise PermissionError(f'Command is unavailable or unauthorized: {request.name}')
    name, tail = request.name, request.arguments
    args = shlex.split(tail)
    index = runtime.memory_index
    owner = request.agent.id if request.self_action else request.actor.id
    text = ''
    if name == 'help':
        text = ', '.join(sorted(COMMANDS))
    elif name == 'persona':
        if args:
            value = int(args[0])
            if len(args) != 1 or not 0 <= value <= 100:
                raise ValueError('persona intensity must be 0–100')
            runtime.amygdala_response = value
            runtime.update_api_temperature(value / 100)
            dmn = getattr(runtime, 'dmn_processor', None)
            if dmn:
                dmn.set_amygdala_response(value)
        text = f'Amygdala arousal: {runtime.amygdala_response}%'
    elif name == 'think':
        from api_schema import THINKING_USAGE, describe_thinking
        if len(args) > 1:
            raise ValueError('use ' + THINKING_USAGE)
        if args:
            reasoning = runtime.update_api_thinking(args[0])
        else:
            state = getattr(runtime, 'api', None) or getattr(getattr(runtime, '_api', None), 'api', None)
            reasoning = state.reasoning
        text = f'Thinking: {describe_thinking(reasoning)}  ({THINKING_USAGE})'
    elif name in {'attention', 'mentions', 'reranking', 'spike'}:
        state = args[0].casefold() if args else 'status'
        if state not in {'status', 'on', 'off'} or len(args) > 1:
            raise ValueError(f'use {name} [status|on|off]')
        obj, attr = (runtime.settings.persona, 'use_hippocampus_reranking') if name == 'reranking' else (runtime, name + '_enabled')
        if name == 'spike':
            obj, attr = runtime.spike_processor, 'enabled'
            if obj is None:
                raise RuntimeError('SPIKE is disabled in this agent configuration')
        if state != 'status':
            setattr(obj, attr, state == 'on')
        text = f"{name}: {'on' if getattr(obj, attr) else 'off'}"
    elif name in {'kill', 'resume'}:
        runtime.set_processing_enabled(name == 'resume')
        text = f"Foreground processing {'enabled' if name == 'resume' else 'paused'}"
    elif name in {'dmn', 'reader'}:
        action = args[0].casefold() if args else 'status'
        if action not in {'status', 'start', 'stop'} or len(args) > 1:
            raise ValueError(f'use {name} [status|start|stop]')
        if action != 'status':
            await runtime.set_background(name, action == 'start')
        processor = getattr(runtime, 'dmn_processor' if name == 'dmn' else 'reading_processor', None)
        text = f"{name}: {'running' if processor and processor.enabled else 'stopped'}"
        bookshelf = getattr(runtime, 'bookshelf_service', None)
        if name == 'reader' and bookshelf:
            text += '\n' + json.dumps((await bookshelf.status(runtime.reader_id)).model_dump(mode='json'), ensure_ascii=False, indent=2)
    elif name == 'add_memory':
        if not tail.strip():
            raise ValueError('provide memory text')
        await index.add_memory_async(owner, tail)
        text = 'Memory added.'
    elif name == 'clear_memories':
        if tail.strip() != 'confirm':
            return CommandResult("Use clear_memories confirm to clear the selected author's memories.")
        await asyncio.to_thread(index.clear_user_memories, owner)
        text = "Selected author's memories cleared."
    elif name == 'search_memories':
        if not tail.strip():
            raise ValueError('provide a search query')
        hits = await index.search_async(tail, k=runtime.settings.persona.memory_capacity,
            user_id=owner if request.surface.is_dm else None)
        text = '\n\n'.join(f'[{score:.3f}] {value}' for value, score in hits) or 'No matching memories.'
    elif name == 'get_logs':
        from logger.log_export import export_sql_logs
        source = args[0] if args else 'all'
        if source not in {'all', 'bot', 'api'} or len(args) > 1:
            raise ValueError('use get_logs [all|bot|api]')
        await asyncio.to_thread(runtime.logger.flush)
        artifacts = []
        for label in (('bot', 'api') if source == 'all' else (source,)):
            export = await asyncio.to_thread(export_sql_logs, runtime.logger.db_path, runtime.logger.bot_id, 1024*1024, label)
            artifacts.append(Artifact(f'{runtime.agent_name}_{label}.jsonl', export.payload, 'application/x-ndjson'))
        return CommandResult('Committed log exports.', tuple(artifacts), visibility='private')
    elif name in {'todo', 'goal', 'todont', 'clear_todos'}:
        text = await _todo(runtime, request, args)
    elif name == 'summarize':
        surface_id, count = request.surface.id, 50
        if args and args[-1].isdigit():
            count = max(1, min(150, int(args.pop())))
        if args:
            surface_id = ' '.join(args).strip('<#>')
        surface = runtime.surface_gateway.surface(surface_id)
        if surface is None:
            raise PermissionError('agent cannot read this surface')
        history, _ = await runtime.surface_gateway.normalized_history(surface, count)
        # User authorization to read another surface is host-provided, independent
        # of whether the agent itself has access.
        if surface.id != request.surface.id and not runtime.can_read_surface(request.actor, surface):
            raise PermissionError('requester cannot read this surface')
        full = '\n'.join(f'@{row.author_name}: {row.content}' for row in reversed(history))
        prompt = runtime.prompt_formats['summarize_channel'].format(assembled_context=surface.location,
            content=full, channel_name=surface.name, channel_history=full)
        text = await runtime.call_api(user_content=prompt,
            system_prompt=runtime.system_prompts['channel_summarization'].replace('{amygdala_response}',str(runtime.amygdala_response)))
        await index.add_memory_async(owner, f'Summarized {len(history)} messages from #{surface.name}. Summary: {text}')
        return CommandResult(text, visibility='private')
    elif name in {'index_repo', 'ask_repo', 'repo_file_chat'}:
        text = await _repository(runtime, owner, name, tail)
    return CommandResult(str(text))


async def _todo(runtime, request, args):
    service = getattr(runtime, 'todo_service', None)
    if service is None:
        raise RuntimeError('todo service is disabled')
    context = todo_context(request.agent, request.agent if request.self_action else request.actor,
        request.targets, surface=request.surface, source='tui' if request.source == 'tui' else 'discord_command',
        manager=not (request.self_action or request.actor.is_bot) and
            (request.operator or 'manager' in request.actor.permissions or 'admin' in request.actor.permissions))
    name = request.name
    sub = args.pop(0) if name == 'todo' and args and args[0] in {'list','add','remove','goal','clear','share'} else None
    target = None
    if '--user' in args:
        pos = args.index('--user')
        if pos + 1 >= len(args):
            raise ValueError('--user requires a mentioned handle')
        target = args[pos+1].lstrip('@')
        del args[pos:pos+2]
    owner = context.target(target, default='requester')
    text = ' '.join(args)
    if name == 'goal' or sub == 'goal':
        operation = service.set_goal(context, owner, text) if text else service.list_todos(context, owner)
    elif name == 'todont' or sub == 'remove':
        operation = service.remove(context, owner, text)
    elif name == 'clear_todos' or sub == 'clear':
        operation = service.clear(context, owner, confirm=text.casefold() == 'confirm')
    elif sub == 'share':
        if len(args) != 2:
            raise ValueError('use todo share @HANDLE view|edit|revoke')
        operation = service.share(context, owner, context.target(args[0].lstrip('@')), args[1])
    elif sub == 'list' or not text:
        operation = service.list_todos(context, owner)
    else:
        operation = service.add(context, owner, text)
    from tools.todos.formatting import format_result
    return format_result(await operation)


async def _repository(runtime, owner, name, tail):
    import os
    from tools.discordGITHUB import GitHubRepo, RepoIndex, process_repo_contents
    repo = getattr(runtime, 'github_repo', None)
    if repo is None:
        token = os.getenv(f'GITHUB_TOKEN_{runtime.agent_name.upper()}') or os.getenv('GITHUB_TOKEN')
        if not token or not runtime.settings.api.github_repo:
            raise RuntimeError('GitHub capability is not configured for this agent')
        runtime.github_repo = repo = await asyncio.to_thread(GitHubRepo, token, runtime.settings.api.github_repo)
    index = getattr(runtime, 'repo_index', None)
    if index is None:
        runtime.repo_index = index = await asyncio.to_thread(RepoIndex, runtime.agent_name)
    if name == 'index_repo':
        args = shlex.split(tail)
        if args and args[0] == 'list':
            return '\n'.join(sorted({p for paths in index.repo_index.values() for p in paths})) or 'No indexed files.'
        if args and args[0] == 'status':
            return f'Indexed terms: {len(index.repo_index)}'
        branch = args[-1] if args else 'main'
        await asyncio.to_thread(lambda: asyncio.run(process_repo_contents(repo.repo, '', index, branch=branch)))
        index.save_cache()
        return f'Repository indexing complete: {branch}'
    if not index.repo_index:
        raise RuntimeError('run index_repo first')
    if not tail.strip():
        raise ValueError('provide a question or file and task')
    if name == 'repo_file_chat':
        parts = tail.split(None,1)
        if len(parts) != 2:
            raise ValueError('use repo_file_chat FILE TASK')
        file_path, task = parts
        if file_path not in {p for paths in index.repo_index.values() for p in paths}:
            raise ValueError('file is not in the agent repository index')
        code = await asyncio.to_thread(repo.get_file_content,file_path)
        prompt = runtime.prompt_formats[name].format(file_path=file_path,code_type=os.path.splitext(file_path)[1],
            repo_code=code,user_task_description=task,assembled_context='Repository discussion')
    else:
        hits = await index.search_repo_async(tail,k=5)
        contents = await asyncio.gather(*(asyncio.to_thread(repo.get_file_content,path) for path,_ in hits))
        context = '\n\n'.join(f'{path}\n{text}' for (path,_),text in zip(hits,contents))
        prompt = runtime.prompt_formats[name].format(assembled_context=context,question=tail)
    response = await runtime.call_api(user_content=prompt,
        system_prompt=runtime.system_prompts[name].replace('{amygdala_response}',str(runtime.amygdala_response)))
    await runtime.memory_index.add_memory_async(owner,f'Repository discussion: {tail}\n@{runtime.agent_name}: {response}')
    return response
