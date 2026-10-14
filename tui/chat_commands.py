"""Local operator commands and restricted agent self-actions over domain services."""
from __future__ import annotations

import asyncio
import json
import re
import shlex
import uuid

from bot_config import config_scope
from tui.chat_repository import now


COMMANDS = {
    "help", "persona", "attention", "mentions", "reranking", "spike", "kill", "resume",
    "dmn", "reader", "add_memory", "clear_memories", "search_memories", "summarize",
    "get_logs", "todo", "goal", "todont", "clear_todos", "index_repo", "ask_repo", "repo_file_chat",
}


def result(environment, room_id, actor_id, session, command, content):
    environment.repository.execute("INSERT INTO command_results VALUES(?,?,?,?,?,?,?)", (
        str(uuid.uuid4()), room_id, actor_id, session.participant["id"] if session else None,
        command, content, now()))
    environment.emit({"kind": "command_result", "room_id": room_id,
                      "author_name": session.participant["name"] if session else "Local operator",
                      "content": content})


async def route_command(environment, room_id, actor_id, text):
    """The local terminal operator is authority, independently of selected memory persona."""
    target = None
    prefix = re.match(r"^@([\w.-]+)\s+!(.*)$", text, re.S)
    command = prefix.group(2) if prefix else text[1:]
    try:
        args = shlex.split(command, posix=True)
        if not args:
            raise ValueError("use /help")
        if prefix:
            target = prefix.group(1)
        if args[0] == "agent":
            if len(args) < 3:
                raise ValueError("use /agent HANDLE COMMAND [arguments]")
            target, args = args[1], args[2:]
            command = shlex.join(args)
        if args[0] in {"room", "stop"}:
            if args[0] == "stop":
                environment.stop(room_id)
                return
            action = args[1] if len(args) > 1 else "list"
            if action == "list":
                content = "\n".join(f"#{r['name']} ({r['kind']})" for r in environment.repository.rooms())
            elif action in {"create", "dm"}:
                if len(args) < 3:
                    raise ValueError("use /room create NAME or /room dm NAME")
                room = environment.repository.create_room(" ".join(args[2:]), "dm" if action == "dm" else "group")
                environment.repository.join(room['id'], actor_id)
                content = f"Created #{room['name']}. Select it and add an agent."
            elif action in {"add", "remove"}:
                if len(args) != 3:
                    raise ValueError("use /room add|remove AGENT_HANDLE")
                session = next((s for s in environment.sessions.values() if s.participant['handle'].casefold() == args[2].lstrip('@').casefold()), None)
                if not session:
                    raise ValueError("connect this agent first")
                operation = environment.repository.join if action == "add" else environment.repository.leave
                operation(room_id, session.participant['id'])
                content = f"{action}: @{session.participant['handle']}"
            else:
                raise ValueError("room actions: list, create, dm, add, remove")
            result(environment, room_id, actor_id, None, command, content)
            environment.emit({"kind": "membership"})
            return
        sessions = environment.connected_members(room_id)
        if target:
            sessions = [s for s in sessions if target.lstrip('@').casefold() in
                        {s.participant['handle'].casefold(), s.participant['profile'].casefold()}]
        if args[0] == "help" and not target:
            result(environment, room_id, actor_id, None, command,
                "Rooms: /room list|create|dm|add|remove; /stop.\n"
                "Agent commands: /agent HANDLE COMMAND [arguments] or @HANDLE !COMMAND.\n"
                + ", ".join(sorted(COMMANDS)) + "\nIn a single-agent room /COMMAND selects that agent. Commands are local operator actions; results stay out of shared history.")
            return
        if len(sessions) != 1:
            raise ValueError("choose one connected room agent: /agent HANDLE COMMAND")
        trigger = {"id": "command:" + str(uuid.uuid4()), "author_id": actor_id,
                   "author_name": environment.repository.participant(actor_id)['name'],
                   "room_id": room_id, "reply_id": None, "root_id": str(uuid.uuid4()),
                   "depth": 0, "seq": 2**63-1, "content": text}
        async with sessions[0].lock:
            await sessions[0].ready.wait()
            sessions[0].runtime.turn_metadata = {'platform':'tui','channel_id':room_id,
                'turn_id':str(uuid.uuid4()),'source_message_id':trigger['id']}
            await execute_command(environment, sessions[0], trigger, command)
    except (ValueError, PermissionError, RuntimeError) as exc:
        result(environment, room_id, actor_id, None, command, f"Command error: {exc}")


async def execute_command(environment, session, trigger, command, *, self_action=False, operator=True):
    runtime, index = session.runtime, session.memory_index
    name = command.split(None, 1)[0].casefold() if command.strip() else ""
    tail = command.split(None, 1)[1] if len(command.split(None, 1)) > 1 else ""
    operator = operator and not self_action
    if not operator and name not in runtime.settings.discord.bot_action_commands:
        return
    try:
        if name not in COMMANDS:
            raise ValueError(f"unknown command: {name}; use /help")
        with config_scope(runtime.settings):
            content = await _action(environment, session, trigger, name, tail, self_action, operator)
        result(environment, trigger['room_id'], runtime.agent_id if self_action else trigger['author_id'], session, command, str(content))
        runtime.logger.log({"event": "tui_command", "platform": "tui", "channel_id": trigger['room_id'],
            "user_id": runtime.agent_id if self_action else trigger['author_id'],
            "operator_id": "local-terminal-operator" if operator else None, "command": command,
            "response": str(content)})
    except Exception as exc:
        result(environment, trigger['room_id'], trigger['author_id'], session, command, f"Command error: {exc}")


async def _action(environment, session, trigger, name, tail, self_action, operator):
    runtime, index = session.runtime, session.memory_index
    args = shlex.split(tail)
    if name == "help":
        return ", ".join(sorted(COMMANDS))
    if name == "persona":
        if args:
            value = int(args[0])
            if len(args) != 1 or not 0 <= value <= 100:
                raise ValueError("persona intensity must be 0–100")
            runtime.amygdala_response = value
            runtime.update_api_temperature(value / 100)
            if runtime.dmn_processor:
                runtime.dmn_processor.set_amygdala_response(value)
        return f"Amygdala arousal: {runtime.amygdala_response}%"
    if name in {"attention", "mentions", "reranking", "spike"}:
        state = args[0].casefold() if args else "status"
        if state not in {"status", "on", "off"} or len(args) > 1:
            raise ValueError(f"use {name} [status|on|off]")
        obj, attr = (runtime.settings.persona, "use_hippocampus_reranking") if name == "reranking" else (runtime, name + "_enabled")
        if name == "spike":
            obj, attr = runtime.spike_processor, "enabled"
            if obj is None:
                raise RuntimeError("SPIKE is disabled in this agent configuration")
        if state != "status":
            setattr(obj, attr, state == "on")
        return f"{name}: {'on' if getattr(obj, attr) else 'off'}"
    if name in {"kill", "resume"}:
        runtime._processing = name == "resume"
        return f"Foreground processing {'enabled' if runtime._processing else 'paused'}"
    if name in {"dmn", "reader"}:
        action = args[0].casefold() if args else "status"
        if action not in {"status", "start", "stop"}:
            raise ValueError(f"use {name} [status|start|stop]")
        if action != "status":
            await runtime.set_background(name, action == "start")
        processor = runtime.dmn_processor if name == "dmn" else runtime.reading_processor
        content = f"{name}: {'running' if processor and processor.enabled else 'stopped'}"
        if name == "reader" and runtime.bookshelf_service:
            content += "\n" + json.dumps((await runtime.bookshelf_service.status(runtime.reader_id)).model_dump(mode='json'), ensure_ascii=False, indent=2)
        return content
    owner = runtime.agent_id if self_action else trigger['author_id']
    if name == "add_memory":
        if not tail.strip():
            raise ValueError("provide memory text")
        await index.add_memory_async(owner, tail)
        return "Memory added."
    if name == "clear_memories":
        if tail.strip() != "confirm":
            return "Use clear_memories confirm to clear the selected author's memories."
        await asyncio.to_thread(index.clear_user_memories, owner)
        return "Selected author's memories cleared."
    if name == "search_memories":
        if not tail.strip():
            raise ValueError("provide a search query")
        hits = await index.search_async(tail, k=runtime.settings.persona.memory_capacity,
            user_id=owner if environment.repository.room(trigger['room_id'])['kind'] == 'dm' else None)
        return "\n\n".join(f"[{score:.3f}] {text}" for text, score in hits) or "No matching memories."
    if name == "get_logs":
        from log_export import export_sql_logs
        source = args[0] if args else "all"
        if source not in {'all','bot','api'}:
            raise ValueError("use get_logs [all|bot|api]")
        await asyncio.to_thread(runtime.logger.flush)
        exports = [await asyncio.to_thread(export_sql_logs, runtime.logger.db_path,
                   runtime.logger.bot_id, 1024*1024, label)
                   for label in (('bot','api') if source == 'all' else (source,))]
        return "\n".join(export.payload.decode('utf-8') for export in exports) or "No committed logs."
    if name in {"todo", "goal", "todont", "clear_todos"}:
        service = runtime.todo_service
        if service is None:
            raise RuntimeError("todo service is disabled")
        msg = environment.normalized(trigger, session)
        # Commands have no public message row; resolve their explicit targets separately.
        from tui.chat_environment import mentioned_participants
        msg.mentioned_ids = mentioned_participants(tail, environment.repository.members(trigger['room_id']))
        context = runtime.todo_context(msg, command=True, self_action=self_action)
        # A terminal operator may administer; an emitting agent remains restricted.
        context.is_manager = operator
        sub = args.pop(0) if name == 'todo' and args and args[0] in {'list','add','remove','goal','clear','share'} else None
        target = None
        if '--user' in args:
            pos = args.index('--user')
            if pos + 1 >= len(args):
                raise ValueError("--user requires a mentioned handle")
            target = args[pos+1].lstrip('@')
            del args[pos:pos+2]
        owner_principal = context.target(target, default='requester')
        text = ' '.join(args)
        if name == 'goal' or sub == 'goal':
            operation = service.set_goal(context, owner_principal, text) if text else service.list_todos(context, owner_principal)
        elif name == 'todont' or sub == 'remove':
            operation = service.remove(context, owner_principal, text)
        elif name == 'clear_todos' or sub == 'clear':
            operation = service.clear(context, owner_principal, confirm=text.casefold() == 'confirm')
        elif sub == 'share':
            if len(args) != 2:
                raise ValueError("use todo share @HANDLE view|edit|revoke")
            operation = service.share(context, owner_principal, context.target(args[0].lstrip('@')), args[1])
        elif sub == 'list' or not text:
            operation = service.list_todos(context, owner_principal)
        else:
            operation = service.add(context, owner_principal, text)
        from tools.todos.discord_commands import format_result
        return format_result(await operation)
    if name == 'summarize':
        room_id = trigger['room_id']
        count = 50
        if args:
            if args[-1].isdigit():
                count = max(1,min(150,int(args.pop())))
            if args:
                label = ' '.join(args).lstrip('#')
                rooms = [r for r in environment.repository.rooms() if label in {r['id'],r['name']}]
                if len(rooms) != 1:
                    raise ValueError('unknown summary room')
                room_id = rooms[0]['id']
        if runtime.agent_id not in {p['id'] for p in environment.repository.members(room_id)}:
            raise PermissionError('agent cannot read this room')
        rows = environment.repository.history(room_id, count)
        full = '\n'.join(f"@{r['author_name']}: {r['content']}" for r in reversed(rows))
        channel_name = environment.repository.room(room_id)['name']
        prompt = session.prompt_formats['summarize_channel'].format(
            assembled_context=f"Local workspace #{channel_name}", content=full,
            channel_name=channel_name, channel_history=full)
        response = await runtime.call_api(user_content=prompt,
            system_prompt=session.system_prompts['channel_summarization'].replace('{amygdala_response}',str(runtime.amygdala_response)))
        await index.add_memory_async(owner, f"Summarized {len(rows)} messages from #{environment.repository.room(room_id)['name']}. Summary: {response}")
        return response
    if name in {'index_repo','ask_repo','repo_file_chat'}:
        return await _repo_action(session, owner, name, tail)
    raise ValueError('command has no implementation')


async def _repo_action(session, owner, name, tail):
    import os
    from tools.discordGITHUB import GitHubRepo, RepoIndex, process_repo_contents
    runtime = session.runtime
    if not hasattr(runtime, 'github_repo'):
        token = os.getenv(f'GITHUB_TOKEN_{runtime.agent_name.upper()}') or os.getenv('GITHUB_TOKEN')
        repo_name = os.getenv(f'GITHUB_REPO_{runtime.agent_name.upper()}') or os.getenv('GITHUB_REPO')
        if not token or not repo_name:
            raise RuntimeError('GitHub capability is not configured for this agent')
        runtime.github_repo = await asyncio.to_thread(GitHubRepo, token, repo_name)
        runtime.repo_index = await asyncio.to_thread(RepoIndex, runtime.agent_name)
    repo, index = runtime.github_repo, runtime.repo_index
    if name == 'index_repo':
        args = shlex.split(tail)
        if args and args[0] == 'list':
            return '\n'.join(sorted({p for paths in index.repo_index.values() for p in paths})) or 'No indexed files.'
        if args and args[0] == 'status':
            return f"Indexed terms: {len(index.repo_index)}"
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
        known = {p for paths in index.repo_index.values() for p in paths}
        if file_path not in known:
            raise ValueError('file is not in the agent repository index')
        code = await asyncio.to_thread(repo.get_file_content,file_path)
        prompt = session.prompt_formats['repo_file_chat'].format(file_path=file_path,code_type=os.path.splitext(file_path)[1],repo_code=code,user_task_description=task,assembled_context='Local repository discussion')
    else:
        hits = await index.search_repo_async(tail,k=5)
        contents = await asyncio.gather(*(asyncio.to_thread(repo.get_file_content,path) for path,_ in hits))
        context = '\n\n'.join(f'{path}\n{text}' for (path,_),text in zip(hits,contents))
        prompt = session.prompt_formats['ask_repo'].format(assembled_context=context,question=tail)
    response = await runtime.call_api(user_content=prompt,
        system_prompt=session.system_prompts[name].replace('{amygdala_response}',str(runtime.amygdala_response)))
    await session.memory_index.add_memory_async(owner,f"Repository discussion: {tail}\n@{runtime.agent_name}: {response}")
    return response
