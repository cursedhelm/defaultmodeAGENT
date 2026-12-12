"""Local operator commands and restricted agent self-actions over domain services."""
from __future__ import annotations

import re
import shlex
import uuid

from bot_config import config_scope
from tui.chat_repository import now


from agent_commands import COMMANDS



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
        from turns import coordinator_for
        async with sessions[0].lock, coordinator_for(sessions[0].runtime).turn(trigger['id'],
            {'platform': 'tui', 'channel_id': room_id, 'turn_id': trigger['id']}) as admitted:
            if not admitted:
                return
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
    if not operator and name not in runtime.settings.commands.bot_action_commands:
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
    from interactions import CommandRequest, SurfaceRef
    from turns import identity_for
    from agent_commands import execute_command as execute_shared
    from tui.chat_environment import mentioned_participants
    message = environment.normalized(trigger, session)
    targets = [session.runtime.identity_for_participant(pid) for pid in
        mentioned_participants(tail, environment.repository.members(trigger['room_id']))]
    request = CommandRequest(name, tail, message.actor, identity_for(session.runtime),
        SurfaceRef(message.channel_id, message.channel_name, 'tui', message.is_dm), tuple(targets),
        self_action=self_action, operator=operator, source='tui')
    response = await execute_shared(session.runtime, request)
    return '\n'.join([response.text, *(artifact.data.decode('utf-8', errors='replace') for artifact in response.artifacts)])
