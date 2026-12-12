"""Room events and bounded, recipient-bound agent turns, independent of Textual."""
from __future__ import annotations

import asyncio
import re
import uuid
from dataclasses import dataclass, field, replace
from datetime import datetime

from adapters.base import HistoryMessage, NormalizedAttachment, NormalizedMessage
from adapters.tui_adapter import TUIAdapter
from bot_config import config_scope
from interactions import Capabilities, Output, should_respond
from turns import coordinator_for


def mentioned_participants(text, members):
    # Address metadata comes only from original unquoted, non-code prose.
    clean = re.sub(r"```[\s\S]*?(?:```|$)|`[^`\n]*`", " ", text)
    clean = "\n".join(line for line in clean.splitlines() if not line.lstrip().startswith(">"))
    handles = {p["handle"].casefold(): p["id"] for p in members}
    return list(dict.fromkeys(handles[m.group(1).rstrip('.').casefold()] for m in
        re.finditer(r"(?<![\w@/])@([\w.-]+)", clean)
        if m.group(1).rstrip('.').casefold() in handles))


@dataclass
class AgentSession:
    participant: dict
    runtime: object
    memory_index: object
    prompt_formats: dict
    system_prompts: dict
    lock: asyncio.Lock = field(default_factory=asyncio.Lock)
    state: str = "idle"
    ready: asyncio.Event = field(default_factory=asyncio.Event)


class RoomAdapter(TUIAdapter):
    capabilities = Capabilities(artifacts=True, private_delivery=True, delivery_ids=True)
    def __init__(self, environment, session, trigger):
        super().__init__(lambda *_: None, session.runtime.user_names)
        self.environment, self.session, self.trigger = environment, session, trigger
        self.failed = False

    async def send(self, channel_id, text):
        self.environment.status(channel_id, text, root_id=self.trigger["root_id"])

    async def deliver(self, output: Output):
        from tui.chat_surfaces import LocalSurfaces
        self.failed = self.failed or output.kind == 'error'
        output = replace(output, root_id=output.root_id or self.trigger['root_id'],
                         depth=self.trigger['depth'] + 1)
        return await LocalSurfaces(self.environment, self.session.runtime).deliver(output)

    async def send_response(self, channel_id, text):
        await self.environment.publish(channel_id, self.session.participant["id"],
            self.format_response(text, None), root_id=self.trigger["root_id"],
            depth=self.trigger["depth"] + 1)

    async def fetch_history(self, channel_id, limit, skip_id=None):
        cutoff = self.trigger["seq"] if channel_id == self.trigger["room_id"] else None
        return [HistoryMessage(row["id"], self.format_response(row["content"], None),
                row["author_name"], datetime.fromisoformat(row["created_at"]))
                for row in self.environment.repository.history(channel_id, limit, cutoff)], {}

    def format_context_header(self, msg):
        members = self.environment.repository.members(msg.channel_id)
        roster = ", ".join(f"@{p['handle']} ({p['kind']})" for p in members)
        return f"Current platform: TUI workspace, channel: #{msg.channel_name}\nRoom members: {roster}\n"

    async def invoke_embedded_commands(self, response, msg):
        from tui.chat_commands import execute_command
        from interactions import embedded_commands
        for command in embedded_commands(response, self.session.runtime.settings.commands.bot_action_commands):
            await execute_command(self.environment, self.session, self.trigger, command, self_action=True)


class ChatEnvironment:
    def __init__(self, repository, on_event=None, *, max_chain_turns=12, max_depth=8,
                 turn_timeout=None, max_pending=64):
        self.repository, self.on_event = repository, on_event
        self.sessions = {}
        self.tasks = set()
        self.max_chain_turns, self.max_depth = max_chain_turns, max_depth
        self.turn_timeout, self.max_pending = turn_timeout, max_pending
        self._roots = {}
        self._stopped = set()
        self._closing = False

    def emit(self, event):
        if self.on_event:
            self.on_event(event)

    def attach_bridge(self, bridge, profile):
        session = self.sessions[profile.casefold()]
        bridge.register('tui', session.runtime, session.runtime.surface_gateway)
        self.bridge = bridge

    def status(self, room_id, content, root_id=None, attachment_ids=()):
        event = self.repository.append(room_id, None, content, kind="status", root_id=root_id,
                                       attachment_ids=attachment_ids)
        self.emit(event)
        return event

    def register(self, runtime, memory_index, prompt_formats, system_prompts):
        key = runtime.agent_name.casefold()
        if key in self.sessions:
            return self.sessions[key]
        participant_id = "tui:agent:" + str(uuid.uuid5(uuid.NAMESPACE_URL, key))
        participant = self.repository.ensure_participant(participant_id, runtime.agent_name, "agent", runtime.agent_name)
        runtime._agent_id = participant_id
        runtime.environment = self
        runtime.memory_index = memory_index
        runtime.prompt_formats, runtime.system_prompts = prompt_formats, system_prompts
        from tui.chat_surfaces import LocalSurfaces
        runtime.surface_gateway = LocalSurfaces(self, runtime)
        from delivery import DeliveryLedger
        runtime.delivery_ledger = DeliveryLedger(self.repository.path.parent / f'delivery_{participant_id.replace(":", "_")}.sqlite3')
        session = AgentSession(participant, runtime, memory_index, prompt_formats, system_prompts)
        session.ready.set()
        self.sessions[key] = session
        self.emit({"kind": "membership"})
        return session

    def connected_members(self, room_id):
        ids = {p["id"] for p in self.repository.members(room_id)}
        return [s for s in self.sessions.values() if s.participant["id"] in ids]

    async def publish(self, room_id, author_id, text, *, reply_id=None, attachment_ids=(), root_id=None, depth=0,
                      source_platform=None, source_message_id=None):
        if self._closing:
            raise RuntimeError("chat environment is closing")
        members = self.repository.members(room_id)
        author = self.repository.participant(author_id)
        if not author or author_id not in {p["id"] for p in members}:
            raise PermissionError("author is not a room member")
        # Slash commands are operator intents, not public bot stimuli.
        literal_slash = author['kind'] == 'human' and text.startswith('//')
        if literal_slash:
            text = text[1:]
        prefix = re.match(r"^@([\w.-]+)\s+!(.*)$", text, re.S)
        if author["kind"] == "human" and not literal_slash and (text.startswith("/") or prefix):
            from tui.chat_commands import route_command
            await route_command(self, room_id, author_id, text)
            return None
        mentions = mentioned_participants(text, members)
        event = self.repository.append(room_id, author_id, text, mentions=mentions,
            reply_id=reply_id, root_id=root_id, depth=depth, attachment_ids=attachment_ids,
            source_platform=source_platform, source_message_id=source_message_id)
        reply = self.repository.message(event["reply_id"]) if event["reply_id"] else None
        # A reply addresses its original speaker without changing explicit mention metadata.
        reply_author_id = reply["author_id"] if reply and reply["kind"] == "utterance" else None
        self.emit(event)
        bridge = getattr(self, 'bridge', None)
        if bridge:
            runtime = bridge.endpoints['tui'][0]
            if runtime.surface_gateway.surface(room_id):
                session = self.sessions[runtime.agent_name.casefold()]
                await bridge.forward(replace(self.normalized(event, session), content=event['content']))
        bot_command = re.match(r"^@([\w.-]+)\s+!(.*)$", text, re.S) if author['kind'] == 'agent' else None
        if event["root_id"] in self._stopped:
            return event
        for session in self.connected_members(room_id):
            if session.participant["id"] == author_id:
                continue
            normalized = self.normalized(event, session)
            addressed = should_respond(normalized, session.participant['id'])
            if bot_command:
                if bot_command.group(1).casefold() == session.participant['handle'].casefold():
                    self.enqueue(session, {**event, 'command': bot_command.group(2)})
                continue
            if author["kind"] == "human" and not addressed:
                addressed = self.repository.room(room_id)["kind"] == "dm"
                if not addressed and getattr(session.runtime, "attention_enabled", True):
                    from dmn.attention import check_attention_triggers_fuzzy
                    with config_scope(session.runtime.settings):
                        addressed = await asyncio.to_thread(check_attention_triggers_fuzzy, text,
                            session.system_prompts.get("attention_triggers", []),
                            memory_index=session.memory_index, user_id=author_id)
            if should_respond(normalized, session.participant['id'], attention=addressed):
                self.enqueue(session, event)
        return event

    def enqueue(self, session, event):
        root = event["root_id"]
        used = self._roots.get(root, 0)
        if root in self._stopped or self._closing:
            return
        limits = session.runtime.settings.tui
        if (used >= min(self.max_chain_turns, limits.max_chain_turns)
                or event["depth"] >= min(self.max_depth, limits.max_chain_depth)
                or len(self.tasks) >= min(self.max_pending, limits.max_pending_turns)):
            self._stopped.add(root)
            self.status(event["room_id"], "Reply chain paused: turn, depth, or queue budget reached.", root)
            return
        inserted = self.repository.execute("INSERT OR IGNORE INTO deliveries(message_id,recipient_id,status) VALUES(?,?,'queued')",
                                            (event["id"], session.participant["id"]))
        if not inserted:
            return
        self._roots[root] = used + 1
        task = asyncio.create_task(self._run_turn(session, event))
        task.chat_root = root
        task.chat_agent = session.participant['id']
        self.tasks.add(task)
        task.add_done_callback(self._done)

    def _done(self, task):
        self.tasks.discard(task)
        if not task.cancelled():
            task.exception()  # failures are recorded by _run_turn
        root = task.chat_root
        if not any(t.chat_root == root for t in self.tasks):
            self._roots.pop(root, None)
            self._stopped.discard(root)

    def normalized(self, event, session):
        author = self.repository.participant(event["author_id"])
        room = self.repository.room(event["room_id"])
        attachments = []
        for item in self.repository.attachments(event["id"]):
            async def fetch(item=item):
                return await asyncio.to_thread(self.repository.read_attachment, item)
            attachments.append(NormalizedAttachment(item["filename"], item["content_type"], item["size"], fetch, item["source_url"]))
        reply = self.repository.message(event["reply_id"]) if event["reply_id"] else None
        # Reply normalization is one level, so malformed references cannot recurse.
        reply_msg = self.normalized({**reply, "reply_id": None}, session) if reply else None
        content = event["content"]
        handle = session.participant["handle"]
        if session.participant["id"] in self.repository.mention_ids(event["id"]):
            content = re.sub(r"(?<![\w@/])@" + re.escape(handle) + r"(?![\w.-])", "", content, flags=re.I).strip()
        if reply_msg:
            content = f"[@{event['author_name']} replying to @{reply_msg.author_name}'s message: {reply_msg.content}]\n\n{content}"
        return NormalizedMessage(id=event["id"], content=content, author_id=author["id"],
            author_name=event["author_name"], channel_id=room["id"], channel_name=room["name"],
            guild_name="Local workspace", is_dm=room["kind"] == "dm",
            mentions_bot=session.participant['id'] in self.repository.mention_ids(event['id']),
            author_is_bot=author["kind"] == "agent", mentioned_ids=self.repository.mention_ids(event["id"]),
            attachments=attachments, reply_to=reply_msg, platform="tui", turn_id=str(uuid.uuid4()),
            actor=session.runtime.identity_for_participant(author['id']),
            targets=[session.runtime.identity_for_participant(pid) for pid in self.repository.mention_ids(event['id'])],
            root_id=event.get('root_id'), kind=event.get('kind', 'utterance'),
            source_platform=event.get('source_platform'), source_message_id=event.get('source_message_id'),
            created_at=datetime.fromisoformat(event['created_at']) if event.get('created_at') else None)

    async def _run_turn(self, session, event):
        from agent_core import process_message
        from tui.chat_repository import now
        status, error = "completed", None
        try:
            async with coordinator_for(session.runtime).turn(event['id'],
                {'platform': 'tui', 'channel_id': event['room_id'], 'source_message_id': event['id'],
                 'root_id': event['root_id']}) as admitted, session.lock:
                if not admitted:
                    status = 'cancelled'
                    return
                await session.ready.wait()
                if event["root_id"] in self._stopped or session.participant["id"] not in {p["id"] for p in self.repository.members(event["room_id"])}:
                    status = "cancelled"
                    return
                if not session.runtime.processing_enabled:
                    status = "paused"
                    return
                session.state = "thinking"
                self.emit({"kind": "membership"})
                self.repository.execute("UPDATE deliveries SET status='running',started_at=? WHERE message_id=? AND recipient_id=?", (now(), event["id"], session.participant["id"]))
                adapter = RoomAdapter(self, session, event)
                msg = self.normalized(event, session)
                session.runtime.turn_metadata = {"platform": "tui", "channel_id": msg.channel_id,
                    "turn_id": msg.turn_id, "source_message_id": msg.id, "root_id": event["root_id"]}
                with config_scope(session.runtime.settings):
                    deadlines = [value for value in (self.turn_timeout, session.runtime.settings.tui.turn_timeout_seconds) if value is not None]
                    timeout = min(deadlines) if deadlines else None
                    if event.get('command'):
                        from tui.chat_commands import execute_command
                        await asyncio.wait_for(execute_command(self, session, event, event['command'], operator=False), timeout)
                    else:
                        await asyncio.wait_for(process_message(msg=msg, adapter=adapter, runtime=session.runtime,
                            memory_index=session.memory_index, prompt_formats=session.prompt_formats,
                            system_prompts=session.system_prompts, github_repo=None), timeout)
                if adapter.failed:
                    status = "failed"
        except asyncio.CancelledError:
            status = "cancelled"
            raise
        except Exception as exc:
            status, error = "failed", str(exc)
            self.status(event["room_id"], f"{session.participant['name']}: {exc}", event["root_id"])
        finally:
            session.state = "idle"
            self.repository.execute("UPDATE deliveries SET status=?,error=?,ended_at=? WHERE message_id=? AND recipient_id=?", (status, error, now(), event["id"], session.participant["id"]))
            self.emit({"kind": "membership"})

    def stop(self, room_id):
        for task in list(self.tasks):
            root = task.chat_root
            rows = self.repository.query("SELECT room_id FROM messages WHERE id=?", (root,))
            if rows and rows[0]["room_id"] == room_id:
                self._stopped.add(root)
                task.cancel()
        self.status(room_id, "Pending reply chains stopped.")

    async def wait_idle(self):
        while self.tasks:
            await asyncio.gather(*tuple(self.tasks), return_exceptions=True)

    async def disconnect(self, profile):
        session = self.sessions.get(profile.casefold())
        if session is None:
            return
        tasks = [t for t in self.tasks if t.chat_agent == session.participant['id']]
        for task in tasks:
            task.cancel()
        await asyncio.gather(*tasks, return_exceptions=True)
        await session.runtime.close()
        saver = getattr(session.memory_index, 'close', None) or getattr(session.memory_index, '_save_cache_sync', None)
        if saver:
            await asyncio.to_thread(saver)
        lease = getattr(session.runtime, 'lease', None)
        if lease:
            lease.close()
        del self.sessions[profile.casefold()]
        self.emit({'kind': 'membership'})

    async def close(self):
        if self._closing:
            return
        self._closing = True
        for task in list(self.tasks):
            task.cancel()
        await self.wait_idle()
        for session in self.sessions.values():
            closer = getattr(session.runtime, "close", None)
            if closer:
                await closer()
            saver = getattr(session.memory_index, 'close', None) or getattr(session.memory_index, "_save_cache_sync", None)
            if saver:
                await asyncio.to_thread(saver)
            lease = getattr(session.runtime, 'lease', None)
            if lease:
                lease.close()
