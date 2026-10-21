"""Local environment capabilities used by SPIKE; no synthetic Discord objects."""
import re
from contextlib import asynccontextmanager
from interactions import SurfaceRef, DeliveryReceipt, Output, Capabilities


class LocalSurfaces:
    capabilities = Capabilities(artifacts=True, private_delivery=True, delivery_ids=True)
    def __init__(self, environment, runtime):
        self.environment, self.runtime = environment, runtime

    def surface(self, surface_id):
        repo = self.environment.repository
        rooms = [room for room in repo.rooms() if str(surface_id) in {room['id'], room['name']}]
        if len(rooms) != 1:
            return None
        room = rooms[0]
        if self.runtime.agent_id not in {p['id'] for p in repo.members(room['id'])}:
            return None
        return SurfaceRef(room['id'], room['name'], 'tui', room['kind'] == 'dm', workspace_name='Local workspace')

    async def history(self, surface, limit):
        if self.surface(surface.id) is None:
            raise PermissionError('agent no longer belongs to this room')
        rows = self.environment.repository.history(surface.id, limit)
        return [f"@{row['author_name']}: {row['content']}" for row in reversed(rows)
                if row['author_id'] != self.runtime.agent_id]

    async def normalized_history(self, surface, limit):
        if self.surface(surface.id) is None:
            raise PermissionError('agent no longer belongs to this room')
        from adapters.base import HistoryMessage
        from datetime import datetime
        return [HistoryMessage(r['id'],r['content'],r['author_name'],datetime.fromisoformat(r['created_at']),r['author_id'])
                for r in self.environment.repository.history(surface.id,limit)], {}

    async def send(self, surface, content):
        return await self.deliver(Output(surface.id, content))

    async def deliver(self, output: Output):
        channel_id = output.channel_id
        if output.visibility == 'private':
            user = (await self.related_users(output.recipient_id, '')).get(output.recipient_id)
            if user is None or user.is_bot:
                raise PermissionError('Private delivery requires an eligible human recipient')
            repo = self.environment.repository
            room = repo.create_room(f'DM {self.runtime.agent_name} · {user.id}', 'dm')
            repo.join(room['id'], self.runtime.agent_id)
            repo.join(room['id'], user.id)
            channel_id = room['id']
        if self.surface(channel_id) is None:
            raise PermissionError('agent no longer belongs to this room')
        attachments = [self.environment.repository.add_attachment_bytes(artifact.filename,
            artifact.data, self.runtime.settings.tui.max_attachment_bytes, artifact.content_type)
            for artifact in output.artifacts]
        if output.kind in {'status', 'error', 'command'}:
            event = self.environment.status(channel_id, output.text, root_id=output.root_id, attachment_ids=attachments)
        else:
            event = await self.environment.publish(channel_id, self.runtime.agent_id,
                self.format_response(self.surface(channel_id), output.text), root_id=output.root_id,
                depth=output.depth, reply_id=output.reply_to_id, attachment_ids=attachments,
                source_platform=output.source_platform, source_message_id=output.source_message_id)
        return DeliveryReceipt(channel_id, (event['id'],) if event else (),
            idempotency_key=output.idempotency_key, platform='tui')

    def format_response(self, surface, content):
        from adapters.user_names import replace_user_mentions
        return replace_user_mentions(content, self.runtime.user_names)

    @asynccontextmanager
    async def thinking(self, surface):
        yield

    async def related_users(self, source_user_id, memory):
        repo = self.environment.repository
        # Local DM outreach is allowed only to participants sharing a current surface.
        visible = {}
        for room in repo.rooms():
            if self.surface(room['id']):
                visible.update({p['id']: p for p in repo.members(room['id'])})
        names = {s.casefold() for s in re.findall(r"@([\w.-]+)", memory)}
        return {p['id']: self.runtime.identity_for_participant(p['id'])
                for p in visible.values() if p['id'] != self.runtime.agent_id
                and (p['id'] == source_user_id or p['handle'].casefold() in names)}

    async def message_user(self, user, content):
        if user.is_bot:
            # Two agents use a channel; the core's DM scope assumes a human counterpart.
            raise PermissionError("agent outreach uses shared channels")
        eligible = await self.related_users(user.id, "")
        if user.id not in eligible:
            raise PermissionError("participant no longer shares an accessible surface")
        repo = self.environment.repository
        room = repo.create_room(f"DM {self.runtime.agent_name} · {user.id}", "dm")
        repo.join(room['id'], self.runtime.agent_id)
        repo.join(room['id'], user.id)
        result = await self.environment.publish(room['id'], self.runtime.agent_id, content)
        if self.runtime.spike_processor:
            self.runtime.spike_processor.log_engagement(room['id'])
        return DeliveryReceipt(room['id'], (result['id'],), platform='tui')
