"""Local environment capabilities used by SPIKE; no synthetic Discord objects."""
from dataclasses import dataclass
import re


@dataclass
class LocalSurface:
    id: str
    name: str
    location: str


@dataclass
class LocalParticipant:
    id: str
    name: str
    display_name: str
    bot: bool
    principal_key: str


class LocalSurfaces:
    def __init__(self, environment, runtime):
        self.environment, self.runtime = environment, runtime

    def surface(self, surface_id):
        repo = self.environment.repository
        if self.runtime.agent_id not in {p['id'] for p in repo.members(str(surface_id))}:
            return None
        room = repo.room(str(surface_id))
        return LocalSurface(room['id'], room['name'], f"Local workspace #{room['name']}")

    async def history(self, surface, limit):
        rows = self.environment.repository.history(surface.id, limit)
        return [f"@{row['author_name']}: {row['content']}" for row in reversed(rows)
                if row['author_id'] != self.runtime.agent_id]

    async def normalized_history(self, surface, limit):
        from adapters.base import HistoryMessage
        from datetime import datetime
        return [HistoryMessage(r['id'],r['content'],r['author_name'],datetime.fromisoformat(r['created_at']))
                for r in self.environment.repository.history(surface.id,limit)], {}

    async def send(self, surface, content):
        if self.surface(surface.id) is None:
            raise PermissionError("agent no longer belongs to this room")
        return await self.environment.publish(surface.id, self.runtime.agent_id, content)

    async def related_users(self, source_user_id, memory):
        repo = self.environment.repository
        # Local DM outreach is allowed only to participants sharing a current surface.
        visible = {}
        for room in repo.rooms():
            if self.surface(room['id']):
                visible.update({p['id']: p for p in repo.members(room['id'])})
        names = {s.casefold() for s in re.findall(r"@([\w.-]+)", memory)}
        return {p['id']: LocalParticipant(p['id'], p['name'], p['name'],
                    p['kind'] == 'agent', p['principal_key'])
                for p in visible.values() if p['id'] != self.runtime.agent_id
                and (p['id'] == source_user_id or p['handle'].casefold() in names)}

    async def message_user(self, user, content):
        if user.bot:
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
        return result
