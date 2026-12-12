"""Platform-neutral interaction values and policy. No SDK or domain imports."""
from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Any, Literal, Protocol, runtime_checkable
import uuid


@dataclass(frozen=True)
class Identity:
    id: str
    name: str
    platform: str
    is_bot: bool = False
    principal_key: str | None = None
    aliases: tuple[str, ...] = ()
    permissions: frozenset[str] = frozenset()

    @property
    def key(self) -> str:
        return self.principal_key or f"{self.platform}:{self.id}"


@dataclass(frozen=True)
class SurfaceRef:
    id: str
    name: str
    platform: str
    is_dm: bool = False
    workspace_id: str | None = None
    workspace_name: str | None = None

    @property
    def location(self) -> str:
        if self.is_dm:
            return "DM"
        if self.platform == 'tui':
            return f"Local workspace #{self.name}"
        return f"#{self.name} in {self.workspace_name}" if self.workspace_name else f"#{self.name}"


@dataclass(frozen=True)
class Reaction:
    emoji: str
    users: tuple[Identity, ...] = ()


@dataclass(frozen=True)
class InteractionEvent:
    kind: Literal["message", "message_edit", "message_delete", "reaction_add", "reaction_remove", "membership", "presence", "component"]
    surface: SurfaceRef
    actor: Identity | None = None
    message: Any = None
    message_id: str | None = None
    correlation_id: str = field(default_factory=lambda: str(uuid.uuid4()))
    occurred_at: datetime = field(default_factory=lambda: datetime.now(timezone.utc))


def should_respond(message, agent_id: str, *, attention: bool = False, enabled: bool = True) -> bool:
    """One addressing policy for both hosts; hosts supply attention evidence."""
    if not enabled or message.author_id == str(agent_id):
        return False
    reply = message.reply_to
    addressed = message.mentions_bot or str(agent_id) in message.mentioned_ids or (
        reply is not None and reply.kind == 'utterance' and reply.author_id == str(agent_id)
    )
    return bool(addressed or (not message.author_is_bot and (message.is_dm or attention)))


@dataclass(frozen=True)
class Artifact:
    filename: str
    data: bytes
    content_type: str = "application/octet-stream"


@dataclass(frozen=True)
class Output:
    channel_id: str
    text: str = ""
    kind: Literal["utterance", "status", "error", "command", "artifact"] = "utterance"
    visibility: Literal["public", "private"] = "public"
    recipient_id: str | None = None
    reply_to_id: str | None = None
    artifacts: tuple[Artifact, ...] = ()
    idempotency_key: str | None = None
    root_id: str | None = None
    depth: int = 0
    source_platform: str | None = None
    source_message_id: str | None = None


@dataclass(frozen=True)
class DeliveryReceipt:
    channel_id: str
    message_ids: tuple[str, ...] = ()
    status: Literal["sent", "uncertain"] = "sent"
    idempotency_key: str | None = None
    platform: str = ""


@dataclass(frozen=True)
class Capabilities:
    artifacts: bool = False
    private_delivery: bool = False
    delivery_ids: bool = False
    edit: bool = False
    delete: bool = False
    streaming: bool = False
    reactions: bool = False
    components: bool = False
    voice: bool = False


class UnsupportedCapability(NotImplementedError):
    pass


def canonical_key(key: str, aliases: dict[str, str]) -> str:
    visited = set()
    while key in aliases:
        if key in visited:
            raise ValueError('Identity alias cycle')
        visited.add(key)
        key = aliases[key]
    return key


@runtime_checkable
class SurfaceGateway(Protocol):
    """Authorized surfaces and principals; no raw SDK objects cross this port."""
    def surface(self, surface_id: str) -> SurfaceRef | None: ...
    async def history(self, surface: SurfaceRef, limit: int) -> list[str]: ...
    async def normalized_history(self, surface: SurfaceRef, limit: int) -> tuple[list, dict]: ...
    async def related_users(self, source_user_id: str, memory: str) -> dict[str, Identity]: ...
    async def send(self, surface: SurfaceRef, content: str) -> DeliveryReceipt: ...
    async def message_user(self, user: Identity, content: str) -> DeliveryReceipt: ...
    def format_response(self, surface: SurfaceRef, content: str) -> str: ...
    def thinking(self, surface: SurfaceRef): ...


@dataclass(frozen=True)
class CommandRequest:
    name: str
    arguments: str
    actor: Identity
    agent: Identity
    surface: SurfaceRef
    targets: tuple[Identity, ...] = ()
    self_action: bool = False
    operator: bool = False
    source: str = "command"


@dataclass(frozen=True)
class CommandResult:
    text: str
    artifacts: tuple[Artifact, ...] = ()
    visibility: Literal["public", "private"] = "public"


def embedded_commands(response: str, allowed: set[str]):
    """Parse self-actions consistently; model text cannot supply actor authority."""
    for line in response.splitlines():
        text = line.strip()
        if text.startswith('!'):
            command = text[1:].strip()
            if command and command.split(None, 1)[0].casefold() in allowed:
                yield command
