"""
Platform abstraction layer for defaultMODE.

New platform adapters implement PlatformAdapter and pass themselves into
agent_core.process_message / process_files alongside an AgentRuntime.
See HOOKS.md for the full contract and a minimal adapter skeleton.
"""
from __future__ import annotations

import asyncio
from abc import ABC, abstractmethod
from contextlib import asynccontextmanager
from dataclasses import dataclass, field
from typing import Any, Callable, List, Optional, Tuple
from datetime import datetime
from interactions import Capabilities, DeliveryReceipt, Identity, Output, Reaction, UnsupportedCapability


@dataclass
class NormalizedAttachment:
    """Platform-agnostic representation of a file attached to a message."""
    filename: str
    content_type: str   # e.g. "image/png", "text/plain", ""
    size: int           # bytes
    _fetch: Callable    # async () -> bytes
    source_url: str | None = None

    async def read(self) -> bytes:
        return await self._fetch()


@dataclass
class NormalizedMessage:
    """Platform-agnostic representation of an inbound message."""
    id: str
    content: str
    author_id: str
    author_name: str
    channel_id: str
    channel_name: str
    guild_name: Optional[str]       # None for DMs / platforms without guilds
    is_dm: bool
    mentions_bot: bool
    attachments: List[NormalizedAttachment] = field(default_factory=list)
    reply_to: Optional[NormalizedMessage] = None
    raw: Any = None                 # original platform object — escape hatch
    author_is_bot: bool = False
    mentioned_ids: list[str] = field(default_factory=list)
    platform: str = ""
    turn_id: str | None = None
    workspace_id: str | None = None
    created_at: datetime | None = None
    actor: Identity | None = None
    targets: list[Identity] = field(default_factory=list)
    root_id: str | None = None
    source_platform: str | None = None
    source_message_id: str | None = None
    kind: str = 'utterance'


@dataclass
class HistoryMessage:
    """Newest-first, already sanitized history shared by local platforms."""
    id: str
    content: str
    author_name: str
    created_at: Any
    author_id: str = ""
    reactions: tuple[Reaction, ...] = ()
    mentions: tuple[Identity, ...] = ()


class PlatformAdapter(ABC):
    """Contract between shared agent processing and platform I/O."""

    capabilities = Capabilities()

    async def normalize(self, message: Any, **kwargs) -> NormalizedMessage:
        if isinstance(message, NormalizedMessage):
            return message
        raise UnsupportedCapability('This adapter requires a normalized message')

    async def deliver(self, output: Output) -> DeliveryReceipt:
        """Typed delivery; legacy adapters explicitly support public text only."""
        if output.visibility != 'public' or output.artifacts:
            raise UnsupportedCapability('Private/artifact delivery is unavailable on this adapter')
        if output.kind == 'utterance':
            await self.send_response(output.channel_id, output.text)
        else:
            await self.send(output.channel_id, output.text)
        return DeliveryReceipt(output.channel_id, idempotency_key=output.idempotency_key)

    async def edit_delivery(self, receipt: DeliveryReceipt, text: str) -> DeliveryReceipt:
        raise UnsupportedCapability('Message editing is unavailable on this adapter')

    async def delete_delivery(self, receipt: DeliveryReceipt) -> None:
        raise UnsupportedCapability('Message deletion is unavailable on this adapter')

    # ------------------------------------------------------------------ #
    # Outbound                                                             #
    # ------------------------------------------------------------------ #

    @abstractmethod
    async def send(self, channel_id: str, text: str) -> None:
        """Send text to the given channel, splitting if the platform requires it."""
        ...

    @abstractmethod
    async def thinking(self, channel_id: str):
        """
        Async context manager that signals the platform the agent is working.

        Usage::

            async with adapter.thinking(channel_id):
                response = await runtime.call_api(...)

        On Discord this shows the typing indicator.  On other platforms it
        may be a no-op or a status update.
        """
        ...

    # ------------------------------------------------------------------ #
    # Inbound / history                                                    #
    # ------------------------------------------------------------------ #

    @abstractmethod
    async def fetch_history(
        self, channel_id: str, limit: int, skip_id: str | None = None
    ) -> Tuple[list, dict]:
        """
        Return ``(messages, reactions_map)`` in the format expected by
        ``context.process_history_dual``.

        ``skip_id`` is the ID of the triggering message and should be omitted
        from the returned list.
        """
        ...

    # ------------------------------------------------------------------ #
    # Formatting                                                           #
    # ------------------------------------------------------------------ #

    @abstractmethod
    def format_context_header(self, msg: NormalizedMessage) -> str:
        """
        Return the platform-context line injected at the top of every LLM
        prompt, e.g.::

            "Current Discord server: MyServer, channel: #general\\n"
            "Current channel: CLI\\n"
        """
        ...

    @abstractmethod
    def format_response(self, response: str, msg: NormalizedMessage) -> str:
        """
        Post-process the LLM response for platform delivery.

        On Discord this converts ``@username`` strings to snowflake mentions.
        On other platforms it may be a no-op.
        """
        ...

    # ------------------------------------------------------------------ #
    # Content parsing                                                      #
    # ------------------------------------------------------------------ #

    @abstractmethod
    def sanitize_content(self, content: str, msg: NormalizedMessage) -> str:
        """
        Strip or convert platform-specific markup from user content before
        it reaches the LLM.  Discord strips ``<@id>`` mention tokens;
        other platforms may need different handling.
        """
        ...

    # ------------------------------------------------------------------ #
    # Optional — platform-specific command dispatch                       #
    # ------------------------------------------------------------------ #

    async def invoke_embedded_commands(
        self, response: str, msg: NormalizedMessage
    ) -> None:
        """
        Scan the LLM response for whitelisted commands and invoke them.

        Default is a no-op.  The Discord adapter overrides this to call
        ``discord_bot.invoke_embedded_commands``.
        """
        return

    async def send_response(self, channel_id: str, text: str) -> None:
        """An utterance, distinguished from error/progress sends by local surfaces."""
        await self.send(channel_id, text)
