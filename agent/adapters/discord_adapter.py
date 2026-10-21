"""
Discord implementation of PlatformAdapter.

Owns all Discord-specific I/O:  message normalisation, chunked sending,
typing indicators, history fetching, mention formatting.
"""
from __future__ import annotations

import asyncio
import os
import io
import uuid
from contextlib import asynccontextmanager
from typing import TYPE_CHECKING, Optional, Tuple

import discord
from pydantic import BaseModel, Field

from .base import NormalizedAttachment, NormalizedMessage, PlatformAdapter
from bot_config import config
from .discord_history import fetch_history_with_reactions
from interactions import Capabilities, DeliveryReceipt, Identity, Output
from agent.discord.discord_utils import format_discord_mentions, sanitize_mentions
from chunker import balance_wraps

if TYPE_CHECKING:
    from discord.ext import commands


class DiscordAdapterPrompts(BaseModel):
    """Hardcoded prompt strings this adapter injects into LLM context.

    The context headers implement format_context_header (how the agent
    perceives where it is); the reply template is how a Discord reply chain
    is rendered into the message content the LLM sees.
    """
    dm_context_header: str = Field(default="Current channel: Direct Message\n")
    guild_context_header: str = Field(default="Current Discord server: {guild_name}, channel: #{channel_name}\n")
    reply_context: str = Field(default=(
        "[@{author} replying to @{original_author}'s message: {original_content}]"
        "\n\n@{author}: {content}"
    ))


PROMPTS = DiscordAdapterPrompts()


class DiscordAdapter(PlatformAdapter):
    """
    Bridges Discord.py objects into the platform-agnostic agent core.

    Pass one instance of this into ``agent_core.process_message`` /
    ``process_files`` alongside an ``AgentRuntime``.
    """

    def __init__(self, bot: "commands.Bot"):
        self._bot = bot

    capabilities = Capabilities(artifacts=True, private_delivery=True, delivery_ids=True, edit=True, delete=True)

    def identity(self, user) -> Identity:
        permissions = set()
        members = [user]
        if not getattr(user, 'guild', None):
            members += [member for guild in getattr(self._bot, 'guilds', ())
                        if (member := guild.get_member(user.id)) is not None]
        for member in members:
            flags = getattr(member, 'guild_permissions', None)
            if flags and (flags.administrator or flags.manage_guild):
                permissions.update(('admin', 'manager'))
            if any(role.name == config.discord.bot_manager_role for role in getattr(member, 'roles', ())):
                permissions.add('manager')
        from interactions import canonical_key
        settings = getattr(self._bot, 'settings', config)
        key = canonical_key(f'discord:{user.id}', settings.interactions.principal_aliases)
        if getattr(getattr(user, 'guild_permissions', None), 'manage_messages', False):
            permissions.add('manage_messages')
        return Identity(str(user.id), getattr(user, 'display_name', None) or user.name, 'discord',
                        bool(getattr(user, 'bot', False)), principal_key=key,
                        aliases=(user.name,), permissions=frozenset(permissions))

    # ------------------------------------------------------------------ #
    # Internal helpers                                                     #
    # ------------------------------------------------------------------ #

    async def _get_channel(self, channel_id: str):
        cid = int(channel_id)
        ch = self._bot.get_channel(cid)
        if ch is None:
            ch = await self._bot.fetch_channel(cid)
        return ch

    # ------------------------------------------------------------------ #
    # Normalisation — discord.Message → NormalizedMessage                 #
    # ------------------------------------------------------------------ #

    async def normalize(
        self,
        message: discord.Message,
        is_command: bool = False,
    ) -> NormalizedMessage:
        """
        Convert a raw Discord message into a NormalizedMessage.

        Handles bot-mention stripping, reply-chain resolution, and
        attachment wrapping.  Replaces ``extract_content_and_reply``.
        """
        is_dm = isinstance(message.channel, discord.DMChannel)
        channel_name = message.channel.name if hasattr(message.channel, "name") else "DM"
        guild_name = message.guild.name if message.guild else None

        # Strip bot mention from content
        if is_command:
            parts = message.content.split(maxsplit=1)
            content = parts[1] if len(parts) > 1 else ""
        elif message.guild and message.guild.me:
            content = (
                message.content
                .replace(f"<@!{message.guild.me.id}>", "")
                .replace(f"<@{message.guild.me.id}>", "")
                .strip()
            )
        else:
            content = message.content.strip()

        # Resolve reply chain
        reply_to: Optional[NormalizedMessage] = None
        if message.reference and not is_command:
            try:
                original = await message.channel.fetch_message(
                    message.reference.message_id
                )
                original_content = original.content.strip()
                for m in original.mentions:
                    original_content = (
                        original_content
                        .replace(f"<@{m.id}>", f"@{m.name}")
                        .replace(f"<@!{m.id}>", f"@{m.name}")
                    )
                for ch in original.channel_mentions:
                    original_content = original_content.replace(
                        f"<#{ch.id}>", f"#{ch.name}"
                    )

                reply_attachments = []
                for att in original.attachments:
                    ext = os.path.splitext(att.filename.lower())[1]
                    allowed = (
                        config.files.allowed_extensions
                        | config.files.allowed_image_extensions
                        | config.files.allowed_audio_extensions
                        | config.files.allowed_video_extensions
                        | config.files.allowed_document_extensions
                    )
                    if ext in allowed or (att.content_type and att.content_type.startswith("image/")):
                        reply_attachments.append(self._wrap_attachment(att))

                reply_to = NormalizedMessage(
                    id=str(original.id),
                    content=original_content,
                    author_id=str(original.author.id),
                    author_name=original.author.name,
                    channel_id=str(original.channel.id),
                    channel_name=channel_name,
                    guild_name=guild_name,
                    is_dm=is_dm,
                    mentions_bot=False,
                    attachments=reply_attachments,
                    raw=original,
                    actor=self.identity(original.author),
                    author_is_bot=bool(original.author.bot),
                    platform='discord',
                    mentioned_ids=[str(user.id) for user in original.mentions],
                    targets=[self.identity(user) for user in original.mentions],
                    workspace_id=str(original.guild.id) if original.guild else None,
                    created_at=original.created_at,
                )

                # Augment content to give the LLM reply context (preserves
                # the same string the old extract_content_and_reply produced)
                if original_content:
                    content = PROMPTS.reply_context.format(
                        author=message.author.name,
                        original_author=original.author.name,
                        original_content=original_content,
                        content=content,
                    )
            except (discord.NotFound, discord.Forbidden):
                pass

        # Wrap attachments
        attachments = [self._wrap_attachment(a) for a in message.attachments]

        mentions_bot = (
            is_dm
            or (message.guild and self._bot.user in message.mentions)
            or (
                message.guild
                and any(r in message.guild.me.roles for r in message.role_mentions)
            )
        )

        return NormalizedMessage(
            id=str(message.id),
            content=content,
            author_id=str(message.author.id),
            author_name=message.author.name,
            channel_id=str(message.channel.id),
            channel_name=channel_name,
            guild_name=guild_name,
            is_dm=is_dm,
            mentions_bot=mentions_bot,
            attachments=attachments,
            reply_to=reply_to,
            raw=message,
            actor=self.identity(message.author),
            author_is_bot=bool(message.author.bot),
            mentioned_ids=[str(user.id) for user in message.mentions],
            targets=[self.identity(user) for user in message.mentions] + ([reply_to.actor] if reply_to else []),
            platform='discord',
            turn_id=str(uuid.uuid4()),
            workspace_id=str(message.guild.id) if message.guild else None,
            created_at=message.created_at,
            root_id=str(message.id),
        )

    def _wrap_attachment(self, att: discord.Attachment) -> NormalizedAttachment:
        return NormalizedAttachment(
            source_url=att.url,
            filename=att.filename,
            content_type=att.content_type or "",
            size=att.size,
            _fetch=att.read,
        )

    # ------------------------------------------------------------------ #
    # PlatformAdapter — outbound                                           #
    # ------------------------------------------------------------------ #

    async def send(self, channel_id: str, text: str) -> None:
        """Send text to a Discord channel, chunking at 1800 chars."""
        channel = await self._get_channel(channel_id)
        return await _send_chunked(channel, text, logger=self._bot.logger)

    async def deliver(self, output: Output) -> DeliveryReceipt:
        if output.visibility == 'private':
            if not output.recipient_id:
                raise ValueError('Private delivery requires an explicit recipient')
            user = self._bot.get_user(int(output.recipient_id)) or await self._bot.fetch_user(int(output.recipient_id))
            channel = await user.create_dm()
        else:
            channel = await self._get_channel(output.channel_id)
        ids = []
        if output.text:
            ids.extend(await _send_chunked(channel, output.text, logger=self._bot.logger, reply_to_id=output.reply_to_id))
        for artifact in output.artifacts:
            message = await channel.send(file=discord.File(io.BytesIO(artifact.data), filename=artifact.filename))
            ids.append(str(message.id))
        return DeliveryReceipt(str(channel.id), tuple(ids), idempotency_key=output.idempotency_key, platform='discord')

    async def edit_delivery(self, receipt, text):
        if len(receipt.message_ids) != 1:
            raise ValueError('Editing requires a single-message receipt')
        channel = await self._get_channel(receipt.channel_id)
        message = await channel.fetch_message(int(receipt.message_ids[0]))
        await message.edit(content=text)
        return receipt

    async def delete_delivery(self, receipt):
        channel = await self._get_channel(receipt.channel_id)
        for message_id in receipt.message_ids:
            message = await channel.fetch_message(int(message_id))
            await message.delete()

    @asynccontextmanager
    async def thinking(self, channel_id: str):
        """Show Discord typing indicator while the agent is working."""
        try:
            channel = await self._get_channel(channel_id)
        except Exception:
            yield
            return
        task = asyncio.create_task(_maintain_typing(channel))
        try:
            yield
        finally:
            task.cancel()
            try:
                await task
            except asyncio.CancelledError:
                pass

    # ------------------------------------------------------------------ #
    # PlatformAdapter — inbound / history                                  #
    # ------------------------------------------------------------------ #

    async def fetch_history(
        self, channel_id: str, limit: int, skip_id: str | None = None
    ) -> Tuple[list, dict]:
        channel = await self._get_channel(channel_id)
        return await fetch_history_with_reactions(
            channel, limit, skip_id=int(skip_id) if skip_id else None
        )

    # ------------------------------------------------------------------ #
    # PlatformAdapter — formatting                                         #
    # ------------------------------------------------------------------ #

    def format_context_header(self, msg: NormalizedMessage) -> str:
        if msg.is_dm:
            return PROMPTS.dm_context_header
        return PROMPTS.guild_context_header.format(guild_name=msg.guild_name, channel_name=msg.channel_name)

    def format_response(self, response: str, msg: NormalizedMessage) -> str:
        guild = msg.raw.guild if msg.raw else None
        return format_discord_mentions(
            response,
            guild,
            getattr(self._bot, "mentions_enabled", False),
            self._bot,
        )

    def sanitize_content(self, content: str, msg: NormalizedMessage) -> str:
        if not msg.raw:
            return content
        raw = msg.raw
        combined = (
            list(raw.mentions)
            + list(raw.channel_mentions)
            + list(raw.role_mentions)
        )
        return sanitize_mentions(content, combined)

    async def invoke_embedded_commands(
        self, response: str, msg: NormalizedMessage
    ) -> None:
        from interactions import CommandRequest, SurfaceRef, embedded_commands
        from agent_commands import execute_command
        from turns import identity_for
        from delivery import deliver
        agent = identity_for(self._bot)
        for index, command in enumerate(embedded_commands(response, self._bot.settings.commands.bot_action_commands)):
            parts = command.split(None, 1)
            request = CommandRequest(parts[0].casefold(), parts[1] if len(parts) > 1 else '', agent, agent,
                SurfaceRef(msg.channel_id, msg.channel_name, 'discord', msg.is_dm, msg.workspace_id, msg.guild_name),
                tuple(msg.targets), self_action=True)
            try:
                result = await execute_command(self._bot, request)
                await deliver(self._bot, self, Output(msg.channel_id, result.text, kind='command',
                    artifacts=result.artifacts, idempotency_key=f'discord:{msg.id}:self:{index}:{request.name}'))
            except (PermissionError, ValueError, RuntimeError) as exc:
                self._bot.logger.error(f'Self-action failed: {exc}')

    def interaction_delivery(self, interaction):
        return DiscordInteractionDelivery(interaction)


class DiscordInteractionDelivery:
    """Request-bound private reply transport, using the same output/receipt ABI."""
    capabilities = Capabilities(artifacts=True, private_delivery=True, delivery_ids=True)

    def __init__(self, interaction):
        self.interaction = interaction

    async def deliver(self, output: Output):
        interaction = self.interaction
        if not interaction.response.is_done():
            await interaction.response.defer(ephemeral=output.visibility == 'private')
        files = [discord.File(io.BytesIO(a.data), filename=a.filename) for a in output.artifacts]
        message = await interaction.followup.send(output.text, files=files,
            ephemeral=output.visibility == 'private', wait=True)
        return DeliveryReceipt(str(interaction.channel_id), (str(message.id),),
            idempotency_key=output.idempotency_key, platform='discord')


# ------------------------------------------------------------------ #
# Private helpers (used only by DiscordAdapter)                       #
# ------------------------------------------------------------------ #

async def _maintain_typing(channel) -> None:
    """Keep Discord typing indicator alive for up to 5 minutes."""
    try:
        async with channel.typing():
            await asyncio.sleep(300)
    except Exception:
        pass


async def _send_chunked(channel, text: str, max_length: int = 1800, logger=None, reply_to_id=None) -> list[str]:
    """
    Send a (possibly long) string to a Discord channel, splitting it into
    chunks that respect code blocks and XML-style tags.

    Extracted verbatim from discord_bot.send_long_message so that
    discord_bot.py can delegate to DiscordAdapter.send().
    """
    if not text:
        return

    segments = []
    lines = text.split("\n")
    current_segment: list[str] = []
    in_code_block = False
    tag_stack: list[str] = []

    for line in lines:
        if "```" in line:
            if not in_code_block:
                if current_segment:
                    segments.append(("\n".join(current_segment), False))
                    current_segment = []
                in_code_block = True
            else:
                in_code_block = False
                current_segment.append(line)
                segments.append(("\n".join(current_segment), True))
                current_segment = []
                continue
        if not in_code_block:
            opens = line.count("<")
            closes = line.count(">")
            if opens > closes:
                tag_stack.extend(["<"] * (opens - closes))
            elif closes > opens and tag_stack:
                tag_stack = tag_stack[: (opens - closes)]
            if tag_stack and not current_segment:
                if current_segment:
                    segments.append(("\n".join(current_segment), False))
                    current_segment = []
            elif (
                not tag_stack
                and current_segment
                and any("<" in s or ">" in s for s in current_segment)
            ):
                current_segment.append(line)
                segments.append(("\n".join(current_segment), True))
                current_segment = []
                continue
        current_segment.append(line)
    if current_segment:
        segments.append(("\n".join(current_segment), in_code_block or bool(tag_stack)))

    chunks: list[str] = []
    current_chunk: list[str] = []
    current_length = 0

    for content, is_wrapped in segments:
        if is_wrapped:
            if len(content) > max_length:
                if current_chunk:
                    chunks.append("\n".join(current_chunk))
                    current_chunk = []
                    current_length = 0
                if "\n" not in content:
                    remaining = content
                    while remaining:
                        chunk_size = max_length - 6
                        if remaining.startswith("```"):
                            chunk = remaining[:chunk_size] + "\n```"
                            remaining = "```\n" + remaining[chunk_size:] if remaining[chunk_size:] else ""
                        else:
                            chunk = remaining[:chunk_size]
                            remaining = remaining[chunk_size:]
                        chunks.append(chunk)
                else:
                    balanced = balance_wraps(content)
                    while balanced:
                        original_length = len(balanced)
                        split_point = balanced.rfind("\n", 0, max_length)
                        if split_point == -1:
                            split_point = max_length - 6
                        chunk = balanced[:split_point]
                        if "```" in chunk and chunk.count("```") % 2 != 0:
                            chunk += "\n```"
                        chunks.append(chunk)
                        balanced = balanced[split_point:].lstrip()
                        if len(balanced) >= original_length:
                            chunks.append(balanced[: max_length - 6])
                            balanced = balanced[max_length - 6:].lstrip()
                        if len(balanced) < 6:
                            if balanced:
                                chunks.append(balanced)
                            break
                        if "```" in chunk and chunk.endswith("```") and balanced:
                            balanced = "```\n" + balanced
            else:
                if current_length + len(content) + 1 > max_length:
                    chunks.append("\n".join(current_chunk))
                    current_chunk = [content]
                    current_length = len(content)
                else:
                    current_chunk.append(content)
                    current_length += len(content) + 1
        else:
            for line in content.split("\n"):
                while len(line) > max_length:
                    if current_chunk:
                        chunks.append("\n".join(current_chunk))
                        current_chunk = []
                    chunks.append(line[:max_length])
                    line = line[max_length:]
                    current_length = 0
                if current_length + len(line) + 1 > max_length:
                    chunks.append("\n".join(current_chunk))
                    current_chunk = [line]
                    current_length = len(line)
                else:
                    current_chunk.append(line)
                    current_length += len(line) + 1
    if current_chunk:
        chunks.append("\n".join(current_chunk))

    sent_ids = []
    for chunk in chunks:
        if not chunk.strip():
            continue
        max_retries = 3
        retry_count = 0
        base_delay = 0.5
        while retry_count < max_retries:
            try:
                kwargs = {}
                if reply_to_id and not sent_ids:
                    kwargs['reference'] = discord.MessageReference(message_id=int(reply_to_id), channel_id=channel.id)
                message = await channel.send(chunk.strip(), **kwargs)
                sent_ids.append(str(message.id))
                await asyncio.sleep(0.1)
                break
            except discord.HTTPException as e:
                if e.status == 429:
                    retry_count += 1
                    if retry_count == max_retries:
                        if logger:
                            logger.error("Max retries reached for message chunk.")
                        raise
                    retry_after = getattr(e, "retry_after", base_delay * (2 ** retry_count))
                    if logger:
                        logger.warning(
                            f"Rate limited. Waiting {retry_after:.2f}s before retry "
                            f"{retry_count}/{max_retries}"
                        )
                    await asyncio.sleep(retry_after)
                else:
                    if logger:
                        logger.error(f"Error sending message chunk: {str(e)}")
                    raise
    return sent_ids
