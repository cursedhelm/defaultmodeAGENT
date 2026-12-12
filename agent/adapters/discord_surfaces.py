"""Discord implementation of the proactive-surface port."""
from __future__ import annotations
import re
import discord
from interactions import Identity, SurfaceRef, Output
from .discord_adapter import DiscordAdapter


class DiscordSurfaces:
    def __init__(self, bot):
        self.bot = bot
        self.adapter = getattr(bot, '_adapter', None) or DiscordAdapter(bot)

    def surface(self, surface_id):
        if not str(surface_id).isdigit():  # another host's surface (e.g. tui:room:…) in the shared engagement log
            return None
        channel = self.bot.get_channel(int(surface_id))
        if channel is None or not isinstance(channel, (discord.TextChannel, discord.DMChannel, discord.Thread)):
            return None
        guild = getattr(channel, 'guild', None)
        if guild and getattr(guild, 'me', None):
            permissions = channel.permissions_for(guild.me)
            can_send = permissions.send_messages_in_threads if isinstance(channel, discord.Thread) else permissions.send_messages
            if not (permissions.view_channel and permissions.read_message_history and can_send):
                return None
        return SurfaceRef(str(channel.id), getattr(channel, 'name', 'DM'), 'discord', guild is None,
                          str(guild.id) if guild else None, guild.name if guild else None)

    async def normalized_history(self, surface, limit):
        if self.surface(surface.id) is None:
            raise PermissionError('Surface is no longer accessible')
        return await self.adapter.fetch_history(surface.id, limit)

    async def history(self, surface, limit):
        messages, _ = await self.normalized_history(surface, limit)
        agent_id = str(getattr(self.bot, 'agent_id', getattr(getattr(self.bot, 'user', None), 'id', '')))
        return [f'@{msg.author_name}: {msg.content}' for msg in reversed(messages)
                if msg.author_id != agent_id and msg.content.strip()]

    async def related_users(self, source_user_id, memory):
        users = {}
        bot_id = str(getattr(self.bot, 'agent_id', getattr(getattr(self.bot, 'user', None), 'id', '')))
        if source_user_id and str(source_user_id) != bot_id:
            try:
                user = await self.bot.fetch_user(int(source_user_id))
                users[str(user.id)] = self.adapter.identity(user)
            except (ValueError, discord.HTTPException):
                pass
        names = {name.casefold() for name in re.findall(r'@([\w.\-]+)', memory)}
        for member in getattr(self.bot, 'get_all_members', lambda: ())():
            if str(member.id) != bot_id and names.intersection({member.name.casefold(), member.display_name.casefold()}):
                users[str(member.id)] = self.adapter.identity(member)
        return users

    def format_response(self, surface, content):
        from agent.discord.discord_utils import format_discord_mentions
        channel = self.bot.get_channel(int(surface.id))
        return format_discord_mentions(content, getattr(channel, 'guild', None),
            getattr(self.bot, 'mentions_enabled', False), self.bot)

    async def send(self, surface, content):
        if self.surface(surface.id) is None:
            raise PermissionError('Surface is no longer accessible')
        return await self.adapter.deliver(Output(surface.id, self.format_response(surface, content)))

    async def message_user(self, user: Identity, content):
        if user.is_bot:
            raise PermissionError('Private proactive outreach requires a human')
        # Same DM formatting as a reply in a DM (guild=None): @handles become plain names.
        from agent.discord.discord_utils import format_discord_mentions
        content = format_discord_mentions(content, None, getattr(self.bot, 'mentions_enabled', False), self.bot)
        return await self.adapter.deliver(Output('', content, visibility='private', recipient_id=user.id))

    def thinking(self, surface):
        return self.adapter.thinking(surface.id)
