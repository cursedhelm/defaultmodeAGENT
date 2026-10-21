"""Discord SDK history is normalized at the transport boundary."""
from .base import HistoryMessage
from interactions import Identity, Reaction
from agent.discord.discord_utils import sanitize_mentions


async def fetch_history_with_reactions(channel, limit, skip_id=None):
    messages = []
    async for message in channel.history(limit=limit):
        if skip_id is not None and str(message.id) == str(skip_id):
            continue
        mentions = list(message.mentions) + list(message.channel_mentions) + list(message.role_mentions)
        reactions = []
        for reaction in getattr(message, 'reactions', ()):
            users = tuple([Identity(str(user.id), user.name, 'discord', bool(user.bot)) async for user in reaction.users()])
            reactions.append(Reaction(str(reaction.emoji), users))
        messages.append(HistoryMessage(str(message.id), sanitize_mentions(message.content, mentions),
            message.author.name, message.created_at, str(message.author.id), tuple(reactions),
            tuple(Identity(str(target.id), target.name, 'discord') for target in mentions)))
    return messages, {}
