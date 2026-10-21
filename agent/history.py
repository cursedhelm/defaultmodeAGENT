"""History normalization compatibility without depending on a platform SDK."""
from adapters.base import HistoryMessage
from interactions import Identity


def normalized_history_message(message):
    if isinstance(message, HistoryMessage):
        return message
    # Legacy callers can supply structural history objects during migration.
    content = message.content
    mentions = []
    for attr, prefix in (('mentions', '@'), ('role_mentions', '@'), ('channel_mentions', '#')):
        for target in getattr(message, attr, ()):
            mentions.append(Identity(str(target.id), target.name, 'legacy'))
            tokens = (f'<#{target.id}>',) if prefix == '#' else (f'<@{target.id}>', f'<@!{target.id}>', f'<@&{target.id}>')
            for token in tokens:
                content = content.replace(token, prefix + target.name)
    return HistoryMessage(str(message.id), content, message.author.name, message.created_at,
                          str(getattr(message.author, 'id', '')), mentions=tuple(mentions))
