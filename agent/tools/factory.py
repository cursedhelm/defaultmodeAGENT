"""One foreground/background domain-tool binding for all hosts."""
from interactions import Identity
from tools.todos.models import Principal, TodoRequestContext
from tools.todos.toolset import build_todo_tool_bundle
from tools.bookshelf.toolset import build_bookshelf_tool_bundle
from tools.bundle import merge_tool_bundles


def principal(identity: Identity) -> Principal:
    return Principal(key=identity.key, display_name=identity.name, is_bot=identity.is_bot)


def known_targets(identities):
    result = {}
    for identity in identities:
        value = principal(identity)
        for key in (identity.id, identity.key, identity.name, *identity.aliases):
            result[key] = result[key.casefold()] = value
    return result


def todo_context(agent: Identity, actor: Identity, targets, *, surface=None, source='agent_tool', manager=False):
    return TodoRequestContext(actor=principal(actor), agent=principal(agent), known_targets=known_targets(targets),
        guild_id=surface.workspace_id if surface else None, channel_id=surface.id if surface else None,
        is_manager=manager, source=source)


def background_tools(runtime, related):
    from turns import identity_for
    agent = identity_for(runtime)
    context = todo_context(agent, agent, related.values(), source='spike')
    return merge_tool_bundles(
        build_todo_tool_bundle(runtime.todo_service, context) if getattr(runtime, 'todo_service', None) else None,
        build_bookshelf_tool_bundle(runtime.bookshelf_service, runtime.reader_id) if getattr(runtime, 'bookshelf_service', None) else None)


async def foreground_tools(runtime, message):
    from turns import identity_for
    from interactions import SurfaceRef
    agent = identity_for(runtime)
    actor = message.actor or Identity(message.author_id, message.author_name, message.platform or 'local', message.author_is_bot)
    targets = list(message.targets)
    if message.reply_to and message.reply_to.actor:
        targets.append(message.reply_to.actor)
    surface = SurfaceRef(message.channel_id, message.channel_name, message.platform, message.is_dm, message.workspace_id, message.guild_name)
    context = todo_context(agent, actor, targets, surface=surface,
        manager=not actor.is_bot and ('manager' in actor.permissions or 'admin' in actor.permissions))
    files = {}
    bookshelf = getattr(runtime, 'bookshelf_service', None)
    if bookshelf:
        settings = runtime.settings.bookshelf
        for attachment in list(message.attachments) + (message.reply_to.attachments if message.reply_to else []):
            if attachment.filename.lower().endswith(('.pdf', '.epub')) and attachment.size <= settings.max_file_bytes:
                files[attachment.filename] = await attachment.read()
    todos = getattr(runtime, 'todo_service', None)
    return merge_tool_bundles(build_todo_tool_bundle(todos, context) if todos else None,
        build_bookshelf_tool_bundle(bookshelf, runtime.reader_id, files) if bookshelf else None)
