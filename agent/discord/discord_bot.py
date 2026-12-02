# Direct script launches need both the project and legacy agent module roots.
# Keep this folder off sys.path so it cannot shadow the discord.py SDK.
import sys
from pathlib import Path

if __package__ in (None, ""):
    sys.path[:] = [entry for entry in sys.path
                   if Path(entry or '.').resolve() != Path(__file__).resolve().parent]
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

#discord
import discord
from discord import app_commands
from discord.ext import commands
# standard libraries
import asyncio
import os
import yaml
from datetime import datetime
import argparse
import re
import importlib.util
import sys
import traceback
# import tools
from tools.discordGITHUB import GitHubRepo, RepoIndex
from tools.todos.factory import create_todo_service
from tools.todos.migration import migrate_todont_directory
from tools.todos.discord_commands import register_todo_commands
from tools.bookshelf.factory import create_bookshelf_service
# import memory module
from dmn.memory import UserMemoryIndex, CacheManager
from dmn.defaultmode import DMNProcessor
from tools.bookshelf.reading import ReadingProcessor
from temporality import TemporalParser
# Discord Format Handling
from dmn.attention import check_attention_triggers_fuzzy, snapshot_theme_cache
from dmn.viz_live import VizLiveServer, make_live_payload
# Action generation
from dmn.spike import SpikeProcessor
from agent.discord.discord_api_worker import DiscordAPIWorker
# Configuration imports
from bot_config import (
    config,
    init_logging,
    apply_overrides,
)
# libraries logging import for jsonl, sqlite and info logging
from logger.logger import BotLogger

init_logging()


# Access config values
DEFAULT_AMYGDALA_RESPONSE = config.persona.default_amygdala_response
DISCORD_BOT_MANAGER_ROLE = config.discord.bot_manager_role

# Attention system control

def log_event(data, bot_id=None):
    """Compatibility facade: persist an event to this bot's SQL database.
    
    Args:
        data (dict): Data to log
        bot_id (str, optional): Bot identifier for log filename. If None, uses current bot's name.
    """
    logger = getattr(bot, "logger", None) if bot is not None else None
    (logger or BotLogger(bot_id or "default")).log(data)


class CustomHelpCommand(commands.HelpCommand):
    async def send_bot_help(self, mapping):
        bot = self.context.bot
        is_self = self.context.author.id == bot.user.id
        
        is_manager = False
        if not is_self:
            try:
                if isinstance(self.context.channel, discord.DMChannel):
                    for guild in bot.guilds:
                        member = guild.get_member(self.context.author.id)
                        if member and (member.guild_permissions.administrator or member.guild_permissions.manage_guild or any(role.name == DISCORD_BOT_MANAGER_ROLE for role in member.roles)):
                            is_manager = True
                            break
                elif self.context.guild:
                    member = self.context.guild.get_member(self.context.author.id)
                    if member:
                        is_manager = (member.guild_permissions.administrator or member.guild_permissions.manage_guild or any(role.name == DISCORD_BOT_MANAGER_ROLE for role in member.roles))
            except (AttributeError, TypeError):
                pass
        
        lines = [f"**{bot.user.name}**"]
        
        if is_self or is_manager:
            status = f"api={bot.api.api_type} model={bot.api.model_name} persona={bot.amygdala_response}%"
            toggles = []
            if getattr(bot, 'github_enabled', False): toggles.append("github")
            if bot.dmn_processor.enabled: toggles.append("dmn")
            if getattr(bot, 'spike_processor', None) and bot.spike_processor.enabled: toggles.append("spike")
            if getattr(bot, 'processing_enabled', True): toggles.append("processing")
            if getattr(bot, 'mentions_enabled', False): toggles.append("mentions")
            if getattr(bot, 'attention_enabled', True): toggles.append("attention")
            status += f" [{'+'.join(toggles) if toggles else 'none'}]"
            lines.append(status)
        
        lines.append("")
        
        for cog, cog_commands in mapping.items():
            try:
                filtered = await self.filter_commands(cog_commands, sort=True)
            except Exception:
                filtered = list(cog_commands) if cog_commands else []
            for cmd in filtered:
                if is_self and cmd.name not in config.commands.bot_action_commands:
                    continue
                if not cmd.hidden or is_manager or is_self:
                    sig = f"!{cmd.name}"
                    for param in cmd.clean_params.values():
                        if param.default == param.empty:
                            sig += f" <{param.name}>"
                        else:
                            sig += f" [{param.name}]"
                    desc = cmd.help.split('\n')[0] if cmd.help else ""
                    if len(desc) > 128:
                        desc = desc[:125] + "..."
                    lines.append(f"`{sig}` {desc}")
        
        await self.get_destination().send('\n'.join(lines))
    
    async def send_command_help(self, command):
        sig = f"!{command.name}"
        for param in command.clean_params.values():
            if param.default == param.empty:
                sig += f" <{param.name}>"
            else:
                sig += f" [{param.name}]"
        lines = [f"**{command.name}**", f"`{sig}`", command.help or "No description."]
        if command.aliases:
            lines.append(f"aliases: {', '.join(command.aliases)}")
        await self.get_destination().send('\n'.join(lines))
def load_private_api_client(bot_id: str, args):
    """
    Return an independent copy of api_client (api object + helpers)
    without touching the original module.
    """
    module_name = f"api_client_{bot_id}"
    if module_name in sys.modules:               # already loaded?
        return sys.modules[module_name]          # reuse

    spec = importlib.util.find_spec("api_client")
    if spec is None:
        raise ImportError("Could not locate api_client.py")

    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    sys.modules[module_name] = mod

    mod.initialize_api_client(args)

    return mod
    
async def dynamic_prefix(bot, message):
    if isinstance(message.channel, discord.DMChannel):
        return ['!']
    if not message.guild or not message.guild.me:
        return ['!']
    tokens = [f'<@{bot.user.id}>', f'<@!{bot.user.id}>'] + [f'<@&{r.id}>' for r in message.guild.me.roles]
    prefixes = []
    for t in tokens:
        prefixes.append(f'{t}!')
        prefixes.append(f'{t} !')
    return prefixes

def setup_bot(prompt_path=None, bot_id=None):
    """Initialize the Discord bot with specified configuration."""
    intents = discord.Intents.default()
    intents.message_content = True
    intents.members = True
    help_command = CustomHelpCommand()
    
    bot = commands.Bot(
        command_prefix=dynamic_prefix,
        intents=intents,
        status=discord.Status.online,
        help_command=help_command
    )
    # Initialize central logger for this bot instance
    bot.logger = BotLogger(bot_id if bot_id else "default")
    # Create base cache directory for this bot
    bot_cache_dir = bot_id if bot_id else "default"
    from pathlib import Path
    from runtime_lease import RuntimeLease
    bot.runtime_lease = RuntimeLease(Path('cache') / bot_cache_dir / 'runtime.lock')
    # Initialize with specific cache types under the bot's directory
    memory_index = UserMemoryIndex(f'{bot_cache_dir}/memory_index', logger=bot.logger)
    repo_index = RepoIndex(bot_id)
    bot.cache = CacheManager(bot_id or "default")

    
    # Initialize GitHub repository with validation
    try:
        if bot_id:
            github_token = os.getenv(f'GITHUB_TOKEN_{bot_id.upper()}')
            github_repo_name = config.api.github_repo
            bot.logger.info(f"Attempting GitHub init with token env: GITHUB_TOKEN_{bot_id.upper()}")
        else:
            github_token = os.getenv('GITHUB_TOKEN')
            github_repo_name = config.api.github_repo
            bot.logger.info("Attempting GitHub init with default token env")

        if not github_token or not github_repo_name:
            bot.github_enabled = False
            github_repo = None
            bot.logger.warning(f"GitHub credentials not found for bot {bot_id or 'default'}. Required token and api.github_repo: " +
                          f"GITHUB_TOKEN_{bot_id.upper() if bot_id else ''}, " +
                          "api.github_repo")
        else:
            github_repo = GitHubRepo(github_token, github_repo_name)
            github_repo.repo.get_contents('/')
            bot.github_enabled = True
            bot.github_repo = github_repo
            bot.logger.info(f"GitHub integration enabled for repository: {github_repo_name}")
    except Exception as e:
        bot.github_enabled = False
        github_repo = None
        bot.logger.warning(f"GitHub initialization failed for bot {bot_id or 'default'}: {str(e)}. GitHub features will be disabled.")

    try:
        with open(os.path.join(prompt_path, 'prompt_formats.yaml'), 'r', encoding='utf-8') as file:
            prompt_formats = yaml.safe_load(file)
        
        with open(os.path.join(prompt_path, 'system_prompts.yaml'), 'r', encoding='utf-8') as file:
            system_prompts = yaml.safe_load(file)
    except Exception as e:
        bot.logger.error(f"Error loading prompt files from {prompt_path}: {str(e)}")
        raise

    bot.amygdala_response = DEFAULT_AMYGDALA_RESPONSE

    bot.memory_index = memory_index
    bot.prompt_formats = prompt_formats
    bot.system_prompts = system_prompts
    bot.temporal_parser = TemporalParser()
    bot.processing_enabled = True
    bot.mentions_enabled = False
    bot.attention_enabled = True
    bot._slash_commands_synced = False
    bot.todo_service = None
    bot.bookshelf_service = None
    bot.reading_processor = None


    async def _build_tools_for_message(msg):
        from tools.factory import foreground_tools
        return await foreground_tools(bot, msg)

    def _reader_id(runtime_bot):
        return str(getattr(runtime_bot, 'reader_id', None) or getattr(runtime_bot, 'agent_name', None) or bot_id or 'default')

    bot.build_tools_for_message = _build_tools_for_message
    if config.todo.enabled:
        register_todo_commands(bot, config)

    # AgentRuntime helpers — satisfy runtime.AgentRuntime protocol
    async def _resolve_user(user_id: str) -> str:
        try:
            user = await bot.fetch_user(int(user_id))
            return user.name if user else f"User({user_id})"
        except Exception:
            return f"User({user_id})"
    bot.resolve_user = _resolve_user

    # Build the DiscordAdapter now; agent_id/agent_name set after on_ready
    from adapters.discord_adapter import DiscordAdapter
    bot._adapter = DiscordAdapter(bot)

    from bot_config import _default_config
    from turns import coordinator_for
    from adapters.discord_surfaces import DiscordSurfaces
    from tools.factory import background_tools
    from interactions import CommandRequest, SurfaceRef, Output
    from agent_commands import execute_command as execute_shared, COMMANDS
    from delivery import DeliveryLedger, deliver
    bot.settings = _default_config
    bot.reader_id = _reader_id(bot)
    bot.repo_index = repo_index
    bot.surface_gateway = DiscordSurfaces(bot)
    def _attach_bridge(bridge):
        bridge.register('discord', bot, bot._adapter)
        bot.bridge = bridge
    bot.attach_bridge = _attach_bridge
    bot.track_task = coordinator_for(bot).track_task
    bot.build_background_tools = lambda related: background_tools(bot, related)
    bot.set_processing_enabled = lambda enabled: setattr(bot, 'processing_enabled', bool(enabled))
    bot.delivery_ledger = DeliveryLedger(Path(config.logging.base_log_dir) / bot_cache_dir / 'deliveries.sqlite3')

    async def _set_background(which, enabled):
        processor = getattr(bot, 'dmn_processor' if which == 'dmn' else 'reading_processor', None)
        if processor is None:
            raise RuntimeError(f'{which} is unavailable')
        await (processor.start() if enabled else processor.stop())
    bot.set_background = _set_background

    def _can_read_surface(actor, surface):
        channel = bot.get_channel(int(surface.id))
        guild = getattr(channel, 'guild', None)
        if guild is None:
            return str(getattr(getattr(channel, 'recipient', None), 'id', '')) == actor.id
        member = guild.get_member(int(actor.id))
        permissions = channel.permissions_for(member) if member else None
        return bool(permissions and permissions.view_channel and permissions.read_message_history)
    bot.can_read_surface = _can_read_surface

    def _command_request(actor, channel, name, tail, targets=(), *, self_action=False):
        from turns import identity_for
        guild = getattr(channel, 'guild', None)
        return CommandRequest(name, tail, bot._adapter.identity(actor), identity_for(bot),
            SurfaceRef(str(channel.id), getattr(channel, 'name', 'DM'), 'discord', guild is None,
                       str(guild.id) if guild else None, guild.name if guild else None), tuple(targets),
            self_action=self_action, source='discord')

    async def _dispatch_ctx(ctx, name, tail):
        targets = [bot._adapter.identity(user) for user in getattr(ctx.message, 'mentions', ())]
        request = _command_request(ctx.author, ctx.channel, name, tail, targets,
            self_action=bool(ctx.author.bot))
        try:
            response = await execute_shared(bot, request)
            await deliver(bot, bot._adapter, Output(str(ctx.channel.id), response.text,
                kind='command', visibility=response.visibility,
                recipient_id=str(ctx.author.id) if response.visibility == 'private' else None,
                artifacts=response.artifacts, idempotency_key=f'discord:{ctx.message.id}:command:{name}'))
        except (PermissionError, ValueError, RuntimeError) as exc:
            await bot._adapter.deliver(Output(str(ctx.channel.id), f'Command error: {exc}', kind='error'))

    async def _dispatch_interaction(interaction, name, tail):
        if not interaction.response.is_done():
            await interaction.response.defer(ephemeral=True)
        targets = [bot._adapter.identity(user) for uid in re.findall(r'<@!?(\d+)>', tail)
                   if (user := bot.get_user(int(uid))) is not None]
        request = _command_request(interaction.user, interaction.channel, name, tail, targets)
        try:
            async with coordinator_for(bot).turn(f'interaction:{interaction.id}',
                {'platform': 'discord', 'channel_id': str(interaction.channel_id),
                 'turn_id': str(interaction.id)}) as admitted:
                if not admitted:
                    return
                response = await execute_shared(bot, request)
                await deliver(bot, bot._adapter.interaction_delivery(interaction),
                    Output(str(interaction.channel_id), response.text, kind='command', visibility='private',
                        artifacts=response.artifacts, idempotency_key=f'discord:interaction:{interaction.id}'))
        except (PermissionError, ValueError, RuntimeError, TimeoutError) as exc:
            await interaction.followup.send(f'Command error: {exc}', ephemeral=True)

    original_close = bot.close
    async def _close_interactions():
        if getattr(bot, 'theme_worker', None):
            await bot.theme_worker.stop()
        for name in ('dmn_processor', 'reading_processor'):
            processor = getattr(bot, name, None)
            if processor:
                await processor.stop()
        if getattr(bot, 'self_service', None):
            await bot.self_service.stop()
        await coordinator_for(bot).close()
        await original_close()
    bot.close = _close_interactions

    @bot.event
    async def on_ready():
        bot.logger.info(f'Logged in as {bot.user.name} (ID: {bot.user.id})')
        from themer.background import start_theme_worker
        start_theme_worker(bot, memory_index)

        # Wire AgentRuntime identity properties now that user is known
        bot.agent_id = str(bot.user.id)
        bot.agent_name = bot.user.name
        bot.identity = bot._adapter.identity(bot.user)
        await bot.self_service.start()

        bot.dmn_processor.logger = bot.logger
        async def _start_spike_and_dmn():
            if bot.spike_processor is not None:
                await bot.spike_processor.initialize()
            await bot.dmn_processor.start()
            bot.logger.info('DMN processor started')
        bot.track_task(bot.loop.create_task(_start_spike_and_dmn()))
        if bot.reading_processor is not None:
            bot.reading_processor.logger = bot.logger
            bot.track_task(bot.loop.create_task(bot.reading_processor.start()))
            bot.logger.info('READER processor starting')

        if config.discord.sync_slash_commands and not bot._slash_commands_synced:
            try:
                if config.discord.slash_guild_id:
                    guild = discord.Object(id=int(config.discord.slash_guild_id))
                    bot.tree.copy_global_to(guild=guild)
                    synced = await bot.tree.sync(guild=guild)
                    bot.logger.info(f"Synced {len(synced)} slash commands to guild {config.discord.slash_guild_id}")
                elif config.discord.global_slash_commands:
                    synced = await bot.tree.sync()
                    bot.logger.info(f"Synced {len(synced)} global slash commands")
                else:
                    total_synced = 0
                    for guild in bot.guilds:
                        bot.tree.copy_global_to(guild=guild)
                        synced = await bot.tree.sync(guild=guild)
                        total_synced += len(synced)
                        bot.logger.info(f"Synced {len(synced)} slash commands to guild {guild.id} ({guild.name})")
                    bot.logger.info(f"Synced {total_synced} slash command registrations across {len(bot.guilds)} guilds")
                bot._slash_commands_synced = True
            except Exception as e:
                bot.logger.error(f"Slash command sync failed: {str(e)}")
                bot.logger.error(traceback.format_exc())

        log_event({
            'event': 'bot_ready',
            'timestamp': datetime.now().isoformat(),
            'bot_name': bot.user.name,
            'bot_id': bot.user.id
        }, bot_id=bot.user.name)

    @bot.event
    async def on_message(message):
        from interactions import should_respond, Output
        from turns import coordinator_for, TurnBusy
        if message.author == bot.user:
            return
        ctx = await bot.get_context(message)
        normalized = None
        if ctx.command is None:
            normalized = await bot._adapter.normalize(message)
            bridge = getattr(bot, 'bridge', None)
            if bridge:
                await bridge.forward(normalized)
            attention = False
            if bot.attention_enabled and not normalized.author_is_bot:
                attention = await asyncio.to_thread(check_attention_triggers_fuzzy,
                    message.content, system_prompts.get('attention_triggers', []),
                    memory_index=memory_index, user_id=normalized.author_id)
            if not should_respond(normalized, str(bot.user.id), attention=attention, enabled=bot.processing_enabled):
                return
        metadata = {'platform': 'discord', 'channel_id': str(message.channel.id),
                    'source_message_id': str(message.id), 'turn_id': str(message.id)}
        try:
            async with coordinator_for(bot).turn(str(message.id), metadata) as admitted:
                if not admitted:
                    return
                if ctx.command is not None:
                    await bot.invoke(ctx)
                else:
                    from agent_core import process_message
                    await process_message(normalized, bot._adapter, bot, memory_index,
                        prompt_formats, system_prompts, github_repo=github_repo)
        except (TurnBusy, TimeoutError) as exc:
            await bot._adapter.deliver(Output(str(message.channel.id), str(exc) or 'Interaction timed out', kind='status'))
        except Exception as exc:
            await bot._adapter.deliver(Output(str(message.channel.id), f'Error processing message: {exc}', kind='error'))
            bot.logger.error(traceback.format_exc())


    @bot.command(name='persona')
    @commands.check(lambda ctx: config.discord.has_command_permission('persona', ctx))
    async def set_amygdala_response(ctx, intensity: int=None):
        await _dispatch_ctx(ctx, 'persona', str(intensity) if intensity is not None else '')

    @bot.tree.command(name='persona', description='Set or view emotional intensity.')
    @app_commands.describe(intensity='Optional intensity from 0 to 100')
    @app_commands.rename(intensity='intensity')
    async def persona_slash(interaction: discord.Interaction, intensity: app_commands.Range[int, 0, 100]=None):
        await _dispatch_interaction(interaction, 'persona', str(intensity) if intensity is not None else '')

    @bot.command(name='think')
    @commands.check(lambda ctx: config.discord.has_command_permission('think', ctx))
    async def set_thinking(ctx, amount: str=None):
        await _dispatch_ctx(ctx, 'think', amount or '')

    @bot.tree.command(name='think', description='Set or view how much the model thinks before replying.')
    @app_commands.describe(level='default, none or a level', tokens='Token budget; overrides level')
    @app_commands.choices(level=[app_commands.Choice(name=value, value=value)
                                 for value in ('default', 'none', 'minimal', 'low', 'medium', 'high', 'max')])
    async def think_slash(interaction: discord.Interaction, level: app_commands.Choice[str]=None,
                          tokens: app_commands.Range[int, 1, 200000]=None):
        amount = str(tokens) if tokens is not None else (level.value if level else '')
        await _dispatch_interaction(interaction, 'think', amount)

    @bot.command(name='attention')
    @commands.check(lambda ctx: config.discord.has_command_permission('attention', ctx))
    async def toggle_attention(ctx, state: str=None):
        await _dispatch_ctx(ctx, 'attention', state or '')

    @bot.tree.command(name='attention', description='Control topic-based attention triggers.')
    @app_commands.describe(state='Show status or turn attention on/off')
    @app_commands.choices(state=[
        app_commands.Choice(name='status', value='status'),
        app_commands.Choice(name='on', value='on'),
        app_commands.Choice(name='off', value='off'),
    ])
    async def attention_slash(interaction: discord.Interaction, state: app_commands.Choice[str]=None):
        await _dispatch_interaction(interaction, 'attention', state.value if state else '')

    @bot.command(name='spike')
    @commands.check(lambda ctx: config.discord.has_command_permission('spike', ctx))
    async def spike_control(ctx, action: str=None):
        await _dispatch_ctx(ctx, 'spike', action or '')

    @bot.tree.command(name='spike', description='Control spike orphaned-memory outreach.')
    @app_commands.describe(action='Show status or turn spike on/off')
    @app_commands.choices(action=[
        app_commands.Choice(name='status', value='status'),
        app_commands.Choice(name='on', value='on'),
        app_commands.Choice(name='off', value='off'),
    ])
    async def spike_slash(interaction: discord.Interaction, action: app_commands.Choice[str]=None):
        await _dispatch_interaction(interaction, 'spike', action.value if action else '')

    @bot.command(name='add_memory')
    @commands.check(lambda ctx: config.discord.has_command_permission('add_memory', ctx))
    async def add_memory(ctx, *, memory_text):
        await _dispatch_ctx(ctx, 'add_memory', memory_text)

    @bot.command(name='clear_memories')
    @commands.check(lambda ctx: config.discord.has_command_permission('clear_memories', ctx))
    async def clear_memories(ctx, confirmation: str = None):
        await _dispatch_ctx(ctx, 'clear_memories', confirmation or '')

    @bot.command(name='summarize')
    @commands.check(lambda ctx: config.discord.has_command_permission('summarize', ctx))
    async def summarize(ctx, *, args=None):
        await _dispatch_ctx(ctx, 'summarize', args or '')

    @bot.command(name='index_repo')
    @commands.check(lambda ctx: config.discord.has_command_permission('index_repo', ctx))
    async def index_repo(ctx, option: str=None, branch: str='main'):
        await _dispatch_ctx(ctx, 'index_repo', ' '.join(value for value in (option, branch) if value))
                
    @bot.command(name='repo_file_chat')
    @commands.check(lambda ctx: config.discord.has_command_permission('repo_file_chat', ctx))
    async def repo_file_chat(ctx, *, input_text: str=None):
        await _dispatch_ctx(ctx, 'repo_file_chat', input_text or '')

    @bot.command(name='ask_repo')
    @commands.check(lambda ctx: isinstance(ctx.channel, discord.DMChannel) or ctx.author.guild_permissions.manage_messages)
    async def ask_repo(ctx, *, question: str=None):
        await _dispatch_ctx(ctx, 'ask_repo', question or '')

    @bot.command(name='search_memories')
    @commands.check(lambda ctx: config.discord.has_command_permission('search_memories', ctx))
    async def search_memories(ctx, *, query):
        await _dispatch_ctx(ctx, 'search_memories', query)

    @bot.command(name='dmn')
    @commands.check(lambda ctx: config.discord.has_command_permission('dmn', ctx))
    async def dmn_control(ctx, action: str=None):
        await _dispatch_ctx(ctx, 'dmn', action or '')

    @bot.command(name='reader')
    @commands.check(lambda ctx: config.discord.has_command_permission('reader', ctx))
    async def reader_control(ctx, action: str='status'):
        await _dispatch_ctx(ctx, 'reader', action or '')

    @bot.command(name='kill')
    @commands.check(lambda ctx: config.discord.has_command_permission('kill', ctx))
    async def kill_tasks(ctx):
        await _dispatch_ctx(ctx, 'kill', '')

    @bot.command(name='resume')
    @commands.check(lambda ctx: config.discord.has_command_permission('resume', ctx))
    async def resume_tasks(ctx):
        await _dispatch_ctx(ctx, 'resume', '')

    @bot.command(name='mentions')
    @commands.check(lambda ctx: config.discord.has_command_permission('mentions', ctx))
    async def toggle_mentions(ctx, state: str=None):
        await _dispatch_ctx(ctx, 'mentions', state or '')

    @bot.tree.command(name='mentions', description='Control username-to-mention conversion.')
    @app_commands.describe(state='Show status or turn mention conversion on/off')
    @app_commands.choices(state=[
        app_commands.Choice(name='status', value='status'),
        app_commands.Choice(name='on', value='on'),
        app_commands.Choice(name='off', value='off'),
    ])
    async def mentions_slash(interaction: discord.Interaction, state: app_commands.Choice[str]=None):
        await _dispatch_interaction(interaction, 'mentions', state.value if state else '')

    @bot.command(name='get_logs')
    @commands.check(lambda ctx: config.discord.has_command_permission('get_logs', ctx))
    async def get_logs(ctx, source: str='all'):
        await _dispatch_ctx(ctx, 'get_logs', source)

    @bot.command(name='reranking')
    @commands.check(lambda ctx: config.discord.has_command_permission('reranking', ctx))
    async def toggle_reranking(ctx, setting: str=None):
        await _dispatch_ctx(ctx, 'reranking', setting or '')

    @bot.tree.command(name='reranking', description='Control hippocampus memory reranking.')
    @app_commands.describe(setting='Show status or turn reranking on/off')
    @app_commands.choices(setting=[
        app_commands.Choice(name='status', value='status'),
        app_commands.Choice(name='on', value='on'),
        app_commands.Choice(name='off', value='off'),
    ])
    async def reranking_slash(interaction: discord.Interaction, setting: app_commands.Choice[str]=None):
        await _dispatch_interaction(interaction, 'reranking', setting.value if setting else '')
    def _slash_callback(name):
        async def callback(interaction: discord.Interaction, arguments: str = ''):
            await _dispatch_interaction(interaction, name, arguments)
        return callback
    existing = {command.name for command in bot.tree.get_commands()}
    for name in sorted(COMMANDS - existing):
        bot.tree.add_command(app_commands.Command(name=name, description=f'{name.replace("_", " ")} for this agent',
            callback=_slash_callback(name)))
    return bot

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description='Run the Discord bot with selected API and model')
    parser.add_argument('--api', choices=['ollama', 'llama-server', 'openai', 'anthropic', 'vllm', 'gemini', 'openrouter', 'unsloth'], 
                        default='ollama', help='Choose the API to use (default: ollama)')
    parser.add_argument('--model', type=str, 
                        help='Specify the model to use. If not provided, defaults will be used based on the API.')
    parser.add_argument('--prompt-path', type=str, 
                        default='agent/prompts',
                        help='Path to prompt files directory (default: agent/prompts)')
    parser.add_argument('--bot-name', type=str,
                        help='Name of the bot to run (used for token and cache management)')
    parser.add_argument('--dmn-api', choices=['ollama', 'llama-server', 'openai', 'anthropic', 'vllm', 'gemini', 'openrouter', 'unsloth'], 
                        help='Choose the API to use for DMN processor (default: use main API)')
    parser.add_argument('--dmn-model', type=str,
                        help='Specify the model to use for DMN processor (default: use main model)')
    parser.add_argument('--reader-api', choices=['ollama', 'llama-server', 'openai', 'anthropic', 'vllm', 'gemini', 'openrouter', 'unsloth'],
                        help='Choose the API for the background READER (default: use main API)')
    parser.add_argument('--reader-model', type=str,
                        help='Specify the model for the background READER (default: use main model)')
    parser.add_argument('--use-chronpression', action='store_true',
                        help='Use chronomic compression instead of LLM for DMN thought distillation')

    args = parser.parse_args()
    # Initialize global logger
    apply_overrides(args.bot_name or "default")
    logger = BotLogger(args.bot_name if args.bot_name else "default")
    # Get base prompt path and combine with bot name if provided
    base_prompt_path = os.path.abspath(args.prompt_path)
    prompt_path = os.path.join(base_prompt_path, args.bot_name.lower() if args.bot_name else 'default')
    if not os.path.exists(prompt_path):
        logger.critical(f"Prompt path does not exist: {prompt_path}")
        exit(1)
    #logger.info(f"Using prompt path: {prompt_path}")
    # Select appropriate token based on bot name
    if args.bot_name:
        token_env_var = f'DISCORD_TOKEN_{args.bot_name.upper()}'
        TOKEN = os.getenv(token_env_var)
        if not TOKEN:
            logger.critical(f"No token found for bot '{args.bot_name}' (Environment variable: {token_env_var})")
            exit(1)
        logger.info(f"Running as {args.bot_name}")
    else:
        TOKEN = os.getenv('DISCORD_TOKEN')  # Fall back to default token
        if not TOKEN:
            logger.critical("No Discord token found in environment variables")
            exit(1)
    # Create private API client for this bot
    args.bot_name = logger.bot_id
    private_api = load_private_api_client(args.bot_name or "default", args)
    # Override DMN config with command line arguments if provided
    if args.use_chronpression:
        config.dmn.use_chronpression = True
    if args.dmn_api or args.dmn_model:
        config.dmn.dmn_api_type = args.dmn_api or config.dmn.dmn_api_type
        config.dmn.dmn_model = args.dmn_model or config.dmn.dmn_model
        #logger.info(f"DMN API overridden: {config.dmn.dmn_api_type}, Model: {config.dmn.dmn_model}")
    bot = setup_bot(prompt_path=prompt_path, bot_id=args.bot_name)
    bot.reader_id = args.bot_name or 'default'
    # Keep every Discord-triggered inference path off the gateway event loop.
    # All channel, reflection, DMN, spike, summary, and repo calls share this
    # async facade and are serialized on its dedicated worker thread.
    api_worker = DiscordAPIWorker(
        private_api.call_api,
        private_api.api,
        name=args.bot_name or "default",
    )
    # Attach per-bot API handles
    bot.api = private_api.api
    bot.log_db_path = private_api.api.log_db_path
    bot.api_worker = api_worker
    async def _call_api(**kwargs):
        from turns import coordinator_for
        from scheduling import observed_inference
        metadata = coordinator_for(bot).metadata
        if metadata:
            kwargs['log_context'] = {**metadata, **(kwargs.get('log_context') or {})}
            kwargs.setdefault('conversation_id', metadata.get('channel_id'))
        async with observed_inference(bot, kwargs) as request_kwargs:
            return await api_worker.call_api(**request_kwargs)
    bot.call_api = _call_api
    bot.update_api_temperature = private_api.update_api_temperature
    bot.update_api_top_p = private_api.update_api_top_p
    bot.update_api_thinking = private_api.update_api_thinking
    if config.todo.enabled:
        bot.todo_service = create_todo_service(
            config.todo, private_api.get_embeddings, bot.logger, embedding_config=config.embedding
        )
        if config.todo.import_directory:
            migration_result = asyncio.run(
                migrate_todont_directory(bot.todo_service, config.todo.import_directory)
            )
            bot.logger.info(f"Todo migration: {migration_result}")
    if args.reader_api or args.reader_model:
        config.reading.reader_api_type = args.reader_api or config.reading.reader_api_type
        config.reading.reader_model = args.reader_model or config.reading.reader_model
    if config.bookshelf.enabled:
        bot.bookshelf_service = create_bookshelf_service(
            bot.cache.get_cache_dir('bookshelf'), config.bookshelf,
            private_api.get_embeddings, bot.logger, embedding_config=config.embedding,
        )
    from tools.selves.service import SelfService
    bot.self_service = SelfService(bot, bot.memory_index, bot.prompt_formats, bot.system_prompts)
    # Initialize DMN processor after API client is attached
    bot.dmn_processor = DMNProcessor(
        memory_index=bot.memory_index,
        prompt_formats=bot.prompt_formats,
        system_prompts=bot.system_prompts,
        runtime=bot,
        dmn_api_type=config.dmn.dmn_api_type,
        dmn_model=config.dmn.dmn_model
    )
    # Sync initial amygdala arousal
    bot.dmn_processor.set_amygdala_response(bot.amygdala_response)
    if config.bookshelf.enabled and bot.bookshelf_service is not None:
        bot.reading_processor = ReadingProcessor(
            bookshelf=bot.bookshelf_service,
            memory_index=bot.memory_index,
            prompt_formats=bot.prompt_formats,
            system_prompts=bot.system_prompts,
            runtime=bot,
            reader_id=bot.reader_id,
            reading_config=config.reading,
        )
    # Initialize spike processor (enabled by default, toggle via !spike on/off)
    bot.spike_processor = SpikeProcessor(
        bot,
        bot.memory_index,
        cache_path=bot.cache.get_cache_dir('spike')
    )
    # Publish the same versioned, read-only state hook used by in-process TUI
    # Chat. The endpoint is localhost-only and never writes memory_cache.pkl.
    def _viz_live_snapshot():
        runtime_state = {
            'agent_id': getattr(bot, 'agent_id', None),
            'agent_name': getattr(bot, 'agent_name', args.bot_name or 'default'),
            'amygdala_response': getattr(bot, 'amygdala_response', None),
            'processing_enabled': getattr(bot, 'processing_enabled', None),
            'transport': 'discord',
        }
        return make_live_payload(
            bot.memory_index._snapshot(),
            runtime=runtime_state,
            themes=snapshot_theme_cache(bot.memory_index),
        )
    bot._viz_live_server = None
    try:
        bot._viz_live_server = VizLiveServer(
            args.bot_name or 'default',
            'cache',
            _viz_live_snapshot,
            logger=logger,
        )
        bot._viz_live_server.start()
    except Exception as e:
        bot._viz_live_server = None
        logger.warning(f"Viz live hook unavailable: {e}")
    # Run the configured bot; discord.py handles reconnect internally
    try:
        bot.run(TOKEN, reconnect=True)
    except KeyboardInterrupt:
        logger.info("Received KeyboardInterrupt, shutting down gracefully...")
    except discord.errors.LoginFailure as e:
        logger.critical(f"Login failed (invalid token): {str(e)}")
    except Exception as e:
        logger.critical(f"Critical error occurred: {str(e)}")
        raise
    finally:
        if bot._viz_live_server is not None:
            bot._viz_live_server.stop()
        api_worker.shutdown()
        private_api.shutdown_api_logger()
        bot.memory_index.close()
        bot.spike_processor._saver.close()
        bot.logger.flush()
        bot.runtime_lease.close()
