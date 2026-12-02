"""TUI implementation of AgentRuntime.

Satisfies the AgentRuntime protocol by wrapping a fresh api_client module
instance (same isolation pattern as discord_bot.load_private_api_client) so
multiple TUI chat connections don't clobber each other's API state.
"""
from __future__ import annotations

import argparse
import importlib.util
import sys
import asyncio
import uuid
from contextvars import ContextVar
from typing import Any, Optional


class TUIRuntime:
    """
    Agent-owned API, configuration, tools, identity, and background lifecycles.
    SPIKE uses local surface capabilities; it never needs a Discord connection.
    """

    def __init__(self, bot_name: str, api_type: str, model: Optional[str] = None):
        self._agent_id = "tui:agent:" + str(uuid.uuid5(uuid.NAMESPACE_URL, bot_name.casefold()))
        from bot_config import config_for_agent
        self.settings = config_for_agent(bot_name)
        self.environment = None
        self._spike = None
        self._tasks = set()
        self._turn_metadata = ContextVar("turn_metadata", default={})
        self.attention_enabled = True
        self.mentions_enabled = True
        self.dmn_processor = None
        self.reading_processor = None
        self._agent_name = bot_name
        self._amygdala = self.settings.persona.default_amygdala_response
        self._processing = True
        self.user_names = {}

        # A runtime owns its module; reconnects reuse the runtime, never reinitialize it.
        spec = importlib.util.find_spec("api_client")
        if spec is None:
            raise ImportError("api_client module not found")
        mod = importlib.util.module_from_spec(spec)
        module_key = f"api_client_tui_{uuid.uuid4().hex}"
        sys.modules[module_key] = mod
        from bot_config import config_scope
        try:
            spec.loader.exec_module(mod)
            with config_scope(self.settings):
                mod.initialize_api_client(argparse.Namespace(api=api_type, model=model, bot_name=bot_name))
        except Exception:
            sys.modules.pop(module_key, None)
            raise
        self._module_key = module_key
        self._api = mod

        from logger.logger import BotLogger
        with config_scope(self.settings):
            self._log = BotLogger(bot_name)

        config = self.settings
        from tools.todos.factory import create_todo_service
        self.todo_service = (
            create_todo_service(config.todo, mod.get_embeddings, self._log, embedding_config=config.embedding)
            if config.todo.enabled else None
        )
        from dmn.memory import CacheManager
        from tools.bookshelf.factory import create_bookshelf_service
        self.reader_id = bot_name
        self.bookshelf_service = (
            create_bookshelf_service(
                CacheManager(bot_name).get_cache_dir("bookshelf"),
                config.bookshelf, mod.get_embeddings, self._log, embedding_config=config.embedding,
            ) if config.bookshelf.enabled else None
        )

    # ── AgentRuntime identity ──────────────────────────────────────────────────

    @property
    def agent_id(self) -> str:
        return self._agent_id

    @property
    def agent_name(self) -> str:
        return self._agent_name

    @property
    def identity(self):
        from interactions import Identity, canonical_key
        key = canonical_key(f'tui:{self.agent_name}', self.settings.interactions.principal_aliases)
        return Identity(self.agent_id, self.agent_name, 'tui', True, key)

    def identity_for_participant(self, participant_id):
        from interactions import Identity
        participant = self.environment.repository.participant(participant_id) if self.environment else None
        if participant:
            from interactions import canonical_key
            key = canonical_key(participant['principal_key'], self.settings.interactions.principal_aliases)
            return Identity(participant['id'], participant['name'], 'tui', participant['kind'] == 'agent',
                key, (participant['handle'],))
        principal = self.principal(participant_id)
        return Identity(str(participant_id), principal.display_name, 'tui', principal.is_bot, principal.key)

    def set_processing_enabled(self, enabled):
        self._processing = bool(enabled)

    def can_read_surface(self, actor, surface):
        return actor.id in {p['id'] for p in self.environment.repository.members(surface.id)}

    # ── State flags ────────────────────────────────────────────────────────────

    @property
    def processing_enabled(self) -> bool:
        return self._processing

    # ── Emotional state ────────────────────────────────────────────────────────

    @property
    def amygdala_response(self) -> int:
        return self._amygdala

    @amygdala_response.setter
    def amygdala_response(self, value: int) -> None:
        self._amygdala = value

    # ── Subsystems ─────────────────────────────────────────────────────────────

    @property
    def spike_processor(self):
        return self._spike

    # ── Logging ────────────────────────────────────────────────────────────────

    @property
    def logger(self) -> Any:
        return self._log

    # ── User resolution ────────────────────────────────────────────────────────

    async def resolve_user(self, uid: str) -> str:
        if getattr(self, "environment", None):
            participant = self.environment.repository.participant(str(uid))
            if participant:
                return participant["name"]
        return self.user_names.get(str(uid), str(uid))

    def set_user_names(self, names: dict) -> None:
        self.user_names = dict(names)

    # ── LLM access ────────────────────────────────────────────────────────────

    async def call_api(self, **kwargs) -> str:
        from bot_config import config_scope
        from scheduling import observed_inference
        with config_scope(self.settings):
            if self.turn_metadata:
                kwargs['log_context'] = {**self.turn_metadata, **(kwargs.get('log_context') or {})}
                kwargs.setdefault('conversation_id', self.turn_metadata.get('channel_id'))
            async with observed_inference(self, kwargs) as request_kwargs:
                return await self._api.call_api(**request_kwargs)

    @property
    def turn_metadata(self):
        from turns import coordinator_for
        return coordinator_for(self).metadata or self._turn_metadata.get()

    @turn_metadata.setter
    def turn_metadata(self, value):
        self._turn_metadata.set(dict(value))

    def track_task(self, task):
        from turns import coordinator_for
        return coordinator_for(self).track_task(task)

    def _task_done(self, task):
        self._tasks.discard(task)
        if not task.cancelled() and task.exception():
            self.logger.error(f"Background task failed: {task.exception()}")

    def principal(self, participant_id, name=None, is_bot=False):
        from tools.todos.models import Principal
        participant = self.environment.repository.participant(participant_id) if self.environment else None
        if participant:
            return Principal(key=participant["principal_key"], display_name=participant["name"],
                             is_bot=participant["kind"] == "agent")
        from .user_names import discord_user_id
        did = discord_user_id(participant_id)
        key = f"discord:{did}" if did else f"tui-user:{participant_id.replace(':', '_')}"
        return Principal(key=key, display_name=name or participant_id, is_bot=is_bot)

    def todo_context(self, msg, *, command=False, self_action=False):
        from tools.factory import todo_context
        from turns import identity_for
        agent = identity_for(self)
        actor = agent if self_action else msg.actor or self.identity_for_participant(msg.author_id)
        targets = list(msg.targets) + ([msg.reply_to.actor] if msg.reply_to and msg.reply_to.actor else [])
        from interactions import SurfaceRef
        return todo_context(agent, actor, targets, source='tui',
            surface=SurfaceRef(msg.channel_id, msg.channel_name, 'tui', msg.is_dm))

    async def build_tools_for_message(self, msg):
        from tools.factory import foreground_tools
        return await foreground_tools(self, msg)

    def build_background_tools(self, related):
        from tools.factory import background_tools
        return background_tools(self, related)

    async def initialize_processors(self, memory_index, prompt_formats, system_prompts):
        from bot_config import config_scope
        from dmn.defaultmode import DMNProcessor
        from tools.bookshelf.reading import ReadingProcessor
        from dmn.spike import SpikeProcessor
        from dmn.memory import CacheManager
        from tui.chat_surfaces import LocalSurfaces
        self.prompt_formats, self.system_prompts = prompt_formats, system_prompts
        self.cache = CacheManager(self._agent_name)
        self.surface_gateway = LocalSurfaces(self.environment, self)
        from tools.selves.service import SelfService
        self.self_service = SelfService(self, memory_index, prompt_formats, system_prompts)
        with config_scope(self.settings):
            from themer.background import start_theme_worker
            start_theme_worker(self, memory_index)
            await self.self_service.start()
            if self.settings.spike.enabled:
                self._spike = SpikeProcessor(self, memory_index, self.cache.get_cache_dir("spike"))
                await self._spike.initialize()
            self.dmn_processor = DMNProcessor(memory_index, prompt_formats, system_prompts, self,
                dmn_config=self.settings.dmn, dmn_api_type=self.settings.dmn.dmn_api_type,
                dmn_model=self.settings.dmn.dmn_model)
            self.dmn_processor.set_amygdala_response(self._amygdala)
            if self.bookshelf_service:
                self.reading_processor = ReadingProcessor(self.bookshelf_service, memory_index,
                    prompt_formats, system_prompts, self, self.reader_id, self.settings.reading)

    async def set_background(self, which, enabled):
        from bot_config import config_scope
        processor = getattr(self, "dmn_processor" if which == "dmn" else "reading_processor")
        if processor is None:
            raise RuntimeError(f"{which} is unavailable")
        token = self._turn_metadata.set({})
        try:
            with config_scope(self.settings):
                await (processor.start() if enabled else processor.stop())
        finally:
            self._turn_metadata.reset(token)

    async def close(self):
        from turns import coordinator_for
        if getattr(self, 'theme_worker', None):
            await self.theme_worker.stop()
        if getattr(self, 'self_service', None):
            await self.self_service.stop()
        await coordinator_for(self).close()
        for processor in (self.dmn_processor, self.reading_processor):
            if processor:
                await processor.stop()
        for task in tuple(self._tasks):
            task.cancel()
        if self._tasks:
            await asyncio.gather(*tuple(self._tasks), return_exceptions=True)
        if self._spike:
            await asyncio.to_thread(self._spike._saver.close)
        await asyncio.to_thread(self.logger.flush)
        sys.modules.pop(self._module_key, None)

    def update_api_temperature(self, temperature: float) -> None:
        self._api.update_api_temperature(temperature)

    def update_api_top_p(self, top_p: float) -> None:
        self._api.update_api_top_p(top_p)

    def update_api_thinking(self, value):
        return self._api.update_api_thinking(value)
