"""Shared turn correlation, duplicate admission and owned-task shutdown."""
from __future__ import annotations

import asyncio
from contextlib import asynccontextmanager
from contextvars import ContextVar
from collections import OrderedDict


class TurnBusy(RuntimeError):
    pass


class TurnCoordinator:
    def __init__(self, *, logger=None, completed_limit=2048, max_pending=64, timeout_seconds=None, scheduler=None):
        from scheduling import WorkScheduler
        self.scheduler = scheduler or WorkScheduler()
        self.logger = logger
        self.completed_limit = completed_limit
        self.max_pending = max_pending
        self.timeout_seconds = timeout_seconds
        self._lock = asyncio.Lock()
        self._tasks = set()
        self._turn_tasks = set()
        self._completed = OrderedDict()
        self._metadata = ContextVar(f'turn_metadata_{id(self)}', default=None)
        self.closing = False

    @property
    def metadata(self):
        return dict(self._metadata.get() or {})

    @asynccontextmanager
    async def turn(self, message_id: str, metadata: dict):
        """Serializes foreground effects and suppresses successful duplicate events."""
        task = asyncio.current_task()
        if self.closing:
            yield False
            return
        if len(self._turn_tasks) >= self.max_pending:
            raise TurnBusy('Interaction queue is full')
        self._tasks.add(task)
        self._turn_tasks.add(task)
        try:
            async with self.scheduler.foreground(), self._lock:
                if self.closing or message_id in self._completed:
                    yield False
                    return
                token = self._metadata.set(dict(metadata))
                deadline = asyncio.timeout(self.timeout_seconds)
                try:
                    async with deadline:
                        yield True
                except TimeoutError as exc:
                    if deadline.expired():
                        raise TimeoutError(f'Interaction exceeded the configured {self.timeout_seconds:g}-second turn limit') from exc
                    raise
                else:
                    self._completed[message_id] = None
                    while len(self._completed) > self.completed_limit:
                        self._completed.popitem(last=False)
                finally:
                    self._metadata.reset(token)
        finally:
            self._tasks.discard(task)
            self._turn_tasks.discard(task)

    def track_task(self, task):
        if self.closing:
            task.cancel()
        self._tasks.add(task)
        task.add_done_callback(self._done)
        return task

    def _done(self, task):
        self._tasks.discard(task)
        if not task.cancelled() and task.exception() and self.logger:
            self.logger.error(f'Owned interaction task failed: {task.exception()}')

    async def close(self):
        self.closing = True
        await self.scheduler.close()
        tasks = [t for t in self._tasks if t is not asyncio.current_task()]
        for task in tasks:
            task.cancel()
        if tasks:
            await asyncio.gather(*tasks, return_exceptions=True)


def coordinator_for(runtime):
    """Lazy construction also supports small embedding/test hosts."""
    coordinator = getattr(runtime, 'turns', None)
    if coordinator is None:
        settings = getattr(getattr(runtime, 'settings', None), 'interactions', None)
        from scheduling import scheduler_for
        coordinator = TurnCoordinator(logger=getattr(runtime, 'logger', None), scheduler=scheduler_for(runtime),
            completed_limit=settings.completed_turns if settings else 2048,
            max_pending=settings.max_pending_turns if settings else 64,
            timeout_seconds=settings.turn_timeout_seconds if settings else None)
        runtime.turns = coordinator
    return coordinator


def identity_for(runtime):
    from interactions import Identity
    identity = getattr(runtime, 'identity', None)
    if identity is not None:
        return identity
    # Host identifier is stable; principal identity need not equal memory ID.
    # Namespaced ids ("tui:…", "matrix:…") name their platform; bare ids are legacy Discord.
    agent_id = str(runtime.agent_id)
    platform = agent_id.split(':', 1)[0] if ':' in agent_id else 'discord'
    return Identity(str(runtime.agent_id), runtime.agent_name, platform, True,
                    principal_key=f'tui:{runtime.agent_name}' if platform == 'tui' else None)
