"""Per-agent foreground priority and cooperative background admission."""
from __future__ import annotations

import asyncio
import inspect
from contextlib import asynccontextmanager
from contextvars import ContextVar
from functools import wraps
from itertools import count


class WorkScheduler:
    """Finish active inference, then serve foreground before queued background.

    Coordination lives on the host loop, before Discord submits to its worker.
    No request is interrupted or restarted when foreground work arrives.
    """
    def __init__(self, *, foreground_priority=True):
        self.foreground_priority = foreground_priority
        self._condition = asyncio.Condition()
        self._foreground = 0
        self._background = 0
        self._pending_background = 0
        self._background_queue = []
        self._busy = False
        self._pending = []
        self._sequence = count()
        self._background_owner = ContextVar(f'background_work_{id(self)}', default=None)
        self.closing = False

    @property
    def state(self):
        return dict(foreground_turns=self._foreground, background_jobs=self._background,
                    queued_background_jobs=self._pending_background,
                    queued_inference=len(self._pending), inference_running=self._busy)

    @asynccontextmanager
    async def foreground(self):
        async with self._condition:
            if self.closing:
                raise asyncio.CancelledError
            self._foreground += 1
            self._condition.notify_all()
        token = self._background_owner.set(None)
        try:
            yield
        finally:
            self._background_owner.reset(token)
            async with self._condition:
                self._foreground -= 1
                self._condition.notify_all()

    @asynccontextmanager
    async def background(self):
        # A DMN episode may invoke SPIKE and its reflection in the same task.
        if self._background_owner.get() is asyncio.current_task():
            yield
            return
        async with self._condition:
            ticket = next(self._sequence)
            self._background_queue.append(ticket)
            self._pending_background += 1
            try:
                await self._condition.wait_for(lambda: self.closing or (
                    self._background_queue[0] == ticket
                    and (not self.foreground_priority or not self._foreground)))
                if self.closing:
                    raise asyncio.CancelledError
                self._background += 1
            finally:
                self._pending_background -= 1
                self._background_queue.remove(ticket)
                self._condition.notify_all()
        token = self._background_owner.set(asyncio.current_task())
        try:
            yield
        finally:
            self._background_owner.reset(token)
            async with self._condition:
                self._background -= 1
                self._condition.notify_all()

    @asynccontextmanager
    async def inference(self):
        background = self._background_owner.get() is not None
        ticket = (int(background and self.foreground_priority), next(self._sequence))
        async with self._condition:
            self._pending.append(ticket)
            try:
                await self._condition.wait_for(lambda: self.closing or (
                    not self._busy and ticket == min(self._pending)
                    and not (background and self.foreground_priority and self._foreground)))
                if self.closing:
                    raise asyncio.CancelledError
                self._busy = True
            finally:
                self._pending.remove(ticket)
                self._condition.notify_all()
        try:
            yield
        finally:
            async with self._condition:
                self._busy = False
                self._condition.notify_all()

    async def close(self):
        async with self._condition:
            self.closing = True
            self._condition.notify_all()


def scheduler_for(runtime):
    scheduler = getattr(runtime, 'work_scheduler', None)
    if scheduler is None:
        settings = getattr(getattr(runtime, 'settings', None), 'interactions', None)
        scheduler = WorkScheduler(foreground_priority=(
            settings.pause_background_during_foreground if settings else True))
        runtime.work_scheduler = scheduler
    return scheduler


def background_work(runtime_attribute=None):
    """Mark a processor episode or standalone reflection as background work."""
    def decorate(function):
        signature = inspect.signature(function)
        @wraps(function)
        async def run(*args, **kwargs):
            runtime = (getattr(args[0], runtime_attribute) if runtime_attribute
                       else signature.bind(*args, **kwargs).arguments['runtime'])
            async with scheduler_for(runtime).background():
                return await function(*args, **kwargs)
        return run
    return decorate
