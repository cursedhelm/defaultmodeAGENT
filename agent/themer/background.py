"""Runtime-owned theme maintenance; interactions read the last published rows."""
from __future__ import annotations

import asyncio
import threading
import time

from bot_config import config, config_scope
from scheduling import scheduler_for
from themer.theme_cache import (
    ThemeRefreshInterrupted, current, load_published, state_for,
)


class ThemeWorker:
    def __init__(self, runtime, memory_index):
        self.runtime, self.memory_index = runtime, memory_index
        self.settings = getattr(runtime, 'settings', None) or config.model_copy(deep=True)
        self.state = state_for(memory_index)
        self.stopping = threading.Event()
        self.runnable = threading.Event()
        self.generation = self.state.generation
        self.task = None
        self.state.managed = True

    def start(self):
        if self.task is None or self.task.done():
            self.stopping.clear()
            self.task = asyncio.create_task(self._run(), name='themes.background')
        return self

    def checkpoint(self):
        while True:
            if self.stopping.is_set() or self.generation != self.state.generation:
                raise ThemeRefreshInterrupted()
            if self.runnable.wait(self.settings.attention.theme_poll_seconds):
                return

    async def _watch_priority(self):
        scheduler = scheduler_for(self.runtime)
        while True:
            activity = scheduler.state
            allowed = (not scheduler.closing and not activity['foreground_turns']
                       and not activity['inference_running'] and activity['background_jobs'] <= 1
                       and getattr(self.runtime, 'processing_enabled', True))
            self.runnable.set() if allowed else self.runnable.clear()
            await asyncio.sleep(self.settings.attention.theme_poll_seconds)

    async def _work(self):
        self.generation = self.state.generation
        self.runnable.clear()
        monitor = asyncio.create_task(self._watch_priority())
        with self.state.lock:
            self.state.refreshing = True
        thread = asyncio.create_task(asyncio.to_thread(current, self.memory_index, checkpoint=self.checkpoint))
        try:
            # Cancellation stops and joins the worker before memory/runtime teardown.
            await asyncio.shield(thread)
        except asyncio.CancelledError:
            self.stopping.set()
            self.runnable.set()
            await asyncio.gather(thread, return_exceptions=True)
            raise
        finally:
            monitor.cancel()
            await asyncio.gather(monitor, return_exceptions=True)
            with self.state.lock:
                self.state.refreshing = False

    async def _run(self):
        with config_scope(self.settings):
            try:
                # Compact global/owner results are independent of evidence hydration.
                bootstrap = asyncio.create_task(asyncio.to_thread(load_published, self.memory_index))
                try:
                    await asyncio.shield(bootstrap)
                except asyncio.CancelledError:
                    await asyncio.gather(bootstrap, return_exceptions=True)
                    raise
                except Exception as error:
                    with self.state.lock:
                        self.state.error = str(error)
                    self.runtime.logger.warning('Could not load saved theme results: %s', error)
                scheduler = scheduler_for(self.runtime)
                while not self.stopping.is_set() and not scheduler.closing:
                    try:
                        async with scheduler.background():
                            await self._work()
                    except ThemeRefreshInterrupted:
                        if self.stopping.is_set():
                            break
                    except Exception as error:
                        with self.state.lock:
                            self.state.error = str(error)
                        self.runtime.logger.warning('Background theme refresh failed: %s', error)
                    # One pending latest-state refresh; missed intervals are never replayed.
                    due = time.monotonic() + self.settings.attention.theme_refresh_seconds
                    while not self.stopping.is_set() and time.monotonic() < due:
                        await asyncio.sleep(min(self.settings.attention.theme_poll_seconds, max(0, due - time.monotonic())))
            finally:
                self.runnable.set()

    async def stop(self):
        self.stopping.set()
        self.runnable.set()
        if self.task:
            self.task.cancel()
            await asyncio.gather(self.task, return_exceptions=True)
            self.task = None
        # Keep last-state reads safe during teardown; do not fall back to extraction.


def start_theme_worker(runtime, memory_index):
    worker = getattr(runtime, 'theme_worker', None)
    if worker is None:
        worker = runtime.theme_worker = ThemeWorker(runtime, memory_index)
    return worker.start()
