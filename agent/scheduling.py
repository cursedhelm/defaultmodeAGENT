"""Per-agent foreground priority and cooperative background admission."""
from __future__ import annotations

import asyncio
import inspect
import math
import time
from contextlib import asynccontextmanager
from contextvars import ContextVar
from functools import wraps
from itertools import count
from uuid import uuid4

_workload = ContextVar('inference_workload', default='foreground')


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
        self._heartbeat_epoch = None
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
        workload_token = _workload.set('foreground')
        try:
            yield
        finally:
            self._background_owner.reset(token)
            _workload.reset(workload_token)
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

    async def periodic_ticks(self, interval, *, offbeat_of=None):
        """Yield phase-aligned due times, awaiting one whole cycle per tick.

        The first periodic processor establishes the runtime's shared clock.
        READER retains its slower cadence, rounded up to whole heartbeat periods
        so every occurrence remains halfway between DMN beats. A caller must
        await its cycle in the loop body; elapsed ticks are never replayed.
        """
        if interval <= 0 or (offbeat_of is not None and offbeat_of <= 0):
            raise ValueError('Periodic intervals must be positive')
        clock = asyncio.get_running_loop().time
        now = clock()
        if self._heartbeat_epoch is None:
            self._heartbeat_epoch = now
        period = interval
        offset = 0
        if offbeat_of is not None:
            period = math.ceil(interval / offbeat_of) * offbeat_of
            offset = offbeat_of / 2
        origin = self._heartbeat_epoch + offset
        due = origin + max(0, math.ceil((now - origin) / period)) * period
        while not self.closing:
            await asyncio.sleep(max(0, due - clock()))
            if self.closing:
                return
            yield due
            # Keep the original phase after queue waits and slow generations.
            # In particular, don't enqueue catch-up work for missed beats.
            due += period
            now = clock()
            if due <= now:
                due += (math.floor((now - due) / period) + 1) * period


def scheduler_for(runtime):
    scheduler = getattr(runtime, 'work_scheduler', None)
    if scheduler is None:
        settings = getattr(getattr(runtime, 'settings', None), 'interactions', None)
        scheduler = WorkScheduler(foreground_priority=(
            settings.pause_background_during_foreground if settings else True))
        runtime.work_scheduler = scheduler
    return scheduler


@asynccontextmanager
async def observed_inference(runtime, kwargs):
    """Expose admission and active-call lifetime without logging prompt contents."""
    scheduler = scheduler_for(runtime)
    context = {**(kwargs.get('log_context') or {}), 'request_id': uuid4().hex}
    context.setdefault('flow', _workload.get())
    kwargs = {**kwargs, 'log_context': context}
    started = time.monotonic()
    phase = 'queued'
    admitted = None
    logger = getattr(runtime, 'logger', None)
    settings = getattr(getattr(runtime, 'settings', None), 'interactions', None)
    interval = getattr(settings, 'inference_log_interval_seconds', 30)

    def emit(event, **fields):
        if logger:
            try:
                logger.log({**context, 'event': event, 'component': 'inference',
                            'phase': phase, 'elapsed_seconds': round(time.monotonic() - started, 3),
                            **scheduler.state, **fields})
            except Exception:
                pass  # Diagnostics must not change request execution.

    async def heartbeat():
        while True:
            await asyncio.sleep(interval)
            emit('inference_waiting' if phase == 'queued' else 'inference_running')

    emit('inference_queued')
    pulse = asyncio.create_task(heartbeat()) if logger and interval else None
    status = 'cancelled'
    try:
        async with scheduler.inference():
            phase = 'running'
            admitted = time.monotonic()
            state = getattr(runtime, 'api', None) or getattr(getattr(runtime, '_api', None), 'api', None)
            emit('inference_started', wait_seconds=round(admitted - started, 3),
                 provider=kwargs.get('api_type_override') or getattr(state, 'api_type', None),
                 model=kwargs.get('model_override') or getattr(state, 'model_name', None))
            yield kwargs
            status = 'succeeded'
    except Exception as error:
        status = 'failed'
        emit('inference_error', error=str(error), error_type=type(error).__name__)
        raise
    finally:
        if pulse:
            pulse.cancel()
            await asyncio.gather(pulse, return_exceptions=True)
        emit('inference_finished', status=status,
             inference_seconds=round(time.monotonic() - admitted, 3) if admitted else None)


def background_work(runtime_attribute=None):
    """Mark a processor episode or standalone reflection as background work."""
    def decorate(function):
        signature = inspect.signature(function)
        @wraps(function)
        async def run(*args, **kwargs):
            runtime = (getattr(args[0], runtime_attribute) if runtime_attribute
                       else signature.bind(*args, **kwargs).arguments['runtime'])
            async with scheduler_for(runtime).background():
                token = _workload.set(function.__qualname__)
                try:
                    return await function(*args, **kwargs)
                finally:
                    _workload.reset(token)
        return run
    return decorate
