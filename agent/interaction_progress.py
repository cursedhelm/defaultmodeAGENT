"""Optional read-only progress events shared by interaction surfaces."""
from __future__ import annotations

import asyncio
from contextlib import contextmanager
from contextvars import ContextVar
from functools import wraps
import inspect
from typing import Literal
import uuid

from pydantic import BaseModel, ConfigDict, Field


class ProgressEvent(BaseModel):
    model_config = ConfigDict(frozen=True)
    event: Literal['start', 'end']
    id: str
    phase: str
    subject: str = ''
    current: int | None = Field(default=None, ge=0)
    total: int | None = Field(default=None, ge=1)
    outcome: Literal['succeeded', 'failed', 'cancelled'] | None = None
    context: dict = Field(default_factory=dict)


_sink = ContextVar('interaction_progress', default=None)
_CONTEXT_FIELDS = {'flow', 'source_message_id', 'root_id', 'operation_id', 'turn_id', 'channel_id', 'request_id'}


@contextmanager
def observing(callback, context):
    metadata = {key: value for key, value in context.items() if key in _CONTEXT_FIELDS}
    metadata.setdefault('flow', 'foreground')
    token = _sink.set((callback, metadata) if callback else None)
    try:
        yield
    finally:
        _sink.reset(token)


@contextmanager
def activity(phase, subject='', *, current=None, total=None):
    sink = _sink.get()
    if sink is None:
        yield
        return
    callback, context = sink
    identifier = uuid.uuid4().hex
    def emit(event, outcome=None):
        try:
            callback(ProgressEvent(event=event, id=identifier, phase=phase, subject=subject,
                current=current, total=total, outcome=outcome, context=dict(context)))
        except Exception:
            pass  # Display failures cannot change execution or its exceptions.
    emit('start')
    outcome = 'succeeded'
    try:
        yield
    except asyncio.CancelledError:
        outcome = 'cancelled'
        raise
    except BaseException:
        outcome = 'failed'
        raise
    finally:
        emit('end', outcome)


async def step(phase, awaitable, subject='', *, current=None, total=None):
    with activity(phase, subject, current=current, total=total):
        return await awaitable


def progress_phase(phase):
    def decorate(function):
        @wraps(function)
        async def observed(*args, **kwargs):
            with activity(phase):
                return await function(*args, **kwargs)
        return observed
    return decorate


def reported_turn(function):
    signature = inspect.signature(function)
    @wraps(function)
    async def observed(*args, **kwargs):
        runtime = signature.bind(*args, **kwargs).arguments.get('runtime')
        callback = getattr(runtime, 'on_progress', None)
        if callback is None:
            return await function(*args, **kwargs)
        with observing(callback, getattr(runtime, 'turn_metadata', {}) or {}), activity('preparing'):
            return await function(*args, **kwargs)
    return observed
