"""Display-only observations; inference arguments, responses and SQL logging stay intact."""
from __future__ import annotations

import logging
import asyncio
import sys

from dmn.thinking_trace import separate_thinking_traces
from interaction_progress import observing
from logger.logger import configure_console_logging as configure_shared_console


class TerminalLogStream:
    """Resolve stderr at emission time, including the current Rich/prompt-toolkit proxy."""
    def _stream(self):
        return sys.__stderr__ if sys.stderr is self else sys.stderr

    def write(self, text):
        return self._stream().write(text)

    def flush(self):
        return self._stream().flush()


_terminal_log_stream = TerminalLogStream()


def configure_console_logging(level):
    """Set the shared policy before startup creates services or new console handlers."""
    configure_shared_console(level, stream=_terminal_log_stream)


class ObservedLogger:
    """Forward existing structured inference events without changing durable logs."""
    def __init__(self, logger, status):
        self._logger, self._status = logger, status
        self._loop = asyncio.get_running_loop()

    def __getattr__(self, name):
        return getattr(self._logger, name)

    def log(self, data, **kwargs):
        if data.get('component') == 'inference':
            try:
                if asyncio.get_running_loop() is self._loop:
                    self._status.inference(data)
                else:
                    self._loop.call_soon_threadsafe(self._status.inference, dict(data))
            except RuntimeError:
                if not self._loop.is_closed():
                    self._loop.call_soon_threadsafe(self._status.inference, dict(data))
            except Exception:
                pass
        return self._logger.log(data, **kwargs)


def observe_api(runtime, host):
    call = runtime._api.call_api

    async def presented(*args, **kwargs):
        context = kwargs.get('log_context') or {}
        with observing(getattr(runtime, 'on_progress', None), context):
            response = await call(*args, **kwargs)
        if context.get('flow') == 'foreground' and host.settings.cli.show_thinking_traces:
            _, traces = separate_thinking_traces(response)
            if traces:
                try:
                    host.terminal.thinking(traces, context)
                except Exception:
                    logging.getLogger(__name__).exception('Unable to display model thinking trace')
        return response

    runtime._api.call_api = presented
