"""Display-only observations; inference arguments, responses and SQL logging stay intact."""
from __future__ import annotations

import logging

from dmn.thinking_trace import separate_thinking_traces


def configure_console_logging(level):
    """Handler thresholds also apply to propagated and background-thread records."""
    loggers = [logging.getLogger(), *(item for item in logging.Logger.manager.loggerDict.values()
        if isinstance(item, logging.Logger))]
    for logger in loggers:
        for handler in logger.handlers:
            if isinstance(handler, logging.StreamHandler) and not isinstance(handler, logging.FileHandler):
                handler.setLevel(level)


def observe_api(runtime, host):
    call = runtime._api.call_api

    async def presented(*args, **kwargs):
        response = await call(*args, **kwargs)
        context = kwargs.get('log_context') or {}
        if context.get('flow') == 'foreground' and host.settings.cli.show_thinking_traces:
            _, traces = separate_thinking_traces(response)
            if traces:
                try:
                    host.terminal.thinking(traces, context)
                except Exception:
                    logging.getLogger(__name__).exception('Unable to display model thinking trace')
        return response

    runtime._api.call_api = presented
