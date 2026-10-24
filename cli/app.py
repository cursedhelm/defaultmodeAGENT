"""CLI bootstrap, async line editing and single-prompt scripting."""
from __future__ import annotations

import asyncio
import json
import logging
import sys
import time

from tui import shared
from bot_config import config_for_agent
from cli.host import HOST_HELP, Host
from cli.terminal import Terminal, prompt_session
from agent_commands import COMMANDS
from api_schema import PROVIDERS
from cli.observations import configure_console_logging


async def progress(host):
    started = None
    while True:
        await asyncio.sleep(host.settings.cli.progress_interval_seconds)
        session = host.session
        state = host.queue() if host.environment else {}
        scheduler = state.get('scheduler', {})
        active = bool(host.operations or (host.environment and host.environment.tasks) or
            (session and not session.ready.is_set()))
        if active:
            started = started or time.monotonic() - host.settings.cli.progress_interval_seconds
            label = session.state if session else 'connecting'
            if label == 'idle':
                label = 'working'
            host.terminal.progress((f'{label} · {int(time.monotonic() - started)}s · '
                f"inference queued {scheduler.get('queued_inference', 0)}") if host.settings.cli.show_progress else '')
        else:
            started = None
            host.terminal.progress('')


async def interactive(host):
    from prompt_toolkit.patch_stdout import patch_stdout
    from rich.console import Console
    session = prompt_session(host.store.path(host.info.id) / 'input.history',
        set(HOST_HELP) | COMMANDS, PROVIDERS, lambda: host.workspace,
        toolbar=lambda: host.terminal.progress_text)
    host.terminal.prompt_app = session.app
    # Patch throughout the REPL, rather than swapping streams around individual requests.
    with patch_stdout(raw=True):
        terminal = host.terminal
        old_output, old_console, old_diagnostics = terminal.output, terminal.console, terminal.diagnostics
        terminal.output = sys.stdout
        terminal.console = Console(file=sys.stdout, no_color=terminal.plain, highlight=False)
        terminal.diagnostics = Console(file=sys.stderr, no_color=terminal.plain, highlight=False)
        try:
            while not host.closing:
                try:
                    text = await session.prompt_async(lambda: '@' + host.name.lstrip('@') + ' > ')
                except KeyboardInterrupt:
                    host.stop()
                    continue
                except EOFError:
                    break
                if text.strip().casefold() in {'/exit', '/quit'}:
                    break
                task = host.dispatch(text)
                # Let fast controls complete and slow work enter its queue before reading again.
                await asyncio.sleep(0)
                if task.done():
                    await task
        finally:
            # Flush asynchronous prints before restoring the output handle.
            terminal.output, terminal.console, terminal.diagnostics = old_output, old_console, old_diagnostics
            terminal.prompt_app = None


async def run(args, home, invocation, output=None):
    output = output or sys.stdout
    logging.getLogger().setLevel(logging.WARNING)
    shared.PATHS = shared.PathConfig(root=home)
    profiles = shared.discover_bots()
    if args.list or (not args.agent and not args.doctor):
        if args.format == 'json':
            output.write(json.dumps({'agents': profiles}) + '\n')
        else:
            output.write('\n'.join(profiles) + '\n')
        if not args.list:
            print('Invoke dmn AGENT; --help lists options.', file=sys.stderr)
        return 0
    agent = next((p for p in profiles if p.casefold() == (args.agent or 'default').casefold()), None)
    if not agent:
        raise ValueError(f'Unknown agent {args.agent!r}; use dmn --list')
    if args.new and args.session:
        raise ValueError('--new and --session are mutually exclusive')
    settings = config_for_agent(agent)
    configure_console_logging(settings.cli.console_log_level)
    is_interactive = args.prompt is None and sys.stdin.isatty()
    terminal = Terminal(output, plain=args.plain, theme=args.theme or settings.cli.theme,
        json_output=args.format == 'json', interactive=is_interactive)
    host = Host(agent, home, invocation, terminal, actor=args.user, name=args.name)
    if args.doctor:
        terminal.result(json.dumps(host.doctor(), indent=2, ensure_ascii=False))
        return 0
    if getattr(args, 'users', False):
        await host.command('users', '')
        return 0
    monitor = None
    try:
        await host.resolve_actor(args.user or settings.cli.actor_id, name=args.name,
            fallback=settings.cli.actor_name if not args.user else None)
        host.open_session(identifier=args.session, new=args.new)
        terminal.note(f'{agent} · session {host.info.id} · {host.workspace}')
        provider, model = args.provider or settings.cli.provider, args.model or settings.cli.model
        if args.provider and args.provider != settings.cli.provider and not args.model:
            model = None
        if model and not provider:
            raise ValueError('--model requires --provider or a saved cli.provider')
        monitor = asyncio.create_task(progress(host))
        if provider:
            terminal.note(f'connecting {provider} / {model or "provider default"}')
            if args.provider or args.model:
                await host.choose(provider, model)
            else:
                await host.connect(provider, model)
        else:
            terminal.note('disconnected · /use PROVIDER MODEL · /help')
        for attachment in args.attach:
            await host.attach(attachment)
        if is_interactive:
            await interactive(host)
        else:
            previous = {row['message_id'] for row in host.repository.query('SELECT message_id FROM deliveries')}
            text = args.prompt if args.prompt is not None else await asyncio.to_thread(sys.stdin.read)
            if text.strip() or host.pending:
                await host.handle(text)
                await host.environment.wait_idle()
            statuses = host.repository.query('SELECT message_id,status FROM deliveries')
            if any(row['message_id'] not in previous and row['status'] in {'failed', 'paused', 'cancelled'} for row in statuses):
                return 1
        return 1 if host.failed else 0
    finally:
        if monitor:
            monitor.cancel()
            await asyncio.gather(monitor, return_exceptions=True)
        if host.edits.patch:
            terminal.note('Unsaved defaults discarded; use /config save to persist choices.')
        await host.close()
