#!/usr/bin/env python3
"""Launch a local agent without depending on the caller's current directory."""
from __future__ import annotations

import argparse
import asyncio
from contextlib import redirect_stdout
import os
from pathlib import Path
import sys


def parser():
    result = argparse.ArgumentParser(prog='dmn', description='defaultMODE terminal chat')
    result.add_argument('agent', nargs='?', help='Agent profile name')
    result.add_argument('--provider', '--api', help='Generation provider')
    result.add_argument('--model', help='Model ID')
    result.add_argument('--session', help='Resume a session ID')
    result.add_argument('--new', action='store_true', help='Create a new transcript')
    result.add_argument('--user', help='Stable human identity')
    result.add_argument('--name', help='Human display name')
    result.add_argument('--users', action='store_true', help='List existing users without connecting to a provider')
    result.add_argument('--attach', '--file', action='append', default=[], help='Attach a file relative to the invocation directory')
    result.add_argument('--prompt', help='Process a single prompt and exit')
    result.add_argument('--format', choices=['text', 'json'], default='text', help='Response output format')
    result.add_argument('--plain', action='store_true', help='Disable colour')
    result.add_argument('--theme', choices=['pink', 'dark', 'mono'])
    result.add_argument('--list', action='store_true', help='List agent profiles')
    result.add_argument('--doctor', action='store_true', help='Check paths/dependencies without generating')
    result.add_argument('--home', type=Path, help='Explicit application checkout root')
    sleep = result.add_argument_group('sleep-time training (no provider connection)')
    sleep.add_argument('--sleep', nargs='+', metavar='ACTION',
                       help='status | start | run | cancel | log [RUN] | search QUERY | select REPO | '
                            'download [REPO] | promote RUN | rollback | schedule HH:MM|off')
    sleep.add_argument('--method', choices=['sft', 'dpo'], help='Override sleep.method for start/run')
    sleep.add_argument('--author', help='Limit --sleep search to one Hugging Face owner')
    sleep.add_argument('--run-id', help=argparse.SUPPRESS)
    sleep.add_argument('--scheduled', action='store_true', help=argparse.SUPPRESS)
    return result


def main(argv=None):
    args = parser().parse_args(argv)
    invocation = Path.cwd().resolve()
    home = (args.home or Path(__file__).resolve().parent).resolve()
    if not (home / 'agent' / 'bot_config.py').is_file():
        print(f'dmn: invalid application home: {home}', file=sys.stderr)
        return 2
    sys.path.insert(0, str(home))
    sys.path.insert(0, str(home / 'agent'))
    # Anchor all existing engine-relative paths before its .env/config imports.
    os.chdir(home)
    binary_dir = Path(sys.executable).parent
    os.environ['PATH'] = str(binary_dir) + os.pathsep + os.environ.get('PATH', '')
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, 'reconfigure'):
            stream.reconfigure(encoding='utf-8', errors='replace')
    try:
        output = sys.stdout
        # Framework libraries can print diagnostics; reserve stdout for CLI results.
        # This process-wide routing is established once, before any async work starts.
        with redirect_stdout(sys.stderr):
            from cli.app import run
            try:
                return asyncio.run(run(args, home, invocation, output))
            finally:
                from logger.log_store import shutdown_stores
                shutdown_stores()
    except KeyboardInterrupt:
        return 130
    except (ValueError, RuntimeError, OSError, ImportError) as error:
        print(f'dmn: {error}', file=sys.stderr)
        return 1


if __name__ == '__main__':
    raise SystemExit(main())
