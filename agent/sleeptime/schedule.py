"""Optional nightly runs through Windows Task Scheduler; manual runs need none of this.

The task runs `run_cli.py AGENT --sleep run --scheduled`, which waits within the
configured window for every agent to stop before it trains.
"""
from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

TASK_FOLDER = 'defaultMODE'


def task_name(agent: str) -> str:
    return f'{TASK_FOLDER}\\sleep-{agent}'


def task_command(home: Path, agent: str, python: str | None = None) -> str:
    python = python or sys.executable
    return subprocess.list2cmdline([python, str(Path(home) / 'run_cli.py'), agent, '--sleep', 'run', '--scheduled'])


def _schtasks(*args) -> subprocess.CompletedProcess:
    if os.name != 'nt':
        raise RuntimeError('Nightly scheduling uses Windows Task Scheduler; use cron to run '
                           '"run_cli.py AGENT --sleep run --scheduled" on this platform')
    return subprocess.run(['schtasks', *args], capture_output=True, text=True, timeout=30)


def create(home: Path, agent: str, at: str) -> dict:
    command = task_command(home, agent)
    if len(command) > 261:
        raise ValueError('The scheduled command exceeds Task Scheduler\'s 261-character limit; '
                         'move the checkout to a shorter path')
    result = _schtasks('/Create', '/F', '/SC', 'DAILY', '/ST', at, '/TN', task_name(agent), '/TR', command)
    if result.returncode:
        raise RuntimeError((result.stderr or result.stdout).strip() or 'schtasks /Create failed')
    return query(agent)


def delete(agent: str) -> dict:
    result = _schtasks('/Delete', '/F', '/TN', task_name(agent))
    if result.returncode and 'cannot find' not in (result.stderr + result.stdout).lower():
        raise RuntimeError((result.stderr or result.stdout).strip() or 'schtasks /Delete failed')
    return {'scheduled': False, 'task': task_name(agent)}


def query(agent: str) -> dict:
    try:
        result = _schtasks('/Query', '/TN', task_name(agent), '/FO', 'LIST', '/V')
    except (RuntimeError, OSError) as error:
        return {'scheduled': False, 'task': task_name(agent), 'note': str(error)}
    if result.returncode:
        return {'scheduled': False, 'task': task_name(agent)}
    fields = {}
    for line in result.stdout.splitlines():
        key, sep, value = line.partition(':')
        if sep and key.strip() not in fields:
            fields[key.strip()] = value.strip()
    return {'scheduled': True, 'task': task_name(agent), 'next_run': fields.get('Next Run Time'),
            'last_run': fields.get('Last Run Time'), 'last_result': fields.get('Last Result'),
            'status': fields.get('Status')}
