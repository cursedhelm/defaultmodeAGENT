"""Process operations shared by terminal and browser operator interfaces."""
from __future__ import annotations

import asyncio
import json
import os
import signal
import subprocess
import sys

from tui.shared import PATHS, get_default_model, check_pid_running


def launch_command(instance):
    command = [sys.executable, str(PATHS.discord_bot), '--api', instance.api, '--bot-name', instance.bot_name]
    if instance.model and instance.model != get_default_model(instance.api):
        command += ['--model', instance.model]
    if instance.dmn_model == 'chronpression':
        command.append('--use-chronpression')
    else:
        if instance.dmn_api:
            command += ['--dmn-api', instance.dmn_api]
        if instance.dmn_model:
            command += ['--dmn-model', instance.dmn_model]
    if instance.reader_api:
        command += ['--reader-api', instance.reader_api]
    if instance.reader_model:
        command += ['--reader-model', instance.reader_model]
    return command


def read_pid(path):
    """Accept both historical integer files and current structured PID files."""
    data = json.loads(path.read_text(encoding='utf-8'))
    data = data if isinstance(data, dict) else {'pid': int(data)}
    if not isinstance(data.get('pid'), int) or data['pid'] <= 0:
        raise ValueError('Invalid PID file')
    return data


async def stop_process(pid, process=None, emit=lambda text: None):
    if process is not None and process.returncode is not None:
        return
    emit(f'Sending interrupt to pid={pid}')
    try:
        if sys.platform == 'win32':
            os.kill(pid, signal.CTRL_BREAK_EVENT)
        elif process is not None:
            os.killpg(os.getpgid(pid), signal.SIGINT)
        else:
            os.kill(pid, signal.SIGINT)
    except OSError as error:
        emit(str(error))
    if process is not None:
        try:
            await asyncio.wait_for(process.wait(), 10)
            return
        except asyncio.TimeoutError:
            pass
    else:
        for _ in range(10):
            if not await asyncio.to_thread(check_pid_running, pid):
                return
            await asyncio.sleep(1)
    emit('Graceful stop timed out; terminating process')
    if sys.platform == 'win32':
        await asyncio.to_thread(subprocess.run, ['taskkill', '/F', '/T', '/PID', str(pid)], capture_output=True, timeout=5)
    elif process is not None:
        process.kill()
    else:
        os.kill(pid, signal.SIGKILL)
    if process is not None:
        await asyncio.wait_for(process.wait(), 3)
