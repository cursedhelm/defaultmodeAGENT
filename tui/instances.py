"""One owner for launched agent processes, shared by every operator view.

Start, stop, restart, detection of processes left by an earlier session, and
each process's output live here. Views (TUI Launch page today, Logs and web
later) subscribe for changes and read ``instance.output``; none of them own a
process or a log stream.
"""
from __future__ import annotations

import asyncio
import codecs
import contextlib
import dataclasses
import json
import os
import subprocess
import sys
from typing import Callable

from tui.process_service import launch_command, read_pid, stop_process
from tui.shared import PATHS, SCRIPT_DIR, STATE, BotInstance, check_pid_running
from bot_config import config_scope

LOG_READ_BYTES = 4096
Listener = Callable[[str, BotInstance, "str | None"], None]


async def stream_lines(stream, emit, keep_running=lambda: True):
    """Emit complete lines, keeping UTF-8 characters split across reads intact through EOF."""
    decoder = codecs.getincrementaldecoder("utf-8")(errors="replace")
    pending = []
    while keep_running():
        try:
            chunk = await asyncio.wait_for(stream.read(LOG_READ_BYTES), timeout=0.1)
        except asyncio.TimeoutError:
            continue
        if not chunk:
            pending.append(decoder.decode(b"", final=True))
            break
        lines = decoder.decode(chunk).split("\n")
        pending.append(lines[0])
        if len(lines) > 1:
            emit("".join(pending).rstrip("\r"))
            for line in lines[1:-1]:
                emit(line.rstrip("\r"))
            pending = [lines[-1]]
    remainder = "".join(pending).rstrip("\r")
    if remainder:
        emit(remainder)


class InstanceManager:
    """Events: ``started``, ``log`` (with the line), ``stopped``."""

    def __init__(self, state=STATE, paths=PATHS):
        self.state = state
        self.paths = paths
        self._listeners: list[Listener] = []
        self._tasks: set[asyncio.Task] = set()

    # ── observation ──────────────────────────────────────────────────────────
    def subscribe(self, listener: Listener) -> Callable[[], None]:
        self._listeners.append(listener)
        return lambda: self._listeners.remove(listener) if listener in self._listeners else None

    def _emit(self, event: str, instance: BotInstance, line: str | None = None) -> None:
        for listener in list(self._listeners):
            try:
                listener(event, instance, line)
            except Exception:
                pass  # A closed view must not stop a process or its log.

    def log(self, instance: BotInstance, line: str) -> None:
        instance.output.append(line)
        self._emit("log", instance, line)

    def get(self, name: str) -> BotInstance | None:
        return self.state.instances.get(name)

    @property
    def instances(self) -> list[BotInstance]:
        return list(self.state.instances.values())

    def _track(self, coroutine) -> asyncio.Task:
        task = asyncio.create_task(coroutine)
        self._tasks.add(task)
        task.add_done_callback(self._tasks.discard)
        return task

    # ── lifecycle ────────────────────────────────────────────────────────────
    async def start(self, instance: BotInstance, settings=None) -> BotInstance:
        """Launch the agent; ``settings`` scopes the command to that agent's config (web, multi-agent hosts)."""
        name = instance.bot_name
        if self.state.is_bot_running(name):
            raise RuntimeError(f"{name} is already running")
        if self.state.is_chat_hosted(name):
            raise RuntimeError(f"{name} is connected in Chat. Close its local runtime before launching Discord.")
        previous = self.get(name)
        if previous is not None:
            instance.output = previous.output  # Keep earlier runs' output across restarts.
        self.state.instances[name] = instance
        with config_scope(settings) if settings is not None else contextlib.nullcontext():
            command = launch_command(instance)
        self.log(instance, f"$ {' '.join(command)}")
        options = ({"creationflags": subprocess.CREATE_NEW_PROCESS_GROUP} if sys.platform == "win32"
                   else {"start_new_session": True})
        instance.process = await asyncio.create_subprocess_exec(
            *command, stdout=asyncio.subprocess.PIPE, stderr=asyncio.subprocess.STDOUT,
            cwd=str(getattr(self.paths, "root", SCRIPT_DIR)), env={**os.environ, "PYTHONIOENCODING": "utf-8"}, **options)
        instance.running = True
        instance.external_pid = None
        self.log(instance, f"pid={instance.process.pid}")
        self._write_pid(instance)
        self._emit("started", instance)
        self._track(self._observe(instance))
        return instance

    async def _observe(self, instance: BotInstance) -> None:
        process = instance.process
        try:
            await stream_lines(process.stdout, lambda line: self.log(instance, line), lambda: instance.running)
            if instance.running:
                await process.wait()
        finally:
            await self._finished(instance, f"exited code={process.returncode}")

    async def _finished(self, instance: BotInstance, message: str) -> None:
        if self.get(instance.bot_name) is not instance:
            return  # Superseded by a newer start.
        was_running = instance.running
        instance.running = False
        self.paths.bot_pid(instance.bot_name).unlink(missing_ok=True)
        if was_running or message:
            self.log(instance, message)
        self._emit("stopped", instance)

    async def stop(self, name: str) -> None:
        instance = self.get(name)
        if instance is None or not instance.running or instance.pid is None:
            return
        instance.running = False
        await stop_process(instance.pid, instance.process, lambda text: self.log(instance, text))
        self.paths.bot_pid(name).unlink(missing_ok=True)
        self.log(instance, "stopped")
        self._emit("stopped", instance)

    async def stop_all(self, owned_only: bool = False) -> None:
        """Stop every running agent; ``owned_only`` spares processes detected from an earlier session.

        Quitting an operator surface uses owned_only, so it never stops a bot it did not start.
        """
        await asyncio.gather(*(self.stop(item.bot_name) for item in self.instances
                               if item.running and not (owned_only and item.external_pid is not None)),
                             return_exceptions=True)

    async def restart(self, name: str) -> BotInstance:
        """Run again with the settings this agent last ran with."""
        instance = self.get(name)
        if instance is None:
            raise RuntimeError(f"{name} has not been launched in this session")
        await self.stop(name)
        fresh = dataclasses.replace(instance, process=None, running=False, external_pid=None, worker=None)
        return await self.start(fresh)

    # ── processes from an earlier session ────────────────────────────────────
    async def scan_existing(self) -> list[BotInstance]:
        found = []
        if not self.paths.cache_dir.exists():
            return found
        for pid_file in self.paths.cache_dir.glob("*/bot.pid"):
            try:
                data = read_pid(pid_file)
            except (ValueError, OSError):
                continue
            name = data.get("bot_name", pid_file.parent.name)
            if self.state.is_bot_running(name):
                continue
            if not await asyncio.to_thread(check_pid_running, data["pid"]):
                pid_file.unlink(missing_ok=True)
                continue
            instance = BotInstance(
                bot_name=name, api=data.get("api", "?"), model=data.get("model", "?"),
                dmn_api=data.get("dmn_api"), dmn_model=data.get("dmn_model"),
                reader_api=data.get("reader_api"), reader_model=data.get("reader_model"),
                running=True, external_pid=data["pid"])
            self.state.instances[name] = instance
            self.log(instance, f"detected existing process pid={data['pid']}; its earlier output is not available")
            self._emit("started", instance)
            self._track(self._watch_external(instance))
            found.append(instance)
        return found

    async def _watch_external(self, instance: BotInstance) -> None:
        while instance.running:
            await asyncio.sleep(3)
            if instance.running and not await asyncio.to_thread(check_pid_running, instance.external_pid):
                await self._finished(instance, f"process pid={instance.external_pid} exited")
                return

    def _write_pid(self, instance: BotInstance) -> None:
        try:
            path = self.paths.bot_pid(instance.bot_name)
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(json.dumps({
                "pid": instance.process.pid, "bot_name": instance.bot_name,
                "api": instance.api, "model": instance.model,
                "dmn_api": instance.dmn_api, "dmn_model": instance.dmn_model,
                "reader_api": instance.reader_api, "reader_model": instance.reader_model,
            }), encoding="utf-8")
        except OSError:
            pass  # Reattachment after a TUI restart is a convenience.


MANAGER = InstanceManager()
