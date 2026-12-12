"""Sleep starts only once main inference has stopped.

Three checks, all read-only except the lease held for the trained agent:
  * no agent profile holds its runtime lease (Discord, CLI, web or TUI chat)
  * Unsloth Studio is neither training nor serving a loaded model
  * the GPU has the configured free VRAM
Every agent is checked, not only the one being trained: they share one GPU.
"""
from __future__ import annotations

import json
import shutil
import subprocess
import urllib.request
from dataclasses import dataclass, field
from pathlib import Path

from runtime_lease import RuntimeLease
from sleeptime.ledger import read_json, read_marker, Paths


@dataclass
class GateReport:
    blockers: list[str] = field(default_factory=list)
    notes: list[str] = field(default_factory=list)
    free_vram_gb: float | None = None

    @property
    def open(self) -> bool:
        return not self.blockers

    def as_dict(self) -> dict:
        return {'open': self.open, 'blockers': self.blockers, 'notes': self.notes,
                'free_vram_gb': self.free_vram_gb}


def _host(agent_dir: Path) -> str:
    pid = read_json(agent_dir / 'bot.pid')
    if isinstance(pid, dict) and pid.get('pid'):
        return f"Discord pid {pid['pid']}"
    if isinstance(pid, int):
        return f'Discord pid {pid}'
    return 'CLI, web or TUI chat'


def live_agents(cache_dir: Path, hold: str | None = None) -> tuple[list[str], RuntimeLease | None]:
    """Names (with host) of agents holding their lease; optionally keep one lease."""
    blockers, held = [], None
    for lock in sorted(Path(cache_dir).glob('*/runtime.lock')):
        agent_dir = lock.parent
        marker = read_marker(Paths(cache_dir, agent_dir.name))
        try:
            lease = RuntimeLease(lock)
        except RuntimeError:
            if marker:
                blockers.append(f'{agent_dir.name}: sleeping (run {marker.get("run_id")})')
            else:
                blockers.append(f'{agent_dir.name}: running ({_host(agent_dir)})')
            continue
        if hold and agent_dir.name.casefold() == hold.casefold():
            held = lease
        else:
            lease.close()
    return blockers, held


def _get(url: str, timeout: float = 3.0):
    with urllib.request.urlopen(url, timeout=timeout) as response:
        return json.loads(response.read().decode('utf-8'))


def studio_blockers(studio_base: str | None) -> tuple[list[str], list[str]]:
    if not studio_base:
        return [], []
    base = studio_base.rstrip('/').removesuffix('/v1')
    try:
        training = _get(base + '/api/train/status')
        inference = _get(base + '/api/inference/status')
    except Exception:
        return [], ['Unsloth Studio is not reachable; assuming it is not serving']
    blockers = []
    if training.get('is_training_running'):
        blockers.append('Unsloth Studio: a training job is running')
    if inference.get('active_model') or inference.get('loaded'):
        blockers.append(f"Unsloth Studio: model loaded ({inference.get('active_model') or inference.get('model_identifier') or 'unknown'}); unload it in Studio")
    return blockers, []


def free_vram_gb() -> float | None:
    exe = shutil.which('nvidia-smi')
    if not exe:
        return None
    try:
        out = subprocess.run([exe, '--query-gpu=memory.free', '--format=csv,noheader,nounits'],
                             capture_output=True, text=True, timeout=10).stdout
        return round(float(out.splitlines()[0]) / 1024, 1)
    except (OSError, ValueError, IndexError, subprocess.TimeoutExpired):
        return None


def check(cache_dir: Path, settings, hold: str | None = None) -> tuple[GateReport, RuntimeLease | None]:
    """Report blockers; with `hold`, also return that agent's lease if the gate opens."""
    report = GateReport()
    agents, lease = live_agents(cache_dir, hold)
    report.blockers += agents
    studio, notes = studio_blockers(settings.providers.unsloth.api_base)
    report.blockers += studio
    report.notes += notes
    report.free_vram_gb = free_vram_gb()
    if report.free_vram_gb is None:
        report.notes.append('nvidia-smi unavailable; VRAM not verified')
    elif report.free_vram_gb < settings.sleep.min_free_vram_gb:
        report.blockers.append(f'GPU: {report.free_vram_gb} GB free, a run needs {settings.sleep.min_free_vram_gb:g} GB '
                               '(another process is holding VRAM)')
    if not report.open and lease:
        lease.close()
        lease = None
    return report, lease
