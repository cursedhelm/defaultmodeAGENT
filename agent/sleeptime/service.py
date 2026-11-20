"""What the CLI, TUI and web app call. Everything here is quick and synchronous:
long work is a detached runner process (`run_cli.py AGENT --sleep run`) or a
detached download, observed through the ledger files.
"""
from __future__ import annotations

import os
import signal
import subprocess
import sys
from pathlib import Path

from bot_config import config_for_agent
from sleeptime import gate, hub, ledger, schedule
from sleeptime.ledger import Paths, now
from sleeptime.runner import TRAINER, studio_python

DETACHED = (subprocess.CREATE_NEW_PROCESS_GROUP | subprocess.DETACHED_PROCESS) if os.name == 'nt' else 0

# Run settings a surface may change between runs (everything else lives in Config).
EDITABLE = ('method', 'dpo_learning_rate', 'sft_learning_rate', 'dpo_beta', 'epochs', 'max_steps',
            'gradient_accumulation_steps', 'lora_r', 'lora_alpha', 'max_seq_length', 'max_prompt_chars',
            'max_reflection_chars', 'rerender_prompts', 'thinned_only', 'quantization', 'eval_prompts',
            'eval_max_tokens', 'promote_margin', 'auto_promote', 'torch_compile', 'backend', 'eval_every_steps',
            'noise_ratio', 'noise_vocabulary', 'training_mode', 'bake_learning_rate', 'bake_max_rows', 'bake_sft_weight',
            'bake_max_chars', 'bake_chunk_chars', 'bake_shadow_min_overlap', 'bake_min_distinct2',
            'bake_max_compression')


def _field_type(field) -> str:
    import typing
    annotation = field.annotation
    if typing.get_origin(annotation) is typing.Literal:
        return 'choice:' + ','.join(map(str, typing.get_args(annotation)))
    return {bool: 'bool', int: 'int', float: 'float'}.get(annotation, 'str')


def pid_alive(pid: int | None) -> bool:
    if not pid:
        return False
    try:
        import psutil
        return psutil.pid_exists(pid) and psutil.Process(pid).status() != psutil.STATUS_ZOMBIE
    except ImportError:
        pass
    except Exception:
        return False
    if os.name == 'nt':
        import ctypes
        handle = ctypes.windll.kernel32.OpenProcess(0x1000, False, pid)
        if not handle:
            return False
        code = ctypes.c_ulong()
        ctypes.windll.kernel32.GetExitCodeProcess(handle, ctypes.byref(code))
        ctypes.windll.kernel32.CloseHandle(handle)
        return code.value == 259  # STILL_ACTIVE
    try:
        os.kill(pid, 0)
        return True
    except OSError:
        return False


class SleepService:
    def __init__(self, home: Path, agent: str):
        self.home = Path(home)
        self.agent = agent
        self.settings = config_for_agent(agent)
        self.config = self.settings.sleep
        self.paths = Paths(self.home / 'cache', agent, self.config.models_dir)

    # -- observation -------------------------------------------------------
    def active_run(self) -> dict | None:
        """The running run, after reconciling a marker left by a killed process."""
        marker = ledger.read_marker(self.paths)
        if not marker:
            return None
        record = ledger.load_run(self.paths, marker['run_id'])
        if pid_alive(marker.get('pid')):
            return record or marker
        if record and record.get('status') in ledger.ACTIVE:
            record.update(status='interrupted', finished=now(), error='runner process ended unexpectedly')
            ledger.save_run(self.paths, record)
        self.paths.marker.unlink(missing_ok=True)
        return None

    def status(self, check_gate: bool = True) -> dict:
        base = self.config.base_model
        report = gate.check(self.paths.cache_dir, self.settings)[0].as_dict() if check_gate else None
        runs = ledger.list_runs(self.paths, 10)
        # A queued record whose runner never started (or died before the marker).
        for record in runs:
            if record.get('status') in ledger.ACTIVE and not pid_alive(record.get('pid')):
                record.update(status='interrupted', finished=record.get('finished') or now())
                ledger.save_run(self.paths, record)
        return {
            'agent': self.agent,
            'base_model': base, 'base_cached': hub.cached(base) if base else False,
            'method': self.config.method, 'quantization': self.config.quantization,
            'models_dir': str(self.paths.models), 'serve_provider': self.config.serve_provider,
            'auto_promote': self.config.auto_promote,
            'gate': report, 'active': self.active_run(), 'runs': runs,
            'models': ledger.model_state(self.paths),
            'schedule': {'time': self.config.schedule, **schedule.query(self.agent)},
            'download': self.download_status(),
            'hf_token': hub.token_available(),
        }

    def run(self, run_id: str, lines: int = 200) -> dict:
        """A run with its log tail, per-step training metrics and live progress."""
        record = ledger.load_run(self.paths, run_id)
        if not record:
            raise FileNotFoundError(f'Unknown sleep run {run_id}')
        return {'run': record, 'log': ledger.log_tail(self.paths, run_id, lines),
                'metrics': ledger.training_metrics(self.paths, run_id),
                'held_out': ledger.held_out_metrics(self.paths, run_id),
                'progress': record.get('progress') or ledger.training_progress(self.paths, run_id)}

    # -- run settings ------------------------------------------------------
    def run_settings(self) -> dict:
        """The run settings the surfaces edit, with their values, defaults and descriptions."""
        fields = type(self.config).model_fields
        defaults = type(self.config)()
        return {name: {'value': getattr(self.config, name), 'default': getattr(defaults, name),
                       'description': fields[name].description or '', 'type': _field_type(fields[name])}
                for name in EDITABLE}

    def update_run_settings(self, values: dict) -> dict:
        """Validate and save run settings; the next run picks them up."""
        unknown = set(values) - set(EDITABLE)
        if unknown:
            raise ValueError(f"Not editable here: {', '.join(sorted(unknown))}")
        updated = type(self.config).model_validate({**self.config.model_dump(), **values})
        overrides = ledger.read_json(self.paths.overrides, {}) or {}
        overrides.setdefault('sleep', {}).update({k: getattr(updated, k) for k in values})
        ledger.atomic_json(self.paths.overrides, overrides)
        self.config = self.settings.sleep = updated
        return self.run_settings()

    # -- control -----------------------------------------------------------
    def start(self, method: str | None = None) -> dict:
        """Check the gate now, then hand the run to a detached runner process."""
        if not self.config.base_model:
            raise ValueError('Select a base model first')
        if method not in (None, 'sft', 'dpo'):
            raise ValueError('method must be sft or dpo')
        if self.active_run():
            raise RuntimeError('A sleep run is already active for this agent')
        report, _ = gate.check(self.paths.cache_dir, self.settings)
        if not report.open:
            raise RuntimeError('Agents are still running: ' + '; '.join(report.blockers))
        record = ledger.new_run(self.paths, 'manual', method or self.config.method, self.config.base_model)
        command = [sys.executable, str(self.home / 'run_cli.py'), self.agent, '--sleep', 'run',
                   '--run-id', record['id']] + (['--method', method] if method else [])
        run_dir = self.paths.run_dir(record['id'])
        with (run_dir / 'runner.out').open('ab') as out:
            process = subprocess.Popen(command, cwd=self.home, stdout=out, stderr=subprocess.STDOUT,
                                       stdin=subprocess.DEVNULL, creationflags=DETACHED,
                                       start_new_session=os.name != 'nt')
        record['pid'] = process.pid
        ledger.save_run(self.paths, record)
        return record

    def cancel(self) -> dict:
        marker = ledger.read_marker(self.paths)
        runs = ledger.list_runs(self.paths, 5)
        record = (ledger.load_run(self.paths, marker['run_id']) if marker else
                  next((r for r in runs if r.get('status') in ledger.ACTIVE), None))
        if not record:
            raise RuntimeError('No sleep run is active')
        pid = (marker or {}).get('pid') or record.get('pid')
        if pid_alive(pid):
            if os.name == 'nt':
                subprocess.run(['taskkill', '/PID', str(pid), '/T', '/F'], capture_output=True, timeout=30)
            else:
                os.killpg(os.getpgid(pid), signal.SIGTERM)
        record.update(status='cancelled', finished=now(), error='cancelled by operator')
        ledger.save_run(self.paths, record)
        self.paths.marker.unlink(missing_ok=True)
        return record

    def promote(self, run_id: str) -> dict:
        record = ledger.load_run(self.paths, run_id)
        model = (record or {}).get('model')
        if not model or not Path(model['path']).exists():
            raise FileNotFoundError('That run has no exported model on disk')
        return ledger.promote(self.paths, model, self.config.serve_provider)

    def rollback(self) -> dict:
        return ledger.rollback(self.paths)

    # -- models ------------------------------------------------------------
    def select(self, repo: str, revision: str | None = None) -> dict:
        info = hub.model_info(repo)
        if not info['full_weight']:
            raise ValueError(f'{repo} is not a full-weight text model (quantized, converted or not text-capable)')
        values = ledger.read_json(self.paths.overrides, {}) or {}
        sleep = values.setdefault('sleep', {})
        sleep['base_model'] = repo
        sleep['base_revision'] = revision
        type(self.config).model_validate({**self.config.model_dump(), **sleep})
        ledger.atomic_json(self.paths.overrides, values)
        self.config = self.settings.sleep = self.config.model_copy(update={'base_model': repo, 'base_revision': revision})
        return info

    def download_status(self) -> dict | None:
        state = ledger.read_json(self.paths.root / 'download.json')
        if not state:
            return None
        if state.get('status') == 'running' and not pid_alive(state.get('pid')):
            state['status'] = 'succeeded' if hub.cached(state['repo']) else 'failed'
            ledger.atomic_json(self.paths.root / 'download.json', state)
        return state

    def download(self, repo: str | None = None) -> dict:
        repo = repo or self.config.base_model
        if not repo:
            raise ValueError('Select a base model first')
        current = self.download_status()
        if current and current.get('status') == 'running':
            raise RuntimeError(f"Already downloading {current['repo']}")
        self.paths.root.mkdir(parents=True, exist_ok=True)
        log = self.paths.root / 'download.log'
        command = [studio_python(self.settings), '-I', str(TRAINER), 'download', '--repo', repo]
        if self.config.base_revision and repo == self.config.base_model:
            command += ['--revision', self.config.base_revision]
        with log.open('ab') as out:
            process = subprocess.Popen(command, cwd=self.paths.root, stdout=out, stderr=subprocess.STDOUT,
                                       stdin=subprocess.DEVNULL, creationflags=DETACHED,
                                       start_new_session=os.name != 'nt')
        state = {'repo': repo, 'pid': process.pid, 'status': 'running', 'started': now(), 'log': str(log)}
        ledger.atomic_json(self.paths.root / 'download.json', state)
        return state

    # -- scheduling --------------------------------------------------------
    def set_schedule(self, at: str | None) -> dict:
        values = ledger.read_json(self.paths.overrides, {}) or {}
        values.setdefault('sleep', {})['schedule'] = at
        type(self.config).model_validate({**self.config.model_dump(), 'schedule': at})
        result = schedule.create(self.home, self.agent, at) if at else schedule.delete(self.agent)
        ledger.atomic_json(self.paths.overrides, values)
        self.config = self.settings.sleep = self.config.model_copy(update={'schedule': at})
        return {'time': at, **result}


def search(query: str, author: str | None = None, limit: int = 20) -> list[dict]:
    return hub.search(query, author=author or None, limit=limit)
