"""Files every surface reads: run records, the active-run marker and the promoted model.

  cache/AGENT/sleeptime/
    sleep.json          present only while a run is active (pid, run id, stage)
    state.json          current and previous promoted models
    runs/RUN_ID/run.json, run.log, data/, adapter/, export/
    models/             default models_dir: AGENT-dmn-BASE-DATE-QUANT.gguf + .json sidecar
    baseline/           the untrained base, quantized the same way, for eval
"""
from __future__ import annotations

import json
import os
import re
import uuid
from datetime import datetime
from pathlib import Path

STAGES = ('gate', 'acquire', 'build', 'train', 'export', 'baseline', 'eval', 'promote')
ACTIVE = {'queued', 'waiting', 'running'}


def now() -> str:
    return datetime.now().isoformat(timespec='seconds')


def atomic_json(path: Path, value) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f'.{path.name}.{uuid.uuid4().hex}.tmp')
    temporary.write_text(json.dumps(value, indent=2, ensure_ascii=False, default=str), encoding='utf-8')
    os.replace(temporary, path)


def read_json(path: Path, default=None):
    try:
        return json.loads(path.read_text(encoding='utf-8'))
    except (OSError, ValueError):
        return default


def slug(text: str) -> str:
    return re.sub(r'[^A-Za-z0-9.-]+', '-', text).strip('-')


class Paths:
    def __init__(self, cache_dir: Path, agent: str, models_dir: str | None = None):
        self.cache_dir = Path(cache_dir)
        self.agent = agent
        self.agent_dir = self.cache_dir / agent
        self.root = self.agent_dir / 'sleeptime'
        self.runs = self.root / 'runs'
        self.marker = self.root / 'sleep.json'
        self.state = self.root / 'state.json'
        self.baseline = self.root / 'baseline'
        self.models = Path(models_dir).expanduser() if models_dir else self.root / 'models'
        self.lease = self.agent_dir / 'runtime.lock'
        self.overrides = self.agent_dir / 'config_overrides.json'

    def run_dir(self, run_id: str) -> Path:
        return self.runs / run_id


def new_run(paths: Paths, trigger: str, method: str, base_model: str | None) -> dict:
    run_id = datetime.now().strftime('%Y%m%d-%H%M%S') + '-' + uuid.uuid4().hex[:6]
    record = {'id': run_id, 'agent': paths.agent, 'trigger': trigger, 'method': method,
              'base_model': base_model, 'status': 'queued', 'created': now(), 'started': None,
              'finished': None, 'pid': os.getpid(), 'stage': None, 'error': None,
              'stages': {name: {'status': 'pending'} for name in STAGES},
              'counts': {}, 'metrics': {}, 'eval': {}, 'model': None, 'promoted': False}
    save_run(paths, record)
    return record


def save_run(paths: Paths, record: dict) -> None:
    atomic_json(paths.run_dir(record['id']) / 'run.json', record)


def load_run(paths: Paths, run_id: str) -> dict | None:
    if not re.fullmatch(r'[\w-]{1,80}', run_id or ''):
        raise ValueError('Invalid run id')
    return read_json(paths.run_dir(run_id) / 'run.json')


def list_runs(paths: Paths, limit: int = 20) -> list[dict]:
    if not paths.runs.exists():
        return []
    records = [read_json(d / 'run.json') for d in sorted(paths.runs.iterdir(), reverse=True) if d.is_dir()]
    return [r for r in records if r][:limit]


def log_tail(paths: Paths, run_id: str, lines: int = 200) -> list[str]:
    path = paths.run_dir(run_id) / 'run.log'
    if not path.exists():
        return []
    with path.open('rb') as f:
        f.seek(0, os.SEEK_END)
        size = f.tell()
        f.seek(max(0, size - 256 * 1024))
        text = f.read().decode('utf-8', errors='replace')
    return text.splitlines()[-lines:]


TRAINING_KEYS = ('loss', 'rewards/accuracies', 'rewards/margins', 'rewards/chosen', 'rewards/rejected',
                 'learning_rate', 'grad_norm', 'epoch', 'peak_vram_gb', 'step', 'time')


def training_metrics(paths: Paths, run_id: str) -> list[dict]:
    """One entry per logged training step, streamed by the worker while it trains."""
    run_dir = paths.run_dir(run_id)
    entries = []
    if (run_dir / 'metrics.jsonl').exists():
        for line in (run_dir / 'metrics.jsonl').read_text(encoding='utf-8').splitlines():
            try:
                entries.append(json.loads(line))
            except ValueError:
                continue  # a line still being written
    else:  # runs from before streaming
        entries = read_json(run_dir / 'metrics.json', []) or []
    steps = [e for e in entries if 'loss' in e]
    for index, entry in enumerate(steps, 1):
        entry.setdefault('step', index)
    # Per-source series (real vs noise pairs) come from the native trainer as source/NAME/KEY.
    return [{k: v for k, v in e.items() if k in TRAINING_KEYS or k.startswith('source/')} for e in steps]


def held_out_metrics(paths: Paths, run_id: str) -> list[dict]:
    """Held-out scores logged during training (eval_* entries with a step)."""
    run_dir = paths.run_dir(run_id)
    if (run_dir / 'metrics.jsonl').exists():
        entries = []
        for line in (run_dir / 'metrics.jsonl').read_text(encoding='utf-8').splitlines():
            try:
                entries.append(json.loads(line))
            except ValueError:
                continue
    else:
        entries = read_json(run_dir / 'metrics.json', []) or []
    return [{k: v for k, v in e.items() if k == 'step' or k.startswith('eval_')}
            for e in entries if 'eval_loss' in e and 'step' in e]


def training_progress(paths: Paths, run_id: str) -> dict | None:
    return read_json(paths.run_dir(run_id) / 'progress.json')


def write_marker(paths: Paths, record: dict) -> None:
    atomic_json(paths.marker, {'run_id': record['id'], 'pid': os.getpid(), 'stage': record['stage'],
                               'status': record['status'], 'started': record['started'] or record['created']})


def read_marker(paths: Paths) -> dict | None:
    return read_json(paths.marker)


def clear_marker(paths: Paths, run_id: str) -> None:
    marker = read_marker(paths)
    if marker and marker.get('run_id') == run_id:
        paths.marker.unlink(missing_ok=True)


def model_state(paths: Paths) -> dict:
    return read_json(paths.state, {'current': None, 'previous': []})


def set_dmn_route(paths: Paths, provider: str | None, model: str | None) -> None:
    """Point (or reset) the DMN route in config_overrides.json; applies on next launch."""
    values = read_json(paths.overrides, {}) or {}
    dmn = values.setdefault('dmn', {})
    if model:
        dmn['dmn_api_type'], dmn['dmn_model'] = provider, model
    else:
        dmn.pop('dmn_api_type', None)
        dmn.pop('dmn_model', None)
        if not dmn:
            values.pop('dmn')
    atomic_json(paths.overrides, values)


def promote(paths: Paths, model: dict, provider: str) -> dict:
    state = model_state(paths)
    current = state.get('current')
    if current and current.get('name') == model['name']:
        return state
    previous = [m for m in state.get('previous', []) if m.get('name') != model['name']]
    if current:
        previous.insert(0, current)
    state = {'current': {**model, 'promoted_at': now(), 'provider': provider}, 'previous': previous}
    atomic_json(paths.state, state)
    set_dmn_route(paths, provider, model['name'])
    return state


def rollback(paths: Paths) -> dict:
    state = model_state(paths)
    previous = list(state.get('previous', []))
    while previous and not Path(previous[0].get('path', '')).exists():
        previous.pop(0)
    if not previous:
        raise RuntimeError('No earlier promoted model is available to roll back to')
    target = previous.pop(0)
    state = {'current': {**target, 'promoted_at': now()}, 'previous': previous}
    atomic_json(paths.state, state)
    set_dmn_route(paths, target.get('provider'), target['name'])
    return state


def prune_models(paths: Paths, keep_last: int) -> list[str]:
    """Delete nightly GGUFs beyond keep_last, never the current or previous model."""
    state = model_state(paths)
    protected = {m.get('path') for m in [state.get('current'), *(state.get('previous') or [])[:1]] if m}
    prefix = f'{paths.agent}-dmn-'
    models = sorted((p for p in paths.models.glob(prefix + '*.gguf')), key=lambda p: p.stat().st_mtime, reverse=True)
    removed = []
    for path in [p for p in models if str(p) not in protected][keep_last:]:
        path.unlink(missing_ok=True)
        path.with_suffix('.json').unlink(missing_ok=True)
        removed.append(str(path))
    return removed
