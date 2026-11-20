"""One sleep run: gate, acquire, build, train, export, baseline, eval, promote.

Runs in its own process (`run_cli.py AGENT --sleep run`), started by a surface,
by hand, or by Task Scheduler, so closing a surface never interrupts training.
GPU stages run as `trainer.py` subprocesses under Unsloth Studio's Python; each
exits before the next starts, so only one model is ever on the GPU.
"""
from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
import time
from datetime import datetime, timedelta
from pathlib import Path

from runtime_lease import RuntimeLease
from sleeptime import evaluate, gate, hub, ledger, pairs
from sleeptime.ledger import Paths, now

TRAINER = Path(__file__).with_name('trainer.py')


def studio_python(settings) -> str:
    if settings.sleep.studio_python:
        return str(Path(settings.sleep.studio_python).expanduser())
    root = Path.home() / '.unsloth' / 'studio' / 'unsloth_studio'
    candidate = root / ('Scripts/python.exe' if os.name == 'nt' else 'bin/python')
    if not candidate.exists():
        raise FileNotFoundError('Unsloth Studio Python not found; set sleep.studio_python')
    return str(candidate)


def llama_server(settings) -> str:
    if settings.sleep.llama_server:
        return str(Path(settings.sleep.llama_server).expanduser())
    build = Path.home() / '.unsloth' / 'llama.cpp' / 'build' / 'bin'
    for candidate in (build / 'Release' / 'llama-server.exe', build / 'llama-server.exe', build / 'llama-server'):
        if candidate.exists():
            return str(candidate)
    found = shutil.which('llama-server')
    if not found:
        raise FileNotFoundError("Unsloth's llama-server not found; set sleep.llama_server")
    return found


def training_settings(settings) -> dict:
    s = settings.sleep
    return {key: getattr(s, key) for key in (
        'max_seq_length', 'lora_r', 'lora_alpha', 'epochs', 'sft_learning_rate', 'dpo_learning_rate',
        'dpo_beta', 'batch_size', 'gradient_accumulation_steps', 'max_steps', 'max_vram_fraction',
        'torch_compile', 'eval_every_steps', 'batch_tokens')} | {
        'revision': s.base_revision}


NATIVE_TRAINER = Path(__file__).with_name('train') / '__main__.py'


def trainer_python(settings) -> str:
    if settings.sleep.trainer_python:
        return str(Path(settings.sleep.trainer_python).expanduser())
    root = Path(__file__).resolve().parents[2] / '.venv-train'
    candidate = root / ('Scripts/python.exe' if os.name == 'nt' else 'bin/python')
    if not candidate.exists():
        raise FileNotFoundError('.venv-train not found; create it (docs/trainer/plan.md, Phase 0) '
                                'or set sleep.trainer_python')
    return str(candidate)


def llama_cpp_dir(settings) -> Path:
    if settings.sleep.llama_cpp_dir:
        return Path(settings.sleep.llama_cpp_dir).expanduser()
    return Path.home() / '.unsloth' / 'llama.cpp'


def worker_command(settings, args) -> list[str]:
    """Train and export run on the configured backend; download stays on Studio's Python for now."""
    if settings.sleep.backend == 'native' and args[0] in ('train', 'export'):
        extra = ['--llama-cpp', str(llama_cpp_dir(settings))] if args[0] == 'export' else []
        return [trainer_python(settings), '-I', str(NATIVE_TRAINER), *args, *extra]
    return [studio_python(settings), '-I', str(TRAINER), *args]


def run_worker(settings, paths: Paths, args, log_file, log) -> dict:
    """Run a GPU worker process, streaming its output to `log_file`."""
    command = worker_command(settings, list(args))
    log('$ ' + subprocess.list2cmdline(command[2:]))
    env = {**os.environ, 'PYTHONIOENCODING': 'utf-8', 'PYTHONUNBUFFERED': '1'}
    # Unsloth compiles into the working directory; one shared folder reuses it across runs.
    workdir = paths.root / 'worker'
    workdir.mkdir(parents=True, exist_ok=True)
    process = subprocess.Popen(command, cwd=workdir, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                               env=env, text=True, encoding='utf-8', errors='replace')
    result = None
    for line in process.stdout:
        line = line.rstrip('\n')
        if line.startswith('@@RESULT '):
            result = json.loads(line[len('@@RESULT '):])
        elif line.strip():
            log_file.write(line + '\n')
            log_file.flush()
    code = process.wait()
    if result is None:
        raise RuntimeError(f'{args[0]} failed (exit {code}); see the log')
    if code != 0:
        # The worker saves everything before emitting its result; a crash after
        # that is process teardown, not lost work.
        log(f'{args[0]} exited with {code} after reporting its result; continuing')
    return result


class Cancelled(Exception):
    pass


class Runner:
    def __init__(self, home: Path, agent: str, settings, trigger: str = 'manual',
                 method: str | None = None, run_id: str | None = None):
        self.home, self.agent, self.settings = Path(home), agent, settings
        self.config = settings.sleep
        self.paths = Paths(self.home / 'cache', agent, self.config.models_dir)
        self.method = method or self.config.method
        if run_id:
            self.record = ledger.load_run(self.paths, run_id)
            if not self.record:
                raise FileNotFoundError(f'Unknown sleep run {run_id}')
            self.record.update(pid=os.getpid(), trigger=trigger, method=self.method)
        else:
            self.record = ledger.new_run(self.paths, trigger, self.method, self.config.base_model)
        self.run_dir = self.paths.run_dir(self.record['id'])
        self.log_file = None
        self.lease = None
        self.store = None

    # -- bookkeeping -------------------------------------------------------
    def log(self, text: str) -> None:
        line = f'[{datetime.now():%H:%M:%S}] {text}'
        if self.log_file:
            self.log_file.write(line + '\n')
            self.log_file.flush()
        print(line, flush=True)

    def event(self, name: str, /, **data) -> None:
        if self.store:
            try:
                self.store.submit({'event': name, 'component': 'sleeptime', 'run_id': self.record['id'], **data})
            except Exception:
                pass

    def save(self) -> None:
        ledger.save_run(self.paths, self.record)
        if self.lease:
            ledger.write_marker(self.paths, self.record)

    def stage(self, name: str, status: str, /, **detail) -> None:
        entry = self.record['stages'][name]
        entry['status'] = status
        entry.update(detail)
        if status == 'running':
            entry['started'] = now()
            self.record['stage'] = name
        elif status in {'succeeded', 'failed', 'skipped'}:
            entry['finished'] = now()
            self.event('sleep_stage_completed', **{
                k: v for k, v in detail.items() if isinstance(v, (str, int, float, bool))},
                stage=name, stage_status=status)
        self.save()

    def worker(self, *args: str) -> dict:
        """Run trainer.py under Studio's Python, streaming its output to run.log."""
        return run_worker(self.settings, self.paths, args, self.log_file, self.log)

    # -- stages ------------------------------------------------------------
    def wait_for_gate(self, scheduled: bool) -> bool:
        self.stage('gate', 'running')
        deadline = datetime.now() + timedelta(minutes=self.config.window_minutes)
        while True:
            report, lease = gate.check(self.paths.cache_dir, self.settings, hold=self.agent)
            self.record['gate'] = report.as_dict()
            if report.open:
                self.lease = lease
                self.record['status'] = 'running'
                self.stage('gate', 'succeeded')
                return True
            self.log('Waiting: ' + '; '.join(report.blockers))
            if not scheduled or datetime.now() + timedelta(minutes=self.config.recheck_minutes) > deadline:
                self.record['status'] = 'blocked'
                self.stage('gate', 'failed', blockers=report.blockers)
                return False
            self.record['status'] = 'waiting'
            self.save()
            time.sleep(self.config.recheck_minutes * 60)

    def acquire(self) -> None:
        base = self.config.base_model
        if hub.cached(base):
            self.stage('acquire', 'skipped', note='already cached')
            return
        self.stage('acquire', 'running')
        args = ['download', '--repo', base] + (['--revision', self.config.base_revision] if self.config.base_revision else [])
        result = self.worker(*args)
        self.stage('acquire', 'succeeded', path=result['path'])

    @property
    def prompts_dir(self) -> Path | None:
        """The agent's YAML prompts, when prompts are re-rendered."""
        if not self.config.rerender_prompts:
            return None
        directory = self.home / 'agent' / 'prompts' / self.agent
        if not (directory / 'prompt_formats.yaml').exists():
            raise FileNotFoundError(f'No DMN templates in {directory}; set sleep.rerender_prompts to false')
        return directory

    def build(self) -> bool:
        self.stage('build', 'running')
        manifest = pairs.build(self.agent, self.paths.cache_dir, out_dir=self.run_dir / 'data',
                               thinned_only=self.config.thinned_only, max_prompt_chars=self.config.max_prompt_chars,
                               max_reflection_chars=self.config.max_reflection_chars, prompts_dir=self.prompts_dir)
        self.record['counts'] = manifest['counts']
        rows = manifest['counts'][f'{self.method}_rows']
        if not rows and self.config.training_mode != 'bake':
            self.stage('build', 'skipped', note='no training pairs yet')
            return False
        if self.config.training_mode == 'bake':
            return self.add_bake_rows(rows)
        if self.method == 'dpo' and self.config.noise_ratio > 0:
            self.add_noise_pairs(rows)
        self.stage('build', 'succeeded', rows=rows)
        return True

    @property
    def bake_ledger(self) -> Path:
        return self.paths.root / 'trained.json'

    def add_bake_rows(self, real_rows: int) -> bool:
        """Bake mode: new memories only; novelty pairs join the first bake only."""
        from sleeptime import bake
        if self.method != 'dpo' or self.config.backend != 'native':
            raise ValueError('bake mode needs method dpo and the native backend')
        previous = (ledger.read_json(self.bake_ledger, {}) or {}).get('adapter')
        first = not (previous and Path(previous).exists())
        rows, manifest = bake.build(self.agent, self.paths.cache_dir, self.config, self.bake_ledger)
        self.bake_hashes = manifest.pop('hashes')
        self.record['counts']['bake'] = manifest
        if not manifest['new_memories']:
            self.stage('build', 'skipped', note='nothing new to bake')
            return False
        path = self.run_dir / 'data' / 'dpo.jsonl'
        if first:
            if self.config.noise_ratio > 0:
                self.add_noise_pairs(real_rows)
            mode = 'a'
        else:
            mode = 'w'  # later bakes: only the new memories, continuing the adapter
        with path.open(mode, encoding='utf-8') as f:
            for row in rows:
                f.write(json.dumps(row, ensure_ascii=False) + '\n')
        # One pass over a bake: the step count follows the data, not sleep.max_steps.
        self.train_overrides = {'epochs': 1, 'max_steps': 0, 'batch_tokens': self.config.bake_batch_tokens,
                                'dpo_learning_rate': self.config.bake_learning_rate,
                                **({} if first else {'init_adapter': previous})}
        self.log(f"bake: {manifest['new_memories']} new memories, {manifest['rows']} rows "
                 f"({manifest['shadow_rows']} with a shadow negative); skipped {manifest['skipped']}"
                 + ('' if first else f'; continuing from {previous}'))
        self.stage('build', 'succeeded', rows=real_rows if first else 0, bake_rows=manifest['rows'])
        return True

    def add_noise_pairs(self, real_rows: int) -> None:
        """Experimental: append vocabulary-noise pairs (findings §33, docs/sleeptime_learning.md)."""
        if self.config.backend != 'native':
            self.log('noise pairs need the native trainer (sleep.backend = native); skipped')
            return
        import random
        from sleeptime import ablation
        ctx = ablation.prepare(self.agent, self.paths.cache_dir, self.prompts_dir, self.config)
        candidates = ablation.gap_fill_candidates(ctx['reflections'], set(), self.config.max_prompt_chars,
                                                  self.config.max_reflection_chars)
        rng = random.Random(self.record['id'])
        positives = rng.sample(candidates, min(len(candidates), round(self.config.noise_ratio * real_rows)))
        noise, stats = ablation.make_noise_rows(ctx, positives, self.config.noise_vocabulary == 'live_minus_shadow',
                                                rng.randrange(1 << 30))
        path = self.run_dir / 'data' / 'dpo.jsonl'
        with path.open('a', encoding='utf-8') as f:
            for row in noise:
                f.write(json.dumps(row, ensure_ascii=False) + '\n')
        self.record['counts'].update(noise_rows=len(noise), noise_vocabulary=self.config.noise_vocabulary,
                                     noise_vocabulary_size=stats['vocabulary'])
        self.log(f"added {len(noise)} noise pairs ({self.config.noise_vocabulary}, {stats['vocabulary']} terms)")

    def train(self) -> None:
        self.stage('train', 'running')
        settings = {**training_settings(self.settings), **getattr(self, 'train_overrides', {})}
        result = self.worker('train', '--method', self.method, '--base', self.config.base_model,
                             '--data', str(self.run_dir / 'data' / f'{self.method}.jsonl'),
                             '--out', str(self.run_dir), '--settings', json.dumps(settings))
        if getattr(self, 'bake_hashes', None):
            from sleeptime import bake
            bake.commit(self.bake_ledger, self.bake_hashes, self.record['id'], result.get('adapter'))
        self.record['metrics'] = result['metrics']
        checkpoints = self.run_dir / 'checkpoints'
        if checkpoints.is_dir() and not any(checkpoints.iterdir()):
            checkpoints.rmdir()
        self.stage('train', 'succeeded', **{k: v for k, v in result['metrics'].items() if v is not None})

    def _export(self, destination: Path, adapter: Path | None) -> Path:
        scratch = self.run_dir / ('export' if adapter else 'export-base')
        args = ['export', '--base', self.config.base_model, '--out', str(scratch),
                '--quant', self.config.quantization, '--max-seq-length', str(self.config.max_seq_length)]
        if adapter:
            args += ['--adapter', str(adapter)]
        elif self.config.base_revision:
            args += ['--revision', self.config.base_revision]
        result = self.worker(*args)
        destination.parent.mkdir(parents=True, exist_ok=True)
        shutil.move(result['gguf'], destination)
        # Unsloth leaves merged 16-bit weights in `scratch` and GGUFs (including any
        # vision projector) in a sibling `<scratch>_gguf`; the DMN needs neither.
        for leftover in (scratch, scratch.with_name(scratch.name + '_gguf')):
            shutil.rmtree(leftover, ignore_errors=True)
        return destination

    def export(self) -> dict:
        self.stage('export', 'running')
        base_name = ledger.slug(self.config.base_model.split('/')[-1])
        name = f'{self.agent}-dmn-{base_name}-{datetime.now():%Y%m%d-%H%M}-{self.config.quantization}'
        path = self._export(self.paths.models / f'{name}.gguf', self.run_dir / 'adapter')
        model = {'name': name, 'path': str(path), 'run_id': self.record['id'], 'method': self.method,
                 'base_model': self.config.base_model, 'base_revision': self.config.base_revision,
                 'quantization': self.config.quantization, 'created': now(),
                 'size_gb': round(path.stat().st_size / 1e9, 2), 'counts': self.record['counts'],
                 'metrics': self.record['metrics']}
        ledger.atomic_json(path.with_suffix('.json'), model)
        self.record['model'] = model
        self.stage('export', 'succeeded', name=name, size_gb=model['size_gb'])
        return model

    def baseline(self) -> Path:
        revision = ledger.slug(self.config.base_revision or 'main')
        path = self.paths.baseline / f"{ledger.slug(self.config.base_model)}-{revision}-{self.config.quantization}.gguf"
        if path.exists():
            self.stage('baseline', 'skipped', note='reusing quantized base', path=str(path))
            return path
        self.stage('baseline', 'running')
        self._export(path, None)
        self.stage('baseline', 'succeeded', path=str(path))
        return path

    def evaluate(self, candidate: dict, baseline: Path) -> tuple[bool, list[str]]:
        self.stage('eval', 'running')
        index_dir = self.paths.agent_dir / 'memory_index'
        reflections = pairs.read_reflections(pairs.log_database(self.paths.agent_dir))
        templates = pairs.load_templates(self.prompts_dir) if self.prompts_dir else None
        reflections, _ = pairs.render_all(reflections, templates)
        manifest = ledger.read_json(self.run_dir / 'data' / 'manifest.json', {})
        prompts = evaluate.held_out_prompts(reflections, set(manifest.get('training_seeds', [])),
                                            self.config.eval_prompts, self.config.max_prompt_chars, pairs.seed_digest)
        if not prompts:
            self.stage('eval', 'failed', note='no held-out prompts')
            return False, ['no held-out DMN prompts to evaluate on']
        judge = evaluate.IndexJudge(pairs.load_index(index_dir / 'memory_cache.pkl'),
                                    pairs.load_index(index_dir / 'shadow_memory_cache.pkl'),
                                    top_k=self.settings.dmn.top_k,
                                    similarity_threshold=self.settings.dmn.similarity_threshold)
        executable = llama_server(self.settings)
        models = {'baseline': baseline, 'candidate': Path(candidate['path'])}
        current = (ledger.model_state(self.paths).get('current') or {})
        if current.get('path') and Path(current['path']).exists():
            models['current'] = Path(current['path'])
        scores = {}
        order = list(models)
        for label, path in models.items():
            self.log(f'Evaluating {label}: {path.name} on {len(prompts)} prompts')

            def report(done, total, label=label):
                self.record['progress'] = {'stage': 'eval', 'model': label, 'models': order,
                                           'model_index': order.index(label), 'done': done, 'total': total}
                self.save()

            report(0, len(prompts))
            scores[label] = evaluate.evaluate_model(executable, path, prompts, judge, self.config, self.log_file,
                                                    self.run_dir / f'eval-{label}.jsonl', progress=report)
            # Partial scorecard, so surfaces can show finished models while the next runs.
            self.record['eval'] = {'scores': dict(scores), 'prompts': len(prompts)}
            self.save()
            self.log(f'{label}: {scores[label]}')
        self.record.pop('progress', None)
        passed, reasons = evaluate.verdict(scores['candidate'], scores['baseline'], scores.get('current'),
                                           self.config.promote_margin)
        self.record['eval'] = {'scores': scores, 'passed': passed, 'reasons': reasons, 'prompts': len(prompts)}
        self.stage('eval', 'succeeded', passed=passed)
        return passed, reasons

    def promote(self, model: dict, passed: bool, reasons: list[str]) -> None:
        if not passed:
            self.stage('promote', 'skipped', note='eval did not pass: ' + '; '.join(reasons))
            return
        if not self.config.auto_promote:
            self.stage('promote', 'skipped', note='auto_promote is off; promote it from a surface')
            return
        self.stage('promote', 'running')
        ledger.promote(self.paths, model, self.config.serve_provider)
        removed = ledger.prune_models(self.paths, self.config.keep_last)
        self.record['promoted'] = True
        self.stage('promote', 'succeeded', model=model['name'], pruned=len(removed))

    # -- lifecycle ---------------------------------------------------------
    def run(self, scheduled: bool = False) -> dict:
        self.run_dir.mkdir(parents=True, exist_ok=True)
        self.log_file = (self.run_dir / 'run.log').open('a', encoding='utf-8')
        try:
            from logger.log_store import SQLLogStore, database_path
            self.store = SQLLogStore(database_path(self.agent, self.settings.logging), self.agent)
        except Exception:
            self.store = None
        global_lock = None
        try:
            if not self.config.base_model:
                raise ValueError('Select a base model first (sleep.base_model)')
            try:
                global_lock = RuntimeLease(self.paths.cache_dir / 'sleeptime.lock')
            except RuntimeError:
                raise RuntimeError('Another sleep run is already active') from None
            self.record.update(started=now(), status='running')
            self.save()
            self.log(f'Sleep run {self.record["id"]} for {self.agent}: {self.method} on {self.config.base_model}')
            self.event('sleep_run_started', method=self.method, base_model=self.config.base_model,
                       trigger=self.record['trigger'])
            if not self.wait_for_gate(scheduled):
                return self.record
            self.acquire()
            if not self.build():
                self.record['status'] = 'skipped'
                return self.record
            self.train()
            model = self.export()
            baseline = self.baseline()
            passed, reasons = self.evaluate(model, baseline)
            self.promote(model, passed, reasons)
            self.record['status'] = 'succeeded'
            return self.record
        except BaseException as error:
            self.record['status'] = 'cancelled' if isinstance(error, (KeyboardInterrupt, Cancelled)) else 'failed'
            self.record['error'] = f'{type(error).__name__}: {error}'
            stage = self.record.get('stage')
            if stage and self.record['stages'][stage]['status'] == 'running':
                self.record['stages'][stage].update(status='failed', finished=now())
            self.log('Failed: ' + self.record['error'])
            if not isinstance(error, Exception):
                raise
            return self.record
        finally:
            self.record.pop('progress', None)
            self.record['finished'] = now()
            ledger.save_run(self.paths, self.record)
            ledger.clear_marker(self.paths, self.record['id'])
            self.event('sleep_run_finished', status=self.record['status'], promoted=self.record['promoted'],
                       error=self.record['error'])
            if self.lease:
                self.lease.close()
            if global_lock:
                global_lock.close()
            if self.store:
                try:
                    self.store.shutdown()
                except Exception:
                    pass
            self.log_file.close()
