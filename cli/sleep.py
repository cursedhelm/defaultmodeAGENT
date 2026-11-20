"""`dmn AGENT --sleep ACTION`: sleep-time training from the terminal, without a provider."""
from __future__ import annotations

import asyncio
import json

from pydantic import BaseModel


class SleepText(BaseModel):
    """Terminal wording for sleep-time results."""
    usage: str = ('Use --sleep status | start | run | cancel | log [RUN] | search QUERY | select REPO | '
                  'download [REPO] | promote RUN | rollback | schedule HH:MM|off')
    no_runs: str = 'No sleep runs yet.'
    no_results: str = 'No full-weight text models matched.'


TEXT = SleepText()


def _gate_lines(gate: dict | None) -> list[str]:
    if not gate:
        return []
    if gate['open']:
        lines = [f"gate: open · {gate['free_vram_gb']} GB VRAM free" if gate.get('free_vram_gb') is not None else 'gate: open']
    else:
        lines = ['gate: closed'] + [f'  · {b}' for b in gate['blockers']]
    return lines + [f'  note: {n}' for n in gate.get('notes', [])]


def _run_line(run: dict) -> str:
    model = (run.get('model') or {}).get('name') or ''
    passed = (run.get('eval') or {}).get('passed')
    verdict = '' if passed is None else (' · eval passed' if passed else ' · eval failed')
    return (f"{run['id']}  {run['status']:<11} {run.get('method', '')}  stage={run.get('stage') or '-'}"
            f"{verdict}{' · promoted' if run.get('promoted') else ''}  {model}")


def render_status(status: dict) -> str:
    models = status['models']
    current = (models.get('current') or {}).get('name') or 'none'
    schedule = status['schedule']
    lines = [
        f"{status['agent']} · base {status['base_model'] or 'not selected'}"
        f"{' (cached)' if status['base_cached'] else ''} · {status['method']} · {status['quantization']}",
        f"models: {status['models_dir']}",
        f"current DMN model: {current} via {status['serve_provider']}",
        f"schedule: {schedule.get('time') or 'manual only'}"
        f"{' · next ' + schedule['next_run'] if schedule.get('next_run') else ''}",
        *_gate_lines(status.get('gate')),
    ]
    if status.get('download'):
        d = status['download']
        lines.append(f"download: {d['repo']} {d['status']}")
    if status.get('active'):
        active = status['active']
        lines.append(f"active run: {active.get('id') or active.get('run_id')} · {active.get('status')} · stage {active.get('stage')}")
    lines.append('runs:' if status['runs'] else TEXT.no_runs)
    lines += ['  ' + _run_line(run) for run in status['runs']]
    return '\n'.join(lines)


def render_search(results: list[dict]) -> str:
    if not results:
        return TEXT.no_results
    rows = [f"{r['id']:<48} {r['params_b']:>6}B  {r['task']:<20} ~{r['train_vram_gb']} GB train"
            f"  {r['downloads']:>8} dl{'  gated' if r['gated'] else ''}{'  cached' if r['cached'] else ''}" for r in results]
    return '\n'.join(rows)


async def sleep_command(args, home, agent, output) -> int:
    from sleeptime.service import SleepService, search
    action, rest = args.sleep[0].casefold(), args.sleep[1:]
    service = SleepService(home, agent)
    as_json = args.format == 'json'

    def show(value, text=None):
        output.write((json.dumps(value, indent=2, ensure_ascii=False, default=str) if as_json or text is None
                      else text) + '\n')

    if action == 'run':
        # The runner process itself: foreground, used by start, Task Scheduler and by hand.
        from sleeptime.runner import Runner
        runner = Runner(home, agent, service.settings, trigger='scheduled' if args.scheduled else 'manual',
                        method=args.method, run_id=args.run_id)
        record = await asyncio.to_thread(runner.run, args.scheduled)
        show(record, _run_line(record) + (f"\n{record['error']}" if record.get('error') else ''))
        return 0 if record['status'] in {'succeeded', 'skipped', 'blocked'} else 1
    if action == 'ablate':
        # Experimental: real pairs vs real + vocabulary-noise pairs, scored on held-out real pairs.
        from sleeptime import ablation
        steps = int(rest[0]) if rest else 24
        ratio = float(rest[1]) if len(rest) > 1 else 1.0
        folds = int(rest[2]) if len(rest) > 2 else 1
        every = int(rest[3]) if len(rest) > 3 else None
        seed = int(rest[4]) if len(rest) > 4 else 3407
        echo = (lambda line: None) if as_json else (lambda line: output.write(line + '\n') or output.flush())
        results = await asyncio.to_thread(lambda: ablation.run(home, agent, service.settings, steps, ratio, seed=seed,
                                                               echo=echo, folds=folds, eval_every=every))
        rows = ablation.summary(results)
        text = '\n'.join(
            f"{r['arm']:<24} held-out pairs {r['pairs']:>3} | step {r['final_step']}: loss {r['final_loss']} "
            f"acc {r['final_accuracy']} margin {r['final_margin']:+} | best step {r['best_step']}: "
            f"loss {r['best_loss']} acc {r['best_accuracy']}" for r in rows) + (
            f"\n(untrained: loss 0.693, margin 0)\nresults: {results['out_dir']}")
        show({'summary': rows, 'out_dir': results['out_dir']}, text)
        return 0
    if action == 'status':
        status = await asyncio.to_thread(service.status)
        show(status, render_status(status))
    elif action == 'start':
        record = await asyncio.to_thread(service.start, args.method)
        show(record, f"started {record['id']} · follow with: dmn {agent} --sleep log {record['id']}")
    elif action == 'cancel':
        record = await asyncio.to_thread(service.cancel)
        show(record, f"cancelled {record['id']}")
    elif action == 'log':
        runs = service.status(check_gate=False)['runs']
        run_id = rest[0] if rest else (runs[0]['id'] if runs else None)
        if not run_id:
            show({'runs': []}, TEXT.no_runs)
            return 0
        detail = service.run(run_id)
        show(detail, _run_line(detail['run']) + '\n' + '\n'.join(detail['log']))
    elif action == 'search':
        if not rest:
            raise ValueError('Use --sleep search QUERY [--author OWNER]')
        results = await asyncio.to_thread(search, ' '.join(rest), args.author)
        show(results, render_search(results))
    elif action == 'select':
        if len(rest) not in (1, 2):
            raise ValueError('Use --sleep select OWNER/MODEL [REVISION]')
        info = await asyncio.to_thread(service.select, rest[0], rest[1] if len(rest) == 2 else None)
        show(info, f"base model: {info['id']} ({info['params_b']}B, {'cached' if info['cached'] else 'not cached; --sleep download fetches it'})")
    elif action == 'download':
        state = await asyncio.to_thread(service.download, rest[0] if rest else None)
        show(state, f"downloading {state['repo']} · log {state['log']}")
    elif action == 'promote':
        if len(rest) != 1:
            raise ValueError('Use --sleep promote RUN_ID')
        state = await asyncio.to_thread(service.promote, rest[0])
        show(state, f"DMN model: {state['current']['name']} · applies on next launch")
    elif action == 'rollback':
        state = await asyncio.to_thread(service.rollback)
        show(state, f"DMN model: {state['current']['name']} · applies on next launch")
    elif action == 'schedule':
        if len(rest) != 1:
            raise ValueError('Use --sleep schedule HH:MM or --sleep schedule off')
        value = None if rest[0].casefold() in {'off', 'none', 'manual'} else rest[0]
        result = await asyncio.to_thread(service.set_schedule, value)
        show(result, f"schedule: {value or 'manual only'}" + (f" · next {result['next_run']}" if result.get('next_run') else ''))
    else:
        raise ValueError(TEXT.usage)
    return 0
