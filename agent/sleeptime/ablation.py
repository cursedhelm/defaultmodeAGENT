"""Experimental: does vocabulary noise help a model prefer what the DMN keeps?

Real pairs are a surviving reflection against a frayed one (full text from the
shadow index) on the same seed. They are scarce. The hypothesis under test fills
the gap with synthetic pairs: a surviving reflection whose seed never frayed,
against a noise string sampled from the live index's vocabulary (posting-count
weighted) with every shadow-index term removed.

Arms, all trained from the same base with the same settings, seed and number of
optimizer steps:

  real                     real pairs only (control)
  noise_live_minus_shadow  real pairs + noise from live vocabulary minus shadow terms
  noise_live               real pairs + noise from the full live vocabulary

Training loss is not comparable across arms (easy noise pairs drive it down by
themselves), so every arm is scored on held-out *real* pairs, split by seed.
Before training every arm scores loss ln 2 (0.693) and margin 0 by construction.
With `folds` > 1 the real pairs are split into k folds by seed and every pair is
held out exactly once; held-out curves are pooled across folds, weighted by size.

  dmn AGENT --sleep ablate [STEPS] [NOISE_RATIO] [FOLDS]
"""
from __future__ import annotations

import json
import math
import random
from collections import defaultdict
from datetime import datetime
from pathlib import Path

from runtime_lease import RuntimeLease
from sleeptime import gate, pairs
from sleeptime.evaluate import terms as terms_of
from sleeptime.ledger import Paths, atomic_json, now
from sleeptime.runner import run_worker, training_settings

# arm -> (exclude shadow terms from the noise vocabulary, weight of noise pairs); None = no noise.
# `dilution` is the control: the same noise pairs as live-minus-shadow at zero weight, so the
# model meets real pairs exactly as often as in the noise arms but learns nothing from noise.
ARMS = {'real': None, 'noise_live_minus_shadow': (True, 1.0), 'noise_live': (False, 1.0),
        'dilution': (True, 0.0)}


def make_noise_rows(ctx: dict, positives: list, exclude_shadow: bool, seed: int, weight: float = 1.0) -> tuple[list, dict]:
    """Noise pairs for surviving reflections: the agent's vocabulary, length-matched, no relations."""
    terms, cumulative = noise_vocabulary(ctx['active'], ctx['shadow'], exclude_shadow)
    rng = random.Random(seed)  # same draw order for every arm built from the same positives
    rows, overlaps = [], []
    for chosen in positives:
        noise = noise_string(rng, terms, cumulative, len(chosen.thought.split()))
        rows.append({**_row(chosen, noise, 'noise' if weight else 'dilution'), 'weight': weight})
        own, words = set(terms_of(chosen.thought)), noise.split()
        overlaps.append(sum(w in own for w in words) / len(words))
    stats = {'vocabulary': len(terms), 'noise_pairs': len(rows), 'noise_weight': weight,
             'noise_terms_also_in_chosen': round(sum(overlaps) / max(1, len(overlaps)), 4),
             'example_noise': rows[0]['rejected'][0]['content'][:300] if rows else None}
    return rows, stats


def noise_vocabulary(active: dict, shadow: dict, exclude_shadow: bool) -> tuple[list[str], list[int]]:
    """Live terms weighted by posting count, optionally without any shadow-index term."""
    removed = set(shadow.get('inverted_index') or {}) if exclude_shadow else set()
    vocabulary = [(term, len(postings)) for term, postings in active['inverted_index'].items()
                  if postings and term not in removed]
    vocabulary.sort()
    terms = [t for t, _ in vocabulary]
    cumulative, total = [], 0
    for _, weight in vocabulary:
        total += weight
        cumulative.append(total)
    return terms, cumulative


def noise_string(rng: random.Random, terms: list[str], cumulative: list[int], length: int) -> str:
    """A length-matched string of vocabulary terms: the agent's words with no relations."""
    return ' '.join(rng.choices(terms, cum_weights=cumulative, k=max(1, length)))


def split_by_seed(real: list, holdout: float, rng: random.Random) -> tuple[list, list, set]:
    seeds = sorted({pairs.seed_digest(c.seed_memory) for c, _ in real})
    rng.shuffle(seeds)
    held = set(seeds[:max(1, math.ceil(len(seeds) * holdout))])
    return _split(real, held) + (held,)


def fold_seeds(real: list, folds: int, rng: random.Random) -> list[set]:
    """k disjoint seed groups covering every real pair's seed."""
    seeds = sorted({pairs.seed_digest(c.seed_memory) for c, _ in real})
    rng.shuffle(seeds)
    return [set(seeds[i::folds]) for i in range(folds)]


def _split(real: list, held: set) -> tuple[list, list]:
    train = [(c, r) for c, r in real if pairs.seed_digest(c.seed_memory) not in held]
    test = [(c, r) for c, r in real if pairs.seed_digest(c.seed_memory) in held]
    return train, test


def gap_fill_candidates(reflections, held: set, max_prompt_chars: int, max_reflection_chars: int) -> list:
    """Surviving reflections whose seed never frayed: the positives with no real partner."""
    frayed_seeds = {r.seed_memory for r in reflections if r.fate == 'evicted'}
    seen, candidates = set(), []
    for r in reflections:
        if (r.fate == 'retained' and r.seed_memory not in frayed_seeds
                and pairs.seed_digest(r.seed_memory) not in held and r.thought not in seen
                and r.prompt_chars <= max_prompt_chars and len(r.thought) <= max_reflection_chars):
            seen.add(r.thought)
            candidates.append(r)
    return candidates


def _row(chosen, rejected_text: str, source: str) -> dict:
    return {'prompt': chosen.messages(), 'chosen': [{'role': 'assistant', 'content': chosen.thought}],
            'rejected': [{'role': 'assistant', 'content': rejected_text}], 'source': source}


def _write(path: Path, rows) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(''.join(json.dumps(r, ensure_ascii=False) + '\n' for r in rows), encoding='utf-8')


def prepare(agent: str, cache_root: Path, prompts_dir: Path | None, config) -> dict:
    """Read the indexes and logs once: reflections (classified, re-rendered) and real pairs."""
    bot_dir = cache_root / agent
    db = pairs.log_database(bot_dir)
    active = pairs.load_index(bot_dir / 'memory_index' / 'memory_cache.pkl')
    shadow = pairs.load_index(bot_dir / 'memory_index' / 'shadow_memory_cache.pkl')
    reflections = pairs.read_reflections(db)
    pairs.classify(reflections, active, shadow, pairs.read_spike_orphans(db))
    reflections, _ = pairs.render_all(reflections, pairs.load_templates(prompts_dir) if prompts_dir else None)
    real = pairs.pair_by_seed(reflections, thinned_only=config.thinned_only,
                              max_prompt_chars=config.max_prompt_chars,
                              max_reflection_chars=config.max_reflection_chars)
    return {'agent': agent, 'config': config, 'active': active, 'shadow': shadow,
            'reflections': reflections, 'real': real}


def write_fold(ctx: dict, held: set, out_dir: Path, noise_ratio: float, seed: int) -> dict:
    """Write eval.jsonl and each arm's train.jsonl for one held-out seed set."""
    config, active, shadow = ctx['config'], ctx['active'], ctx['shadow']
    train, test = _split(ctx['real'], held)
    if not train or not test:
        raise RuntimeError(f"Too few real pairs to ablate ({len(ctx['real'])}); need pairs on several seeds")
    candidates = gap_fill_candidates(ctx['reflections'], held, config.max_prompt_chars, config.max_reflection_chars)
    rng = random.Random(seed)
    positives = rng.sample(candidates, min(len(candidates), round(noise_ratio * len(train))))
    real_rows = [_row(c, r.thought, 'real') for c, r in train]
    _write(out_dir / 'eval.jsonl', [_row(c, r.thought, 'real') for c, r in test])
    arms = {}
    for arm, spec in ARMS.items():
        rows, stats = list(real_rows), {}
        if spec is not None:
            exclude_shadow, weight = spec
            noise_rows, stats = make_noise_rows(ctx, positives, exclude_shadow, seed, weight)
            rows += noise_rows
        random.Random(seed).shuffle(rows)
        _write(out_dir / arm / 'train.jsonl', rows)
        arms[arm] = {'train_rows': len(rows), 'real_pairs': len(real_rows), **stats}
    manifest = {'agent': ctx['agent'], 'built_at': now(), 'seed': seed, 'noise_ratio': noise_ratio,
                'real_pairs': len(ctx['real']), 'held_out_pairs': len(test), 'held_out_seeds': len(held),
                'gap_fill_candidates': len(candidates), 'arms': arms,
                'live_vocabulary': len(active['inverted_index']),
                'shadow_vocabulary': len(shadow.get('inverted_index') or {}),
                'live_terms_in_shadow': len(set(active['inverted_index']) & set(shadow.get('inverted_index') or {}))}
    atomic_json(out_dir / 'manifest.json', manifest)
    return manifest


def build(agent: str, cache_root: Path, prompts_dir: Path | None, config, out_dir: Path,
          noise_ratio: float = 1.0, holdout: float = 0.25, seed: int = 3407) -> dict:
    """A single held-out split (holdout share of seeds)."""
    ctx = prepare(agent, cache_root, prompts_dir, config)
    _, _, held = split_by_seed(ctx['real'], holdout, random.Random(seed))
    manifest = write_fold(ctx, held, out_dir, noise_ratio, seed)
    manifest['holdout'] = holdout
    atomic_json(out_dir / 'manifest.json', manifest)
    return manifest


def held_out_curve(metrics_path: Path) -> list[dict]:
    history = json.loads(Path(metrics_path).read_text(encoding='utf-8'))
    return [e for e in history if 'eval_loss' in e and 'step' in e]


def pool(fold_curves: list[tuple[int, list[dict]]]) -> list[dict]:
    """Per-step held-out scores averaged over folds, weighted by each fold's held-out pairs."""
    by_step = defaultdict(list)
    for size, curve in fold_curves:
        for entry in curve:
            by_step[int(entry['step'])].append((size, entry))
    pooled = []
    for step in sorted(by_step):
        group = by_step[step]
        total = sum(size for size, _ in group)
        mean = lambda key: sum(size * float(e.get(key, 0.0)) for size, e in group) / total
        pooled.append({'step': step, 'pairs': total, 'loss': mean('eval_loss'),
                       'accuracy': mean('eval_rewards/accuracies'), 'margin': mean('eval_rewards/margins')})
    return pooled


def run(home: Path, agent: str, settings, steps: int = 24, noise_ratio: float = 1.0, holdout: float = 0.25,
        seed: int = 3407, echo=print, folds: int = 1, eval_every: int | None = None) -> dict:
    """Build the arms, then train and score each in turn while the agents are stopped."""
    config = settings.sleep
    if not config.base_model:
        raise ValueError('Select a base model first (sleep.base_model)')
    paths = Paths(Path(home) / 'cache', agent, config.models_dir)
    out_dir = paths.root / 'ablations' / datetime.now().strftime('%Y%m%d-%H%M%S')
    out_dir.mkdir(parents=True, exist_ok=True)
    prompts_dir = Path(home) / 'agent' / 'prompts' / agent if config.rerender_prompts else None
    try:
        global_lock = RuntimeLease(paths.cache_dir / 'sleeptime.lock')
    except RuntimeError:
        raise RuntimeError('Another sleep run or ablation is already active') from None
    lease = None
    log_file = (out_dir / 'ablation.log').open('a', encoding='utf-8')

    def log(text):
        line = f'[{datetime.now():%H:%M:%S}] {text}'
        log_file.write(line + '\n')
        log_file.flush()
        echo(line)

    try:
        report, lease = gate.check(paths.cache_dir, settings, hold=agent)
        if not report.open:
            raise RuntimeError('Agents are still running: ' + '; '.join(report.blockers))
        ctx = prepare(agent, paths.cache_dir, prompts_dir, config)
        if folds > 1:
            groups = fold_seeds(ctx['real'], folds, random.Random(seed))
        else:
            groups = [split_by_seed(ctx['real'], holdout, random.Random(seed))[2]]
        train_settings = {**training_settings(settings), 'max_steps': steps, 'seed': seed,
                          'eval_every_steps': eval_every or config.eval_every_steps}
        results = {'agent': agent, 'steps': steps, 'folds': len(groups), 'noise_ratio': noise_ratio,
                   'settings': train_settings, 'backend': config.backend, 'manifests': [], 'runs': {}}
        log(f"real pairs {len(ctx['real'])} on {len({pairs.seed_digest(c.seed_memory) for c, _ in ctx['real']})} "
            f"seeds · {len(groups)} fold(s) · {steps} steps · LR {train_settings['dpo_learning_rate']} · "
            f"backend {config.backend}")
        for index, held in enumerate(groups):
            fold_dir = out_dir / f'fold{index}' if len(groups) > 1 else out_dir
            manifest = write_fold(ctx, held, fold_dir, noise_ratio, seed)
            results['manifests'].append(manifest)
            for arm in ARMS:
                log(f"fold {index} arm {arm}: {manifest['arms'][arm]['train_rows']} training pairs, "
                    f"{manifest['held_out_pairs']} held out")
                arm_dir = fold_dir / arm
                outcome = run_worker(settings, paths, [
                    'train', '--method', 'dpo', '--base', config.base_model, '--data', str(arm_dir / 'train.jsonl'),
                    '--eval-data', str(fold_dir / 'eval.jsonl'), '--out', str(arm_dir),
                    '--settings', json.dumps(train_settings), '--no-save'], log_file, log)
                after = (outcome.get('held_out') or {}).get('after') or {}
                results['runs'][f'{index}/{arm}'] = {'held_out': outcome.get('held_out'),
                                                     'metrics': outcome.get('metrics'),
                                                     'held_out_pairs': manifest['held_out_pairs']}
                log(f"fold {index} arm {arm}: held-out accuracy {after.get('eval_rewards/accuracies')} "
                    f"margin {after.get('eval_rewards/margins')} loss {after.get('eval_loss')}")
                atomic_json(out_dir / 'results.json', results)
        results['curves'] = {arm: pool([(m['held_out_pairs'],
                                         held_out_curve((out_dir / f'fold{i}' if len(groups) > 1 else out_dir)
                                                        / arm / 'metrics.json'))
                                        for i, m in enumerate(results['manifests'])])
                             for arm in ARMS}
        results['finished'] = now()
        atomic_json(out_dir / 'results.json', results)
        results['out_dir'] = str(out_dir)
        return results
    finally:
        if lease:
            lease.close()
        global_lock.close()
        log_file.close()


def summary(results: dict) -> list[dict]:
    """One row per arm from the pooled held-out curve: final and best step."""
    rows = []
    for arm, curve in (results.get('curves') or {}).items():
        if not curve:
            continue
        final, best = curve[-1], min(curve, key=lambda e: e['loss'])
        rows.append({'arm': arm, 'pairs': final['pairs'], 'final_step': final['step'],
                     'final_loss': round(final['loss'], 4), 'final_accuracy': round(final['accuracy'], 3),
                     'final_margin': round(final['margin'], 3), 'best_step': best['step'],
                     'best_loss': round(best['loss'], 4), 'best_accuracy': round(best['accuracy'], 3),
                     'best_margin': round(best['margin'], 3)})
    return rows
