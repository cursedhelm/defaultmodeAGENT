"""The index as judge: does a model write reflections the DMN would not fray?

Each model generates for the same held-out DMN prompts on a temporary llama-server.
Every reflection is then scored against the agent's own indexes:

  redundancy     share of its terms already in the seed or its BM25 neighbours,
                 which is exactly what term pruning would wear away (lower is better)
  shadow_overlap highest Jaccard similarity to an already-frayed shadow memory
  orphan         shares no term with any other memory of that owner, so the DMN
                 could not connect it (spike would be its only route)
  distinct2      distinct word-bigram ratio; a guard against repetitive collapse
"""
from __future__ import annotations

import json
import math
import socket
import subprocess
import time
import urllib.request
from collections import Counter
from contextlib import contextmanager
from pathlib import Path

from chunker import clean_response
from dmn.thinking_trace import separate_thinking_traces
from sleeptime.pairs import Reflection

STOPWORDS = frozenset(
    'the a an and or but nor yet so in on at to for of with by from up about i you he she it we they me him '
    'her us them is are was were be been have has had can could may might must shall should will would '
    'this that these those'.split())


def terms(text: str) -> list[str]:
    """The index's tokenization (memory.clean_text) without learned stopwords."""
    text = text.lower().translate(str.maketrans({c: ' ' for c in '!"#$%&\'()*+,-./:;<=>?@[\\]^_`{|}~'}))
    return [w for w in text.split() if w not in STOPWORDS and (not w.isdigit() or len(w) == 4)]


class IndexJudge:
    """BM25 over the real active postings, mirroring UserMemoryIndex.search_owned."""

    def __init__(self, active: dict, shadow: dict, top_k: int = 24, similarity_threshold: float = 0.5):
        self.memories = active['memories']
        self.postings = active['inverted_index']
        self.owners = {str(k): set(v) for k, v in active['user_memories'].items()}
        self.top_k, self.threshold = top_k, similarity_threshold
        self.total = sum(1 for m in self.memories if m)
        self.lengths = {mid: len(m.split()) for mid, m in enumerate(self.memories) if m}
        self.shadow_sets = [set(terms(m)) for m in shadow['memories'] if m]

    def neighbours(self, query: list[str], owner: str | None, exclude: str | None = None) -> list[int]:
        allowed = self.owners.get(str(owner)) if owner is not None else None
        pool = allowed if allowed else self.lengths.keys()
        average = (sum(self.lengths[m] for m in pool if m in self.lengths) / max(1, len(pool))) or 1.0
        scores = Counter()
        for word in set(query):
            posting = [m for m in self.postings.get(word, ()) if allowed is None or m in allowed]
            if not posting:
                continue
            counts = Counter(posting)
            idf = math.log((self.total - len(counts) + 0.5) / (len(counts) + 0.5) + 1.0)
            for mid, tf in counts.items():
                norm = 1.2 * (0.25 + 0.75 * self.lengths.get(mid, 1) / average)
                scores[mid] += idf * 2.2 * tf / (norm + tf)
        for mid in scores:
            scores[mid] /= max(1e-9, math.log(1 + self.lengths.get(mid, 1)))
        top = max(scores.values(), default=1.0)
        ranked = sorted(scores.items(), key=lambda item: -item[1])
        return [mid for mid, score in ranked if score / top >= self.threshold
                and self.memories[mid] != exclude][:self.top_k]

    def score(self, reflection: Reflection, output: str) -> dict:
        words = set(terms(output))
        if not words:
            return {'empty': 1, 'redundancy': 1.0, 'shadow_overlap': 0.0, 'orphan': 1, 'distinct2': 0.0}
        seed_words = terms(reflection.seed_memory)
        context = set(seed_words)
        for mid in self.neighbours(seed_words, reflection.user_id, exclude=reflection.seed_memory):
            context.update(terms(self.memories[mid]))
        overlap = max((len(words & s) / len(words | s) for s in self.shadow_sets if s), default=0.0)
        connected = self.neighbours(list(words), reflection.user_id, exclude=reflection.seed_memory)
        tokens = output.lower().split()
        bigrams = list(zip(tokens, tokens[1:]))
        return {'empty': 0, 'redundancy': len(words & context) / len(words), 'shadow_overlap': overlap,
                'orphan': int(not connected), 'distinct2': len(set(bigrams)) / max(1, len(bigrams))}


def aggregate(scores: list[dict]) -> dict:
    if not scores:
        return {}
    keys = ('redundancy', 'shadow_overlap', 'orphan', 'distinct2', 'empty')
    summary = {key: round(sum(s[key] for s in scores) / len(scores), 4) for key in keys}
    summary['n'] = len(scores)
    return summary


def verdict(candidate: dict, baseline: dict, current: dict | None, margin: float) -> tuple[bool, list[str]]:
    """Promote only a model that frays less than the base without degenerating."""
    reasons = []
    if not candidate or not baseline:
        return False, ['missing scores']
    if candidate['empty'] > baseline['empty'] + 0.05:
        reasons.append('more empty reflections than the base')
    if candidate['distinct2'] < 0.8 * baseline['distinct2']:
        reasons.append('more repetitive than the base')
    if candidate['orphan'] > baseline['orphan'] + 0.1:
        reasons.append('more orphaned reflections than the base')
    if candidate['redundancy'] > baseline['redundancy'] - margin:
        reasons.append(f"redundancy {candidate['redundancy']:.3f} not {margin:g} below base {baseline['redundancy']:.3f}")
    if candidate['shadow_overlap'] > baseline['shadow_overlap'] + 0.02:
        reasons.append('closer to frayed memories than the base')
    if current and candidate['redundancy'] > current.get('redundancy', 1.0):
        reasons.append(f"redundancy above the current model's {current['redundancy']:.3f}")
    return not reasons, reasons


def free_port() -> int:
    with socket.socket() as s:
        s.bind(('127.0.0.1', 0))
        return s.getsockname()[1]


def _request(url: str, body: dict | None = None, timeout: float = 600):
    data = json.dumps(body).encode() if body is not None else None
    request = urllib.request.Request(url, data=data, headers={'Content-Type': 'application/json'})
    with urllib.request.urlopen(request, timeout=timeout) as response:
        return json.loads(response.read().decode('utf-8'))


@contextmanager
def llama_server(executable: str, model: Path, context: int, log, startup_seconds: float = 300):
    """A private llama-server for one GGUF, stopped when the block exits."""
    port = free_port()
    command = [executable, '-m', str(model), '--host', '127.0.0.1', '--port', str(port),
               '-c', str(context), '-ngl', '999', '--parallel', '1', '--jinja',
               # Reflections are trained without thinking traces; thinking models would
               # otherwise spend the token budget before writing any reflection.
               '--reasoning', 'off']
    options = {'creationflags': subprocess.CREATE_NO_WINDOW} if hasattr(subprocess, 'CREATE_NO_WINDOW') else {}
    process = subprocess.Popen(command, stdout=log, stderr=subprocess.STDOUT, **options)
    base = f'http://127.0.0.1:{port}'
    try:
        deadline = time.monotonic() + startup_seconds
        while True:
            if process.poll() is not None:
                raise RuntimeError(f'llama-server exited with {process.returncode} while loading {model.name}')
            try:
                if _request(base + '/health', timeout=5).get('status') == 'ok':
                    break
            except Exception:
                pass
            if time.monotonic() > deadline:
                raise TimeoutError(f'llama-server did not load {model.name} within {startup_seconds:.0f}s')
            time.sleep(2)
        yield base
    finally:
        process.terminate()
        try:
            process.wait(15)
        except subprocess.TimeoutExpired:
            process.kill()


def generate(base: str, reflection: Reflection, max_tokens: int, temperature: float) -> str:
    result = _request(base + '/v1/chat/completions', {
        'messages': reflection.messages(), 'max_tokens': max_tokens, 'temperature': temperature,
        'chat_template_kwargs': {'enable_thinking': False}})
    text = (result.get('choices') or [{}])[0].get('message', {}).get('content') or ''
    # Exactly the DMN's own post-processing, so the judge scores what would be stored.
    visible, _ = separate_thinking_traces(text)
    return clean_response(visible).strip()


def evaluate_model(executable: str, model: Path, prompts: list[Reflection], judge: IndexJudge,
                   settings, log, outputs_path: Path | None = None, progress=None) -> dict:
    """Generate and score every prompt; `progress(done, total)` is called after each."""
    context = settings.max_seq_length + settings.eval_max_tokens
    scores, rows = [], []
    with llama_server(executable, model, context, log) as base:
        for done, reflection in enumerate(prompts, 1):
            output = generate(base, reflection, settings.eval_max_tokens, settings.eval_temperature)
            score = judge.score(reflection, output)
            scores.append(score)
            rows.append({'event_id': reflection.event_id, 'output': output, **score})
            if progress:
                progress(done, len(prompts))
    if outputs_path:
        outputs_path.write_text(''.join(json.dumps(r, ensure_ascii=False) + '\n' for r in rows), encoding='utf-8')
    return aggregate(scores)


def held_out_prompts(reflections: list[Reflection], training_seeds: set[str], count: int,
                     max_prompt_chars: int, digest) -> list[Reflection]:
    """The most recent DMN prompts whose seeds were not trained on."""
    chosen, seen = [], set()
    for reflection in sorted(reflections, key=lambda r: r.occurred_at, reverse=True):
        key = digest(reflection.seed_memory)
        if key in training_seeds or key in seen or reflection.prompt_chars > max_prompt_chars:
            continue
        seen.add(key)
        chosen.append(reflection)
        if len(chosen) >= count:
            break
    return chosen
