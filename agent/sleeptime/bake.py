"""Memory baking (training_mode = 'bake'): every live memory becomes a training row.

Prompt: a recall cue built from the index (owner, distinctive terms, part i of n).
Chosen: the memory text (split on paragraph/sentence boundaries when long).
Rejected: a length-matched live-vocabulary noise string, and, when one is close
enough in topic, the nearest frayed shadow memory. Rows carry `sft_weight`, so the
trainer adds a reconstruction term on the chosen side (L = DPO + a * NLL).

A ledger (`trained.json`) records memories already baked; only new or edited
memories are built, so a night with nothing new trains nothing.
"""
from __future__ import annotations

import hashlib
import math
import random
import re
import zlib
from collections import Counter, defaultdict
from pathlib import Path

from pydantic import BaseModel, Field

from sleeptime import pairs
from sleeptime.ablation import noise_string, noise_vocabulary
from sleeptime.evaluate import terms as terms_of
from sleeptime.ledger import atomic_json, read_json


class BakePrompts(BaseModel):
    system: str = Field(default="you are {agent}, remembering. recall the memory exactly as it was kept.")
    cue: str = Field(default="recall your memory with @{owner} about: {terms}{part}")
    part: str = Field(default=" (part {index} of {count})")


PROMPTS = BakePrompts()
FAILURE_STRINGS = ('Hmmm... nothing comes to mind', '<|endoftext|>', '<|im_end|>', 'Error code:', 'Traceback (most recent call last)')


def digest(text: str) -> str:
    return hashlib.sha256(text.encode('utf-8')).hexdigest()


def degenerate(text: str, min_distinct2: float, max_compression: float) -> str | None:
    """A reason when a memory looks like repetitive model output, else None."""
    if any(s in text for s in FAILURE_STRINGS):
        return 'failure string'
    words = text.lower().split()
    if len(words) >= 40:
        bigrams = list(zip(words, words[1:]))
        if len(set(bigrams)) / len(bigrams) < min_distinct2:
            return 'low variety'
        if len(zlib.compress(text.encode('utf-8'))) / max(1, len(text.encode('utf-8'))) < max_compression:
            return 'compressible loop'
    lines = [l.strip() for l in text.splitlines() if len(l.strip()) > 20]
    if len(lines) >= 6 and Counter(lines).most_common(1)[0][1] >= len(lines) / 2:
        return 'repeated line'
    return None


def split(text: str, max_chars: int, chunk_chars: int) -> list[str]:
    """Whole if under max_chars; otherwise chunks on paragraph, then sentence, boundaries."""
    if len(text) <= max_chars:
        return [text]
    pieces = []
    for paragraph in re.split(r'\n\s*\n', text):
        if len(paragraph) <= chunk_chars:
            pieces.append(paragraph)
        else:
            pieces.extend(re.split(r'(?<=[.!?])\s+', paragraph))
    chunks, current = [], ''
    for piece in pieces:
        if current and len(current) + len(piece) + 2 > chunk_chars:
            chunks.append(current)
            current = ''
        current = (current + '\n\n' + piece).strip() if current else piece[:chunk_chars]
    if current:
        chunks.append(current)
    return chunks


def build(agent: str, cache_root: Path, config, ledger_path: Path, seed: int = 3407) -> tuple[list[dict], dict]:
    """Rows for memories not yet in the ledger, and a manifest (counts, drop reasons, hashes)."""
    index_dir = cache_root / agent / 'memory_index'
    active = pairs.load_index(index_dir / 'memory_cache.pkl')
    shadow = pairs.load_index(index_dir / 'shadow_memory_cache.pkl')
    trained = (read_json(ledger_path, {}) or {}).get('memories', {})
    # Cues name people by display name (the framework's cached names), not raw platform IDs,
    # so a question about "frase" can reach memories baked under frase's ID.
    names = {str(k): v for k, v in (read_json(cache_root / agent / 'tui_names.json', {}) or {}).items()}
    excluded = {str(o) for o in config.exclude_owners}
    excluded |= {owner for owner, name in names.items() if name in excluded}
    owner_of = {}
    for owner, mids in active['user_memories'].items():
        for mid in mids:
            owner_of.setdefault(mid, str(owner))
    total = max(1, sum(1 for m in active['memories'] if m))
    df = {t: len(set(p)) for t, p in active['inverted_index'].items()}
    shadow_postings = shadow.get('inverted_index') or {}
    shadow_texts = shadow.get('memories') or []
    terms, cumulative = noise_vocabulary(active, shadow, exclude_shadow=False)
    rng = random.Random(seed)
    rows, hashes, reasons = [], [], Counter()
    # Newest first: when a night is capped, recent memories bake first and older ones follow.
    candidates = [(mid, text) for mid, text in enumerate(active['memories']) if text][::-1]
    for mid, text in candidates:
        owner = owner_of.get(mid, 'unknown')
        key = digest(text)
        if key in trained:
            reasons['already baked'] += 1
            continue
        if owner in excluded:
            reasons['owner excluded'] += 1
            continue
        reason = degenerate(text, config.bake_min_distinct2, config.bake_max_compression)
        if reason:
            reasons[reason] += 1
            continue
        chunks = split(text, config.bake_max_chars, config.bake_chunk_chars)
        for index, chunk in enumerate(chunks, 1):
            words = terms_of(chunk)
            counts = Counter(words)
            ranked = sorted(counts, key=lambda t: -counts[t] * math.log(total / (1 + df.get(t, 0))))
            cue_terms = ranked[:8]
            part = PROMPTS.part.format(index=index, count=len(chunks)) if len(chunks) > 1 else ''
            prompt = [{'role': 'system', 'content': PROMPTS.system.format(agent=agent)},
                      {'role': 'user', 'content': PROMPTS.cue.format(owner=names.get(owner, owner).lstrip('@'),
                                                                      terms=', '.join(cue_terms), part=part)}]
            chosen = [{'role': 'assistant', 'content': chunk}]
            noise = noise_string(rng, terms, cumulative, len(chunk.split()))
            rows.append({'prompt': prompt, 'chosen': chosen, 'rejected': [{'role': 'assistant', 'content': noise}],
                         'source': 'bake_noise', 'sft_weight': config.bake_sft_weight, 'memory': key})
            overlap = Counter()
            for term in set(ranked[:20]):
                overlap.update(set(shadow_postings.get(term, ())))
            if overlap:
                best, shared = overlap.most_common(1)[0]
                if shared / max(1, min(20, len(set(words)))) >= config.bake_shadow_min_overlap and best < len(shadow_texts):
                    rows.append({'prompt': prompt, 'chosen': chosen,
                                 'rejected': [{'role': 'assistant', 'content': shadow_texts[best][:len(chunk)]}],
                                 'source': 'bake_shadow', 'sft_weight': 0.0, 'memory': key})
        hashes.append(key)
        if config.bake_max_rows and len(rows) >= config.bake_max_rows:
            break
    manifest = {'new_memories': len(hashes), 'rows': len(rows),
                'shadow_rows': sum(r['source'] == 'bake_shadow' for r in rows),
                'skipped': dict(reasons), 'capped': bool(config.bake_max_rows and len(rows) >= config.bake_max_rows)}
    return rows, {**manifest, 'hashes': hashes}


def commit(ledger_path: Path, hashes: list[str], run_id: str, adapter: str | None) -> None:
    """Record baked memories and the adapter the next bake continues from."""
    state = read_json(ledger_path, {}) or {}
    memories = state.setdefault('memories', {})
    for key in hashes:
        memories[key] = run_id
    if adapter:
        state['adapter'] = adapter
    atomic_json(ledger_path, state)
