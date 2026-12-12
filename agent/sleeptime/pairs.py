"""Sleep-time datasets: DMN reflections paired by their fate in the two indexes.

The DMN is the rollout. Every `dmn_thought_generated` log event records the exact
prompt and the reflection it produced; the active and shadow indexes record which
reflections survived term pruning and which frayed to zero and moved to shadow.
A frayed reflection is not a bad one: its content is already represented by the
memories that wore it down, so regenerating it adds nothing. For a seed that was
drawn more than once, a surviving reflection is therefore the preferred response
and a frayed one the less preferred response (TRL names that column `rejected`).

Two datasets come out of the same pairs, so the only difference between them is
the fraying signal:

  sft.jsonl  {"prompt": [system, user], "completion": [assistant=chosen]}
  dpo.jsonl  {"prompt": [system, user], "chosen": [assistant], "rejected": [assistant]}

Prompts are re-rendered with the agent's current YAML templates: the seed and the
connected memories are recovered from each logged prompt and refilled into
today's `dmn_thought_generation` / `generate_dmn_thought`, so the model trains on
the prompt style it will be served with. The reflections themselves, and so the
fraying signal, are untouched.

Building only reads: pickles are replaced atomically by the bot and the log
database is opened read-only. Runs in the repo environment (not Studio's).
"""
from __future__ import annotations

import hashlib
import json
import pickle
import re
import sqlite3
from collections import Counter, defaultdict
from contextlib import closing
from datetime import datetime
from pathlib import Path

from pydantic import BaseModel, Field


class PairPrompts(BaseModel):
    """Strings that tie training rows to the DMN's own prompt scaffolding."""
    # Mirrors DMNPrompts.thought_memory with the LLM label. Chronpression
    # "Distillation" memories are not model outputs and are never trained on.
    reflection_prefix: str = Field(default="Reflections on priors with @")
    body_separator: str = Field(default=":\n")
    # Fallbacks when a logged event lacks them (older events).
    unknown_user: str = Field(default="someone")
    default_intensity: int = Field(default=50)


PROMPTS = PairPrompts()

# Every DMN generation logged its connected memories as "TEXT [Weight: 0.42]"
# under one of these headers (older "Considering N thoughts:", current
# "N Connected memories:"), followed by the instruction section.
MEMORY_HEADER = re.compile(r'\d+ Connected memories:|Connected \d+ memories:|Considering \d+ thoughts:')
WEIGHT = re.compile(r'\[Weight: ([\d.]+)\]')
INSTRUCTION_MARKERS = ('Generate a thoughtful', 'yr reflection')
USER_INTENSITY = re.compile(r'(\d+)% intensity')
# The DMN's own timestamp rewrite (defaultmode._generate_thought).
TIMESTAMP = re.compile(r'\((\d{2}):(\d{2})\s*\[(\d{2}/\d{2}/\d{2})\]\)')

# Spike logs truncate the orphan text; this is the longest prefix every event keeps.
ORPHAN_PREFIX_CHARS = 200
# Events logged before August 2026 carry the rendered user turn as `prompt`.
REFLECTION_FIELDS = ('system_prompt', 'user_content', 'prompt', 'seed_memory', 'generated_thought')


class Reflection(BaseModel):
    event_id: str
    occurred_at: str
    user_id: str | None = None
    user_name: str | None = None
    amygdala: int | None = None
    system_prompt: str
    user_content: str
    seed_memory: str
    thought: str
    fate: str = 'unknown'        # retained | evicted | unknown
    route: str | None = None     # thinned | spike, for evicted reflections

    @property
    def prompt_chars(self) -> int:
        return len(self.system_prompt) + len(self.user_content)

    def messages(self) -> list[dict]:
        return [{'role': 'system', 'content': self.system_prompt},
                {'role': 'user', 'content': self.user_content}]


def load_index(path: Path) -> dict:
    """An index snapshot, or an empty one when the agent has never evicted."""
    if not path.exists():
        return {'memories': [], 'user_memories': {}, 'inverted_index': {}}
    with path.open('rb') as f:
        return pickle.load(f)


def reflection_bodies(memories) -> dict[str, str]:
    """Map each stored reflection's thought text to its full memory text."""
    bodies = {}
    for text in memories:
        if text and text.startswith(PROMPTS.reflection_prefix) and PROMPTS.body_separator in text:
            bodies[text.split(PROMPTS.body_separator, 1)[1].strip()] = text
    return bodies


def log_database(bot_dir: Path) -> Path:
    databases = sorted((bot_dir / 'logs').glob('bot_log_*.db'))
    if not databases:
        raise FileNotFoundError(f'No log database under {bot_dir / "logs"}')
    return databases[0]


def _connect(db: Path) -> sqlite3.Connection:
    return sqlite3.connect(f'{db.resolve().as_uri()}?mode=ro', uri=True)


def read_reflections(db: Path) -> list[Reflection]:
    fields = defaultdict(dict)
    with closing(_connect(db)) as connection:
        rows = connection.execute(f"""
            SELECT e.event_id, e.occurred_at_utc, e.user_id, e.user_name, e.attributes_json,
                   ep.field_name, p.content
            FROM log_events e
            JOIN log_event_payloads ep ON ep.event_id = e.event_id
            JOIN log_payloads p ON p.payload_id = ep.payload_id
            WHERE e.event_type = 'dmn_thought_generated'
              AND ep.field_name IN ({','.join('?' for _ in REFLECTION_FIELDS)})
            ORDER BY e.id""", REFLECTION_FIELDS)
        for event_id, occurred_at, user_id, user_name, attributes, field, content in rows:
            event = fields[event_id]
            if 'occurred_at' not in event:
                event.update(occurred_at=occurred_at, user_id=user_id, user_name=user_name,
                             amygdala=_intensity(attributes))
            event[field] = content
    reflections = []
    for event_id, data in fields.items():
        user_content = data.get('user_content') or data.get('prompt') or ''
        values = (data.get('system_prompt', ''), user_content,
                  data.get('seed_memory', ''), data.get('generated_thought', ''))
        if all(value.strip() for value in values):
            reflections.append(Reflection(
                event_id=event_id, occurred_at=data['occurred_at'], user_id=data.get('user_id'),
                user_name=data.get('user_name'), amygdala=data.get('amygdala'),
                system_prompt=values[0], user_content=user_content,
                seed_memory=values[2], thought=values[3].strip()))
    return reflections


def _intensity(attributes: str | None) -> int | None:
    try:
        value = json.loads(attributes or '{}').get('amygdala_response')
        return int(value) if value is not None else None
    except (ValueError, TypeError):
        return None


# -- re-rendering with the current templates ---------------------------------

class Templates(BaseModel):
    system: str
    user: str


def load_templates(prompts_dir: Path) -> Templates:
    import yaml
    system = yaml.safe_load((prompts_dir / 'system_prompts.yaml').read_text(encoding='utf-8'))
    formats = yaml.safe_load((prompts_dir / 'prompt_formats.yaml').read_text(encoding='utf-8'))
    return Templates(system=system['dmn_thought_generation'], user=formats['generate_dmn_thought'])


def memory_entries(user_content: str) -> tuple[list[tuple[str, float]], str] | None:
    """The connected memories (text, weight) in a logged prompt, plus any text the
    DMN appended after them (relational-self context); None if not recoverable."""
    # The seed precedes the header and the instructions follow the last entry; both
    # can quote older prompts (weights, "yr reflection:"), so anchor on the first
    # header and look for the instructions only after the final weight marker.
    header = MEMORY_HEADER.search(user_content)
    if not header:
        return None
    block = user_content[header.end():]
    # Each entry is the text since the previous weight marker (a linear scan; a
    # lazy `(.*?)` pattern backtracks quadratically on long prompts).
    entries, position = [], 0
    for match in WEIGHT.finditer(block):
        try:
            entries.append((block[position:match.start()].strip(), float(match.group(1))))
        except ValueError:
            continue
        position = match.end()
    if not entries:
        return None
    rest = block[position:]
    ends = [i for i in (rest.find(m) for m in INSTRUCTION_MARKERS) if i >= 0]
    return entries, rest[:min(ends) if ends else len(rest)].strip()


def _local_time(occurred_at: str) -> datetime:
    moment = datetime.fromisoformat(occurred_at)
    return moment.astimezone().replace(tzinfo=None) if moment.tzinfo else moment


def render(reflection: Reflection, templates: Templates) -> Reflection | None:
    """The same reflection, under the prompt today's templates would have produced."""
    from dmn.defaultmode import PROMPTS as DMN
    from temporality import TemporalParser
    recovered = memory_entries(reflection.user_content)
    if not recovered:
        return None
    entries, appended = recovered
    when = _local_time(reflection.occurred_at)
    parser = TemporalParser(reference_time=when)

    def relative(match):
        stamp = datetime.strptime(f'{match.group(1)}:{match.group(2)} {match.group(3)}', '%H:%M %d/%m/%y')
        return f'({parser.get_temporal_expression(stamp).base_expression})'

    memory_text = (DMN.connected_memories_header.format(count=len(entries))
                   + ''.join(DMN.memory_entry.format(memory=text, score=score) for text, score in entries)
                   + (appended + '\n' if appended else ''))
    expression = parser.get_temporal_expression(when)
    timestamp = expression.base_expression + (f' in the {expression.time_context}' if expression.time_context else '')
    # The DMN fills the user turn before updating intensity from memory density and
    # the system prompt after, so the two can differ; reproduce what it actually sent.
    intensity = reflection.amygdala if reflection.amygdala is not None else PROMPTS.default_intensity
    stated = USER_INTENSITY.search(reflection.user_content)
    user_intensity = int(stated.group(1)) if stated else intensity
    user = templates.user.format(memory_text=memory_text, seed_memory=TIMESTAMP.sub(relative, reflection.seed_memory),
                                 timestamp=timestamp, user_name=reflection.user_name or PROMPTS.unknown_user,
                                 amygdala_response=user_intensity)
    system = templates.system.replace('{amygdala_response}', str(intensity))
    return reflection.model_copy(update={'system_prompt': system, 'user_content': user})


def render_all(reflections: list[Reflection], templates: Templates | None) -> tuple[list[Reflection], int]:
    """Re-render every reflection; returns the renderable ones and how many were not."""
    if templates is None:
        return reflections, 0
    rendered = [render(r, templates) for r in reflections]
    return [r for r in rendered if r is not None], sum(r is None for r in rendered)


def read_spike_orphans(db: Path) -> set[str]:
    """Prefixes of every memory that was handed to spike as an orphan."""
    with closing(_connect(db)) as connection:
        rows = connection.execute("""
            SELECT p.content
            FROM log_events e
            JOIN log_event_payloads ep ON ep.event_id = e.event_id
            JOIN log_payloads p ON p.payload_id = ep.payload_id
            WHERE e.event_type LIKE 'spike%' AND ep.field_name = 'orphaned_memory'""")
        return {content[:ORPHAN_PREFIX_CHARS] for (content,) in rows}


def classify(reflections, active, shadow, orphans) -> None:
    """Set each reflection's fate, and for evictions the route that caused it.

    Both routes end in the shadow index and both count as frayed. `thinned`
    reflections lost their last posting to overlap with a seed; `spike` ones had
    no neighbours left, were offered to a live surface, and were dissolved. The
    route is recorded so the two can be compared, not to exclude either.
    """
    active_bodies = reflection_bodies(active['memories'])
    shadow_bodies = reflection_bodies(shadow['memories'])
    for reflection in reflections:
        if reflection.thought in active_bodies:
            reflection.fate = 'retained'
        elif reflection.thought in shadow_bodies:
            reflection.fate = 'evicted'
            text = shadow_bodies[reflection.thought]
            reflection.route = 'spike' if text[:ORPHAN_PREFIX_CHARS] in orphans else 'thinned'


def pair_by_seed(reflections, thinned_only=False, max_prompt_chars=None,
                 max_reflection_chars=None) -> list[tuple[Reflection, Reflection]]:
    """(chosen, frayed) for every seed with both a retained and an evicted reflection.

    Length caps drop whole pairs rather than truncating: a cut prompt loses its
    system prompt or seed, and a cut reflection teaches an unfinished thought.
    """
    by_seed = defaultdict(list)
    for reflection in reflections:
        by_seed[reflection.seed_memory].append(reflection)

    def short(r):
        return max_reflection_chars is None or len(r.thought) <= max_reflection_chars

    pairs = []
    for group in by_seed.values():
        chosen = [r for r in group if r.fate == 'retained' and short(r)
                  and (max_prompt_chars is None or r.prompt_chars <= max_prompt_chars)]
        rejected = [r for r in group if r.fate == 'evicted' and short(r)
                    and (not thinned_only or r.route == 'thinned')]
        pairs.extend((c, r) for r in rejected for c in chosen if c.thought != r.thought)
    return pairs


def _assistant(text: str) -> list[dict]:
    return [{'role': 'assistant', 'content': text}]


def sft_rows(pairs) -> list[dict]:
    """One row per distinct chosen reflection, under the prompt that produced it.

    Prompt/completion form, so only the reflection is trained on whatever the
    model's chat template looks like.
    """
    chosen = {c.event_id: c for c, _ in pairs}
    return [{'prompt': c.messages(), 'completion': _assistant(c.thought)} for c in chosen.values()]


def dpo_rows(pairs) -> list[dict]:
    """The chosen reflection's real prompt, with the evicted same-seed reflection as the alternative."""
    return [{'prompt': c.messages(), 'chosen': _assistant(c.thought),
             'rejected': _assistant(r.thought)} for c, r in pairs]


def _write_jsonl(path: Path, rows) -> str:
    content = ''.join(json.dumps(row, ensure_ascii=False) + '\n' for row in rows)
    path.write_text(content, encoding='utf-8')
    return hashlib.sha256(content.encode('utf-8')).hexdigest()


def build(bot: str, cache_root: Path = Path('cache'), out_dir: Path | None = None,
          thinned_only: bool = False, max_prompt_chars: int | None = None,
          max_reflection_chars: int | None = None, prompts_dir: Path | None = None) -> dict:
    """Write sft.jsonl, dpo.jsonl and manifest.json for one agent; return the manifest.

    With `prompts_dir`, prompts are re-rendered from that agent's current YAML;
    reflections whose memories cannot be recovered from the logged prompt are left out.
    """
    bot_dir = cache_root / bot
    index_dir = bot_dir / 'memory_index'
    db = log_database(bot_dir)
    active = load_index(index_dir / 'memory_cache.pkl')
    shadow = load_index(index_dir / 'shadow_memory_cache.pkl')
    reflections = read_reflections(db)
    classify(reflections, active, shadow, read_spike_orphans(db))
    reflections, unrenderable = render_all(reflections, load_templates(prompts_dir) if prompts_dir else None)
    pairs = pair_by_seed(reflections, thinned_only=thinned_only, max_prompt_chars=max_prompt_chars,
                         max_reflection_chars=max_reflection_chars)

    out_dir = out_dir or bot_dir / 'sleeptime' / datetime.now().strftime('%Y-%m-%d')
    out_dir.mkdir(parents=True, exist_ok=True)
    sft, dpo = sft_rows(pairs), dpo_rows(pairs)
    evicted = [r for r in reflections if r.fate == 'evicted']
    manifest = {
        'bot': bot,
        'built_at': datetime.now().isoformat(timespec='seconds'),
        'thinned_only': thinned_only,
        'max_prompt_chars': max_prompt_chars,
        'max_reflection_chars': max_reflection_chars,
        'prompts': f're-rendered from {prompts_dir}' if prompts_dir else 'as logged',
        'counts': {
            'active_memories': sum(1 for m in active['memories'] if m),
            'shadow_memories': sum(1 for m in shadow['memories'] if m),
            'reflections_logged': len(reflections) + unrenderable,
            'unrenderable_prompts': unrenderable,
            'fates': dict(Counter(r.fate for r in reflections)),
            'eviction_routes': dict(Counter(r.route for r in evicted)),
            'seeds_paired': len({c.seed_memory for c, _ in pairs}),
            'sft_rows': len(sft),
            'dpo_rows': len(dpo),
            'longest_prompt_chars': max((c.prompt_chars for c, _ in pairs), default=0),
        },
        'files': {
            'sft.jsonl': _write_jsonl(out_dir / 'sft.jsonl', sft),
            'dpo.jsonl': _write_jsonl(out_dir / 'dpo.jsonl', dpo),
        },
        'training_seeds': sorted({hashlib.sha256(c.seed_memory.encode()).hexdigest() for c, _ in pairs}),
        'pairs': [{'chosen_event': c.event_id, 'rejected_event': r.event_id,
                   'rejected_route': r.route, 'chosen_at': c.occurred_at,
                   'rejected_at': r.occurred_at} for c, r in pairs],
    }
    (out_dir / 'manifest.json').write_text(json.dumps(manifest, indent=2), encoding='utf-8')
    manifest['out_dir'] = str(out_dir)
    return manifest


def seed_digest(seed: str) -> str:
    return hashlib.sha256(seed.encode()).hexdigest()
