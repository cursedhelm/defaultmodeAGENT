"""Turn pairs.jsonl rows into token ids. Over-length examples are dropped, never truncated."""
from __future__ import annotations

import json
from pathlib import Path


def load_rows(path: Path) -> list[dict]:
    return [json.loads(line) for line in Path(path).read_text(encoding='utf-8').splitlines() if line.strip()]


def _text(messages) -> str:
    return messages[0]['content'] if isinstance(messages, list) else str(messages)


def encode_dpo(adapter, tokenizer, rows: list[dict], max_tokens: int) -> tuple[list[dict], int]:
    """Each pair as {'chosen': ids+mask, 'rejected': ids+mask, 'source', 'weight'}; returns (pairs, dropped)."""
    pairs, dropped = [], 0
    for row in rows:
        chosen = adapter.render(tokenizer, row['prompt'], _text(row['chosen']))
        rejected = adapter.render(tokenizer, row['prompt'], _text(row['rejected']))
        if max(len(chosen['input_ids']), len(rejected['input_ids'])) > max_tokens:
            dropped += 1
            continue
        pairs.append({'chosen': chosen, 'rejected': rejected, 'source': row.get('source', 'real'),
                      'weight': float(row.get('weight', 1.0)), 'sft_weight': float(row.get('sft_weight', 0.0))})
    return pairs, dropped


def encode_sft(adapter, tokenizer, rows: list[dict], max_tokens: int) -> tuple[list[dict], int]:
    examples, dropped = [], 0
    for row in rows:
        encoded = adapter.render(tokenizer, row['prompt'], _text(row['completion']))
        if len(encoded['input_ids']) > max_tokens:
            dropped += 1
            continue
        examples.append({'example': encoded, 'source': row.get('source', 'real'),
                         'weight': float(row.get('weight', 1.0))})
    return examples, dropped
