"""Find full-weight Hugging Face models to train from, and see what is already cached.

Search uses the public Hub REST API with the standard library, so it works in the
repo's own environment; downloads run in Studio's Python (see trainer.py). No
token is sent with searches.
"""
from __future__ import annotations

import json
import os
import re
import urllib.parse
import urllib.request
from pathlib import Path

HUB_API = 'https://huggingface.co/api/models'
# Gemma 4 and Qwen 3.5 are tagged as multimodal, not text-generation.
TEXT_TASKS = {'text-generation', 'image-text-to-text', 'any-to-any', 'text2text-generation'}
# Already-quantized or converted repositories: not full weights.
EXCLUDED = re.compile(r'(gguf|mlx|bnb|4bit|8bit|awq|gptq|fp8|fp4|nf4|qat|w4a16|w8a8|onnx|exl2|int4|int8|litert)', re.I)


def hf_cache_dir() -> Path:
    if os.getenv('HF_HUB_CACHE'):
        return Path(os.environ['HF_HUB_CACHE'])
    home = Path(os.getenv('HF_HOME', Path.home() / '.cache' / 'huggingface'))
    return home / 'hub'


def cached(repo: str) -> bool:
    """True once a snapshot with safetensors weights is in the shared HF cache."""
    snapshots = hf_cache_dir() / ('models--' + repo.replace('/', '--')) / 'snapshots'
    return snapshots.exists() and any(snapshots.glob('*/*.safetensors'))


def token_available() -> bool:
    return bool(os.getenv('HF_TOKEN') or (Path.home() / '.cache' / 'huggingface' / 'token').exists())


def full_weight(entry: dict) -> bool:
    tags = entry.get('tags') or []
    return (entry.get('pipeline_tag') in TEXT_TASKS
            and bool((entry.get('safetensors') or {}).get('total'))
            and not EXCLUDED.search(entry.get('id', ''))
            and not any(EXCLUDED.fullmatch(tag) for tag in tags))


def describe(entry: dict) -> dict:
    params = (entry.get('safetensors') or {}).get('total') or 0
    billions = round(params / 1e9, 2)
    return {
        'id': entry['id'], 'task': entry.get('pipeline_tag'), 'params_b': billions,
        'downloads': entry.get('downloads', 0), 'likes': entry.get('likes', 0),
        'gated': bool(entry.get('gated')), 'cached': cached(entry['id']),
        # bf16 weights on disk; QLoRA holds 4-bit weights plus adapters and activations.
        'disk_gb': round(params * 2 / 1e9, 1),
        'train_vram_gb': round(billions * 0.7 + 3, 1),
    }


def _fetch(url: str, timeout: float) -> list[dict]:
    request = urllib.request.Request(url, headers={'User-Agent': 'defaultMODE-sleeptime'})
    with urllib.request.urlopen(request, timeout=timeout) as response:
        return json.loads(response.read().decode('utf-8'))


def search(query: str, author: str | None = None, limit: int = 20, timeout: float = 20) -> list[dict]:
    """Full-weight, text-capable models matching `query`, most downloaded first."""
    params = [('search', query), ('sort', 'downloads'), ('direction', '-1'), ('limit', str(max(limit * 4, 40)))]
    if author:
        params.append(('author', author))
    params += [('expand[]', key) for key in ('safetensors', 'pipeline_tag', 'gated', 'tags', 'downloads', 'likes')]
    entries = _fetch(HUB_API + '?' + urllib.parse.urlencode(params), timeout)
    return [describe(e) for e in entries if full_weight(e)][:limit]


def model_info(repo: str, timeout: float = 20) -> dict:
    entry = _fetch(f'{HUB_API}/{urllib.parse.quote(repo, safe="/")}?' + urllib.parse.urlencode(
        [('expand[]', key) for key in ('safetensors', 'pipeline_tag', 'gated', 'tags', 'downloads', 'likes')]), timeout)
    return {**describe(entry), 'full_weight': full_weight(entry)}
