"""Disposable, task-aware embedding input preparation. Source objects are never edited."""
from __future__ import annotations

import asyncio
import logging
import math
from dataclasses import dataclass

import httpx

from tokenizer import count_tokens
from tools.chronpression import chronomic_filter, fit_compressed_units

EMBEDDING_PREPARATION_VERSION = 'chronpression-native-v1'


class EmbeddingCapacityError(ValueError):
    def __init__(self, limit):
        self.limit = limit
        super().__init__(f'Embedding passage exceeds the {limit} token capacity')


def embedding_model_limit(model: str) -> int | None:
    name = model.casefold().replace('_', '-').replace('embeddinggemma2', 'embeddinggemma-2')
    if 'embeddinggemma' in name:
        return 8192 if 'embeddinggemma-2' in name else 2048
    return None


def embedding_prefix(model: str, task: str, title: str | None = None) -> str:
    if task not in ('query', 'document', 'similarity'):
        raise ValueError('Embedding task must be query, document, or similarity')
    if 'embeddinggemma' not in model.casefold():
        return ''
    if task == 'query':
        return 'task: search result | query: '
    if task == 'document':
        return f'title: {title or "none"} | text: '
    return 'task: sentence similarity | query: '


@dataclass
class PreparedEmbeddings:
    inputs: list[str]
    reports: list[dict]
    budget: int
    tokenizer: str


class NativeCounter:
    """Use a bounded cache within this preparation call, avoiding stale model counts."""
    def __init__(self, client: httpx.Client, base: str, model: str):
        self.client, self.base, self.model = client, base, model
        self.cache = {}

    def __call__(self, text: str) -> int:
        if text not in self.cache:
            response = self.client.post(self.base + '/tokenize', json={
                'content': text, 'add_special': True, 'parse_special': True, 'model': self.model})
            response.raise_for_status()
            tokens = response.json().get('tokens')
            if not isinstance(tokens, list):
                raise ValueError('llama.cpp tokenizer returned no token list')
            self.cache[text] = len(tokens)
        return self.cache[text]


def fit_item(text: str, prefix: str, budget: int, counter) -> tuple[str, dict]:
    """Bounded fitting; every candidate is rechecked using the active tokenizer."""
    if not isinstance(text, str) or not text:
        raise ValueError('Embedding inputs must be nonempty strings')
    original = counter(prefix + text)
    safe_budget = budget - 4  # Reserve server-added boundaries beyond counted BOS.
    prefix_tokens = counter(prefix) if prefix else 0
    body_budget = safe_budget - prefix_tokens
    if body_budget < 1:
        raise ValueError('Embedding budget cannot fit its task prefix/title')
    if original <= safe_budget:
        return prefix + text, {'input_tokens': original, 'output_tokens': original, 'method': 'unchanged'}

    best, best_count = text, original
    strength = min(.99, max(.02, 1 - body_budget * .94 / max(1, original - prefix_tokens)))
    for compression in dict.fromkeys((strength, min(.99, strength + .15), min(.99, strength + .35))):
        candidate = chronomic_filter(text, compression=compression, fuzzy_strength=1.0)
        if not candidate.strip():
            continue
        tokens = counter(prefix + candidate)
        if tokens < best_count:
            best, best_count = candidate, tokens
        if tokens <= safe_budget:
            return prefix + candidate, {'input_tokens': original, 'output_tokens': tokens, 'method': 'chronpression'}

    # Estimate unit costs locally to avoid one HTTP round trip per sentence.
    # Native verification of each joined result remains authoritative.
    ratio = max(.05, (best_count - prefix_tokens) / max(1, count_tokens(best)))
    estimated_count = lambda value: math.ceil(count_tokens(value) * ratio)
    fitting_budget = body_budget
    for _ in range(5):
        candidate = fit_compressed_units(best, fitting_budget, token_counter=estimated_count)
        if not candidate.strip():
            break
        tokens = counter(prefix + candidate)
        if tokens <= safe_budget:
            return prefix + candidate, {'input_tokens': original, 'output_tokens': tokens, 'method': 'guarded-hybrid'}
        fitting_budget = max(1, int(fitting_budget * min(.85, body_budget / max(1, tokens - prefix_tokens))))
    raise ValueError('Embedding input cannot fit without cutting protected spans; use smaller source chunks or a larger budget')


def _prepare_sync(texts: list[str], *, provider: str, model: str, api_base: str | None,
                  api_key: str | None, max_tokens: int, task: str, titles: list[str | None],
                  server_limit: int | None = None, allow_compression: bool = True) -> PreparedEmbeddings:
    if max_tokens < 8:
        raise ValueError('Embedding budget must be at least 8 tokens')
    if len(titles) != len(texts):
        raise ValueError('Embedding titles must align with input items')
    headers = {'Authorization': f'Bearer {api_key}'} if api_key else {}
    with httpx.Client(timeout=15, headers=headers, trust_env=False) as client:
        budget = min(max_tokens, server_limit or max_tokens)
        model_hint = model
        if provider == 'llama-server':
            base = (api_base or '').rstrip('/')
            base = base[:-3] if base.endswith('/v1') else base
            if not base:
                raise ValueError('llama.cpp embedding preparation requires its endpoint')
            # The runtime allocation can lower a model limit, never raise its trained limit.
            try:
                response = client.get(base + '/props', params={'model': model})
                response.raise_for_status()
                props = response.json()
                context = props.get('default_generation_settings', {}).get('n_ctx')
                if isinstance(context, int) and context > 0:
                    budget = min(budget, context)
                model_hint += ' ' + str(props.get('model_path', ''))
            except (httpx.HTTPError, ValueError, TypeError):
                pass  # /tokenize remains required for exact counts.
            counter = NativeCounter(client, base, model)
            tokenizer = 'llama.cpp'
        else:
            counter = count_tokens
            tokenizer = 'cl100k_base estimate'
        model_limit = embedding_model_limit(model_hint)
        if model_limit:
            budget = min(budget, model_limit)
        values, reports = [], []
        for index, (text, title) in enumerate(zip(texts, titles)):
            prefix = embedding_prefix(model_hint, task, title)
            if not allow_compression and counter(prefix + text) > budget - 4:
                raise EmbeddingCapacityError(budget)
            try:
                value, report = fit_item(text, prefix, budget, counter)
            except Exception as exc:
                raise ValueError(f'Embedding input {index} preparation failed: {exc}') from exc
            values.append(value)
            reports.append({'index': index, **report})
        logging.debug('Embedding preparation: model=%s task=%s budget=%d tokenizer=%s counts=%s',
                     model, task, budget, tokenizer, reports)
        return PreparedEmbeddings(values, reports, budget, tokenizer)


async def prepare_embedding_inputs(texts: list[str], **kwargs) -> PreparedEmbeddings:
    # Both compression and tokenization run off the gateway/TUI event loop.
    return await asyncio.to_thread(_prepare_sync, texts, **kwargs)
