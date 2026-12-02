"""One profile and passage contract for all embedding consumers.

Offsets always refer to untouched parent text. Sets are complete unless the
caller opts into `trim`, which keeps each source's leading passages to fit the
work budget. Requests go straight to the server, which queues them itself.
The provider transport retains its separate single-vector compatibility API.
"""
from __future__ import annotations

import asyncio
import hashlib
import json
import math
import os
import threading
from collections import OrderedDict
from typing import Literal, TypedDict, NotRequired

import httpx
from pydantic import BaseModel, ConfigDict, Field

from bot_config import EmbeddingConfig, config
from embedder.embedding_preparation import (NativeCounter, embedding_prefix, embedding_model_limit,
                                   EmbeddingCapacityError, EMBEDDING_PREPARATION_VERSION)
from embedder.embedding_passages import split_passages, PASSAGE_VERSION
from tokenizer import counter_for, estimate_tokens


class EmbeddingRequest(BaseModel):
    model_config = ConfigDict(extra='forbid')
    texts: list[str]
    task: Literal['document', 'query', 'similarity'] = 'document'
    max_passages: int | None = Field(default=None, ge=1)
    trim: bool = False


class EmbeddingPassage(TypedDict):
    ordinal: int
    start_char: int
    end_char: int
    vector: list[float]
    token_count: NotRequired[int]


def resolve_profile(legacy=None, selected=None):
    """Loaded modular profile wins; old fields are only a migration fallback."""
    explicit = selected is not None
    selected = selected if explicit else config.embedding
    if explicit or selected.enabled or legacy is None:
        return selected.model_copy(deep=True)
    return EmbeddingConfig(provider=legacy.embedding_provider, model=legacy.embedding_model,
        api_base=getattr(legacy, 'embedding_api_base', None) or
                 ('http://localhost:11434' if legacy.embedding_provider == 'ollama' else selected.api_base),
        max_embed_tokens=getattr(legacy, 'max_embed_tokens', selected.max_embed_tokens),
        passage_tokens=getattr(legacy, 'embedding_passage_tokens', selected.passage_tokens), dimensions=None)


def coverage(left, right, *, symmetric=False):
    """Best document match for each query passage, weighted by source coverage."""
    if not left or not right:
        raise ValueError('Cannot score incomplete embedding sets')
    def directional(a, b):
        scores, weights = [], []
        for passage in a:
            vector = passage['vector']
            matches = []
            for other in b:
                target = other['vector']
                if len(vector) != len(target):
                    raise ValueError('Embedding dimensions do not match')
                denominator = math.sqrt(sum(x*x for x in vector) * sum(x*x for x in target))
                if not denominator:
                    raise ValueError('Zero embedding vector')
                matches.append(sum(x*y for x, y in zip(vector, target)) / denominator)
            scores.append(max(matches))
            weights.append(passage['end_char'] - passage['start_char'])
        return sum(s*w for s, w in zip(scores, weights)) / sum(weights)
    value = directional(left, right)
    return (value + directional(right, left)) / 2 if symmetric else value


def _plan(texts, profile, task):
    headers = {}
    key = os.getenv(profile.provider.upper().replace('-', '_') + '_API_KEY')
    if key:
        headers['Authorization'] = 'Bearer ' + key
    with httpx.Client(timeout=15, headers=headers, trust_env=False) as client:
        counter, budget, hint = None, profile.max_embed_tokens, profile.model
        if profile.provider == 'llama-server':
            base = profile.api_base.rstrip('/')
            base = base[:-3] if base.endswith('/v1') else base
            counter = NativeCounter(client, base, profile.model)
            try:
                response = client.get(base + '/props')
                response.raise_for_status()
                props = response.json()
                hint += ' ' + str(props.get('model_path', ''))
                context = props.get('default_generation_settings', {}).get('n_ctx')
                if isinstance(context, int) and context > 0:
                    budget = min(budget, context)
            except (httpx.HTTPError, ValueError, TypeError):
                pass
        if counter is None:
            counter = counter_for(profile.provider, profile.model, profile.api_base)
        budget = min(budget, embedding_model_limit(hint) or budget, profile.batch_tokens)
        prefix = embedding_prefix(hint, task)
        target = min(profile.passage_tokens, budget - counter(prefix) - 8)
        if target < 1:
            raise ValueError('Embedding budget cannot fit its task prefix')
        result = []
        for text in texts:
            if not isinstance(text, str) or not text.strip():
                raise ValueError('Embedding sources must be nonempty strings')
            passages = []
            for planned in split_passages(text, target):
                start, stop = planned['start_char'], planned['end_char']
                while start < stop:
                    end = stop
                    tokens = counter(prefix + text[start:end])
                    if tokens > budget - 4:
                        low, high = start + 1, end
                        end = start
                        while low <= high:
                            middle = (low + high) // 2
                            if counter(prefix + text[start:middle]) <= budget - 4:
                                end, low = middle, middle + 1
                            else:
                                high = middle - 1
                        if end == start:
                            raise ValueError('Embedding capacity cannot fit one source character')
                        tokens = counter(prefix + text[start:end])
                    passages.append(dict(ordinal=len(passages), start_char=start, end_char=end,
                                         token_count=tokens))
                    start = end
            result.append(passages)
        return result


class EmbeddingService:
    def __init__(self, profile=None, embedder=None):
        self.profile = (profile or resolve_profile()).model_copy(deep=True)
        if embedder is None:
            from api_client import get_embeddings
            embedder = get_embeddings
        self.embedder = embedder
        self.native = getattr(embedder, 'lossless_passages', False)
        representation = {key: getattr(self.profile, key) for key in
                          ('provider', 'model', 'api_base', 'max_embed_tokens', 'passage_tokens', 'dimensions')}
        representation['max_embed_tokens'] = min(self.profile.max_embed_tokens, self.profile.batch_tokens)
        self.version = 'source-passages-v2:' + PASSAGE_VERSION + ':' + EMBEDDING_PREPARATION_VERSION + ':' + hashlib.sha256(
            json.dumps(representation, sort_keys=True).encode()).hexdigest()[:24]
        self.cache = OrderedDict()
        # Source offsets/token counts are as reusable as vectors for this fixed
        # model/profile. Do not call /props and /tokenize again on warm recall.
        # Keys retain hashes, not another copy of large memory source strings.
        self.plan_cache = OrderedDict()
        self._cached_plan_passages = 0
        self._runtime_limit = None
        self.cache_lock = threading.Lock()

    async def _plans(self, texts, profile, task):
        budget = min(profile.max_embed_tokens, profile.batch_tokens)
        keys = [(task, budget, hashlib.sha256(text.encode()).hexdigest()) for text in texts]
        found, missing = {}, OrderedDict()
        with self.cache_lock:
            for key, text in zip(keys, texts):
                cached = self.plan_cache.get(key)
                if cached is None:
                    missing[key] = text
                else:
                    self.plan_cache.move_to_end(key)
                    found[key] = cached
        if missing:
            if self.native:
                generated = await asyncio.to_thread(_plan, list(missing.values()), profile, task)
            else:
                def local_plan():
                    return [split_passages(text, min(profile.passage_tokens, max(1, profile.max_embed_tokens - 64)))
                            for text in missing.values()]
                generated = await asyncio.to_thread(local_plan)
            if len(generated) != len(missing):
                raise ValueError('Embedding planner returned an unexpected source count')
            with self.cache_lock:
                for key, passages in zip(missing, generated):
                    # sets() annotates its working plans with vector-cache keys;
                    # neither those annotations nor callers may mutate this cache.
                    cached = tuple(dict(passage) for passage in passages)
                    found[key] = cached
                    previous = self.plan_cache.pop(key, ())
                    self._cached_plan_passages -= len(previous)
                    if len(cached) > profile.cache_vectors:
                        continue
                    self.plan_cache[key] = cached
                    self._cached_plan_passages += len(cached)
                    self.plan_cache.move_to_end(key)
                    while self._cached_plan_passages > profile.cache_vectors:
                        _, removed = self.plan_cache.popitem(last=False)
                        self._cached_plan_passages -= len(removed)
        return [[dict(passage) for passage in found[key]] for key in keys]

    async def vectors(self, texts, *, task='similarity', allow_compression=None):
        """Compatibility single-vector route, using the same profile.

        Source consumers use sets(); this route retains the legacy return ABI.
        """
        profile = self.profile
        # Pack by estimated cost: preparation fits each item to at most
        # max_embed_tokens, so short memories share a request instead of each
        # reserving a whole window.
        batches, batch, tokens = [], [], 0
        for text in texts:
            cost = min(estimate_tokens(text) + 16, profile.max_embed_tokens)
            if batch and (len(batch) >= profile.batch_items or tokens + cost > profile.batch_tokens):
                batches.append(batch)
                batch, tokens = [], 0
            batch.append(text)
            tokens += cost
        if batch:
            batches.append(batch)
        extra = {} if allow_compression is None else {'allow_compression': allow_compression}
        result = []
        for batch in batches:
            values = await self.embedder(batch, provider=profile.provider, model=profile.model,
                api_base=profile.api_base, max_tokens=profile.max_embed_tokens, task=task, **extra)
            if len(values) != len(batch):
                raise ValueError('Embedding batch returned an unexpected vector count')
            result.extend(values)
        return result

    def _collect(self, texts, plans, task):
        """Split planned passages into cached vectors and passages still to embed."""
        unique, values = OrderedDict(), {}
        for text, passages in zip(texts, plans):
            for passage in passages:
                body = text[passage['start_char']:passage['end_char']]
                digest = hashlib.sha256((task + '\0' + body).encode()).hexdigest()
                passage['_key'] = digest
                with self.cache_lock:
                    cached = self.cache.get(digest)
                    if cached is not None:
                        self.cache.move_to_end(digest)
                if cached is not None:
                    values[digest] = cached
                else:
                    cost = passage['token_count'] if 'token_count' in passage else estimate_tokens(body) + 64
                    unique[digest] = (body, cost)
        return unique, values

    async def sets(self, texts, *, task='document', max_passages=None, trim=False):
        request = EmbeddingRequest(texts=texts, task=task, max_passages=max_passages, trim=trim)
        texts, task, max_passages, trim = request.texts, request.task, request.max_passages, request.trim
        if not texts:
            return []
        if any(not text.strip() for text in texts):
            raise ValueError('Embedding sources must be nonempty strings')
        profile = self.profile
        with self.cache_lock:
            if self._runtime_limit is not None:
                profile = profile.model_copy(update={'max_embed_tokens': min(profile.max_embed_tokens, self._runtime_limit)})
        for attempt in range(2):
            plans = await self._plans(texts, profile, task)
            unique, values = self._collect(texts, plans, task)
            limit = max_passages if max_passages is not None else profile.max_work_passages
            if len(unique) > limit and trim:
                # Score every source on its opening passages rather than none of them.
                per_text = max(1, limit // len(texts))
                plans = [passages[:per_text] for passages in plans]
                unique, values = self._collect(texts, plans, task)
            if len(unique) > limit:
                raise RuntimeError(f'Embedding work budget exceeded: {len(unique)} missing passages, limit {limit}')
            try:
                batches, batch, tokens = [], [], 0
                for key, (body, cost) in unique.items():
                    if batch and (len(batch) >= profile.batch_items or tokens + cost > profile.batch_tokens):
                        batches.append(batch)
                        batch, tokens = [], 0
                    batch.append((key, body))
                    tokens += cost
                if batch:
                    batches.append(batch)
                for batch in batches:
                    kwargs = dict(provider=profile.provider, model=profile.model, api_base=profile.api_base,
                                  max_tokens=profile.max_embed_tokens, task=task)
                    if self.native:
                        kwargs['allow_compression'] = False
                    vectors = await self.embedder([body for _, body in batch], **kwargs)
                    if len(vectors) != len(batch):
                        raise ValueError('Embedding batch returned an unexpected vector count')
                    for (key, _), vector in zip(batch, vectors):
                        vector = [float(x) for x in vector]
                        if not vector or not all(map(math.isfinite, vector)) or not any(vector):
                            raise ValueError('Invalid embedding vector')
                        if (profile.dimensions and len(vector) != profile.dimensions) or any(
                                len(previous) != len(vector) for previous in values.values()):
                            raise ValueError('Embedding dimensions do not match the selected profile')
                        values[key] = vector
                        with self.cache_lock:
                            self.cache[key] = vector
                            self.cache.move_to_end(key)
                            while len(self.cache) > profile.cache_vectors:
                                self.cache.popitem(last=False)
                result = []
                for passages in plans:
                    result.append([{k: v for k, v in p.items() if k != '_key'} | {'vector': values[p['_key']]} for p in passages])
                dimensions = {len(p['vector']) for group in result for p in group}
                if len(dimensions) > 1 or (profile.dimensions and dimensions != {profile.dimensions}):
                    raise ValueError('Embedding dimensions do not match the selected profile')
                return result
            except EmbeddingCapacityError as exc:
                if attempt or exc.limit >= profile.max_embed_tokens:
                    raise
                with self.cache_lock:
                    self._runtime_limit = min(self._runtime_limit or exc.limit, exc.limit)
                profile = profile.model_copy(update={'max_embed_tokens': exc.limit})
        raise RuntimeError('Embedding passage planning failed')
