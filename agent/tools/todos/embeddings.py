from __future__ import annotations

import math
from collections.abc import Awaitable, Callable
from typing import Any

from .repository import TodoRepository
from embedder.embedding_preparation import EMBEDDING_PREPARATION_VERSION
from embedder.embedding_service import EmbeddingService, coverage
from bot_config import EmbeddingConfig


Embedder = Callable[..., Awaitable[Any]]


class TodoEmbeddings:
    def __init__(
        self,
        repository: TodoRepository,
        embedder: Embedder | None,
        *,
        provider: str,
        model: str,
        max_tokens: int = 256,
        embedding_config=None,
    ):
        self.repository = repository
        self.embedder = embedder
        self.provider = provider
        self.model = model
        self.max_tokens = max_tokens
        self.cache_version = f"{EMBEDDING_PREPARATION_VERSION}:similarity:max_tokens={max_tokens}"
        self.service = EmbeddingService(embedding_config or EmbeddingConfig(
            provider=provider, model=model, max_embed_tokens=max_tokens, dimensions=None), embedder)
        self.provider, self.model = self.service.profile.provider, self.service.profile.model
        self.max_tokens = self.service.profile.max_embed_tokens
        self.cache_version = self.service.version + ':similarity:single-vector'

    async def get_sets(self, texts):
        version = self.service.version + ':similarity'
        groups = [self.repository.get_passage_set(text, version) for text in texts]
        missing = list(dict.fromkeys(text for text, group in zip(texts, groups) if group is None))
        if missing:
            if self.embedder is None:
                raise RuntimeError('todo embedding provider is not configured')
            generated = await self.service.sets(missing, task='similarity')
            for text, group in zip(missing, generated):
                self.repository.put_passage_set(text, version, group)
            by_text = dict(zip(missing, generated))
            groups = [group if group is not None else by_text[text] for text, group in zip(texts, groups)]
        return groups

    @staticmethod
    def similarity(left, right, *, symmetric=False):
        return coverage(left, right, symmetric=symmetric)

    async def get_many(self, texts: list[str]) -> list[list[float]]:
        if not texts:
            return []
        vectors: list[list[float] | None] = [None] * len(texts)
        missing_texts: list[str] = []
        missing_indexes: list[int] = []
        for index, text in enumerate(texts):
            cached = self.repository.get_embedding(
                self.provider, self.model, text, version=self.cache_version
            )
            if cached is None:
                missing_texts.append(text)
                missing_indexes.append(index)
            else:
                vectors[index] = cached

        if missing_texts:
            if self.embedder is None:
                raise RuntimeError("todo embedding provider is not configured")
            response = await self.service.vectors(missing_texts, task='similarity')
            if len(missing_texts) == 1 and response and isinstance(response[0], (int, float)):
                response = [response]
            if not isinstance(response, list) or len(response) != len(missing_texts):
                raise RuntimeError("embedding provider returned an unexpected batch shape")
            for index, text, vector in zip(missing_indexes, missing_texts, response):
                clean = [float(value) for value in vector]
                if not clean or not all(math.isfinite(value) for value in clean):
                    raise RuntimeError("embedding provider returned an invalid vector")
                self.repository.put_embedding(
                    self.provider, self.model, text, clean, version=self.cache_version
                )
                vectors[index] = clean

        result = [vector for vector in vectors if vector is not None]
        if len(result) != len(texts) or len({len(vector) for vector in result}) != 1:
            raise RuntimeError("embedding dimensions do not match")
        return result

    @staticmethod
    def cosine(left: list[float], right: list[float]) -> float:
        if not left or len(left) != len(right):
            raise ValueError("embedding dimensions do not match")
        dot = sum(a * b for a, b in zip(left, right))
        left_norm = math.sqrt(sum(value * value for value in left))
        right_norm = math.sqrt(sum(value * value for value in right))
        if left_norm == 0 or right_norm == 0:
            return 0.0
        return dot / (left_norm * right_norm)
