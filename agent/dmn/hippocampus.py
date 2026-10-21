from typing import List, Tuple, Optional, Dict
from collections import OrderedDict
from time import perf_counter
import numpy as np
from logger.logger import logging
from api_client import get_embeddings
from bot_config import HippocampusConfig, EmbeddingConfig
from embedder.embedding_service import EmbeddingService, resolve_profile, coverage


class Hippocampus:
    def __init__(self, config: HippocampusConfig, logger=None, embedding_config=None):
        self.config = config
        self._embedding_cache: OrderedDict[tuple[str, str], np.ndarray] = OrderedDict()
        self._embedding_cache_max = int(getattr(config, 'embedding_cache_max', 5000))
        self.embedding_config = resolve_profile(config, embedding_config)
        self.embeddings = EmbeddingService(self.embedding_config, get_embeddings)
        self._dimensions = self.embedding_config.dimensions
        self.logger = logger or logging.getLogger("bot.default")

    def _cache_put(self, k: tuple[str, str], v: np.ndarray) -> None:
        self._embedding_cache[k] = v
        self._embedding_cache.move_to_end(k)
        while len(self._embedding_cache) > self._embedding_cache_max:
            self._embedding_cache.popitem(last=False)

    def _cache_get(self, k: tuple[str, str]) -> Optional[np.ndarray]:
        v = self._embedding_cache.get(k)
        if v is not None:
            self._embedding_cache.move_to_end(k)
        return v

    async def _get_embedding(self, text: str, task: str = 'query') -> Optional[np.ndarray]:
        cached = self._cache_get((task, text))
        if cached is not None:
            return cached
        vectors = await self._get_embeddings_batch([text], task=task)
        return vectors[0] if len(vectors) and np.linalg.norm(vectors[0]) > 0 else None

    async def _get_embeddings_batch(self, texts: List[str], task: str = 'document') -> np.ndarray:
        missing = list(dict.fromkeys(text for text in texts if (task, text) not in self._embedding_cache))
        if missing:
            try:
                values = await self.embeddings.vectors(missing, task=task)
                if len(values) != len(missing):
                    raise ValueError('Embedding batch returned an unexpected vector count')
                validated = []
                dimensions = self._dimensions
                for value in values:
                    vector = np.asarray(value, dtype=float)
                    if vector.ndim != 1 or not len(vector) or not np.all(np.isfinite(vector)):
                        raise ValueError('Invalid embedding vector')
                    dimensions = dimensions or len(vector)
                    if len(vector) != dimensions:
                        raise ValueError(f'Embedding dimensions changed: expected {dimensions}, got {len(vector)}')
                    norm = np.linalg.norm(vector)
                    if norm == 0:
                        raise ValueError('Empty embedding vector')
                    validated.append(vector / norm)
                self._dimensions = dimensions
                for text, vector in zip(missing, validated):
                    self._cache_put((task, text), vector)
            except Exception as exc:
                self.logger.error(f'Embedding generation failed: {exc}')
        return np.array([self._cache_get((task, text)) if (task, text) in self._embedding_cache
                         else np.zeros(self._dimensions or 0) for text in texts])

    async def rerank_memories(
        self,
        query: str,
        memories: List[Tuple[str, float]],
        threshold: float = 0.6,
        blend_factor: Optional[float] = None,
    ) -> List[Tuple[str, float]]:
        """Rerank memories using batched vector similarity and blend with original scores."""
        started = perf_counter()
        blend = self.config.blend_factor if blend_factor is None else blend_factor
        self.logger.info(
            f"Reranking {len(memories)} memories (threshold {threshold:.3f}, lexical blend {blend:.2f})"
        )

        # Keep original memories for returning to agent
        original_memories = [str(m[0]) for m in memories]
        initial_scores = np.array([m[1] for m in memories])

        initial_scores = np.clip(initial_scores, 0.0, 1.0)
        combined_scores = initial_scores.copy()
        stages = {'query': 0.0, 'documents': 0.0, 'scoring': 0.0}
        stage, stage_started = 'query', perf_counter()
        mode = 'embeddings'
        try:
            query_set = (await self.embeddings.sets([query], task='query'))[0]
            stages['query'] = perf_counter() - stage_started
            stage, stage_started = 'documents', perf_counter()
            memory_sets = await self.embeddings.sets(original_memories, task='document')
            stages['documents'] = perf_counter() - stage_started
            stage, stage_started = 'scoring', perf_counter()
            similarities = np.array([0.5 * (coverage(query_set, passages) + 1) for passages in memory_sets])
            combined_scores = np.clip(blend * initial_scores + (1 - blend) * similarities, 0, 1)
            stages['scoring'] = perf_counter() - stage_started
        except Exception as exc:
            stages[stage] = perf_counter() - stage_started
            mode = 'lexical fallback'
            self.logger.warning(f'Passage reranking unavailable; retaining lexical scores: {exc}')

        # Return ORIGINAL uncompressed memories with their reranked scores
        reranked = [(original_memories[i], float(combined_scores[i]))
                    for i in range(len(original_memories))
                    if combined_scores[i] >= threshold]
        reranked.sort(key=lambda x: x[1], reverse=True)

        self.logger.info(
            f"Reranking complete: {len(reranked)}/{len(memories)} memories, {mode}, "
            f"{perf_counter() - started:.2f}s total "
            f"(query {stages['query']:.2f}s, documents {stages['documents']:.2f}s, "
            f"scoring {stages['scoring']:.2f}s)"
        )
        return reranked
