import asyncio
import re
from typing import Dict, List, Optional, Sequence, Tuple
from collections import Counter, OrderedDict
from time import perf_counter
import numpy as np
from logger.logger import logging
from api_client import get_embeddings
from bot_config import HippocampusConfig, EmbeddingConfig
from embedder.embedding_preparation import EmbeddingCapacityError, embedding_model_limit, embedding_prefix
from embedder.embedding_service import EmbeddingService, resolve_profile
from tokenizer import counter_for

# Share of the window used when the embedder's tokenizer can only be estimated.
ESTIMATE_FILL = 0.9
SERVER_RESERVE = 4  # tokens preparation reserves for server-added boundaries


class Hippocampus:
    """Embedding rerank over each memory's term bag.

    A memory is embedded as its live indexed terms, densest first, cut to the
    model window. Bags fit without compression and carry the DMN's thinning;
    on LOOP's index they tracked a full-text reference better than chronpressed
    text at a fraction of the cost.
    """

    def __init__(self, config: HippocampusConfig, logger=None, embedding_config=None):
        self.config = config
        self._embedding_cache: OrderedDict[tuple[str, str], np.ndarray] = OrderedDict()
        self._embedding_cache_max = int(getattr(config, 'embedding_cache_max', 5000))
        self.embedding_config = resolve_profile(config, embedding_config)
        self.embeddings = EmbeddingService(self.embedding_config, get_embeddings)
        self._dimensions = self.embedding_config.dimensions
        self._window: Optional[int] = None  # lowered when a server reports a smaller capacity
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

    def counter(self):
        """The embedding model's own tokenizer when knowable (blocks while it is built)."""
        profile = self.embedding_config
        return counter_for(profile.provider, profile.model, profile.api_base)

    def window(self, counter=None) -> int:
        """Tokens available per input, including any task prefix and specials."""
        profile = self.embedding_config
        limit = min(profile.max_embed_tokens, embedding_model_limit(profile.model) or profile.max_embed_tokens)
        if self._window is not None:
            limit = min(limit, self._window)
        exact = getattr(counter, 'exact', False)
        return max(8, (limit if exact else int(limit * ESTIMATE_FILL)) - SERVER_RESERVE)

    @staticmethod
    def fit_words(words: Sequence[str], budget: int, counter, prefix: str = '') -> str:
        """Longest leading run of words whose prefixed text fits budget."""
        def cost(n):
            return counter(prefix + ' '.join(words[:n]))
        if cost(len(words)) <= budget:
            return ' '.join(words)
        low, high = 1, len(words)
        while low < high:
            middle = (low + high + 1) // 2
            if cost(middle) <= budget:
                low = middle
            else:
                high = middle - 1
        return ' '.join(words[:low])

    def _fit(self, query: str, bags: List[List[Tuple[str, int]]]):
        counter = self.counter()
        budget = self.window(counter)
        model = self.embedding_config.model
        query_input = self.fit_words(query.split(), budget, counter, embedding_prefix(model, 'query')) or query[:64]
        document_prefix = embedding_prefix(model, 'document')
        bag_inputs = [self.fit_words([term for term, _ in bag], budget, counter, document_prefix) for bag in bags]
        return query_input, bag_inputs

    @staticmethod
    def fallback_bag(text: str) -> List[Tuple[str, int]]:
        """Text-derived bag for memories the index could not resolve."""
        counts = Counter(re.findall(r'[a-z0-9]+', text.lower()))
        return sorted(counts.items(), key=lambda x: (-x[1], x[0])) or [('empty', 1)]

    async def _get_embeddings_batch(self, texts: List[str], task: str = 'document') -> np.ndarray:
        """One unit vector per already-fitted text; compression is never applied."""
        missing = list(dict.fromkeys(text for text in texts if (task, text) not in self._embedding_cache))
        fresh = {}
        if missing:
            values = await self.embeddings.vectors(missing, task=task, allow_compression=False)
            if len(values) != len(missing):
                raise ValueError('Embedding batch returned an unexpected vector count')
            dimensions = self._dimensions
            for text, value in zip(missing, values):
                vector = np.asarray(value, dtype=float)
                if vector.ndim != 1 or not len(vector) or not np.all(np.isfinite(vector)):
                    raise ValueError('Invalid embedding vector')
                dimensions = dimensions or len(vector)
                if len(vector) != dimensions:
                    raise ValueError(f'Embedding dimensions changed: expected {dimensions}, got {len(vector)}')
                norm = np.linalg.norm(vector)
                if norm == 0:
                    raise ValueError('Empty embedding vector')
                fresh[text] = vector / norm
            self._dimensions = dimensions
            for text, vector in fresh.items():
                self._cache_put((task, text), vector)
        # Fresh vectors are read locally: a large batch may evict its own early entries.
        local = {text: fresh[text] if text in fresh else self._cache_get((task, text))
                 for text in dict.fromkeys(texts)}
        return np.array([local[text] for text in texts])

    async def _embed_fitted(self, query: str, bags: List[List[Tuple[str, int]]]):
        for attempt in range(2):
            # Counting may call the embedding server, so fit off the event loop.
            query_input, bag_inputs = await asyncio.to_thread(self._fit, query, bags)
            try:
                query_vector = (await self._get_embeddings_batch([query_input], task='query'))[0]
                return query_vector, await self._get_embeddings_batch(bag_inputs, task='document')
            except EmbeddingCapacityError as exc:
                # The server holds less than the profile/model table claims; refit once.
                if attempt or (self._window is not None and exc.limit >= self._window):
                    raise
                self._window = exc.limit
                self.logger.info(f'Embedding window lowered to {exc.limit} tokens; refitting term bags')
        raise RuntimeError('Term bag fitting failed')

    async def rerank_memories(
        self,
        query: str,
        memories: List[Tuple[str, float]],
        threshold: float = 0.6,
        blend_factor: Optional[float] = None,
        term_bags: Optional[Dict[str, List[Tuple[str, int]]]] = None,
    ) -> List[Tuple[str, float]]:
        """Rerank memories by query/term-bag similarity blended with lexical scores.

        term_bags maps memory text to (term, tf) pairs from the memory index;
        memories missing from it fall back to a bag derived from their text.
        """
        started = perf_counter()
        blend = self.config.blend_factor if blend_factor is None else blend_factor
        self.logger.info(
            f"Reranking {len(memories)} memories (threshold {threshold:.3f}, lexical blend {blend:.2f})"
        )

        original_memories = [str(m[0]) for m in memories]
        initial_scores = np.clip(np.array([m[1] for m in memories]), 0.0, 1.0)
        combined_scores = initial_scores.copy()
        term_bags = term_bags or {}
        bags = [term_bags.get(text) or self.fallback_bag(text) for text in original_memories]
        indexed = sum(1 for text in original_memories if term_bags.get(text))
        mode = 'term bags'
        embed_started = perf_counter()
        try:
            query_vector, memory_vectors = await self._embed_fitted(query, bags)
            similarities = 0.5 * (memory_vectors @ query_vector + 1)
            combined_scores = np.clip(blend * initial_scores + (1 - blend) * similarities, 0, 1)
        except Exception as exc:
            mode = 'lexical fallback'
            self.logger.warning(f'Embedding reranking unavailable; retaining lexical scores: {exc}')

        reranked = [(original_memories[i], float(combined_scores[i]))
                    for i in range(len(original_memories))
                    if combined_scores[i] >= threshold]
        reranked.sort(key=lambda x: x[1], reverse=True)

        self.logger.info(
            f"Reranking complete: {len(reranked)}/{len(memories)} memories, {mode} "
            f"({indexed}/{len(memories)} from index, window {self._window or 'model'}), "
            f"{perf_counter() - started:.2f}s total, embedding {perf_counter() - embed_started:.2f}s"
        )
        return reranked
