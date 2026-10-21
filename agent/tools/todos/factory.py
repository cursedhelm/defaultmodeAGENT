from __future__ import annotations

from typing import Any
from embedder.embedding_service import resolve_profile

from .embeddings import TodoEmbeddings
from .repository import TodoRepository
from .service import TodoService


def create_todo_service(todo_config, embedder, logger: Any = None, embedding_config=None) -> TodoService:
    selected = resolve_profile(todo_config, embedding_config)
    repository = TodoRepository(todo_config.database_path)
    requested_profile = {
        "algorithm": "passage-coverage-v2",
        "embedding_provider": selected.provider,
        "embedding_model": selected.model,
        "max_embed_tokens": selected.max_embed_tokens,
        "max_items": todo_config.max_items,
        "remove_threshold": todo_config.semantic_remove_threshold,
        "ambiguity_margin": todo_config.semantic_ambiguity_margin,
    }
    if selected.api_base:
        requested_profile['embedding_api_base'] = selected.api_base
    if getattr(todo_config, 'embedding_revision', None):
        requested_profile['embedding_revision'] = todo_config.embedding_revision
    profile = repository.get_or_create_runtime_profile(requested_profile,
        embedding_override=embedding_config is not None or getattr(todo_config, 'embedding_profile_explicit', False))
    # Legacy stores retain their canonical embedding choice until explicitly selected.
    selected = selected.model_copy(update={
        'provider': profile['embedding_provider'], 'model': profile['embedding_model'],
        'api_base': profile.get('embedding_api_base', selected.api_base),
        'max_embed_tokens': int(profile['max_embed_tokens'])})
    if logger and profile != requested_profile:
        logger.warning(
            "Todo service is using the shared store's canonical runtime profile "
            f"instead of this bot's requested profile: {profile}"
        )
    embeddings = TodoEmbeddings(
        repository,
        embedder,
        provider=profile["embedding_provider"],
        model=profile["embedding_model"],
        max_tokens=int(profile["max_embed_tokens"]),
        embedding_config=selected,
    )
    if profile.get('embedding_api_base'):
        import hashlib
        embeddings.cache_version += ':endpoint=' + hashlib.sha256(profile['embedding_api_base'].encode()).hexdigest()[:16]
    if profile.get('embedding_revision'):
        embeddings.cache_version += ':profile=' + profile['embedding_revision']
    service = TodoService(
        repository,
        embeddings,
        max_items=int(profile["max_items"]),
        remove_threshold=float(profile["remove_threshold"]),
        ambiguity_margin=float(profile["ambiguity_margin"]),
    )
    if logger:
        logger.info(
            f"Todo service ready: database={todo_config.database_path} "
            f"embeddings={profile['embedding_provider']}/{profile['embedding_model']}"
        )
    return service
