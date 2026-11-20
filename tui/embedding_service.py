"""Persisted embedding profiles and local llama.cpp process ownership."""
from __future__ import annotations

import asyncio
import json
import os
import shutil
import subprocess
from pathlib import Path
from urllib.parse import urlparse

import aiohttp
from bot_config import EmbeddingConfig, config
from embedder.embedding_preparation import embedding_model_limit


def preferred_profile() -> EmbeddingConfig:
    return EmbeddingConfig(enabled=True, provider='llama-server',
        model='unsloth/embeddinggemma-2-GGUF:UD-Q4_K_XL',
        api_base='http://127.0.0.1:9931', dimensions=None, max_embed_tokens=2048)


def provider_profile(provider: str) -> EmbeddingConfig:
    settings = config.providers.for_provider(provider)
    profile = preferred_profile() if provider == 'llama-server' else EmbeddingConfig(
        enabled=True, provider=provider, model='', dimensions=None,
        api_base=settings.api_base or ('https://api.openai.com/v1' if provider == 'openai' else ''),
        max_embed_tokens=160 if provider == 'ollama' else 2048)
    return profile.model_copy(update={
        'model': settings.embedding_model or profile.model,
        'api_base': settings.embedding_api_base or profile.api_base})


def load_profile(cache_dir: Path, bot_name: str) -> EmbeddingConfig:
    path = cache_dir / bot_name / 'config_overrides.json'
    values = json.loads(path.read_text(encoding='utf-8')) if path.exists() else {}
    return EmbeddingConfig.model_validate(values['embedding']) if 'embedding' in values else preferred_profile()


def save_profile(cache_dir: Path, bot_name: str, profile: EmbeddingConfig) -> None:
    validate_endpoint(profile.api_base)
    path = cache_dir / bot_name / 'config_overrides.json'
    values = json.loads(path.read_text(encoding='utf-8')) if path.exists() else {}
    values['embedding'] = profile.model_dump(mode='json')
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix('.embedding.tmp')
    temporary.write_text(json.dumps(values, indent=2), encoding='utf-8')
    temporary.replace(path)


def validate_endpoint(base: str):
    parsed = urlparse(base)
    if parsed.scheme not in ('http', 'https') or not parsed.hostname or parsed.username or parsed.password:
        raise ValueError('Use an HTTP(S) endpoint without credentials in the URL')
    if parsed.query or parsed.fragment:
        raise ValueError('Endpoint must not contain a query or fragment')
    return parsed


def _embedding_model(entry: dict) -> bool:
    """Prefer advertised capabilities; recognize common names on older servers."""
    tasks = {'embed', 'embedding', 'embeddings', 'feature-extraction', 'text-embedding'}
    capabilities = entry.get('capabilities')
    if isinstance(capabilities, list):
        return bool(tasks.intersection(capabilities))
    if isinstance(capabilities, dict) and capabilities:
        return any(capabilities.get(task) for task in tasks)
    task = entry.get('task') or entry.get('pipeline_tag')
    if isinstance(task, str):
        return task.lower() in tasks
    model = entry['id'].lower()
    return any(name in model for name in ('embed', 'minilm', 'bge-', 'bge_', 'e5-', 'gte-'))


def _embedding_ids(entries: list[dict], provider: str) -> list[str]:
    return list(dict.fromkeys(entry['id'] for entry in entries
                             if provider == 'openrouter' or _embedding_model(entry)))


def _embedding_headers(profile: EmbeddingConfig) -> dict:
    from api_client import get_api_config
    key = get_api_config(profile.provider).api_key
    return {'Authorization': f'Bearer {key}'} if key else {}


async def _model_catalogue(session, profile: EmbeddingConfig) -> list[dict]:
    base = profile.api_base.rstrip('/').removesuffix('/v1')
    if profile.provider == 'ollama':
        async with session.get(base + '/api/tags') as response:
            if response.status != 200:
                raise RuntimeError(f'Model discovery failed ({response.status})')
            data = (await response.json()).get('models', [])
        entries = [dict(item, id=item.get('name') or item.get('model'))
                   for item in data if isinstance(item, dict) and (item.get('name') or item.get('model'))]
        semaphore = asyncio.Semaphore(4)
        async def capabilities(entry):
            async with semaphore:
                try:
                    async with session.post(base + '/api/show', json={'model': entry['id']}) as response:
                        if response.status == 200:
                            entry.update(await response.json())
                except (aiohttp.ClientError, asyncio.TimeoutError):
                    pass
        await asyncio.gather(*(capabilities(entry) for entry in entries))
        return entries
    endpoints = ['/v1/embeddings/models'] if profile.provider == 'openrouter' else ['/v1/models']
    if profile.provider in {'llama-server', 'vllm', 'unsloth'}:
        endpoints.append('/models')
    for endpoint in endpoints:
        async with session.get(base + endpoint) as response:
            if response.status in (404, 405) and endpoint != endpoints[-1]:
                continue
            if response.status != 200:
                raise RuntimeError(f'Model discovery failed ({response.status})')
            data = (await response.json()).get('data', [])
        return [entry for entry in data if isinstance(entry, dict)
                and isinstance(entry.get('id'), str) and entry['id']]
    return []


async def list_embedding_models(profile: EmbeddingConfig) -> list[str]:
    """Discover only at the embedding endpoint, independently of chat catalogues."""
    validate_endpoint(profile.api_base)
    timeout = config.providers.for_provider(profile.provider).model_list_timeout_seconds
    async with aiohttp.ClientSession(timeout=aiohttp.ClientTimeout(total=timeout),
                                     headers=_embedding_headers(profile)) as session:
        return _embedding_ids(await _model_catalogue(session, profile), profile.provider)


async def check_profile(profile: EmbeddingConfig) -> dict:
    """A successful vector request, not merely an open port, establishes readiness."""
    validate_endpoint(profile.api_base)
    base = profile.api_base.rstrip('/')
    base = base if base.endswith('/v1') else base + '/v1'
    async with aiohttp.ClientSession(timeout=aiohttp.ClientTimeout(total=15),
                                     headers=_embedding_headers(profile)) as session:
        models = []
        advertised = []
        try:
            entries = await _model_catalogue(session, profile)
            advertised = [entry['id'] for entry in entries]
            models = _embedding_ids(entries, profile.provider)
        except (aiohttp.ClientError, asyncio.TimeoutError, RuntimeError):
            pass
        if advertised and profile.model not in advertised:
            return {'available': False, 'models': models,
                    'message': 'Selected model is not advertised here; choose a model from the list.'}
        async with session.post(base + '/embeddings', json={
            'model': profile.model, 'input': ['embedding availability check', 'second embedding check']}) as response:
            if response.status != 200:
                raise RuntimeError(f'Embedding request failed ({response.status}): {(await response.text())[:500]}')
            result = await response.json()
    import math
    vectors = [item['embedding'] for item in result.get('data', [])]
    if len(vectors) != 2 or not vectors[0] or any(len(v) != len(vectors[0]) for v in vectors):
        raise ValueError('Server returned invalid embedding dimensions or batch count')
    if any(not all(math.isfinite(float(x)) for x in vector) or not any(vector) for vector in vectors):
        raise ValueError('Server returned invalid embedding values')
    return {'available': True, 'models': models, 'dimensions': len(vectors[0]),
            'message': f'Ready: {profile.model}, {len(vectors[0])} dimensions, batch embeddings verified.'}


def serve_command(profile: EmbeddingConfig) -> list[str]:
    parsed = validate_endpoint(profile.api_base)
    if profile.provider != 'llama-server':
        raise ValueError('Launch server is available for llama.cpp profiles')
    if parsed.hostname not in ('localhost', '127.0.0.1', '::1') or parsed.scheme != 'http' or parsed.path.rstrip('/') not in ('', '/v1'):
        raise ValueError('Launch server requires a local HTTP endpoint')
    executable = shutil.which(profile.executable)
    if not executable:
        raise FileNotFoundError(f'Cannot find {profile.executable}; enter its executable path')
    if not profile.hf_repo or profile.hf_repo.startswith('-'):
        raise ValueError('Enter a Hugging Face repository and quantization')
    if not profile.model or profile.model.startswith('-'):
        raise ValueError('Enter a model alias')
    args = [] if Path(executable).stem.lower() == 'llama-server' else ['serve']
    budget = min(profile.max_embed_tokens, embedding_model_limit(profile.hf_repo) or profile.max_embed_tokens)
    cpu_only = ['--n-gpu-layers', '0'] if config.compute.embedding_on_cpu else []
    return [executable, *args, '-hf', profile.hf_repo, '--embedding', '--host', parsed.hostname,
            '--port', str(parsed.port or 80), '--batch-size', str(budget), '--ubatch-size', str(budget),
            '--ctx-size', str(budget), '--parallel', '1', '--log-verbosity', '2', *cpu_only,
            '--alias', profile.model]


class EmbeddingServer:
    """Only owns a process it started; external servers are never stopped."""
    def __init__(self):
        self.process = None

    async def start(self, profile: EmbeddingConfig, log_path: Path):
        if self.process and self.process.returncode is None:
            raise RuntimeError('The embedding server started here is already running')
        parsed = validate_endpoint(profile.api_base)
        reader = writer = None
        try:
            reader, writer = await asyncio.wait_for(asyncio.open_connection(parsed.hostname, parsed.port or 80), 2)
        except (OSError, asyncio.TimeoutError):
            pass
        else:
            raise RuntimeError('This port is already in use. Check the existing server or choose another port.')
        finally:
            if writer:
                writer.close()
                await writer.wait_closed()
        command = serve_command(profile)
        log_path.parent.mkdir(parents=True, exist_ok=True)
        options = {'creationflags': subprocess.CREATE_NO_WINDOW} if os.name == 'nt' else {'start_new_session': True}
        with log_path.open('ab') as output:
            self.process = await asyncio.create_subprocess_exec(*command, stdout=output, stderr=output, **options)
        return command

    async def stop(self):
        if self.process and self.process.returncode is None:
            self.process.terminate()
            try:
                await asyncio.wait_for(self.process.wait(), 5)
            except asyncio.TimeoutError:
                self.process.kill()
                await self.process.wait()
