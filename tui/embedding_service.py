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
from bot_config import EmbeddingConfig
from embedder.embedding_preparation import embedding_model_limit


def preferred_profile() -> EmbeddingConfig:
    return EmbeddingConfig(enabled=True, provider='llama-server',
        model='unsloth/embeddinggemma-2-GGUF:UD-Q4_K_XL',
        api_base='http://127.0.0.1:9931', dimensions=None, max_embed_tokens=2048)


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


async def check_profile(profile: EmbeddingConfig) -> dict:
    """A successful vector request, not merely an open port, establishes readiness."""
    validate_endpoint(profile.api_base)
    base = profile.api_base.rstrip('/')
    base = base if base.endswith('/v1') else base + '/v1'
    key = os.getenv(profile.provider.upper().replace('-', '_') + '_API_KEY')
    headers = {'Authorization': f'Bearer {key}'} if key else {}
    async with aiohttp.ClientSession(timeout=aiohttp.ClientTimeout(total=15), headers=headers) as session:
        models = []
        try:
            async with session.get(base + '/models') as response:
                if response.status == 200:
                    models = [item['id'] for item in (await response.json()).get('data', [])]
        except (aiohttp.ClientError, asyncio.TimeoutError):
            pass
        if models and profile.model not in models:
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
    return [executable, *args, '-hf', profile.hf_repo, '--embedding', '--host', parsed.hostname,
            '--port', str(parsed.port or 80), '--batch-size', str(budget), '--ubatch-size', str(budget),
            '--ctx-size', str(budget), '--parallel', '1', '--alias', profile.model]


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
