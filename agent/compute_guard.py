"""Keeps local generation and embedding servers from colliding on one GPU.

Three independent defences, all driven by ``config.compute``:
  * a per-event-loop semaphore that serialises local GPU requests
  * a VRAM/RAM budget report checked against nvidia-smi and psutil at startup
  * an Ollama warm-up that loads both models once with a matching keep_alive,
    and a native CPU embedding route for ``embedding_on_cpu``
"""

import asyncio
import logging
import shutil
import weakref
from contextlib import asynccontextmanager
from urllib.parse import urlparse

import aiohttp
from pydantic import BaseModel

from bot_config import config

LOCAL_PROVIDERS = frozenset({"ollama", "llama-server", "vllm", "unsloth"})
LOOPBACK_HOSTS = frozenset({"localhost", "127.0.0.1", "::1"})


class _Prompts(BaseModel):
    warmup_input: str = "warm"


PROMPTS = _Prompts()

_slots: "weakref.WeakKeyDictionary[asyncio.AbstractEventLoop, asyncio.Semaphore]" = weakref.WeakKeyDictionary()


def is_local(provider: str | None, api_base: str | None) -> bool:
    """Only loopback servers share this machine's GPU."""
    if provider not in LOCAL_PROVIDERS:
        return False
    host = urlparse(api_base).hostname if api_base else "localhost"
    return host in LOOPBACK_HOSTS


def _semaphore() -> asyncio.Semaphore:
    loop = asyncio.get_running_loop()
    slot = _slots.get(loop)
    if slot is None:
        slot = _slots[loop] = asyncio.Semaphore(config.compute.gpu_concurrency)
    return slot


@asynccontextmanager
async def gpu_slot(provider: str | None, api_base: str | None, *, embedding: bool = False):
    """Hold a GPU slot for one network call. Never wrap a tool loop: tools embed, and would deadlock."""
    compute = config.compute
    if (
        not compute.serialize_gpu
        or not is_local(provider, api_base)
        or (embedding and compute.embedding_on_cpu)
    ):
        yield
        return
    slot = _semaphore()
    await asyncio.wait_for(slot.acquire(), compute.slot_timeout_seconds)
    try:
        yield
    finally:
        slot.release()


def native_base(api_base: str | None) -> str:
    """Ollama's native API lives beside, not under, the OpenAI-compatible /v1 route."""
    base = (api_base or "http://localhost:11434").rstrip("/")
    return base[:-3] if base.endswith("/v1") else base


async def _post(url: str, body: dict, timeout: float) -> dict:
    async with aiohttp.ClientSession(timeout=aiohttp.ClientTimeout(total=timeout)) as session:
        async with session.post(url, json=body) as response:
            if response.status != 200:
                raise RuntimeError(f"{url} failed ({response.status}): {(await response.text())[:300]}")
            return await response.json()


def _embed_options() -> dict:
    return {"num_gpu": 0} if config.compute.embedding_on_cpu else {}


async def ollama_embed(model: str, inputs: list[str], api_base: str | None) -> list[list[float]]:
    """Native /api/embed: the only Ollama route that accepts keep_alive and num_gpu."""
    compute = config.compute
    result = await _post(
        f"{native_base(api_base)}/api/embed",
        {"model": model, "input": inputs, "keep_alive": compute.keep_alive, "options": _embed_options()},
        timeout=120,
    )
    return result["embeddings"]


async def warm_ollama(generation: tuple[str, str | None] | None, embedding: tuple[str, str | None] | None) -> None:
    """Load each model once, generation first, so nothing loads mid-conversation."""
    compute = config.compute
    if generation:
        model, base = generation
        options = {"num_ctx": compute.num_ctx} if compute.num_ctx else {}
        async with gpu_slot("ollama", base):
            await _post(
                f"{native_base(base)}/api/generate",
                {"model": model, "keep_alive": compute.keep_alive, "options": options},
                timeout=300,
            )
        logging.info("Warmed Ollama generation model %s (keep_alive=%s)", model, compute.keep_alive)
    if embedding:
        model, base = embedding
        async with gpu_slot("ollama", base, embedding=True):
            await ollama_embed(model, [PROMPTS.warmup_input], base)
        where = "CPU" if compute.embedding_on_cpu else "GPU"
        logging.info("Warmed Ollama embedding model %s on %s", model, where)


async def _nvidia_smi() -> tuple[float, float] | None:
    """(total_gb, free_gb) of GPU 0, or None without nvidia-smi."""
    exe = shutil.which("nvidia-smi")
    if not exe:
        return None
    process = await asyncio.create_subprocess_exec(
        exe, "--query-gpu=memory.total,memory.free", "--format=csv,noheader,nounits",
        stdout=asyncio.subprocess.PIPE, stderr=asyncio.subprocess.DEVNULL,
    )
    out, _ = await asyncio.wait_for(process.communicate(), 10)
    try:
        total, free = (float(part) / 1024 for part in out.decode().splitlines()[0].split(","))
    except (ValueError, IndexError):
        return None
    return total, free


def _ram_gb() -> tuple[float, float] | None:
    """(total_gb, available_gb), with the configured total overriding detection."""
    try:
        import psutil
    except ImportError:
        return None
    memory = psutil.virtual_memory()
    total = config.compute.ram_total_gb or memory.total / 2**30
    return total, memory.available / 2**30


async def budget_report() -> list[str]:
    """Plain-language budget lines; lines starting with WARN mean the plan will not fit."""
    compute = config.compute
    lines = [
        f"VRAM {compute.vram_total_gb:g} GB: generation {compute.generation_vram_gb:.1f} GB "
        f"(vLLM utilization {compute.generation_vram_fraction}), "
        + ("embedding on CPU" if compute.embedding_on_cpu
           else f"embedding {compute.embedding_vram_gb:g} GB (vLLM utilization {compute.embedding_vram_fraction})")
        + f", reserve {compute.vram_reserve_gb:g} GB"
    ]
    if compute.check_vram_on_start:
        gpu = await _nvidia_smi()
        if gpu is None:
            lines.append("nvidia-smi unavailable; VRAM not verified")
        else:
            wanted = compute.generation_vram_gb + (0 if compute.embedding_on_cpu else compute.embedding_vram_gb)
            if gpu[1] < wanted:
                lines.append(f"WARN: only {gpu[1]:.1f} GB VRAM free, budget wants {wanted:.1f} GB; "
                             "another process is holding the card")
    if compute.embedding_on_cpu:
        ram = _ram_gb()
        if ram and ram[1] - compute.ram_reserve_gb < compute.embedding_ram_gb:
            lines.append(f"WARN: {ram[1]:.1f} GB RAM available, embedding on CPU needs "
                         f"{compute.embedding_ram_gb:g} GB plus {compute.ram_reserve_gb:g} GB reserve")
    return lines
