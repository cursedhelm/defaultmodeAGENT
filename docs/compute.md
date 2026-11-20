# Local GPU/CPU compute budget

Local generation and embedding models are separate server processes. Each
assumes it owns the card, so on a single GPU they can fight over VRAM and cause
stutters or crashes. `config.compute` (`ComputeConfig` in `agent/bot_config.py`)
and `agent/compute_guard.py` keep them apart in three ways: a VRAM/RAM budget,
a semaphore that makes local GPU requests take turns, and a startup warm-up.

## Settings

Set these under `compute` in `config_overrides.json` (per agent) or the defaults.

| Setting | Default | Meaning |
|---|---|---|
| `vram_total_gb` | 24 | Card capacity (RTX 4090 = 24) |
| `vram_reserve_gb` | 2.5 | Held back for the desktop, CUDA context and KV-cache growth |
| `embedding_vram_gb` | 1.5 | VRAM for the embedder when it runs on the GPU |
| `embedding_on_cpu` | false | Run embeddings on the CPU; they stop using VRAM and skip the GPU gate |
| `ram_total_gb` | autodetect | System RAM (needs `psutil` to autodetect) |
| `ram_reserve_gb` | 8 | RAM kept free for the OS and the bot |
| `embedding_ram_gb` | 2 | RAM the embedder needs on CPU |
| `serialize_gpu` | true | Gate local GPU requests behind an asyncio semaphore |
| `gpu_concurrency` | 1 | Concurrent local GPU requests, generation and embedding combined |
| `slot_timeout_seconds` | 300 | Longest wait for a slot; null waits forever |
| `keep_alive` | `-1` | Ollama `keep_alive` used at warm-up; `-1` keeps models resident |
| `num_ctx` | unset | Ollama context size used at warm-up |
| `warm_on_start` | true | Load both models when an agent starts |
| `check_vram_on_start` | true | Compare `nvidia-smi` free VRAM with the budget |

Generation gets what is left: `vram_total_gb - vram_reserve_gb`, minus
`embedding_vram_gb` when the embedder is on the GPU. With the defaults that is
20 GB. The config also gives the matching vLLM `--gpu-memory-utilization`
values (`generation_vram_fraction`, `embedding_vram_fraction`).

## What each part does

**Budget report.** At startup the bot logs the plan and compares it with
`nvidia-smi`. A line starting with `WARN` means another process is holding VRAM
or, for CPU embedding, that RAM is short.

**Semaphore (`gpu_slot`).** One `asyncio.Semaphore` per event loop, shared by
every agent in the process. It wraps only the single network call to a local
server, never a whole tool loop, because tools call embeddings and would
deadlock. It applies only to loopback servers (`localhost`, `127.0.0.1`, `::1`)
of the `ollama`, `llama-server`, `vllm` and `unsloth` providers. Remote
providers are never gated. A CPU embedder bypasses it.

**Warm-up (`warm_local_models`).** Loads the generation model, then the
embedding model, once, using `keep_alive` and `num_ctx`. It runs only for
Ollama. A failed warm-up is logged as a warning and never stops the bot.

**CPU embedding.**
- Ollama: uses the native `/api/embed` route with `num_gpu: 0`. The OpenAI
  compatible `/v1` route cannot set `keep_alive` or `num_gpu`.
- llama-server launched from the TUI: gets `--n-gpu-layers 0`.
- vLLM: not supported; the toggle has no effect.

## Where it runs

| Surface | Warm-up | Semaphore | Notes |
|---|---|---|---|
| Discord bot | `on_ready` | yes | One process per bot |
| TUI and CLI | `TUIRuntime.initialize_processors` | yes | Agents share one process, so they share one semaphore |

The semaphore is in-process. Several Discord bots, or a bot plus the TUI,
are separate processes with separate semaphores and do not coordinate. Keep
those on one inference server (Ollama queues across clients) and use the
budget to size separate servers.

In the TUI and CLI each agent has its own settings snapshot. Chat calls read
that agent's `compute` settings. Embedding calls made outside an agent's
config scope fall back to the defaults, so set `embedding_on_cpu` in the
defaults if you want it everywhere. The semaphore size comes from the first
agent that uses it.

## Server settings the bot cannot set

Set these in the Ollama environment, then restart it:

- `OLLAMA_KEEP_ALIVE=-1`
- `OLLAMA_MAX_LOADED_MODELS=2`
- `OLLAMA_NUM_PARALLEL=1` (each parallel slot multiplies KV-cache VRAM)
- `OLLAMA_FLASH_ATTENTION=1` and `OLLAMA_KV_CACHE_TYPE=q8_0`
- `OLLAMA_CONTEXT_LENGTH` equal to `compute.num_ctx`. Ollama's `/v1` chat route
  cannot set context per request, and a mismatch with warm-up reloads the model.

In the NVIDIA Control Panel, set "CUDA - Sysmem Fallback Policy" to "Prefer No
Sysmem Fallback" so an overflow fails loudly instead of stuttering.

## Separate servers

For llama-server and vLLM, make the budgets add up, start the large model
first, wait until it is ready, then start the embedder. vLLM needs WSL2 or
Docker on Windows. Example for a 24 GB card with the defaults: generation
`--gpu-memory-utilization 0.833`, embedder `0.062`.
