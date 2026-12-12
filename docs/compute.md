# Local model servers

Local generation and embedding servers (Ollama, llama-server, Unsloth Studio,
vLLM) manage their own model loading, request queueing and residency. The bot
does not warm models, gate GPU requests or budget VRAM; those controls could not
see other processes and were overridden by the servers on the next request.

What the bot still decides:

| Setting | Default | Meaning |
|---|---|---|
| `compute.embedding_on_cpu` | true | Keep local embeddings off the GPU so they never take VRAM from generation |
| `compute.keep_alive` | `-1` | Ollama `keep_alive` sent with each embedding request; `-1` keeps the embedder resident |

Ordering stays in two places: each agent's `WorkScheduler` runs one model call
at a time with foreground ahead of background, and each server queues what it
receives.

## Embeddings

- **Ollama** always uses the native `/api/embed` route, which can carry
  `keep_alive` and, on CPU, `num_gpu: 0`. Ollama has no per-model placement
  setting, so the per-request option is how the embedder stays on the CPU while
  generation keeps the GPU. The OpenAI-compatible `/v1` route cannot set either.
  The TUI's Check button uses the same route, so a check never reloads the model
  onto the GPU.
- **llama-server launched from the TUI** gets `--n-gpu-layers 0` on CPU. A
  server you start yourself follows its own flags.
- **vLLM and remote providers** are not affected by these settings.

Embeddings are never queued behind generation. The first embedding after a
start loads the model; there is no separate warm-up.

## Generation

The first request loads the model. Set residency and context on the server:

- Ollama environment, then restart it:
  - `OLLAMA_KEEP_ALIVE=-1`
  - `OLLAMA_MAX_LOADED_MODELS=2` (generation and embedder)
  - `OLLAMA_NUM_PARALLEL=1` (each parallel slot multiplies KV-cache VRAM)
  - `OLLAMA_CONTEXT_LENGTH` set to the context you want; the `/v1` chat route
    cannot set it per request
  - `OLLAMA_FLASH_ATTENTION=1` and `OLLAMA_KV_CACHE_TYPE=q8_0`
- llama-server and Unsloth Studio: context, slots and GPU layers are server
  flags or Studio settings. A per-request thinking budget is not honoured; use
  `!think` levels, or the server-wide `--reasoning-budget N`.

Two processes driving one single-model server can make it swap models and drop
a request mid-generation. Give each process its own server, or keep both models
loaded. A dropped connection is retried twice (2 s, then 8 s); timeouts are not.

In the NVIDIA Control Panel, set "CUDA - Sysmem Fallback Policy" to "Prefer No
Sysmem Fallback" so a VRAM overflow fails loudly instead of stuttering.
