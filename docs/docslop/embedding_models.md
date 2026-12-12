# Choosing an embedding model

Launch has an **Embedding model · recall, todos, bookshelf** panel. Select a bot,
expand the panel, choose the provider and model, and enter its embedding endpoint.
This endpoint is independent of the agent's chat, reflection, and reading models.
Changing the provider or endpoint clears the model dropdown and asynchronously
requests that endpoint's embedding catalogue. Provider defaults include vLLM and
Unsloth; models from the previous endpoint are not reused. Delayed responses from
earlier selections are ignored.
The optional repository, executable, input-token limit, and embedding passage size are under **Server
settings**. The configuration pane scrolls when these controls exceed the terminal
height; the Launch controls stay above the embedding form.

The suggested llama.cpp profile is
`unsloth/embeddinggemma-2-GGUF:UD-Q4_K_XL` at `http://127.0.0.1:9931`.
**Check** lists the endpoint's models and sends a small batch embedding request.
It verifies the returned vectors and discovers their dimensions. An open server
or an advertised model alone does not establish embedding readiness.

Ollama discovery uses its installed models and their advertised capabilities.
OpenRouter uses its [embedding model catalogue](https://openrouter.ai/docs/api/api-reference/embeddings/list-all-embeddings-models).
Other compatible servers use their model catalogue, filtering advertised embedding
capabilities or recognized embedding model names. A custom alias without capability
metadata can still be entered manually and verified with **Check**.

**Save** preserves the profile in the selected agent's existing configuration
overrides. **Launch Bot** saves the current selection too. New Discord and Chat
runtimes use the saved profile; disconnect/reconnect existing Chat agents or
restart Discord agents to apply a change. Older profiles without this selection
retain their existing embedding settings.

**Start server** starts the chosen llama executable with fixed arguments, including
the Hugging Face repository, quantization, model alias, `--embedding`, and selected
local host/port. The first start may download weights. Server output is written to
`cache/tui_environment/embedding_server.log`. The TUI checks readiness while the
server starts; **Check** can be used again for longer downloads. An occupied port
is reported rather than replacing the running process. **Stop server** and TUI
shutdown stop only the process this TUI started. Independently started servers
remain under their owner's control.

For a manually started server, use:

```powershell
llama serve -hf unsloth/embeddinggemma-2-GGUF:UD-Q4_K_XL --embedding --port 9931
```

This follows the [llama.cpp embedding server example](https://github.com/ggml-org/llama.pages/blob/master/src/docs/serve.md#beyond-chat-embeddings-reranking-multimodal).

Memory reranking, bookshelf passages, and todos use the selected profile. Memory
reranking discovers vector dimensions and keeps its cache within the runtime.
Persistent vector caches distinguish provider, model, endpoint, and profile
settings. Existing bookshelf vectors stay stored; missing vectors for a changed
profile are rebuilt from saved passages during search. Full memories and book
texts are preserved.

Bookshelf reading chunks and embedding passages have different resolutions.
Reading chunks retain the configured reading size (normally around 1,200 tokens)
and stable IDs, text, locators, and reader cursors. Each gets several smaller
embedding passages, targeting 384 locally counted tokens by default. **Embedding
passage tokens** in Server settings adjusts that target independently. A smaller
input budget lowers the target to reserve space for task prefixes.

Passage vectors are stored in the per-agent bookshelf SQL database with their
parent chunk ID, ordinal, and source-character range. The ranges cover the whole
reading chunk. Search takes the strongest compatible passage match when scoring
its parent, then returns the full reading chunk. Existing books rebuild missing
passage vectors during search; changing the passage profile preserves reading
progress. Old vector profiles remain separate. This adds vectors and embedding
work in exchange for more precise retrieval within larger reading sections.

The shared embedding service uses the loaded `embedding` configuration for all
active consumers. Recall and todos now use passage sets too. Source ranges cover
each whole parent; llama.cpp native counts subdivide oversized ranges without
compressing away source content. Planning runs off the UI/event loop. The old
single-vector API remains available and retains its guarded chronpression fallback
for oversized callers, independently of the new source-preserving passage API.

Requests have separate item, aggregate-token, queue and admitted-work budgets.
Repeated passage text is deduplicated. An endpoint lease coordinates requests
across participating processes using the same cache root; interactive requests
receive priority over background ingestion within each process.

The service also caches source passage plans, keyed by task, source hash and
effective token budget. Repeated recall with cached plans and vectors makes no
`/props`, `/tokenize` or embedding requests. Planning still covers the complete
source; this optimization does not shorten memories or remove candidates.
Plan storage is bounded by the configured vector-cache passage count. These
recall caches are in memory and warm again after restarting an agent. A smaller
capacity reported by the server is retained for the service's lifetime, avoiding
repeated failed batches and replanning at the old budget.

Reranking vitals report total time and separate query-embedding, document-embedding
and scoring times through the agent logger. Embedding times include planning,
queue admission and transport. They do not include later theme preparation,
model queueing or response generation.

Books become readable once conversion and reading chunks are committed. Vector
failures leave `embedding_status=pending`, allowing lexical retrieval and later
derivative rebuilding without rewriting reading text or progress. Foreground
searches rebuild only a bounded number of missing parents.

llama.cpp's `/tokenize` supplies model-specific counts, including task prefixes
and special tokens. The configured cap is bounded by the model's trained context
and any smaller advertised server context. EmbeddingGemma 2 is bounded to 8,192
tokens; the original EmbeddingGemma is bounded to 2,048. A server's larger runtime
allocation does not increase these limits. Other providers currently use the
local tokenizer estimate rather than an exact provider tokenizer.

EmbeddingGemma recall and bookshelf inputs use distinct query/document prefixes.
Todo comparisons use the same sentence-similarity prefix on both sides. Prefixes
are included in passage planning and the verified budget. See
[Google's task and context guidance](https://ai.google.dev/gemma/docs/embeddinggemma/model_card_2#best-practices).

The TUI starts llama.cpp with context and physical/logical batches sized to the
configured budget and one server slot. External servers may impose smaller
limits. An explicit context/physical-batch size error triggers one re-fit of the
original items and one retry; authentication, missing embedding support, and
other errors are not retried by this path. Preparation logs show each item's
before/after token counts and fitting method. Persistent vector caches include
the preparation version so vectors created with the old character-cutting rule
are not reused.

Todos use a shared store. An explicit profile updates its canonical embedding
settings while preserving ranking policies and list content. New embedding cache
entries use a separate profile identity. Restart agents sharing that store when
changing profiles so they use the same ranking semantics. Stored todo ordering
is refreshed on the next ordinary goal/list mutation, as before.
