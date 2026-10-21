# Embedding touchpoints and passage expansion

Initial read-only review, 2026-10-13. The implementation update below supersedes
the original trace and proposal, which remain as a record of the starting point.

## Implemented update

`agent/embedding_service.py` now owns the shared validated `EmbeddingRequest`,
passage shape, loaded `EmbeddingConfig`, profile identity, source planning,
vector validation/cache, request budgets and endpoint admission. TUI and Discord
pass their isolated loaded embedding profile explicitly to recall, todo and
bookshelf consumers. Their old model fields are migration inputs for legacy
factory callers; active runtimes use `config.embedding` as the ground truth.
The low-level `get_embeddings` ABI is preserved for compatibility. Its default
settings now come from the embedding profile, independently of the chat model.
The explicit `get_embedding_sets` API and active source consumers use passages.

`agent/embedding_passages.py` is the common splitter. llama.cpp passage planning
checks prefixed inputs with `/tokenize` and subdivides oversized source ranges.
Corpus passage requests disable compression. A reported smaller physical/context
capacity causes one lossless replan and retry. Other providers retain estimated
token planning. Full source objects, IDs and memory graph nodes stay unchanged.

Recall scores the best document match per query passage, weighted by query source
coverage. Its shared derivative cache is bounded by vector count, uses content
hashes and separate task roles, and stays in memory. Missing embeddings or an
exhausted work budget retain lexical scores rather than inventing zero-vector
similarity. Recall cache persistence across restarts remains a possible follow-up.

Todos persist complete range/vector sets in `todo_passage_sets`, keyed by content
and representation profile. Goal ranking uses directional coverage; semantic
removal uses symmetric coverage. Exact/substring/ID paths, ownership, thresholds
and ambiguity checks are preserved. Short fitting texts still have one passage.
The shared store records `passage-coverage-v2`; ranking limits remain canonical,
while explicit loaded profiles update embedding settings.

Requests cap items and aggregate tokens independently; missing work is bounded
by `max_work_passages`. Identical passage bodies are deduplicated per role/profile.
An OS endpoint lease serializes participating processes within the shared cache
root. A bounded local queue gives interactive requests priority over background
ingestion; cross-process priority and servers called outside this framework are
not controlled by that local ordering. Defaults are 16 items, 2,048 aggregate
tokens, 256 missing passages per admitted operation, 5,000 cached vectors, and
32 queued requests with a 30-second admission timeout.

Bookshelf ingestion commits converted reading chunks before vector generation.
An embedding outage leaves a ready/readable book with `embedding_status=pending`
and the derivative error in metadata. Completed parent batches persist, and
`reindex_book` resumes missing sets without conversion or cursor changes.
Foreground searches warm at most eight missing parent chunks by default and
otherwise retain lexical retrieval. Vector readiness is exposed in bookshelf
tool results separately from source readiness.

LOOP's stored *Being and Time* was retried through `bookshelf_add` and normal
ingestion, then reindexed through the new service: 339 reading chunks, 1,172
passage vectors at 768 dimensions, and a 1,780,766-byte Markdown document.
Source EPUB and Markdown hashes, other book records, reader progress/current
selection and reading events were preserved during the final verification.
`tools/repair_loop_bookshelf.py` provides the reproducible service/tool check;
it obtains LOOP's runtime lease and stops only an embedding server it starts.

Validation: 141 regression tests passed across embedding preparation, launch
profiles, provider contracts, bookshelf, todos, compression, context and TUI
chatrooms. The final real-server check also exercised retrieval and verified
complete source-range coverage for every stored reading chunk. Only the existing
Discord `audioop` deprecation warning appeared.

## Active producers and entry points

All active provider embedding requests pass through `agent/api_client.py:get_embeddings`.
It uses OpenAI-compatible `/v1/embeddings` for OpenAI, Ollama, llama.cpp, OpenRouter,
vLLM and Unsloth, and Gemini's native `embed_content`. Anthropic has no embedding
route in this framework. Its return contract remains one vector per supplied item.

`agent/embedding_preparation.py` prepares disposable inputs, checks budgets and
task prefixes, and uses chronpression/guarded fitting for oversized items. llama.cpp
counts use its `/tokenize`; other providers use the local tokenizer estimate.
This runs in a worker thread, but that alone does not limit simultaneous requests.

Discord constructs todo and bookshelf services with its private API module's
embedding callable. TUI runtimes do the same with their private modules.
Hippocampus imports the common embedding helper directly and passes its copied
embedding profile explicitly. The selected embedding endpoint is separate from
the conversation API. Bot configuration synchronizes explicit profiles to todos
and bookshelf settings; hippocampus copies the profile when first created.

### Memory recall / hippocampus

`agent/memory.py:UserMemoryIndex.search` uses lexical BM25-style scoring over full
stored memories. It performs no embedding on insertion or initial retrieval.
Deduplication uses character-trigram overlap, not embedding cosine.

`agent/context.py:rerank_if_enabled` optionally sends retrieved candidates to
`agent/hippocampus.py:Hippocampus.rerank_memories`. Its entry points are:

- `agent/agent_core.py:process_message`: ordinary conversation recall.
- `agent/spike.py`: recall for the shared SPIKE context/reranking path.
- `agent/reading.py:_read_next`: memories related to the current full reading chunk.

Hippocampus currently creates one query vector and one document vector per full
memory, normalized to unit length. Oversized inputs are fitted in the shared
preparation layer. A per-runtime LRU holds up to 5,000 vector entries, keyed by
task and full text. Missing texts are deduplicated within a request, but there is
no explicit missing-vector batch size or persistent vector cache. Clearing or
restarting the runtime loses this cache. The original memory text is returned
after scores are blended with lexical scores and thresholded.

Failed document embeddings currently produce zero-vector placeholders. Their
cosine becomes zero and is mapped to semantic score 0.5. A future multi-vector
implementation should represent missing embeddings explicitly and preserve the
lexical fallback instead of treating these as real semantic scores.

### Todos

`agent/tools/todos/embeddings.py:TodoEmbeddings.get_many` obtains one vector per
whole text and uses the symmetric similarity task. Its consumers are:

- `TodoService._rerank`: compares the full goal with every candidate item when a
  goal is set or an item is added; ranks before enforcing the list limit.
- `TodoService.remove`: semantic matching of a removal description against items
  when exact ID/text/substring matching does not resolve the request.

Goals and newly added items are limited to 1,000 characters, so most ordinary
English items need only one vector. Character length does not guarantee a model
token limit, especially for other languages and dense code/identifiers.

Vectors are stored in `cache/shared/todos.sqlite3:todo_embeddings`. Cache keys
include provider, model, full text hash and a version containing preparation,
budget and explicit profile/endpoint identity. The shared store establishes a
canonical ranking profile; explicit embedding profile changes update its
embedding settings while keeping ranking policies. Missing inputs are sent
together without a token-total batch limit or request-size setting.

These consumers are reachable through Discord commands, TUI commands, foreground
model tools and permitted SPIKE background tools. Reading a todo list itself does
not embed it. Semantic ranking failures retain newest items; semantic removal
failures require a more explicit selector.

### Bookshelf

The bookshelf already separates reading and embedding resolution:

- Ingestion and legacy EPUB derivative upgrades build passage vectors under full
  reading chunks in `BookshelfService._embed_reading_chunks`.
- `search_chunks` embeds a query and scores parent chunks against their best
  compatible passage vector, blended with BM25.
- `selection_candidates` uses that search to select books from curiosity themes.
- `prior_chunks` uses it to retrieve already-read sections for reflection.
- Missing passage profiles rebuild lazily during search.

Reading chunk IDs, ordinals, source text, locators, event references and cursors
remain at reading resolution. The SQL `passage_embeddings` table stores parent
chunk ID, passage ordinal, source character range and vector profile. Ranges
cover the whole parent chunk. The former `chunk_embeddings` table remains for
legacy compatibility and is not the current multi-passage search representation.

The default passage target is 384 local tokens. Input budgets reserve room for
prefixes, and the common preparation layer verifies native llama.cpp counts.
However, passage splitting itself still estimates using the local tokenizer;
an oversized native-token passage can still be compressed in preparation.
Batches are capped at 16 items by default, not at an aggregate token budget.
The semantic scan limit counts parent chunks, not their multiplied passage count.
One foreground search may rebuild many missing passages before returning.

Ingestion currently requires embedding success before committing reading chunks
and marking a book ready. Separating source readiness from vector readiness is a
related improvement, especially for external server outages.

## Components without direct embedding work

- DMN (`agent/defaultmode.py`) selects/composes memories using graph density and
  lexical search. It does not call hippocampus or an embedding provider itself.
- Theme extraction and attention triggers use corpus/index and fuzzy logic.
- GitHub repository search uses its word-to-file inverted index and term counts.
- Conversation history formatting/compression does not generate embeddings.
- Memory insertion, reflection persistence, graph updates and visualization do
  not embed every stored object. Later recall can pass those memories to hippocampus.
- Ordinary image/audio/video analysis uses conversational/media routes; the
  active embedding helper accepts text strings, not multimodal embedding objects.

SPIKE and READER indirectly touch embeddings through the consumers above. The
copied `agent/api_client copy.py` and archived clients have older embedding code,
but are not part of the active runtime imports reviewed here.

## Proposed common representation

Keep three independent units:

1. Source object: a whole memory, todo/goal, or reading section.
2. Embedding passage: a smaller source range, with its own vector and task/profile.
3. Request batch: a bounded group of passages sent to the service.

Introduce a passage-set API alongside the existing single-vector helper rather
than changing the shape of `get_embeddings` silently. It should return parent
identity/revision, ordered start/end ranges, vector profile, token counts and
completion state. Source stores remain authoritative; vectors are disposable
derivatives and never replace source text.

Move the reusable splitter out of the bookshelf-specific package. Use a cheap
local plan followed by native validation, subdividing only oversized passages.
Preserve complete source coverage and Unicode boundaries. Do not create separate
memory nodes, todo items or reading events for the embedding passages. Default
overlap can remain zero; optional small overlap is a retrieval tradeoff that
needs measurement rather than an automatic multiplication of work.

Hippocampus is the first extension target: lexical retrieval still chooses the
same full candidate memories, then passage sets rerank and return those parents.
Use content hashes plus source/agent scope for stable cache identity: numerical
memory IDs can change during compaction. Cache capacity should bound vectors or
bytes rather than merely counting parent objects. A per-agent SQL derivative
cache could survive restarts without changing `memory_cache.pkl` or its graph.

Todos should keep a single vector for fitting short texts and create passage sets
only when necessary. Add a versioned shared passage-vector cache while preserving
goal/item IDs and ownership. Do not average all passage vectors into one vector:
that loses the localized matches this design is intended to retain.

## Scoring and workload controls

For a short retrieval query, best document-passage cosine is a useful initial
parent score, matching bookshelf behavior. Long sources have more opportunities
to produce a high maximum; compare best-match and top-few pooling on representative
retrievals before making it universal.

Long queries also need passage sets. A single best query/document pair may ignore
most of the query. A useful candidate policy is best document match per query
passage, then a weighted mean across query passages. Todo semantic removal should
use a symmetric coverage score or another separately validated policy; do not
silently reuse retrieval scoring for edits/removals. Existing semantic thresholds,
ambiguity checks and canonical profile versions need explicit validation.

Bound work independently of representation:

- Deduplicate identical passage text within each task/model/profile, retaining all
  parent references. Reuse cached vectors for repeated boilerplate.
- Limit items and total tokens per request, in-flight requests per endpoint, queue
  depth and passage work admitted per turn.
- Prioritize interactive recall over background ingestion and warm missing
  vectors incrementally. Exhausting a work budget should return full parents
  using lexical fallback, with incomplete vector readiness recorded separately.
- A shared coordinator can bound TUI-hosted agents in one process. Discord agents
  in separate processes need server-side limits or a shared broker for a true
  machine-wide cap; a per-process semaphore alone does not provide that cap.
- Changing source content, tokenizer/model, task, passage size, overlap or
  preparation policy invalidates the appropriate derived profile. Rebuild only
  accessed objects and reject partial/incompatible vector sets when scoring.

Recommended order: shared passage planning and request budgeting; hippocampus
multi-vector recall; bounded bookshelf rebuilding/source readiness; then the
smaller todo extension with scoring/ambiguity checks.
