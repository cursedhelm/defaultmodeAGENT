# Runtime wait trace — 22 October 2026

The main live bottleneck is a long background inference call occupying the
agent's single inference slot. The READER completed one call in **316.8 seconds**;
SPIKE then acquired the same slot and began a multi-round tool cycle. Other
inference for this agent must wait until the current cycle returns.

This trace combines the running LOOP agent, TUI and Unsloth process stacks,
read-only SQL queries, Unsloth's monitor, llama-server's slots/metrics, Windows
memory counters, and NVIDIA GPU counters. Observation window: approximately
00:24–00:32 NZDT. SQL timestamps below are UTC on 21 October; add 13 hours for
local time on 22 October.

## Measured waits

| Stage | Evidence | Interpretation |
| --- | --- | --- |
| Initial memory load | 41,642 memories, 28 owners, 177,893 vocabulary terms; loaded by 00:21:40 | A substantial corpus, but loading finished before the long wait. |
| Reader memory reranking | 00:21:47.180 → 00:22:46.377: **59.2 s** for 32 candidates | This wall time includes embedding preparation, endpoint admission, embeddings and any concurrent startup contention. Individual substage durations are not logged. |
| Startup theme warm | Login at 00:21:44.543; theme warm completed 00:23:11.663: **87.1 s** | Overlaps reranking; these durations must not be added together. Reading and SPIKE both consult themes. |
| Reader model call | API start 00:23:11.664; completion 00:28:28.417: **316.8 s** | Successful inference, not a deadlock. Source SQL event 960602, followed by the reader completion event. |
| Model load | Unsloth recorded **11.6 s** | Included in the broader API call; not a separate additional wait. |
| Reader prompt evaluation | **5,874 prompt tokens**, **22.7 s** | llama-server reported completed prompt evaluation. |
| Reader decoding | **4,406 output tokens**, **278.1 s**, **15.84 tokens/s** | Most of the model-call duration. While sampled, the slot's generation prefix opened `<think>` and the monitor's visible reply preview was empty despite thousands of decoded tokens. |
| Next SPIKE cycle | First round **49.6 s**, 1,351 output tokens, finish reason `tool_calls`; subsequent round still running at capture | One framework API call can contain several provider calls and tool executions. The inference slot remains occupied across them. |
| Embedding health | **62 ms**, status `ok` during the long reader call | The embedding service was responsive at that point. This does not measure the earlier embedding workload. |
| SQL inspection | Recent-event and API-duration queries completed in well under one second | The SQL writer thread was idle, waiting for queue work. |

The reader was reflecting on section 47 of 339 of *Being and Time*. Once its
model call completed, memory insertion and the final reader event followed
within about 60 ms. The 156 MB memory snapshot saved in about 0.47 seconds.
Those completion steps do not account for the preceding five-minute delay.

## Foreground flow

```mermaid
flowchart TD
    A[Discord message or TUI room delivery] --> B[Normalize and route]
    B --> C[Foreground turn admission and turn lock]
    C --> D[History, lexical recall, embedding reranking]
    D --> E[Theme context and relational self context]
    E --> F[Per-agent inference slot]
    G[DMN, SPIKE, READER, post-response reflections] --> F
    F --> H[Discord API worker or direct TUI API client]
    H --> I[Provider request, retries, model load, prompt evaluation, generation]
    I --> J{Tool calls?}
    J -->|yes, within round limit| K[Execute tools and build continuation]
    K --> I
    J -->|finished| L[Print response and persist API result]
    L --> M[Release inference slot]
    M --> N[Deliver response, store memory, queue reflection]
```

Discord's dynamic attention check can itself consult themes **before** foreground
turn admission. A cold theme build can therefore delay both routing and the
point at which foreground priority becomes active.

1. **Turn coordination:** `agent/turns.py:34` holds one turn lock per agent across
   foreground processing and counts waiting foreground turns. A slow turn makes
   later turns wait, even if they belong to different channels. TUI room delivery
   uses this same coordinator plus its session lock.
2. **Context preparation:** `agent/agent_core.py:212` reads history, searches
   memory, runs hippocampus reranking, constructs themes and self context, then
   calls the runtime. Most expensive retrieval/theme work is offloaded to worker
   threads, but callers still await its completion.
3. **Inference admission:** `agent/scheduling.py:84` uses one `_busy` flag for all
   model calls on that runtime. Its key is the agent, not provider, model,
   endpoint or channel. Separate configured APIs still share this slot.
4. **Host dispatch:** `agent/discord/discord_bot.py:673` holds this slot while
   awaiting `DiscordAPIWorker.call_api()`. The worker independently executes one
   complete API coroutine at a time on its own event loop. TUI's
   `agent/adapters/tui_runtime.py:154` holds the same scheduler slot around a
   direct call.
5. **Provider execution:** `agent/api_client.py:988` sends a non-streaming chat
   request to the provider. Unsloth internally streams from llama-server, but
   the framework receives the completed result. Its `_tool_loop` at line 953 can
   make up to four rounds by default, including awaited tool execution, before
   returning to the runtime and releasing admission.
6. **Completion and logging:** `APIClient.call_api_detailed()` persists the API
   record in `finally`, after execution. Framework API records therefore appear
   only when the entire API/tool cycle ends. A long running call can leave no new
   `api_call` record for minutes, despite ongoing generation. Response delivery,
   memory insertion and queued reflections follow.

## Why foreground priority does not remove this wait

`WorkScheduler.foreground()` increases the foreground count and wakes queued
work. `inference()` prefers foreground tickets when the slot becomes free; it
does not cancel or preempt an admitted background call. A reply arriving during
the measured reader call can therefore wait for its remaining duration.

`pause_background_during_foreground=false` changes background admission and queue
priority. It **does not** remove `_busy` or permit parallel inference. There is
also no process-wide GPU coordinator: independent agents have independent
schedulers but may compete for the same server and GPU. The live Unsloth model
server itself had capacity one (`--parallel 1`).

The framework default is **12,000 output tokens per provider round**, with no
provider read deadline and no foreground whole-turn deadline. At the measured
15.84 tokens/s, a full 12,000-token decode alone would take approximately
**12.6 minutes**. This is a capacity estimate, not the measured reader duration.
A four-round tool cycle can hold the slot longer still.

LFM2.5-24B-A2B is an always-reasoning model: Liquid AI documents that its chat
template opens `<think>` for every response. Simply hiding captured reasoning,
or assuming a thinking toggle makes it behave like an instruct model, will not
remove the generation cost. See the [official model card](https://huggingface.co/LiquidAI/LFM2.5-24B-A2B#chat-template).

The current reader temperature was 0.7; the observed SPIKE decision call used
0.5. The slot also showed repetition penalty 1.0, frequency penalty 0.8 and
presence penalty 0.5. Liquid AI recommends different model-specific generation
settings. Those differences warrant a controlled comparison, but this trace
does not establish them as the cause of the long reasoning output.

## Other contributors

### Theme reconstruction and shared theme access

`agent/themer/theme_cache.py:99` takes the per-index theme-state lock, snapshots
the memory/posting index, fingerprints the full snapshot and derives scope
themes. On a fresh process, `_load()` reads saved metadata only as the previous
rows used for trend comparisons. It does **not** restore the calculated state
or take a matching persisted-signature shortcut: `extract_scopes()` still runs.
The startup comment saying an existing pickle makes warming a no-op is therefore
incorrect for this implementation.

The state lock remains held through extraction and persistence. Concurrent
theme consumers wait for the build. Later memory changes cause another full
posting/fingerprint scan and aggregate ranking, although the in-process
document/aggregate caches avoid recomputing all unchanged phrase contributions.
The measured 87-second startup warm is a separate, substantial latency source.

### Embedding preparation and shared endpoint admission

`agent/embedder/embedding_service.py:142` combines process-local priority with an
OS lease per embedding endpoint, so retrieval, TODO and bookshelf consumers can
wait for each other across processes. `sets()` performs native passage planning
before checking its vector cache. Planning calls `/props` and `/tokenize`;
embedding transport then prepares and verifies inputs again. These are concrete
sources of additional work, even on some vector-cache hits. The 59-second reader
rerank is measured, but this trace cannot divide it precisely between these
steps, GPU execution and concurrent theme-build contention.

### Memory pressure

At one sample, GPU allocation was about **21.4 of 22.5 GiB**, GPU utilization was
**97%**, and Windows reported about **1.62 GiB of shared GPU memory** for
llama-server. LOOP used about **9.76 GiB of private memory**. System commit was
about **111.2 of 113.6 GiB**. This is additional resource pressure; the trace does
not isolate its contribution to inference speed or attribute all LOOP memory to
theme caches.

### What the live stacks ruled out

The Discord gateway and TUI main threads were polling their event loops, not
stuck in synchronous Python work. The SQL writer was waiting for queued records;
the memory saver was waiting for a save request. Discord's API worker was
awaiting its active coroutine, while Unsloth's generation worker was reading
the llama-server response. No model-catalogue lookup was running in these
samples. The TUI model-list cache lock is used only by discovery functions and
does not participate in the runtime inference path.

## Changes with the clearest benefit

1. Give background reading, DMN and SPIKE explicit workload/model generation
   budgets instead of inheriting a universal 12,000-token allowance. For a pure
   reasoning model, preserve room for the answer: a smaller total cap can end
   inside reasoning and yield an empty reader reflection.
2. If foreground latency must stay low while background cognition runs, introduce
   a scheduling boundary between tool rounds. Truly simultaneous independent
   providers additionally require admission keyed to the intended endpoint or
   resource and a Discord worker design that supports that separation. Merely
   assigning a second model or disabling background priority does not do this.
3. Restore validated persisted theme rows on startup and reduce full-corpus work
   on ordinary context reads; measure cold and incremental builds separately.
4. Record request start, queue wait, active workload, elapsed inference, tool
   round and retrieval/theme substage timings. The current completion-only API
   log conceals the distinction between queueing and generation.

No running process was stopped and no runtime settings or execution behavior
were changed for this investigation. Thirteen scheduler/API-worker tests passed.
Sanitized live evidence and process stack dumps are in
`scratch/diagnostics/flow_evidence.json`, `runtime_snapshot.json`,
`discord_stacks.json`, `tui_stacks.json` and `unsloth_stacks.json`.
