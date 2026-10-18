# API endpoint manager

## Current implementation — 2026-10-15

The implementation has been consolidated in `agent/api_client.py`, with the existing
`agent/api_schema.py` providing the Pydantic models imported at the top. No additional
production modules were introduced. The original full-file review is retained below
as a historical baseline; its descriptions of old behavior are superseded by this section.

### Ownership and request flow

`APIClient` owns an `APIState`: identity, endpoint configuration, nested
`SamplingConfig`, and nested `ReasoningConfig`. Legacy flat state attributes and module
functions remain available. Each privately loaded client module still owns its own
`api` instance; initialization preserves that object's identity.

The stateful path is `APIClient.call_api_detailed` → `resolve_request` →
`prepare_media` → `execute_request` → observation/logging. Resolution makes a deep
copy into `ProviderRequest`; execution does not mutate caller options, tools, media,
or state. `execute_request(ProviderRequest(...))` is also the stateless entry point:
it uses the supplied configuration without reading application defaults or environment
variables itself. SDKs can still consult their own environment settings. Stateful
here means reusable defaults, not stored conversation history or pooled SDK sessions.

Sections within the script separate the facade, configuration/model policy, media,
provider serialization/tool conversations, logging, embeddings, and CLI. Shared
behavior is implemented once, while native conversation state stays in each adapter:
Responses output/reasoning items, Anthropic content/signatures, Gemini candidate
content/thought signatures, and compatible chat messages.

### Deliberate behavior changes from the baseline

- Sampling and reasoning assignments validate through the nested Pydantic models.
  Reasoning updates preserve omitted fields; explicit null clears nullable fields.
  Same-provider/model overrides preserve state credentials and base URL. Switching
  providers uses the destination's defaults instead of inheriting another provider's
  sampling state. Explicit request controls take precedence.
- One image codec produces resized JPEGs for all protocols. `MediaPart` and
  `PreparedMedia` carry normalized inputs and ephemeral payloads. Unsloth audio/video
  extensions no longer mutate reusable options. Compatible audio accepts WAV/MP3
  instead of falsely labeling unknown formats as WAV; unknown native MIME types use
  `application/octet-stream`.
- Retries wrap individual SDK requests, so a failed continuation does not restart
  already executed tool rounds. OpenAI/Anthropic SDK retries are disabled; Gemini's
  SDK retry policy is unchanged. The common loop totals usage and deduplicates
  reasoning across rounds. At `max_rounds`, pending calls are returned without
  executing tools whose results could not receive another model turn.
- Malformed tool JSON returns a tool error instead of invoking the function with
  empty arguments. Tool arguments remain arbitrary dictionaries: full validation
  against `ToolSpec.parameters` is not implemented. Synchronous tools still execute
  inline and can block their event loop.
- SDK clients close on completion/failure. Explicit base URLs now reach official
  OpenAI, Anthropic, and Gemini clients as well as compatible endpoints; OpenAI and
  Gemini embedding bases are honored too. Only local compatible providers add `/v1`.
- Logging uses the resolved model, preserves failure conversation IDs, and counts
  typed media. Logging failures cannot mask a provider result/error. Resolution
  failures before the logging scope are still not persisted. Local token estimates
  remain separate from provider usage. Full console previews remain enabled.
- Gemini embedding results must match input cardinality. Existing embedding fitting,
  lossless replanning, and string/list return contracts remain. The CLI now uses the
  initializer and supports automatic tools through all four protocols.

### Lazy provider loading

Provider SDKs are imported inside their execution branches: OpenAI for OpenAI,
OpenRouter, Ollama, llama-server, vLLM, and Unsloth; Anthropic for Anthropic; Google
GenAI for Gemini. Python caches these normal imports after first use. Configuration
lookup and importing `api_client` do not import any provider SDK or open a connection.
Gemini media/types and embedding routes import their SDK only when needed. Image
encoding loads Pillow on use, successful log estimation loads the tokenizer on use,
and embedding preparation loads when embeddings are requested.

This uses ordinary local imports, without proxy objects or another loader module.
The first request pays its selected SDK's import cost. TUI model-list functions
already use local imports; other TUI pages still have their own eager dependencies.

### TUI launch and Running Instances diagnosis

Before lazy loading, a local cold import of Textual plus the launch-page stack took
about **3.11 seconds**. `tui/shared.py` imported the API client for provider metadata,
which previously loaded all SDKs, media, and embedding dependencies. `run_tui.py`
also imports all pages before the app starts. The SDK part is addressed above;
this measurement is not an isolated SDK timing or a guarantee of total startup time.

The Running Instances stall has a separate rendering path in `tui/launch_page.py`:
`_stream_process_log` reads chunks, waits for complete lines, and calls
`_write_process_log` immediately for each line. ANSI decoding and `RichLog.write`
run synchronously on Textual's UI event loop, including wrapping long lines.
`RichLog(max_lines=None)` retains unlimited rendered history. A headless measurement
of this real widget took **17.3 ms for a 64 KiB line** and **373 ms for a 256 KiB
line**, with 4,553 rendered lines retained after the sample sequence. Full prompt
and response previews can feed this path. These are synthetic measurements, not
a trace of the user's particular stalled instance.

Partial lines are withheld until newline/EOF, inference responses are non-streaming,
and the child command lacks `-u`/`PYTHONUNBUFFERED`. A plain Python print/sleep probe
delivered its first line after 0.527 seconds buffered versus 0.025 seconds unbuffered;
Colorama and logging flush many actual bot writes, so buffering is a possible
secondary cause rather than a proven explanation for every pause.

Lazy imports do not fix this log-rendering bottleneck. The remaining targeted work
is bounded visible history, rendering batches with a time budget, partial-line
updates, and unbuffered child output. No TUI rendering changes accompany this refactor.

### Verification

Before lazy loading, **107 focused tests passed**, covering provider contracts,
request isolation, all four protocols' retries/tool limits/client closure, Discord
worker integration, embedding preparation, and TUI embeddings. An earlier wider
`tests/` run had 216 passes and two TUI failures: an embedding layout check passed
on isolated rerun; the live-graph source-label failure also reproduced with the
original API files. Repository-root collection includes archived/generated files
and does not currently complete cleanly. No live inference requests were made.

After lazy loading, the same 107 focused tests passed. Temporary fresh-interpreter
checks also exercised configuration and SDK construction/closure for all eight
providers without network calls; those extra parameterized cases were removed to
keep the maintained test changes focused. The existing TUI cold-import test now
asserts that no provider SDK is loaded. A separate clean-process check confirmed
this for `run_tui`; importing `api_client` alone took **0.139 seconds** locally.
That timing has a narrower scope than the earlier launch-stack measurement.
Production Ruff checks and `git diff --check` passed.

| Production file | Original lines | Final lines |
| --- | ---: | ---: |
| `agent/api_client.py` | 1,836 | 1,658 |
| `agent/api_schema.py` | 155 | 239 |
| **Total** | **1,991** | **1,897** |

The total reduction is **94 lines (4.7%)**, including the lazy imports and added
request models. This counts both original production files, not just the facade.

## Historical baseline review — 2026-10-14

Reviewed 2026-10-14 at commit `3f6d06da0afcafa46ae5403baaa727dfae5628a0`.
At the time of this baseline, both requested files were read in full, including every helper, provider branch, embedding path, and CLI block. The following review was recorded before implementation changes.

The main source of complexity is `api_client.py`: it combines endpoint configuration, mutable runtime defaults, model policy, media preparation, four conversation protocols, tool execution, logging, embeddings, and a demo CLI. `api_schema.py` is comparatively small and coherent. Reducing total maintained code requires consolidating repeated behavior; moving the same code into more files only reduces the size of the original file.

## Baseline and scope

| File | Physical lines | Nonblank lines | Current responsibility |
| --- | ---: | ---: | --- |
| `agent/api_client.py` | 1,836 | 1,655 | Configuration through transport, execution, persistence, embeddings, and CLI |
| `agent/api_schema.py` | 155 | 118 | Validated transport-neutral values and legacy text rendering |
| Total | 1,991 | 1,773 | Baseline for the later reduction |

Byte-level SHA-256 fingerprints:

```text
api_client.py  92e9df3066b4f604bf5e5b30167c0ec42d199582d45b76a522a3b174b6c3d8f0
api_schema.py  64e96f8ab78b17264d0a346d82feba18fdd75a6cd8553d2389afd02447c211ad
```

Line references below refer to this baseline. Provider and model rules describe what this repository currently does; they are not an independent verification of current external provider capabilities. No live inference endpoints were called for this review.

Related code inspected includes TUI and Discord runtime wiring, `DiscordAPIWorker`, embedding service/preparation integration, and the existing API/context/embedding contract tests. `agent/api_client copy.py` is a separate duplicate file encountered during searches; it is not the requested implementation and was excluded from the behavior trace.

## Public contract and ownership

| Entry point | Contract |
| --- | --- |
| `initialize_api_client(args)` | Configure module-local `api`, bot identity, logging path, and provider defaults. Reads `args.api` and `args.model`; `bot_name` is optional. |
| `get_api_config(provider, model_override=None)` | Resolve model, credentials, and optional base URL from environment/defaults. Returns `ProviderConfig`. |
| `call_api_detailed(user_content, **options)` | Return a `ProviderResponse`, after dispatch, console output, token estimation, and awaited log submission. |
| `call_api(*args, **kwargs)` | Preserve the agent-facing string ABI, including optional `<think>` blocks. |
| `update_api_*` | Mutate defaults for subsequent requests. Existing callers directly access `api` too. |
| `get_embeddings(...)` | Return one vector for a string, a list of vectors for a list, and `[]` for an empty list. |
| `get_embedding_sets(...)` | Delegate multi-passage work to `EmbeddingService` using this module's embedding function. |
| `log_api_record(data)` / `shutdown_api_logger(timeout=5.0)` | Submit SQL records or flush the agent's store. `timeout` is currently unused. |

TUI runtimes load private copies of the module and initialize them under their configuration scope. Discord also loads a private module per bot, exposes its state and update functions, and passes its `call_api` to a dedicated worker. Isolation currently depends on those private module instances. Moving mutable state into a shared imported module would break this arrangement.

`DiscordAPIWorker` serializes requests on its own thread/event loop and snapshots non-`None` sampling/reasoning defaults at submission. TUI calls the private module directly under `config_scope`. Consequently, the client's precedence rules are not the whole story: worker-supplied keyword defaults can override nested `provider_options` before the client sees them. The client itself provides no general serialization or concurrency guard.

## End-to-end chat flow

```mermaid
flowchart TD
    A[Agent runtime] --> B[call_api]
    B --> C[call_api_detailed]
    C --> D[Resolve provider, sampling, reasoning and tool options]
    D --> E[Prepare media and tool definitions]
    E --> F[Retry dispatch: up to three attempts]
    F --> G{Provider and model policy}
    G --> H[OpenAI compatible Chat Completions]
    G --> I[OpenAI Responses]
    G --> J[Anthropic Messages]
    G --> K[Gemini generate_content]
    H --> L[ProviderResponse]
    I --> L
    J --> L
    K --> L
    L --> M[Render text, estimate tokens, await SQL record]
    M --> N[Return structured response]
    N --> O[call_api renders legacy string]
```

1. Importing the client imports all three provider SDK families and media/tokenization dependencies, initializes Colorama, loads dotenv, configures root logging, and creates `api = APIState()`.
2. `call_api_detailed` selects the provider, constructs validated sampling/options values, resolves reasoning precedence, and applies Unsloth request-level media fields.
3. It prints full system/user inputs, prepares provider-specific media, and adapts tool definitions. There is no conversation history store here: assembled history normally arrives inside `user_content`; `supplemental_system_context` is explicitly system-role material.
4. The nested `dispatch` resolves endpoint credentials/model, selects a protocol, and runs a single request or a tool conversation.
5. `retry_api_call` wraps the entire dispatch. It permits three total attempts, delaying one then two seconds for exceptions with status 429 or 500–599. Other exceptions propagate immediately. It does not explicitly retry status-less connection/time-out errors. Chat SDK retry defaults are not disabled, so three dispatch attempts are not a guaranteed three HTTP requests.
6. Dispatch failures produce an awaited failure log and re-raise. Successful responses get `capture_reasoning` metadata, are rendered/printed, receive local token estimates, and are persisted with their structured provider response.
7. The detailed API returns the structured result; the legacy API renders it again to a string.

Preparation/validation before the retry block is outside its failure logging. Success rendering, token counting, and logging are also outside the dispatch exception handler. A logging error can therefore prevent a successful provider result from reaching the caller, or mask the original exception on the failure path.

## Endpoint resolution

The client uses SDK methods rather than a standalone HTTP endpoint registry. The table identifies routes from the selected SDK operation and explicit base construction; SDK defaults and SDK-level environment handling remain external to these modules.

| Provider | Default model | Explicit base configuration | Chat operation | Credential rule |
| --- | --- | --- | --- | --- |
| `openai` | `gpt-4.1-mini` | No base passed from `ProviderConfig` | `chat.completions.create` or `responses.create` | Require `OPENAI_API_KEY` |
| `openrouter` | `moonshotai/kimi-k2:free` | `OPENROUTER_API_BASE`, default `https://openrouter.ai/api/v1`; passed unchanged | `chat.completions.create` | Require `OPENROUTER_API_KEY` |
| `ollama` | `gemma4:12b` | `OLLAMA_API_BASE`, default `http://localhost:11434`; ensure `/v1` | `chat.completions.create` | Fixed `ollama` sentinel in config |
| `llama-server` | `unsloth/gemma-4-E2B-it-GGUF:Q4_K_XL` | `LLAMA_SERVER_API_BASE`, default `http://127.0.0.1:8888`; ensure `/v1` | `chat.completions.create` | `LLAMA_SERVER_API_KEY`, default `llama-server` |
| `vllm` | `google/gemma-3-4b-it` | `VLLM_API_BASE`, default `http://localhost:4000`; ensure `/v1` | `chat.completions.create` | Require `VLLM_API_KEY`, including local endpoints |
| `unsloth` | `gemma-4-26B-A4B-it-GGUF` | `UNSLOTH_API_BASE`, default `http://localhost:8888`; ensure `/v1` | `chat.completions.create` | Loopback defaults to `not-needed`; remote or `UNSLOTH_REQUIRE_AUTH` requires key |
| `anthropic` | `claude-haiku-4-5` | No base passed from `ProviderConfig` | `messages.create` | Require `ANTHROPIC_API_KEY` |
| `gemini` | `gemini-3-flash-preview` | No base passed from `ProviderConfig` | `client.aio.models.generate_content` | Require `GEMINI_API_KEY` |

Every model default can be replaced by `<PREFIX>_MODEL_NAME` or the explicit model argument; prefixes uppercase provider names and replace `-` with `_`. `_with_v1_base` strips trailing slashes and appends `/v1` unless already present. It does not validate a URL; an absent base becomes `/v1`. Loopback recognition is limited to hostnames `localhost`, `127.0.0.1`, and `::1`. Unsloth ignores even a configured key on loopback unless authentication is explicitly required.

### Configuration precedence and mutation

- Provider: `api_type_override` or `api.api_type`.
- Dispatch config: a truthy provider override without a model override reloads that provider's default config; a model override reloads config with that model; otherwise dispatch snapshots the module's model/key/base. Thus even overriding with the same provider reloads environment configuration, and a model-only override does not preserve customized state credentials/base.
- Temperature/top-p/frequency/presence penalties: explicit non-`None` keyword, otherwise current state, even when switching providers.
- Top-k/min-p/repetition penalty/output cap: explicit non-`None` keyword, otherwise state for the active provider or provider environment defaults when switching. `max_tokens` is the public keyword for `SamplingConfig.max_output_tokens`.
- Reasoning fields: explicit non-`None` keyword, then explicitly set fields in nested `ProviderOptions.reasoning`, then state/environment. `model_fields_set` preserves the distinction between omitted and explicitly null nested fields. Cross-provider capture defaults to `True`, rather than reading `<PREFIX>_CAPTURE_REASONING`.
- Server tools: environment `<PREFIX>_ENABLE_TOOLS` and `<PREFIX>_ENABLED_TOOLS` apply only when `provider_options is None`. Passing `{}` suppresses those environment defaults.
- A supplied `ProviderOptions` instance is reused and mutated: resolved reasoning replaces its reasoning object, and Unsloth can add media to its `extra_body`. Reusing it can retain earlier state and media.

`APIState` repeats all eight sampling fields and four reasoning fields from the schema, but inherits plain `BaseModel`, not `PersistableModel`. Construction validates fields; subsequent assignments are not configured for validation. Four update functions manually check ranges, while top-k/min-p/repetition/reasoning assignments do not. `update_api_reasoning(capture=False)` also resets enabled/effort/budget to `None`; it is not a partial update for those fields. The eventual `SamplingConfig`/`ReasoningConfig` construction performs another validation pass.

## Provider request policies

### OpenAI model policy as implemented

`_openai_capabilities` is an ordered model-name matcher. Order matters: chat-latest, pro, and codex checks precede general family checks. Unknown nonmatching names receive ordinary sampling/penalty behavior.

| Matched family | Efforts | Temperature/top-p | Responses required without tools |
| --- | --- | --- | --- |
| GPT-5/GPT-6 containing `chat-latest` | None | Always | No |
| `gpt-5-pro` and its snapshots | high | Never | Yes |
| Other GPT-5/GPT-6 names containing `-pro` | medium, high, xhigh | Never | Yes |
| GPT-5/GPT-6 names containing `codex` | low, medium, high, xhigh | Never | Yes |
| `gpt-6-sol`, `gpt-6-luna`, `gpt-5.6` prefixes | none, low, medium, high, xhigh, max | At `none` | No |
| Other `gpt-6` prefixes | low, medium, high, xhigh, max | Never | No |
| `gpt-5.2` through `gpt-5.5` prefixes | none, low, medium, high, xhigh | At `none` | No |
| `gpt-5.1` prefix | none, low, medium, high | At `none` | No |
| Exact `gpt-5` or `gpt-5-` prefix | minimal, low, medium, high | Never | No |
| Remaining GPT-5 names | low, medium, high | Never | No |
| `o1`, `o3`, `o4` prefixes | low, medium, high, except fixed variants | Never | Only names containing `-pro` |
| Other names | None | Always | No |

Fixed legacy variants are `o1-preview`, `o1-mini`, `o1-pro`, and `o3-pro`. All recognized GPT-5/GPT-6 and legacy reasoning branches disable penalties. `chat-latest` is classified as non-reasoning. Prefix matching means, for example, `gpt-6.1-sol` falls through to general GPT-6 behavior; this is covered by the existing tests.

Disabled reasoning, requested `none`, or unspecified reasoning selects the first supported effort, which need not disable reasoning. Enabled reasoning without an effort selects medium where supported. Unsupported efforts raise, except when the disabling branch takes precedence. Models with no effort control reject any truthy effort setting.

Responses is selected for `responses_only` models or when an OpenAI reasoning model has function tools, irrespective of whether automatic execution is enabled. Other OpenAI requests use Chat Completions. Responses maps effort into `reasoning`, requests a summary only for explicitly requested non-disabled reasoning with capture enabled, and sends `store=False` plus `include=["reasoning.encrypted_content"]`. Function tools are flat with `strict=False`; ordinary Chat Completions tools have nested `function` definitions.

OpenAI rejects managed model/sampling/token/reasoning controls in `extra_body`. Other keys remain unrestricted. Effective control metadata records selected request controls and omitted sampling fields, but does not constitute a complete final HTTP payload audit.

### Other provider controls

| Provider/path | Current control mapping |
| --- | --- |
| Compatible chat | Non-OpenAI providers always receive temperature, top-p, frequency and presence penalties. OpenAI/OpenRouter/vLLM/Unsloth use `max_completion_tokens`; Ollama/llama-server use `max_tokens`. |
| llama-server/vLLM/Unsloth | Add non-null top-k, min-p, repetition penalty through `extra_body`. Ollama does not get these fields through this helper. |
| Ollama/llama-server | Send explicit reasoning effort, or medium/none based on enabled. llama-server also sets `chat_template_kwargs.enable_thinking` when enabled is specified. |
| OpenRouter | Reasoning extension precedence: budget as `max_tokens`, otherwise effort, otherwise enabled; `exclude` is the inverse of capture. |
| Unsloth | Top-level extra fields for `enable_thinking`, `reasoning_effort`, server `enable_tools`/`enabled_tools`, audio/video. Server tools are separate from harness function tools. |
| Anthropic | Send output cap and tools; omit sampling for selected named families; otherwise send temperature/top-p and nonnegative top-k. Effort maps to `output_config`. Enabled thinking chooses adaptive by model markers or `ANTHROPIC_THINKING_TYPE`; manual thinking defaults to 2048 and requires 1024 <= budget < output cap. Thinking sets temperature to 1 when it is present, retaining top-p. Disabled thinking is explicit. Capture maps to summarized/omitted display. |
| Gemini | Send temperature/top-p/output cap/frequency/presence penalties, nonnegative top-k, and text/plain output. Disable SDK automatic tool execution when tools exist. Build thinking config only when enabled is non-null. Gemini-3 uses explicit effort or medium/minimal; other models use explicit budget or zero when disabled. An explicit budget can therefore survive enabled=False on a non-Gemini-3 model. |

Anthropic adaptive markers are Opus/Sonnet 4.6–4.8, Claude Opus/Sonnet/Fable 5, and Claude Mythos; sampling rejection uses the same list except 4.6. These are hard-coded substring policies. Anthropic and Gemini ignore `extra_body` and server-tool options. Compatible providers merge `options.extra_body` last, allowing it to replace generated extensions, including entire nested maps.

## Media preparation

`MediaPart` accepts text/image/audio/video. Normalization validates supplied dictionaries, appends legacy image/audio paths, then inserts `user_content` as the first text part unless an identical text part already exists. Duplicate paths are not removed. With no media inputs the content remains a plain string.

Images are resized proportionally to a maximum dimension of 640, converted to RGB, and JPEG encoded at quality 75. Resized dimensions feed local token estimates. Gemini repeats that conversion internally rather than using `encode_image`. Gemini always orders image/video before text before audio; Gemma-4 name matching applies that ordering to Ollama, llama-server, and Unsloth too.

| Protocol | Image | Audio | Video |
| --- | --- | --- | --- |
| Compatible chat | JPEG data URL in `image_url` | Base64 `input_audio`; wav/mp3 extension retained, all other extensions labeled wav without transcoding | OpenRouter/vLLM use `video_url`; llama-server uses `input_video`; OpenAI/Ollama reject |
| OpenAI Responses | Convert compatible image block to `input_image`, default detail auto | Explicitly rejected during Responses conversion | Unsupported |
| Anthropic | Base64 JPEG source block | Rejected | Rejected; error suggests extracted image frames |
| Gemini | Native bytes `Part`, JPEG | Native bytes `Part` | Native bytes `Part` |
| Unsloth | Compatible image block | Request-level `audio_base64` | Request-level `video_base64` |

Unsloth permits at most one path per audio/video type and uses `setdefault`: preexisting extension values win, although the file is still read to evaluate the default. Its chat content skips audio/video blocks. MIME inference falls back to `image/jpeg` for unknown extensions, including audio/video. These adapters describe serialization support; they do not check whether a selected model supports that modality. Media reads and image processing are synchronous inside the async call flow.

## Tool execution and response handling

All four tool loops default to four model rounds. Each collects reasoning, executes calls through `_execute_tool_call`, and appends provider-specific results. Tools execute only with automatic execution and a nonempty runtime; otherwise structured calls are returned. The compatible loop receives the automatic-execution decision from dispatch.

| Protocol | State preserved between rounds | Tool result encoding | Usage returned |
| --- | --- | --- | --- |
| Compatible chat | Raw assistant content/tool calls and reasoning fields | `role=tool`, tool call ID, string content | Last response only |
| Responses | All raw output items, including reasoning/encrypted state | `function_call_output` using provider call ID when available | Sum across rounds |
| Anthropic | All assistant content blocks, including thinking/signatures | User `tool_result` blocks; errors have `is_error=True` | Last response only |
| Gemini | Original candidate content, retaining thought signatures | User content with native function responses; JSON objects or wrapped `result` values | Last response only |

At the round limit, each loop still executes tools returned by the final model round, then returns that last response with `finish_reason="tool_round_limit"`. Those final tool results receive no further model turn. Final `tool_calls` can therefore describe calls already executed. Prior-round text, calls, results, and most metadata are not accumulated into `ProviderResponse`; reasoning is accumulated and only Responses accumulates usage. The public entry point does not expose `max_rounds`.

Argument normalization keeps dictionaries, parses JSON strings, wraps non-object JSON in `{"value": ...}`, and turns malformed JSON into `{}` while retaining the raw string. It does not validate arguments against `ToolSpec.parameters`. Missing tools become `tool_not_found`; exceptions become `tool_exception`; both are serialized error results. A function receives one argument dictionary. Awaitable results are awaited. `asyncio.gather` schedules calls together, but synchronous tool bodies still run inline on the event loop and can block it.

Compatible chat reads the first choice and can fail on an empty choice list. Gemini reads the first candidate and tolerates no candidates by returning an empty response. Responses collects output text, refusals, reasoning summaries, function calls, completion status, and incomplete details. Anthropic joins all text blocks and collects thinking/tool-use blocks.

`ProviderResponse.as_agent_text` strips content and wraps nonempty reasoning traces in `<think>` blocks unless capture is disabled or a trace is already a substring of content. It does not deduplicate identical traces against one another. Compatible reasoning extraction can encounter the same text both as an attribute and in `model_extra`. Capture=False affects rendering and some request controls; it does not universally remove reasoning from the structured response/log.

## Logging and embeddings

SQL logging resolves `log_store.get_store` through the current bot configuration. Disabled SQL logging returns an already-completed `concurrent.futures.Future`; enabled logging submits with source `api`. Calls await that future with `asyncio.wrap_future`. Shutdown flushes only; the shared writer owns process-exit closure.

Successful records include timestamps, duration, conversation ID, requested sampling, OpenAI effective controls where available, media descriptors, prompt/content, rendered output, estimated tokens, and serialized `ProviderResponse`. `log_context` is merged first, so standard fields override collisions. Estimates count prompt strings and resized images, not complete tool histories/audio/video or extra text in `media_parts`; actual provider usage is separately nested in the structured response. Legacy media booleans/counts only inspect `image_paths`/`audio_paths`, although the media descriptor list also includes typed parts.

The logged outer `model` is calculated before actual config resolution and can disagree with the selected model on a provider-only override. The failure record omits the explicit `conversation_id` argument unless supplied through `log_context`. `logged_user_content` is constructed but never used. Full prompt and rendered output previews print even with SQL logging disabled.

Embedding flow is separate from chat dispatch:

1. Normalize string/list input; return early for an empty list. Default titles are aligned to input items.
2. When provider is omitted, take provider/model/base/token budget from `bot_config.config.embedding`, respecting explicit arguments. When provider is supplied, skip those profile defaults; fallback token budget is 256.
3. Use matching active chat state for credentials/base if it has a model; otherwise resolve provider config. Choose base from explicit argument, `<PREFIX>_EMBED_API_BASE`, then config. Anthropic is rejected after this config resolution.
4. Pick the embedding model and call `prepare_embedding_inputs` with task, titles, budget, credentials, base, and compression policy. Preparation owns fitting/prefix behavior; this is not chat token estimation.
5. Gemini uses `client.aio.models.embed_content`; all compatible providers use `client.embeddings.create`. Gemini/OpenAI do not pass the resolved embedding base to their SDK constructors here, although preparation receives it. Compatible local bases get `/v1`; OpenRouter's base is unchanged.
6. Compatible embedding clients disable SDK retries. For llama-server only, a recognized API status error reporting a smaller context/batch limit triggers one re-preparation of original items and one retry. With compression disabled, it raises `EmbeddingCapacityError` for higher-level lossless replanning instead.
7. Clients close in `finally`. Compatible results are sorted by index and checked for the expected vector count. Gemini checks only for a nonempty result and does not enforce exact batch cardinality here.

Embedding defaults: OpenAI `text-embedding-3-small`, Ollama `all-minilm:latest`, OpenRouter `openai/text-embedding-3-small`, Gemini `gemini-embedding-001`; llama-server/vLLM/Unsloth fall back to their configured model. Explicit model wins over `<PREFIX>_EMBED_MODEL`. `get_embeddings.lossless_passages = True` is an integration flag consumed by `EmbeddingService` and must survive a move. Existing embedding services already own passage planning, profiles, admission, and cache behavior; an endpoint refactor should not create competing versions of those responsibilities.

## Complete source inventory

Ranges cover the full reviewed files, including initialization, declarations, comments, and separators. Each executable helper is accounted for; names grouped in a row share a responsibility.

| `api_client.py` lines | Symbols / behavior |
| --- | --- |
| 1–38 | Imports, `MAX_IMAGE_DIM`, Colorama/dotenv/logging side effects |
| 39–77 | `_console_preview`, `APIState`, `api`, `PROVIDER_TOOL_STYLE` |
| 78–127 | `adapt_tools`, `adapt_openai_responses_tools` |
| 128–158 | `_require_env`, `_env_bool`, `_env_int`, `_env_float`, `_env_list` |
| 159–180 | `build_chat_messages`, unused `_is_gpt5` |
| 181–231 | `OpenAIModelCapabilities`, `_openai_capabilities`, `_is_openai_reasoning_model` |
| 232–287 | `_openai_effective_effort`, `_openai_request_controls`, `_openai_request_metadata`, `_validate_openai_extensions` |
| 288–325 | `_anthropic_prefers_adaptive`, `_anthropic_rejects_sampling`, `_with_v1_base`, `_is_loopback_url`, `_openai_compat_base`, `_openai_compat_key` |
| 326–377 | `_is_gemma4`, `_audio_format`, `_normalise_media_parts`, `_apply_unsloth_media_extensions`, `_read_b64`, `_read_bytes` |
| 378–501 | `encode_image`, `prepare_multimodal_content`, compatibility wrapper `prepare_image_content` |
| 502–519 | `shutdown_api_logger`, `log_api_record` |
| 520–587 | `get_api_config`, `_load_stateful_provider_defaults`, `initialize_api_client` |
| 588–624 | `update_api_temperature`, `update_api_top_p`, `update_api_frequency_penalty`, `update_api_presence_penalty`, `update_api_top_k`, `update_api_min_p`, `update_api_repetition_penalty`, `update_api_reasoning` |
| 625–638 | `retry_api_call` |
| 639–724 | `_model_dump`, `_normalise_arguments`, `_extract_openai_tool_calls`, `_usage_from_openai`, `_field`, `_usage_from_openai_responses`, `_add_usage` |
| 725–816 | `_openai_responses_input`, `_parse_openai_responses` |
| 817–884 | `_message_extra`, `_extract_openai_reasoning`, `_execute_tool_call`, `_content_text` |
| 885–998 | `_openai_extra_body`, `_openai_compat_chat` |
| 999–1041 | `_openai_compat_call_with_auto_tools` |
| 1042–1118 | `_openai_responses_call` |
| 1119–1369 | `call_api_detailed`, including nested `dispatch` |
| 1370–1392 | `call_api`, `_call_openai_compat` |
| 1393–1519 | `_call_anthropic` |
| 1520–1529 | `_mime`, unused `_gemini_parts_from_paths` |
| 1530–1682 | `_call_gemini` |
| 1683–1793 | `get_embeddings`, `lossless_passages` flag, `get_embedding_sets` |
| 1794–1836 | `tool_get_time`, `TOOL_RUNTIME`, `TOOL_SPECS`, interactive CLI |

| `api_schema.py` lines | Symbols / behavior |
| --- | --- |
| 1–24 | Module contract, imports, eight-name `ProviderName` literal |
| 25–36 | `PersistableModel`: forbid unknown top-level fields, validate assignment. `ProviderConfig`: model/base/key; key excluded from serialization, not configured as a masked secret value. |
| 37–54 | `SamplingConfig` and `ReasoningConfig`: ranges/defaults; effort is an unrestricted optional string. |
| 55–67 | `ProviderToolOptions` and `ProviderOptions`: server-tool flags, reasoning, open extension dictionary. The description says bounded extensions, but the dictionary's keys/values are not bounded by the schema. |
| 68–89 | `MediaPart`: type plus path/text/MIME; `_non_empty_path` rejects blank paths; `_required_payload` requires text or a path. Does not check existence or prohibit irrelevant extra payload fields. |
| 90–111 | `ToolSpec`, `ToolCall`, `ToolResult`: generic schemas/arguments, raw arguments, local/provider IDs, serialized content and error flag. |
| 112–119 | `TokenUsage`: five nonnegative counters, no equation enforcing total = input + output. |
| 120–145 | `ProviderResponse`, `as_agent_text`: normalized result and legacy text conversion. |
| 146–155 | `json_content`: preserve strings, otherwise JSON with Unicode/default=str, then string fallback. Does not sort keys or provide canonical JSON. |

The CLI directly assigns four config fields instead of calling `initialize_api_client`, so it skips provider sampling/reasoning environment loading and bot-specific logging setup. Its `--tools` auto-execution allowlist excludes Anthropic/Gemini although their adapters implement tool loops. Each prompt calls `asyncio.run` separately; it is a stateless demonstration, not a persistent conversation manager.

## Findings to resolve before restructuring

| Priority | Evidence | Consequence / treatment |
| --- | --- | --- |
| High | Retry wraps complete tool conversations, 626–638 and 1311 | A retryable failure after a tool side effect can restart the conversation and execute work again. Move retry to individual transport requests as an explicit behavior change, with regression coverage. |
| High | Raw provider state is replayed in all four loops | A generic text-only history abstraction would lose Responses reasoning items, Anthropic blocks/signatures, or Gemini thought signatures. Preserve adapter-owned protocol state. |
| High | Private module isolation and mutable `api` | A new shared singleton would couple agents. Use explicit per-runtime manager state or preserve the compatibility facade's ownership. |
| Medium | OpenAI chat/Responses and Anthropic construct clients without explicit close | Client lifecycle differs from embeddings/Gemini. Compatible chat constructs another client every round. Introduce owned lifetimes rather than an unscoped cross-event-loop pool. Gemini chat also creates/configures before entering its closing `try`, leaving setup failures outside it. |
| Medium | `_add_usage` is used only by Responses | Multi-round costs/tokens are incomparable across providers. Standardizing totals is a separately documented behavior change. |
| Medium | Caller-owned options mutated at 1205 and Unsloth `setdefault` | Reused options can leak request defaults/media into later calls. Copy at the request boundary when changing this behavior. |
| Medium | Model/base/default resolution repeated and inconsistent | Provider overrides can reload credentials unexpectedly; media ordering does a separate config lookup with swallowed errors; logs can report a stale model. Resolve one request snapshot and use it consistently. |
| Medium | Logging exceptions and incomplete failure coverage | Observability can mask inference results/errors. Define failure policy before moving the code. |
| Medium | Last-round tools execute without a following model response | Shared loop extraction must characterize this first; changing the limit semantics is not mechanical cleanup. |
| Medium | `APIState` duplicates schemas without assignment validation | Setters have inconsistent validation and null-update semantics. Consolidate defaults with an explicit compatibility policy. |
| Low | Unused helpers/local variable and no-op vLLM branch | Direct deletion candidates with no observed repository use; verify public compatibility wrappers separately. |
| Low | Global import side effects, SDK imports, example code | Configuration, transport, and demonstration concerns have become coupled. Relocate startup/CLI responsibility deliberately. |

Additional behavior gaps to characterize: malformed tool arguments currently execute as `{}`; synchronous tools can block the loop; duplicate reasoning can be rendered twice; media-derived flags/estimates differ by input representation; Gemini embedding cardinality checks are weaker; configured OpenAI/Gemini embedding bases do not reach SDK construction here. These are source findings, not claims that a production failure has already occurred.

## Proposed reduction and clean endpoint-manager structure

Start with low-risk deletions and shared value handling. Keep provider-specific protocol code explicit. Avoid a generic adapter framework whose callbacks/classes exceed the duplicated code it replaces.

| Boundary | Owns | Excludes |
| --- | --- | --- |
| Existing `api_schema.py` | Request/response values, one source of sampling/reasoning defaults | SDK clients, environment reads, logging setup |
| Thin `api_client.py` facade / manager | Existing entry points, per-agent defaults, resolved request, adapter selection | Image codecs, provider response parsers, embedding fitting, demo tools |
| Endpoint configuration/policy module | Provider registry, environment resolution, base/auth rules, ordered model capabilities | Request execution and bot logging |
| Media helper module | One image conversion path, media normalization and provider serializers | Conversation/tool-loop control |
| Provider adapters, grouped by protocol | Request controls, native state, response parsing, client lifetime | Runtime default mutation and SQL construction |
| Small shared tool runner | Execute normalized calls, shared termination/accounting policy after characterization | Reconstructing provider-native history |
| Existing embedding layer plus transport helper if needed | Profile/preparation/service integration and embedding SDK calls | A second profile/cache/admission framework |
| Logging and CLI entry points | Record construction/persistence bridge; standalone demonstration | Provider policy |

This is a boundary proposal, not a requirement to create one file per row. Keep small helpers together where that improves navigation. Retain `call_api`, `call_api_detailed`, `api`, update functions, imported `ToolSpec`, and embedding exports until callers migrate. Preserve existing monkeypatch/import seams where practical during incremental extraction.

### Reduction sequence and measurements

1. Remove `_is_gpt5` (2 lines), `_gemini_parts_from_paths` (6), the no-op vLLM branch (2), and unused `logged_user_content` assignment (5): **15 executable/source lines**, plus associated spacing, with no observed repository callers for the two private helpers. `prepare_image_content` has no observed caller but is a public compatibility wrapper; do not silently treat it as dead.
2. Deduplicate image conversion, repeated system-prompt joining, and repeated config/environment resolution. Use one validated request snapshot. Consolidate the 12 duplicated sampling/reasoning declarations without changing precedence accidentally.
3. Replace repeated provider membership/default maps with a modest registry. Model-family policy must remain ordered and separately readable; do not encode complex behavior in an opaque mega-dictionary.
4. Consolidate compatible single-call/auto-tool orchestration, then extract only the genuinely common portions of the four loops. Preserve provider-specific continuation payloads. Keep current usage/limit semantics during pure extraction, or explicitly change and test them separately.
5. Relocate embeddings and CLI: about 110 and 43 physical lines respectively leave the facade, but count this as relocation, not total-code reduction. Reuse the established embedding service.
6. Apply consistent formatting: one import per standard grouping, ordinary multiline statements, consistent modern type annotations, and readable signatures. Formatting may add physical lines while improving maintainability; do not minify to hit a number.

Track both facade size and total production lines across all successor modules against 1,991. Also compare duplicated policies, branch count in orchestration, and clarity of endpoint lookup. No large percentage reduction is promised before implementing and measuring the shared paths. The 249-line `call_api_detailed`, 110-line media dispatcher, and repeated tool loops are the main structural targets; the 155-line schema is not the primary source of bloat.

## Verification baseline and refactor gates

The following existing suite was run after the source review:

```powershell
.venv\Scripts\python.exe -m pytest -q tests/test_api_provider_contracts.py tests/test_api_context_contract.py tests/test_discord_api_worker.py tests/test_embedding_preparation.py tests/test_tui_embeddings.py
```

Result: **85 passed in 10.85 seconds**, with one existing Discord `audioop` deprecation warning. No new tests or implementation edits were made. These are local contract/regression tests, not live provider certification.

Coverage includes OpenAI effort/sampling/routing, Responses tool state and accumulated usage, compatible tool execution, Anthropic/Gemini controls and parsing, Unsloth extensions/auth, selected media formats, context placement, SQL logging, Discord worker isolation/snapshotting, embedding preparation and endpoint/profile behavior.

Before changing semantics, add focused characterization where the current suite does not establish the complete behavior: retry after a successful tool side effect; all four protocols at the round limit; client closure on setup/request failure; caller-owned option reuse; same-provider and cross-provider override precedence; worker interaction with nested reasoning options; usage totals across all protocols; log failures/stale model metadata; full schema validation/serialization and duplicate reasoning; Gemini embedding batch cardinality. Mechanical documentation/deletion changes do not require a new broad test framework.

Completion criteria for the later refactor: existing public contracts preserved or deliberately migrated, no cross-agent state sharing, native tool/reasoning state preserved, explicit endpoint/base/auth ownership, measured total-code reduction, and passing focused regression checks. This document records the current implementation and proposed next steps; the refactor itself has not started.
