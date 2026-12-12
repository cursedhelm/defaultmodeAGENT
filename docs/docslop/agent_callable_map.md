# Agent callable map

Reviewed 2026-10-15. This records the working tree at the time of the review.

**Current inventory: 70 Python files, 18,644 physical lines under `agent/`.** Of these, 66 are potentially reachable from Discord startup or the TUI. That includes optional features, schemas, and package initializers—not 66 modules executing on every message.

This is a static callable/dependency map checked against the implementation. Conditional execution depends on configuration and message content. No implementation files were edited or bots started for this review.

| Location | Files | Lines |
|---|---:|---:|
| `agent/` directly | 34 | 12,013 |
| `agent/adapters/` | 6 | 979 |
| `agent/tools/` directly | 8 | 2,359 |
| `agent/tools/bookshelf/` | 9 | 1,714 |
| `agent/tools/spike/` | 3 | 254 |
| `agent/tools/todos/` | 10 | 1,325 |
| **Total** | **70** | **18,644** |

The principal paths are:

```text
CLI menus / TUI Launch
  → discord_bot
    → DiscordAdapter → agent_core
    → DiscordAPIWorker → api_client

TUI Chat
  → TUIRuntime + ChatEnvironment
    → RoomAdapter → agent_core
    → api_client

Both hosts
  → memory, context, attention, embeddings
  → DMN / reading / SPIKE
  → todo / bookshelf services and tool bundles
  → logging
```

In the tables, **I/O identifies direct external effects or effects explicitly delegated to another service**. “None” means the file itself performs no external I/O.

## Files directly under `agent/`

| File · lines | Called/used by; main callable | Input → output; I/O |
|---|---|---|
| `__init__.py` · 0 | Package marker | Empty; no behavior. |
| `discord_bot.py` · 1,663 | CLI and TUI Launch; `setup_bot`, script entry point | Launch arguments/configuration → running Discord agent. Discord network, prompts, runtime lease, memory/services, logging, live snapshot server. |
| `agent_core.py` · 1,058 | Discord adapter path and local chat; `process_message`, `process_files`, `generate_and_save_thought` | Normalized message + adapter/runtime/memory/prompts → replies and memories. Delegates inference, history, scraping, documents; handles temporary media and media subprocesses. |
| `runtime.py` · 120 | Shared core; `AgentRuntime` protocol | Declares host capabilities. No implementation or I/O. |
| `runtime_lease.py` · 32 | Discord, TUI Chat, embedding admission; `RuntimeLease` | Lock-file path → exclusive ownership or error. Filesystem and OS locking. |
| `api_client.py` · 1,658 | Hosts, worker, embedding consumers; `call_api`, `execute_request`, `get_embeddings` | Validated requests/defaults → text, structured responses, vectors. Provider network, media reads, console previews, delegated SQL logging. SDKs load lazily. |
| `api_schema.py` · 239 | API, processors, tool builders | Dictionaries/values → validated requests, state, media, tools, responses. No external I/O. |
| `api_client copy.py` · 774 | **No active caller found** | Older standalone API implementation with its own provider/media/logging behavior. Outside current launch paths. |
| `discord_api_worker.py` · 184 | Discord host; `DiscordAPIWorker` | API jobs → futures/results. Bounded queue, dedicated thread/event loop; provider I/O delegated to client. |
| `discord_utils.py` · 140 | Discord adapter, context, SPIKE, summary commands | Text + Discord mention/member information → sanitized or platform-formatted text. No direct persistence or network requests. |
| `bot_config.py` · 540 | Most runtime components and TUI configuration | Environment + per-agent overrides → Pydantic settings and scoped configuration. Reads dotenv/JSON; supplies Discord permission checks. |
| `memory.py` · 416 | Both hosts, core/processors, GitHub tooling | Memory text/user IDs → searchable memories and snapshots. Pickle persistence, atomic saver thread, temporary files and janitor. Also contains a separate `RepoIndex`. |
| `context.py` · 200 | Core, processors, Discord adapter | History/memories → bounded prompt context; optional reranking. Discord history I/O through helper; embedding work delegated. |
| `history_compression.py` · 68 | `context.process_history_dual` | History text + age/budget → disposable compressed prompt text. No external I/O. |
| `chunker.py` · 139 | Core, context, processors, delivery | Text/budget → truncated, cleaned, balanced text. Tokenizer dependency; no application storage/network. |
| `tokenizer.py` · 49 | Context, media estimates, embeddings, converters | Text/tokens/image dimensions → tokens, text, estimates. Lazy tiktoken encoding initialization; library cache resources may be needed. |
| `temporality.py` · 229 | Core, context, processors | Stored timestamps → temporal expressions. No external I/O. |
| `thinking_trace.py` · 50 | Core, Discord commands, processors | Response → separated reasoning/content; traces → memory entries. Persistence delegated to memory index. |
| `attention.py` · 150 | Hosts, core, processors, chat routing | Message + triggers + memory themes → attention decision or prompt themes. Theme-cache effects delegated. |
| `theme_extraction.py` · 165 | Attention/theme cache | Memory snapshot + settings → weighted theme terms and fingerprints. No external I/O. |
| `theme_cache.py` · 189 | Attention | Memory revision/scope → cached themes and snapshots. Reads/writes derived pickle/JSON caches. |
| `hippocampus.py` · 106 | Context reranking; `Hippocampus.rerank_memories` | Query + candidate memories → ranked memories. In-memory cache; embedding calls delegated. |
| `embedding_service.py` · 299 | Hippocampus, todos, bookshelf, API wrapper | Texts + profile → vectors or source-linked passage sets. Batching/cache/admission; endpoint lock files and optional native tokenization; embedding transport delegated. |
| `embedding_preparation.py` · 162 | API embeddings, embedding service, TUI embedding setup | Texts + task/model/budget → fitted inputs and reports. llama-server `/props` and `/tokenize`; other providers use local estimates. |
| `embedding_passages.py` · 50 | Embedding service | Original text + token target → passages with source offsets. No external I/O beyond tokenizer dependency. |
| `defaultmode.py` · 672 | Both hosts; `DMNProcessor` | Memory graph + prompts/runtime → background thoughts and graph changes. Delegates inference, memory persistence, orphan handling. |
| `reading.py` · 303 | Both hosts; `ReadingProcessor` | Bookshelf state + memories/prompts → reading events and memories. Reads prompt YAML; delegates library storage, inference, embeddings. |
| `spike.py` · 1,357 | Both hosts and DMN; `SpikeProcessor`, `handle_orphaned_memory` | Orphaned memories + accessible surfaces → decisions, outreach, tool actions, reflections. Engagement cache/YAML, action repository; network through runtime/platform hooks. Still includes Discord-specific branches. |
| `logger.py` · 111 | Hosts, runtime/services | Messages/records → console output and structured logs; query results. Delegates SQLite writes to log store. |
| `log_store.py` · 289 | Logger, API, exports, TUI Logs | Records → queued SQL writes/futures; filters → records. SQLite, bounded writer thread, flush/shutdown. |
| `log_database.py` · 74 | Log store and logger; optional standalone CLI | Database path + SQL migrations → initialized/versioned database. SQLite and migration-file reads. |
| `log_export.py` · 96 | Discord/local commands; `export_sql_logs` | Database/filter/byte limit → export bytes and counts. SQL reads. Also retains `read_recent_jsonl`. |
| `log_import.py` · 135 | **Standalone maintenance CLI**, not ordinary runtime | Legacy JSONL → resumable SQL import/rejection records. Reads source logs; writes database. |
| `viz_live.py` · 296 | Discord host, TUI visualization | Snapshot callback → versioned live payload; request → snapshot. Local TCP server/client and endpoint advertisement file. |

## `agent/adapters/`

| File · lines | Called/used by; main callable | Input → output; I/O |
|---|---|---|
| `__init__.py` · 3 | Adapter package imports | Re-exports base contracts; no independent operations. |
| `base.py` · 164 | Core and platform implementations | Defines normalized messages/attachments/history and `PlatformAdapter`. Attachment reads invoke supplied async callback. |
| `discord_adapter.py` · 435 | Discord host; `DiscordAdapter` | Discord messages ↔ normalized messages/replies/history. Discord network, typing, mention formatting, embedded-command delegation. |
| `tui_adapter.py` · 61 | Local `RoomAdapter`; older page adapter path | Text → callback delivery/display-name formatting. Base history/typing are no-ops; room adapter overrides these expectations. |
| `tui_runtime.py` · 259 | TUI Chat; `TUIRuntime` | Agent profile/provider/model → owned API state, tools, processors. Configuration/prompts/services/logging; inference and shutdown. Imports local surfaces from `tui/`. |
| `user_names.py` · 57 | Local adapter/runtime/repository and Chat page | Identity keys, indexed memories, cached names → display names/principals/mention replacement. No external I/O. |

## Files directly under `agent/tools/`

| File · lines | Called/used by; main callable | Input → output; I/O |
|---|---|---|
| `__init__.py` · 3 | Tool-package imports | Re-exports tool-bundle helpers. |
| `bundle.py` · 37 | Hosts, SPIKE, tool builders | Tool bundles → combined specifications and implementations. No external I/O. |
| `chronpression.py` · 692 | Core, history, embeddings, DMN/SPIKE, ingestion | Text + compression/budget → compressed text. Main functions are pure; standalone CLI can read files/stdin. |
| `chron_spans.py` · 63 | Chronpression | Text/protected labels → masked text/span map → restored text. No external I/O. |
| `anyDOCER.py` · 350 | Core attachment handling, bookshelf converter | Document bytes/path → Markdown/result; optional compression. Path reads, executor work, optional document-decoder library. |
| `webSCRAPE.py` · 792 | Core URL handling; `scrape_webpage` | URL → extracted/compressed content, metadata, downloaded image paths. HTTP, optional browser subprocess, yt-dlp, temporary image files. |
| `discordGITHUB.py` · 246 | Discord commands and local repo commands | GitHub repo/token/query → repository content/index/search results. GitHub network, local pickle index, background work. |
| `discordSUMMARISER.py` · 176 | Discord summary commands; `ChannelSummarizer` | Channel/history + runtime/prompts → summary. Discord history and delegated inference. |

## `agent/tools/todos/`

| File · lines | Called/used by; main callable | Input → output; I/O |
|---|---|---|
| `__init__.py` · 15 | Todo-package imports | Re-exports models, repository, service, tool builder; imports several layers. |
| `models.py` · 90 | Todo service/adapters, hosts/SPIKE | Principal, request, item/list/grant values → validated models. No external I/O. |
| `policy.py` · 37 | Todo service; `TodoPolicy` | Request context + ownership/grants → permission decision/error. Grant reads delegated to repository. |
| `repository.py` · 407 | Factory, service, embeddings, migration | CRUD/grant/cache/audit operations → typed records. Shared SQLite store. |
| `service.py` · 209 | Commands and tool implementations; `TodoService` | Authorized operations → operation results. Delegates persistence, auditing, semantic ranking. |
| `embeddings.py` · 104 | Factory/service; `TodoEmbeddings` | Todo/query text → cached vectors/passage sets/similarity. SQL cache and embedding work delegated. |
| `factory.py` · 64 | Both hosts; `create_todo_service` | Settings + embedder/logger → configured service. Initializes repository and canonical shared embedding profile. |
| `toolset.py` · 115 | Both hosts/SPIKE | Service + actor context → tool schemas and callable implementations. Effects occur when tools execute. |
| `discord_commands.py` · 191 | Discord registration; local commands reuse formatter | Discord command/actor → service call and rendered result. Discord I/O and delegated domain operations. |
| `migration.py` · 93 | Discord startup when configured; standalone CLI | Legacy markdown directory → todo records/import summary. Source-file reads and delegated SQLite writes. |

## `agent/tools/bookshelf/`

| File · lines | Called/used by; main callable | Input → output; I/O |
|---|---|---|
| `__init__.py` · 13 | Bookshelf-package imports | Re-exports factory, models, service, tool builder; imports several layers. |
| `models.py` · 83 | Repository, service, converter, reader | Book/assets/chunks/progress/events → validated models. No external I/O. |
| `factory.py` · 18 | Both hosts | Cache root + config/embedder → library service. Creates SQLite repository. |
| `repository.py` · 581 | Factory/service | Book/chunk/vector/cursor/event operations → records. SQLite, recovery and synchronization state. |
| `service.py` · 342 | Tools and reading processor | Book bytes/path, search/read commands → registered books, ranked chunks, progress/events. Managed source/derived files; delegates conversion, SQL, embeddings. |
| `converter.py` · 450 | Bookshelf service | PDF/EPUB source → Markdown, assets, reading chunks and locators. Source/archive reads; derived Markdown/image writes. |
| `index.py` · 100 | Bookshelf service | Query + chunks/vectors → lexical/hybrid rankings. No direct external I/O. |
| `toolset.py` · 126 | Hosts/SPIKE | Service + reader/attachments → validated tool schemas and callable implementations. Delegates library effects. |
| `passages.py` · 1 | **No active caller found** | Re-exports `embedding_passages` symbols. Compatibility wrapper only. |

## `agent/tools/spike/`

| File · lines | Called/used by; main callable | Input → output; I/O |
|---|---|---|
| `__init__.py` · 13 | SPIKE-package imports | Re-exports action models and repository. |
| `models.py` · 74 | SPIKE processor/repository | Action, execution and outcome values → validated records. No external I/O. |
| `repository.py` · 167 | SPIKE processor | Action/reflection state → persisted events and recovery queries. SQLite outbox. |

## Other files that participate

Two SQL scripts are executable inputs to `log_database.py`:

| File | Input → output |
|---|---|
| `agent/log_schema/001_initial.sql` | Empty/new log database → initial tables and constraints. |
| `agent/log_schema/002_read_indexes.sql` | Existing schema → indexes for bounded log queries/import rejection lookup. |

Prompt YAML, override JSON, database contents, and caches are data/configuration rather than additional Python modules.

Outside `agent/`, the runtime also touches `tui/chat_environment.py`, `chat_repository.py`, `chat_commands.py`, and `chat_surfaces.py`. These contain actual workspace behavior—routing, storage, commands, and background capabilities—so the complete agent boundary currently extends outside the folder being counted.

## Where expansion is worth questioning

- **Clear duplicate file:** `api_client copy.py` has no active caller found and contributes 774 lines.
- **Compatibility-only file:** `tools/bookshelf/passages.py` is a one-line re-export with no active caller found.
- **Duplicate implementation inside an active file:** `memory.RepoIndex` has no caller found; the hosts use `tools.discordGITHUB.RepoIndex`.
- **Overlapping active implementations:** Discord retains reflection and long-message helpers while shared core/adapters have corresponding implementations. These still have callers, so consolidation requires tracing behavioral differences.
- **Thin construction layers:** bookshelf’s 18-line factory is a reasonable consolidation candidate. Todo’s factory does more: it reconciles a shared persistent embedding profile.
- **Eager package exports:** todo/bookshelf initializers import service and tool layers. Feature execution may be disabled while its implementation is still imported.
- **Justified separation:** schema models, persistence repositories, and domain services have distinct inputs, outputs, and ownership. Combining them solely to reduce file count would not reduce their responsibilities.

The largest outward expansion is **todos plus bookshelf: 19 files and 3,039 lines**. Those are substantial features with real persistence and tool behavior. The strongest cleanup opportunities are the duplicate and compatibility seams above, followed by overlapping host/core behavior—not another round of splitting files.
