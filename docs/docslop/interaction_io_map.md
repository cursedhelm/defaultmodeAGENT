# defaultMODE interaction I/O map

**Historical audit:** the matrices below describe the pre-refactor tree. The 14 concrete gaps are addressed in the [shared interaction contracts and closure matrix](interaction_contracts.md). The [visual/searchable map](interaction_io_map.html) is regenerated from the current implementation; extension ideas remain optional.

Reviewed against the working tree on 2026-10-18. This is a static implementation audit, not a record of live traffic or a network test. Conditional paths require the relevant configuration, credentials, permissions, files and model capabilities. No agents were launched for this audit.

Open [the offline interactive map and searchable index](interaction_io_map.html), or [the standalone visual map](interaction_io_map.svg). The editable flowchart source is [interaction_io_map.mmd](interaction_io_map.mmd); [the generated interface index](interaction_io_index.json) records source locations for contracts, commands, web routes, TUI event bindings and tool declarations. Rebuild these artifacts with `python tools/audit_interaction_io.py`; the generator reads source only.

## Scope and terminology

The current conversational hosts are **Discord and local TUI rooms**. The repository also contains **two standalone browser administration apps**, a **local visualization socket service**, a **provider CLI**, and **setup/maintenance CLIs**. These are additional I/O surfaces, not additional conversational platforms.

An interaction includes incoming stimuli, observation, permission decisions, outgoing communication, domain mutations, background actions, control operations and feedback. Internal computation such as ranking and compression is included only where it connects those boundaries.

Boundary labels used below:

- **Adapter**: explicitly declared by `PlatformAdapter` in [base.py](../agent/adapters/base.py).
- **Runtime**: explicitly declared by `AgentRuntime` in [runtime.py](../agent/runtime.py).
- **Implicit**: a convention or dynamically attached capability, absent from those contracts.
- **Host**: Discord/TUI-specific dispatch, policy, UI or lifecycle code.
- **Service**: a separate inference, storage, ingestion or domain interface. Being outside a platform hook is appropriate for these effects.

## 1. Main flow

```mermaid
flowchart TD
  D[Discord messages and DMs] --> H[Host routing and authority]
  T[TUI messages and room events] --> H
  H -->|ordinary conversation| N[NormalizedMessage and attachments]
  H -->|commands| CMD[Host command handlers]
  N --> C[agent_core]
  C <--> P[PlatformAdapter: history, formatting, typing, sending]
  C <--> R[AgentRuntime: identity, inference, tools]
  C --> W[URL and attachment ingestion]
  R --> L[Model providers and embeddings]
  R --> F[Request-bound domain tools]
  F --> S[TODO and bookshelf services]
  C --> M[Memories, reflections and logs]
  P --> O[Chat utterances or status messages]
  CMD --> O
  CMD --> S
  CMD --> M
  B[Background ticks and orphan events] --> BG[DMN, READER and SPIKE]
  BG --> R
  BG --> M
  BG --> G[Optional surface gateway or direct Discord]
  G --> O
  O -. TUI utterance feedback .-> H
  A[Operator controls and web editors] --> S
  A --> M
  A --> H
```

## 2. Inputs, observation and dispatch

| ID | Input or observation | Implementation and resulting effect | Boundary |
|---|---|---|---|
| I01 | Discord gateway message | `setup_bot.on_message`: skip this bot's own messages; dispatch recognized commands first; otherwise evaluate DM, direct mention, role mention or fuzzy attention eligibility before calling core. Other bots are not categorically excluded. | Host |
| I02 | TUI human or agent utterance | `ChatEnvironment.publish`: validate membership, persist message, resolve mentions and reply addressee; human DMs/attention may trigger turns; addressed agents enqueue independently. Agent text can address another agent. | Host |
| I03 | Reply context | `DiscordAdapter.normalize` fetches one referenced message and embeds its text; `ChatEnvironment.normalized` resolves a stored local reply. Reply handling is not a required normalization method on the adapter. | Implicit + Host |
| I04 | Identity, names and explicit targets | `resolve_user` is a runtime hook. Host-specific principal builders resolve mentioned/replied-to users for authorization. TUI can separately resolve legacy Discord identities using Discord REST and cache the names. | Runtime + Host |
| I05 | Channel/room history | `fetch_history` supplies messages and reaction map. Discord reads platform history; TUI reads canonical SQLite utterances before the triggering sequence. | Adapter |
| I06 | Historical reactions | `context.fetch_history_with_reactions` reads reaction users; `process_history_dual` renders them. No standalone reaction event handler was found. TUI returns an empty reaction map. | Adapter entry; Discord-shaped implementation |
| I07 | Attachment bytes and provenance | `NormalizedAttachment.read` delegates to a callback. Discord downloads platform attachments; TUI copies a local file into managed content-addressed storage and later reads it. Filename, MIME, size and optional source URL accompany bytes. | Explicit data/callback contract |
| I08 | Text/code, documents, images, audio and video | `agent_core.process_files`: classify, decode, resize, compress and prepare model inputs. Audio is bounded/prepared with ffmpeg; video becomes sampled frames; documents become text. Support varies by provider/model. | Service, entered through normalized attachments |
| I09 | URLs embedded in messages | Core detects URLs; `webSCRAPE.scrape_webpage` fetches/extracts content, downloads relevant images and can use optional Playwright or YouTube subtitle extraction. This is URL ingestion, not a universal browser-action tool. | Service |
| I10 | Stored memories, themes and temporal context | Core, DMN, READER and SPIKE query the memory index; recall scope differs for DMs and public conversations. Optional embedding reranking adds provider I/O. | Service |
| I11 | Foreground scheduling and interruption | TUI uses per-session locks, delivery records, sequence cutoffs, chain/root/depth limits, queue limits, timeouts, stop and disconnect. Discord has separate dispatch and an API-worker queue. | Host |
| I12 | Inference and tool results | Provider SDK results become `ProviderResponse`, `ToolCall`, `ToolResult`, reasoning and usage. Runtime `call_api` renders the structured response through the text ABI used by core. | Runtime + Service |

Sources: [Discord dispatch](../agent/discord_bot.py), [Discord normalization](../agent/adapters/discord_adapter.py), [TUI routing](../tui/chat_environment.py), [room storage](../tui/chat_repository.py), [history](../agent/context.py), [core](../agent/agent_core.py), [scraping](../agent/tools/webSCRAPE.py), [provider boundary](../agent/api_client.py).

## 3. Outbound communication and feedback

| ID | Output | Implementation and constraints | Boundary |
|---|---|---|---|
| O01 | Ordinary response text | Core calls `format_response` then `send_response`. Discord inherits `send_response -> send` and chunks text; TUI publishes a durable utterance. | Adapter |
| O02 | Progress, warnings and errors | Core calls `send`. TUI `RoomAdapter.send` creates status output that cannot trigger another agent turn; Discord sends ordinary channel text. Message kind therefore changes behavior across hosts. | Adapter, host-specific semantics |
| O03 | Typing/busy feedback | `thinking` wraps foreground inference. Discord refreshes typing; base TUI typing is a no-op, while room/session state emits UI updates separately. | Adapter + Host |
| O04 | Rendered mentions and context headers | Adapter sanitization, context-header and response formatting hooks. Discord mention/member types still appear in shared history utilities and SPIKE. File-analysis header bypasses the header hook. | Adapter + leakage |
| O05 | Prefix command reply | Discord command handlers call `ctx.send`, long-message helpers or user DM APIs directly. TUI stores a `command_results` record and emits a separate UI event. | Host |
| O06 | Private slash-command result | Discord response/followup APIs support ephemeral responses and deferred results. No equivalent visibility/acknowledgment option exists on `PlatformAdapter.send`. | Host |
| O07 | Outbound files | Discord log export and repository index listing can attach `discord.File` objects. TUI log commands return export text. Core adapter sends only text; there is no shared file/artifact output hook. | Host |
| O08 | Summary delivery to another surface | Discord summarization reads an authorized channel and delivers a summary to the requester by DM; TUI summarizes accessible rooms and returns an operator command result. | Host + Service |
| O09 | Background channel outreach | SPIKE selects eligible recent engaged surfaces, applies score/cooldown/budget limits, formats and sends through an optional gateway or direct Discord channel API. | Implicit + direct platform fallback |
| O10 | Background user outreach | SPIKE may message an eligible related human. TUI `LocalSurfaces.message_user` checks shared-surface eligibility and creates/joins a local DM room. Discord uses user sending APIs. | Implicit + direct platform fallback |
| O11 | Silence or action failure | SPIKE can explicitly choose silence; tool errors and bounded execution results become persisted action records/reflections. Silence is an actual decision output, not missing output. | Service |
| O12 | Agent-to-agent feedback | TUI response publication re-enters routing under the same root and higher depth; eligible mentions/replies trigger bounded chains. Discord delivery can be observed by other bots, but there is no equivalent shared chain budget or bridge. | Host |

Sources: [adapter contract](../agent/adapters/base.py), [Discord delivery](../agent/adapters/discord_adapter.py), [room adapter](../tui/chat_environment.py), [commands](../agent/discord_bot.py), [local command results](../tui/chat_commands.py), [outreach](../agent/spike.py), [local surfaces](../tui/chat_surfaces.py).

## 4. Commands, structured tools and autonomous actions

These are three distinct invocation mechanisms; they have different authority and output paths.

| ID | Mechanism | Entry and possible effects | Contract |
|---|---|---|---|
| A01 | Human prefix/slash/local command | Parse command and arguments; apply platform/operator permissions; execute host handler; return platform-specific command output. | Host; no shared command request/result schema |
| A02 | LLM-emitted `!command` text | Core invokes `adapter.invoke_embedded_commands`. Discord scans text and uses a synthetic self-message/command context; TUI scans lines starting with `!` and executes with `self_action=True`. Allowlist restrictions apply. | Adapter entry, separate host command implementations |
| A03 | Structured foreground tool call | `runtime.build_tools_for_message` builds schemas and implementations bound to the requester, agent and known targets. Provider tool loop executes only bound runtime names and feeds results back to the model. | Runtime + `AgentToolBundle` service contract |
| A04 | TODO tools | `todo_list`, `todo_set_goal`, `todo_add`, `todo_remove`, `todo_clear`, `todo_share`. Read/write goals, items and grants; owner/actor/target policy; ranking/embeddings; SQLite audit and persistence. Clear requires explicit confirmation in tool input. | Separate validated domain service |
| A05 | Bookshelf tools | `bookshelf_status`, `bookshelf_list`, `bookshelf_begin`; `bookshelf_add` is exposed only with eligible PDF/EPUB attachments. Mutate private library, current book/progress and managed source data. | Separate validated domain service |
| A06 | READER selection tool | Autonomous book choice exposes a restricted `bookshelf_begin` containing only candidate IDs. A top-ranked fallback applies when the model makes no selection. This is narrower than the foreground bookshelf bundle. | Service-local tool binding |
| A07 | SPIKE action tools | Conditionally expose `spike_reach_channel`, `spike_message_user`, `spike_search_user_memories`; always expose `spike_choose_silence`. Eligible target IDs are constrained to the current episode. | Service-local bindings plus implicit surfaces |
| A08 | SPIKE domain tools | Optional TODO/bookshelf bundle, bound to the agent as actor; related-user access remains subject to domain policy. No attachment-ingest tool is added without files. | Implicit `build_background_tools` on TUI; separate Discord construction |
| A09 | Provider-hosted extensions | Provider options can pass server-tool controls to compatible endpoints. Such execution belongs to the remote server; configured names are not proof of a local Python, terminal or browser implementation. | Provider-specific service capability |
| A10 | Background cognition | DMN reads/thins memory associations, updates emotional/sampling state, stores thoughts and sends orphaned associations to SPIKE. READER ingests pending books, selects/reads sections, persists progress and reflects into memory. Neither normally chats directly; SPIKE is the outreach branch. | Runtime + domain services; lifecycle remains Host |
| A11 | Standalone provider CLI example | `api_client.main --tools` exposes a local `get_time` function and reads prompts from stdin; it is a direct provider demonstration, not a full agent host or a general execution tool. | Separate CLI-local binding |

`api_client._tool_loop` bounds model rounds; `_execute_tool_call` dispatches only the supplied implementation map, awaits async implementations and renders failures as tool results. Multiple tool calls in one response execute concurrently. SPIKE additionally reserves/persists executions, limits episode actions, permits at most one outward-message attempt per episode and enforces an outreach cooldown. These policies do not constitute a universal turn coordinator.

### Command inventory

**Discord root prefix commands:** `persona`, `attention`, `spike`, `add_memory`, `clear_memories`, `summarize`, `index_repo`, `repo_file_chat`, `ask_repo`, `search_memories`, `dmn`, `reader`, `kill`, `resume`, `mentions`, `get_logs`, `reranking`, `todo`, `goal`, `todont`, `clear_todos`, plus the configured help command. `todo` has prefix subcommands `list` and `add`.

**Discord slash commands:** `persona`, `attention`, `spike`, `mentions`, `reranking`, plus `/todo list|add|remove|goal|clear|share`. These are registrations; actual availability depends on synchronization and runtime configuration. Prefix/slash parity is incomplete.

**TUI agent command names:** `help`, `persona`, `attention`, `mentions`, `reranking`, `spike`, `kill`, `resume`, `dmn`, `reader`, `add_memory`, `clear_memories`, `search_memories`, `summarize`, `get_logs`, `todo`, `goal`, `todont`, `clear_todos`, `index_repo`, `ask_repo`, `repo_file_chat`. Selection uses `/agent HANDLE COMMAND`, `@HANDLE !COMMAND`, or a single-agent room. `/room list|create|dm|add|remove` and `/stop` are environment commands. `//` escapes literal slash-prefixed conversation text.

**Authorization paths:** Discord command checks use roles/guild permissions or per-command checks; TODO services separately evaluate owner/grants/manager authority; TUI operator authority is distinct from the chosen memory identity; LLM self-actions remain allowlisted. A command being present in configuration is not proof that every host registers it or exposes the same syntax.

Sources: [Discord commands and tool binding](../agent/discord_bot.py), [TODO commands](../agent/tools/todos/discord_commands.py), [local commands](../tui/chat_commands.py), [TODO tools](../agent/tools/todos/toolset.py), [bookshelf tools](../agent/tools/bookshelf/toolset.py), [provider execution](../agent/api_client.py), [SPIKE](../agent/spike.py), [READER](../agent/reading.py), [DMN](../agent/defaultmode.py).

## 5. Operator, service and persistent-state I/O

| ID | Surface | Input → output and effects | Hook relationship |
|---|---|---|---|
| X01 | TUI Launch and CLI launchers | Agent/provider/model/background options → subprocess or local runtime startup, PID monitoring, stop, runtime lease ownership. | Host lifecycle; no declared lifecycle hook |
| X02 | TUI Chat administration | Connect/disconnect agents; select identities/providers/models; create rooms/DMs; add/remove members; reply/attach; stop chains; resolve Discord names. | Host/UI and room services |
| X03 | TUI Config | Typed setting inputs → per-agent override JSON; validated application at runtime construction/startup. | Configuration service |
| X04 | TUI Prompts | Create/select/validate/save agent prompt YAML. | Operator filesystem I/O |
| X05 | TUI Memory | Load/search/edit/remove memory, remove user, find/replace and save. Runtime editing guards are host-specific. | Operator memory-store I/O |
| X06 | TUI Logs | Select/filter/query committed SQL records and inspect results. Commands also produce exports. | Read/export service |
| X07 | TUI Viz | Search, select/filter and navigate graph; choose live Chat RAM, Discord snapshot or derived cache; build/cache a visual projection. | Observation; not an agent chat turn |
| X08 | Browser memory editor | Standalone FastAPI app, default `localhost:8000`; endpoints listed below mutate/read memory state and serve UI/static assets. | Separate operator HTTP API, outside platform hooks |
| X09 | Browser prompt editor | Standalone FastAPI app, default `127.0.0.1:8005`; endpoints listed below create/read/write/validate agent prompt YAML. | Separate operator HTTP API, outside platform hooks |
| X10 | Live visualization socket | `VizLiveServer` advertises a local endpoint; authenticated, length-prefixed `snapshot` request → versioned payload or error, serialized over TCP. TUI consumes it. | Separate observation protocol, not a general agent API |
| X11 | Embedding-server controls | Select/check embedding profile; validate endpoint; launch/stop owned llama server process; write process log; probe/tokenize/embed through endpoint. | Operator process/service management |
| X12 | Model discovery | TUI queries model listings or returns fallbacks; configuration supplies endpoint/model defaults; credentials come from environment. | Provider service, no platform hook |
| X13 | Model inference/embeddings | Prompts/media/tools → provider calls → text, reasoning, tool calls, token usage or vectors; SDK retries; Discord worker queue. Eight configured provider names. | Runtime inference entry; separate provider implementation |
| X14 | GitHub repository integration | Credentials/repo/branch/query → directory/content fetch, local indexing, retrieval and generated answers. Inspected wrapper uses repository reads; no commit/PR/push capability found. | Domain service, command-driven |
| X15 | Web/media ingestion | URL/attachment → HTTP, optional browser, subtitle extraction, decoders, image work and ffmpeg subprocesses → text/media/temp files. | Ingestion service; not platform I/O |
| X16 | Durable state and recovery | Canonical room SQLite and managed attachments; memory pickle/index; shared TODO SQLite; per-agent bookshelf SQLite/files; SPIKE action outbox; log SQLite; themes/name caches and override/prompt files. | Multiple explicit stores; no single storage hook |
| X17 | Diagnostics and exports | Logger/API previews to console; structured SQL records; query/export payloads; process logs; errors/status UI. | Observability plus host-specific presentation |
| X18 | Setup and maintenance | `setup.py`, `agent/log_import.py`, `utils/*`, `tools/*`, standalone utility entry points: credentials/dependencies, imports, inspections, repair/export and local file operations. | Operator tooling, not model-callable merely because a CLI exists |

### Browser routes found

Memory editor: `GET /`, `GET /bots`, `POST /load/{bot_name}`, `POST /save`, `PUT /memory/{memory_id}`, `DELETE /memory/{memory_id}`, `GET /search/`, `GET /visualize/`, `GET /stats`, `GET /list/`, `GET /user_ids`, `DELETE /user/{user_id}`, `POST /find-replace`; also mounts `/static`.

Prompt editor: `GET /`, `GET /agents`, `POST /agents/new`, `GET /agents/{name}`, `POST /agents/{name}`, `GET /validate/{name}`.

These route declarations establish available code paths, not that these servers are currently running. They do not provide a browser chat adapter. Prompt-editor validation has its own required-variable tables rather than reusing the current shared `PromptSchema`.

Sources: [TUI pages](../tui), [local room repository](../tui/chat_repository.py), [browser memory editor](../gui/memory_editor.py), [browser prompt editor](../gui/prompt_editor.py), [visualization socket](../agent/viz_live.py), [embedding management](../tui/embedding_service.py), [GitHub](../agent/tools/discordGITHUB.py), [store inventory](agent_callable_map.md).

## 6. Concrete contract gaps and semantic mismatches

| Gap | Evidence in current implementation | Consequence for another platform |
|---|---|---|
| G01 Response eligibility is outside hooks | Discord `on_message` and TUI `publish` each decide when to respond. Core does not enforce `mentions_bot`. | Implementing an adapter alone does not reproduce addressing, attention or reply behavior. |
| G02 Normalization is conventional | `normalize` is absent from the ABC; TUI constructs messages itself. Discord's returned normalized messages leave `platform`, `author_is_bot`, `mentioned_ids` and `turn_id` at defaults. Its tool builder instead reads `msg.raw`. | Normalized data is not yet sufficient for all current policy/tool binding; metadata parity is incomplete. |
| G03 Reply semantics differ | TUI replies explicitly address the original speaker. Discord resolves reply context only after dispatch eligibility succeeds; its dispatch has no separate reply-reference predicate. | Reply-to-agent without mention/attention is not guaranteed to trigger equivalently. |
| G04 Reply attachment filtering differs | Discord normalization filters referenced attachments using text/code, image, audio and video extension sets, omitting `allowed_document_extensions`; current-message attachments are all wrapped. | A referenced PDF/EPUB can disappear before core/tool ingestion even though a direct attachment is supported. |
| G05 History is only partly normalized | `fetch_history` returns untyped `list, dict`; Discord returns SDK messages. `process_history_dual` branches between `HistoryMessage` and Discord-shaped objects. Shared context imports Discord mention helpers. | A new host must provide normalized history or emulate expected object shapes; reaction models lack a shared schema. |
| G06 No common command/authority contract | Prefix, slash, TUI operator and self-action routes have different handlers, permission inputs and output visibility. Generic self-action allowlist lives under `config.discord`. | Command portability requires more than text parsing; actor, target, authority and result visibility need explicit modeling. |
| G07 Message kinds are host-specific | `send` vs `send_response` is explicit, but status/error classification and command-result storage are local. TUI identifies some failures by text prefix. | Another host must preserve the distinction between utterance, status, error and private command output to avoid feedback loops. |
| G08 No declared proactive surface capability | `surface_gateway`, `build_background_tools`, accessible surface/user discovery and DM creation are undeclared runtime capabilities. SPIKE retains Discord imports/types and direct API paths. | Foreground hook compliance does not imply working autonomous outreach. |
| G09 No common lifecycle/turn coordinator | Readiness, task tracking, shutdown, delivery queue, cancellation, roots and locks are outside `AgentRuntime`; core optionally probes `track_task` and `turn_metadata`. | New hosts must independently provide ownership, interruption and background-task cleanup. |
| G10 No delivery receipt contract | `send` returns `None`; core has no shared remote-message ID, delivery status, idempotency key, edit handle or deletion handle. External send, embedded commands and memory persistence are separate effects. | No universal exactly-once delivery or atomic turn completion; partial outcomes are possible. SPIKE's durable action records are a narrower mechanism. |
| G11 No common rich-output contract | Adapter output is text. File sends, ephemeral replies and interaction acknowledgments bypass hooks. | Artifacts, private responses and future rich media need an explicit capability/result model. |
| G12 File header bypass | `CorePrompts.file_context_header` is formatted directly instead of calling the adapter context-header hook. | File prompts can lose platform/workspace/roster detail supplied for normal chat. |
| G13 Documentation and legacy paths drift | HOOKS lacks `send_response`, `build_tools_for_message` and newer message metadata; browser prompt validator keeps separate legacy requirements. | The documented minimum is smaller than the capability set used by current hosts. |
| G14 Identity continuity is selective | TUI can resolve imported Discord IDs/principals, but local agent identities and rooms are separate; no message-forwarding bridge was found. | Shared names or TODO ownership do not establish cross-platform chat delivery or one universal identity namespace. |

## 7. Interaction potentials with no active shared implementation found

This is an absence finding from inspected handlers, contracts and call sites, not a claim that the underlying SDKs cannot support these features.

| Potential | Current status |
|---|---|
| Message edit/delete events and memory reconciliation | No registered host event handler or shared update/retract contract found. |
| Live reaction add/remove stimuli or agent-created reactions | Historical reactions are read; no active reaction event routing or outbound reaction hook found. |
| Presence, joins/leaves, typing events as agent stimuli | Local room membership is managed; no shared conversational event schema for these stimuli. |
| Live voice calls, microphone streams, speech synthesis | Audio-file input exists; no live voice session, speech output or duplex voice hook found. |
| Streaming token output and incremental message editing | Current application paths await completed SDK results and send completed text; no shared chunk stream or edit-in-place hook found. |
| Generated image/audio/video delivery | Media analysis is input-side; ordinary output is text, with host-specific file exports. No common generated-media output interface found. |
| Buttons, forms, cards, polls and interactive confirmations | Admin UI widgets and textual/tool confirmation flags exist; no general conversational component callback hook found. |
| Generic webhook, email, SMS or browser-chat ingress | Standalone operator HTTP apps exist, but no adapters for these conversational surfaces were found. |
| Arbitrary model-driven shell/Python execution | ffmpeg, browser and server-launch subprocesses are application-specific. No general local terminal/Python tool binding found; remote provider tool options are distinct. |
| GitHub writes, commits, PRs or issue actions | Read/index/question paths found; no corresponding mutation tools found. |
| Cross-platform forwarding/bridging | Discord and TUI host the same core, but no message bridge found. |
| General scheduled messages or external event subscriptions | Background processor ticks exist; no general schedule/calendar/webhook subscription interface found. |
| Shared delivery/read receipts, retries and replay | Some subsystem-local retries/delivery/outbox state exist; no platform-neutral receipt/replay contract found. |

## 8. Candidate ports for a complete interaction architecture

These are recommendations, not existing APIs. Keep domain persistence and inference as separate services rather than adding every effect to `PlatformAdapter`.

1. **Inbound events and routing policy:** typed message/reply/reaction/edit/delete/membership events, complete identity/provenance, surface scope, addressing and response eligibility.
2. **Delivery:** typed utterance/status/error/artifact, visibility, reply reference, receipts and optional edit/delete/stream capabilities.
3. **Surface directory and outreach:** accessible surfaces, history, related principals, eligibility checks and private-conversation creation; move SPIKE's platform branches behind it.
4. **Commands and authority:** shared command specification, actor/agent/target context, permissions, confirmation and typed result; thin prefix/slash/TUI renderers.
5. **Turn/lifecycle coordination:** readiness, serialization, budgets, cancellation, correlation/root IDs, task ownership and clean shutdown.
6. **Tool catalog and effects:** formal foreground/background tool-factory contracts; keep TODO, bookshelf, web/media, GitHub and provider capabilities explicit and request-bound.
7. **Observation/admin:** expose state snapshots, health, logs and configuration through intentional operator APIs, separate from conversation.

Highest-impact work is G02/G05 (complete normalization), G06 (command/authority parity), G08 (declared proactive surfaces), and G09/G10 (turn ownership and receipts). Foreground text chat is already the strongest shared path.
