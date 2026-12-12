# defaultMODE hooks

How the framework is wired, where you can plug in, and what each hook is for.

The agent's cognition (memory, the DMN, SPIKE, reflection, the READER) never talks to Discord, a terminal or a browser directly. It talks to a few small interfaces, and each host supplies its own implementation. Build on the framework by implementing or extending those interfaces. You should not need to edit the core.

> Source of truth is the code. Every section names the file it describes. If this document and the code disagree, the code wins, so please fix the document.

---

## 1. The map

```mermaid
flowchart LR
    subgraph Hosts
        D[Discord<br/>discord/discord_bot.py]
        T[ChatEnvironment<br/>tui/chat_environment.py<br/>used by TUI, CLI, web]
    end

    subgraph Seams["Hooks (the seams)"]
        PA[PlatformAdapter<br/>adapters/base.py]
        RT[AgentRuntime<br/>runtime.py]
        SG[SurfaceGateway<br/>interactions.py]
    end

    subgraph Shared["Shared services"]
        TC[TurnCoordinator<br/>turns.py]
        WS[WorkScheduler<br/>scheduling.py]
        DL[deliver + DeliveryLedger<br/>delivery.py]
        CMD[Command catalog<br/>agent_commands.py]
        TF[Tool factory<br/>tools/factory.py]
    end

    subgraph Cognition
        CORE[agent_core<br/>process_message / process_files]
        REF[generate_and_save_thought]
        DMN[DMNProcessor]
        SPK[SpikeProcessor]
        RD[ReadingProcessor]
        SELF[SelfService]
        TH[ThemeWorker]
        MEM[(UserMemoryIndex)]
    end

    D -- normalize --> PA
    T -- normalize --> PA
    D & T -- admit turn --> TC
    TC --> CORE
    CORE -- I/O --> PA
    CORE -- state, LLM, tools --> RT
    CORE --> DL --> PA
    CORE -- spawn --> REF
    RT --> WS
    DMN & RD & SELF & TH & REF -- background slot --> WS
    DMN -- orphan --> SPK
    SPK -- proactive I/O --> SG
    CMD --> RT
    RT --> TF
    CORE & DMN & SPK & RD & REF --> MEM
```

The pieces:

| Piece | File | Answers |
|---|---|---|
| **PlatformAdapter** | [`agent/adapters/base.py`](../agent/adapters/base.py) | *How do I read and write on this platform for this message?* Normalizing, history, sending, typing indicator, formatting. |
| **AgentRuntime** | [`agent/runtime.py`](../agent/runtime.py) | *Who is the agent and what can it do?* Identity, mood, the LLM, tools, memory, background processors, lifecycle. |
| **SurfaceGateway** | [`agent/interactions.py`](../agent/interactions.py) | *Where may the agent speak unprompted?* Used by SPIKE and `summarize`. |
| **TurnCoordinator** | [`agent/turns.py`](../agent/turns.py) | One foreground turn at a time, duplicate suppression, owned tasks, shutdown. |
| **WorkScheduler** | [`agent/scheduling.py`](../agent/scheduling.py) | Foreground before background, one inference at a time, the shared heartbeat. |
| **deliver / DeliveryLedger** | [`agent/delivery.py`](../agent/delivery.py) | Typed output, capability checks, idempotent sends, "uncertain" outcomes. |
| **Command catalog** | [`agent/agent_commands.py`](../agent/agent_commands.py) | One set of `!commands`, one authority policy, run the same way on every host. |
| **Tool factory** | [`agent/tools/factory.py`](../agent/tools/factory.py) | Request-bound TODO and bookshelf tools for foreground turns and for SPIKE. |
| **Progress / observers** | [`agent/interaction_progress.py`](../agent/interaction_progress.py), [`agent/context.py`](../agent/context.py) | Read-only callbacks a UI can attach to watch a turn. |

Value types shared by all of these (no SDK imports) are in [`agent/interactions.py`](../agent/interactions.py) and [`agent/adapters/base.py`](../agent/adapters/base.py) (section 9).

---

## 2. Hosts that exist today

| Host | Runtime object | Adapter for replies | Proactive gateway | Notes |
|---|---|---|---|---|
| **Discord** (`agent/discord/discord_bot.py`) | The `commands.Bot` itself. `setup_bot()` and `__main__` attach the runtime attributes to it. `on_ready` sets `agent_id`, `agent_name` and `identity`. | `DiscordAdapter` ([`adapters/discord_adapter.py`](../agent/adapters/discord_adapter.py)) | `DiscordSurfaces` ([`adapters/discord_surfaces.py`](../agent/adapters/discord_surfaces.py)) | Inference goes through `DiscordAPIWorker` on its own thread, so the gateway loop never blocks. Slash commands use `DiscordInteractionDelivery`. |
| **Rooms**: TUI Chat tab, `dmn` CLI ([`cli/host.py`](../cli/host.py)), web app ([`gui/web_manager.py`](../gui/web_manager.py)) | `TUIRuntime` ([`adapters/tui_runtime.py`](../agent/adapters/tui_runtime.py)) | `RoomAdapter` (in [`tui/chat_environment.py`](../tui/chat_environment.py)), a subclass of `TUIAdapter` | `LocalSurfaces` ([`tui/chat_surfaces.py`](../tui/chat_surfaces.py)) | Several agents and humans share SQLite-backed rooms. Agents can address each other, bounded by chain/depth budgets. |
| **Legacy single chat** (`ChatPage._dispatch` in [`tui/chat_page.py`](../tui/chat_page.py)) | `TUIRuntime` | `TUIAdapter` (callback-based) | none | Calls `process_message` directly with a hand-built `NormalizedMessage`, without a turn coordinator. It is the smallest working example of the core contract. |

Every writable host takes a **`RuntimeLease`** ([`agent/runtime_lease.py`](../agent/runtime_lease.py)) on `cache/<agent>/runtime.lock` before it touches memory. It is an OS-level exclusive lock, so only one process at a time can write an agent's memory. Sleep-time training holds the same lease. Room hosts also lock their room store (`host.lock`).

---

## 3. Foreground flow: a message arrives

This is the path from "someone typed something" to "the agent replied and remembered it". Hook calls are in **bold**.

```
platform event
  │
  ├─ 1. adapter.normalize(raw)                  → NormalizedMessage
  ├─ 2. (optional) bridge.forward(msg)          → mirror to other platforms
  ├─ 3. attention check (host-side, fuzzy)      → bool
  ├─ 4. should_respond(msg, agent_id, attention, enabled)
  ├─ 5. async with runtime.turns.turn(msg.id, metadata) as admitted:
  │        └─ WorkScheduler.foreground()  (background work pauses)
  └─ 6. agent_core.process_message(msg, adapter, runtime, memory_index,
                                    prompt_formats, system_prompts)
```

### 3.1 Host side (steps 1–5)

1. **Normalize.** `PlatformAdapter.normalize(raw, **kwargs)` turns the platform object into a `NormalizedMessage`. This is where the platform's mention tokens, reply chains, attachments and identities get resolved:
   - The agent's own mention is stripped from `content`.
   - A reply is resolved one level deep into `reply_to`, and the content is rewritten as `[@a replying to @b's message: …]\n\n@a: …` so the model can see the thread.
   - `actor` is an `Identity` carrying `permissions` (`admin`, `manager`, `manage_messages`). Authority comes from here and nowhere else.
   - `targets` lists the identities mentioned or replied to. Tools use them to resolve "@alice".
   - Attachments become `NormalizedAttachment`s with a lazy `read()`.
2. **Bridge (opt-in).** If the host has an `InteractionBridge` attached, it forwards the normalized utterance along configured routes (section 7.4).
3. **Attention.** Attention is host-side evidence. Hosts call `dmn.attention.check_attention_triggers_fuzzy(text, system_prompts['attention_triggers'], memory_index=…, user_id=…)` for unaddressed human messages when `runtime.attention_enabled` is on.
4. **Addressing policy.** `interactions.should_respond(message, agent_id, *, attention, enabled)` is the single rule both hosts use:
   - never respond to the agent's own messages, or when `enabled` is false;
   - respond if the message mentions the agent, lists the agent in `mentioned_ids`, or replies to one of the agent's **utterances** (a reply to a status or error line does not count);
   - otherwise respond only to a **human** in a DM, or to a human when `attention` is true.
5. **Admit the turn.** `runtime.turns.turn(message_id, metadata)` (`TurnCoordinator.turn`) is an async context manager that yields `admitted: bool`:
   - Turns are serialized per agent by a lock, and the scheduler marks them as foreground, so DMN, READER and themes wait.
   - `False` means the coordinator is closing or this `message_id` already completed. Return quietly in that case.
   - It raises `TurnBusy` when `max_pending_turns` is exceeded and `TimeoutError` when `turn_timeout_seconds` (default `None`) expires.
   - `metadata` (platform, channel_id, turn_id, source_message_id, root_id…) becomes `runtime.turns.metadata` for the duration of the turn. Every log line and inference call inherits it.

The `ChatEnvironment` adds room semantics on top: one queued delivery per (message, agent), per-root chain and depth budgets (`tui.max_chain_turns`, `tui.max_chain_depth`), `/stop`, and a per-session lock. Agent-to-agent `@handle !command` lines run as self-actions instead of chat.

### 3.2 Core side: `process_message` (step 6)

In [`agent/agent_core.py`](../agent/agent_core.py). It is decorated with `@reported_turn`, so if `runtime.on_progress` is set, progress events start flowing (section 8.1).

| # | What happens | Hook used |
|---|---|---|
| a | Bail if `runtime.processing_enabled` is false (the kill switch). | runtime |
| b | If the message or its reply has supported attachments, hand off to `process_files` (3.3) and stop. | — |
| c | `adapter.sanitize_content(msg.content, msg)` converts platform markup (e.g. `<@123>`) to readable text. | adapter |
| d | In parallel: `adapter.fetch_history(channel_id, max_history, skip_id=msg.id)`, `memory_index.search_async(query, k, user_id=… only in DMs)`, and `scrape_webpage(url)` for each URL. | adapter, memory |
| e | `process_history_dual` formats the history. `rerank_if_enabled(runtime, …)` runs hippocampus reranking, with the threshold shaped by `runtime.amygdala_response`, then calls `runtime.on_memories_recalled` if set. | runtime |
| f | Assemble the context: **`adapter.format_context_header(msg)`**, then the memory block, web content, the `<conversation>` block, then the relational-self context (`self_context(runtime, …)`). | adapter, `runtime.self_service` |
| g | Pick `prompt_formats['introduction']` on a first interaction, otherwise `['chat_with_memory']`. Render with `{assembled_context}`, `{user_name}`, `{user_message}`. The system prompt is `system_prompts['default_chat']` with `{amygdala_response}` and `{themes}` substituted. | — |
| h | Inside `async with adapter.thinking(channel_id)`: call `runtime.build_tools_for_message(msg)`, then `runtime.call_api(user_content, system_prompt, temperature=amygdala/100, image_paths, tools…)`. Thinking traces are split off and stored as memories, and the response is cleaned. | adapter, runtime |
| i | `adapter.format_response(response, msg)` (e.g. `@name` becomes `<@id>`), then `deliver(runtime, adapter, Output(..., idempotency_key='{platform}:{channel}:{msg}:{agent}:response'))`. | adapter, delivery |
| j | `runtime.spike_processor.log_engagement(channel_id)` records that this surface is active, which makes it a SPIKE candidate. | runtime |
| k | `adapter.invoke_embedded_commands(response, msg)` runs whitelisted `!command` lines the model wrote (section 6.3). | adapter |
| l | Write the memory with `PROMPTS.channel_memory` or `PROMPTS.dm_memory` under `msg.author_id`. | memory |
| m | Spawn `generate_and_save_thought(...)` as an owned background task (`coordinator_for(runtime).track_task`). | runtime |
| n | Log `chat_interaction`. On failure, deliver `Output(kind='error')` and log `chat_error`. A `DeliveryUncertain` is logged as `delivery_uncertain` and **not** retried. | logger |

### 3.3 `process_files`

Same signature plus `user_message` and `attachments`. It sorts each attachment by extension and content type into image, audio, video, document or text:

- Images over 1 MB are thumbnailed to 512 px. Audio is converted to 16 kHz mono WAV and video to frames (both with `ffmpeg`, capped by `files.audio_max_seconds` / `video_max_seconds` / `video_frame_rate`).
- Documents are decoded by `anyDOCER.decode_bytes`. Documents and text then go through `prepare_attachment_text` (chronpression if enabled).
- History is fetched at `minimal_history` depth.

The prompt pair is chosen by media mix:

| Media | prompt_formats | system_prompts |
|---|---|---|
| more than one kind | `analyze_combined` | `combined_analysis` |
| images | `analyze_image` | `image_analysis` |
| audio | `analyze_audio` (built-in fallback) | `audio_analysis` → `combined_analysis` |
| video | `analyze_video` (built-in fallback) | `video_analysis` → `combined_analysis` |
| text / docs | `analyze_file` | `file_analysis` |

After delivery it writes a `file_memory` ("Grokking …") and spawns a reflection. The reflection gets the file context and media paths, and a cleanup callback deletes the temp files when it finishes.

Per-file problems (oversize, unreadable, unsupported) go out through plain **`adapter.send()`**. They are status lines, not utterances.

### 3.4 Reflection: `generate_and_save_thought`

It is decorated with `@background_work()`, so it queues behind any foreground turn. It renders `prompt_formats['generate_thought']` (`{user_name}`, `{memory_text}`, `{timestamp}`, `{conversation_context}`) with `system_prompts['thought_generation']`, calls `runtime.call_api`, and stores `"Reflections on interactions with @user (HH:MM [DD/MM/YY]):\n …"` under the same user. It logs `thought_generation`.

> **The memory string templates (`CorePrompts` in `agent_core.py`) are a schema.** Their `@name in … (HH:MM [DD/MM/YY])` headers are parsed by regex elsewhere (temporal parsing, `user_names.indexed_user_names`, the visualizers). Treat any change to them as a migration.

---

## 4. Background flow: the agent thinking on its own

Every background job goes through the runtime's `WorkScheduler` (`scheduler_for(runtime)`). Its rules:

- **Foreground first.** While any foreground turn is queued or active, new background work waits (`interactions.pause_background_during_foreground`, default on). An inference that is already running is never interrupted.
- **One inference at a time per runtime.** `scheduler.inference()` is a FIFO with foreground tickets first. `observed_inference(runtime, kwargs)` wraps every `call_api` and logs `inference_queued`, `inference_started`, `inference_waiting` / `inference_running` (every `inference_log_interval_seconds`), `inference_error` and `inference_finished` with `component='inference'`. Prompts are never logged here.
- **One shared heartbeat.** `scheduler.periodic_ticks(interval, offbeat_of=None)` yields phase-aligned ticks. The DMN sets the beat, and READER runs on the off-beat, halfway between DMN ticks. Missed beats are skipped, never replayed.
- **`@background_work(runtime_attribute)`** marks a coroutine as one background episode. Nested calls in the same task (DMN → SPIKE → reflection) reuse the slot instead of deadlocking.

| Processor | File | Started by | What it does each cycle | Runtime hooks it uses |
|---|---|---|---|---|
| **DMNProcessor** | [`dmn/defaultmode.py`](../agent/dmn/defaultmode.py) | `start()` / `stop()`, via `runtime.set_background('dmn', on)` | Picks a seed memory weighted by TF, searches for related memories, prunes overlapping terms, generates a thought, stores it, thins neighbour postings, and evicts memories whose TF reached zero. **Orphan** seeds (nothing related) go to SPIKE. | `processing_enabled`, `resolve_user`, `call_api` (with `api_type_override` / `model_override` from `dmn.dmn_api_type` / `dmn_model`), `update_api_temperature`, `update_api_top_p`, writes `amygdala_response`, `spike_processor`, `self_service`, `agent_id` |
| **SpikeProcessor** | [`dmn/spike.py`](../agent/dmn/spike.py) | `initialize()`. Called by DMN through `handle_orphaned_memory(...)`. `enabled` is toggled by `!spike`. | Finds recently engaged surfaces, compresses their recent history, scores them against the orphan, then gives the model tools: `spike_reach_channel`, `spike_message_user`, `spike_search_user_memories`, `spike_choose_silence`, plus the domain tools from `build_background_tools`. Returns an outcome (`grounded`, `release_recommended`, `reflection_memory`) that DMN uses to dissolve or replace the seed. | `surface_gateway` (via `adapters.surfaces.gateway_for`), `build_background_tools(related)`, `call_api`, `agent_id` |
| **ReadingProcessor** (READER) | [`tools/bookshelf/reading.py`](../agent/tools/bookshelf/reading.py) | `start()` / `stop()`, via `runtime.set_background('reader', on)` | Chooses a book (as a tool call), reads the next span, and writes reading memories under the agent's own id. See `docs/bookshelf.md`. | `processing_enabled`, `call_api` (with `reading.reader_api_type` / `reader_model`), `agent_id`, `agent_name`, `amygdala_response` |
| **SelfService** | [`tools/selves/service.py`](../agent/tools/selves/service.py) | `start()` / `stop()` | Relational "self" documents per person. DMN calls `prepare(thought)` and then `enqueue(...)`. The core reads `self_context(runtime, uids)` into every prompt. | `settings.self_consolidation`, `cache`, `resolve_user`, `identity_for_participant` (rooms), `call_api` |
| **ThemeWorker** | [`themer/background.py`](../agent/themer/background.py) | `start_theme_worker(runtime, memory_index)` | Refreshes the theme snapshot that fills `{themes}`. It runs only when no foreground turn or inference is active and at most one other background job is running. Prompt building only reads the last published snapshot. | `settings.attention.theme_*`, `processing_enabled`, scheduler state |

`runtime.processing_enabled = False` (`!kill`) stops foreground turns and is checked by DMN and READER between cycles. `!resume` turns it back on.

---

## 5. Delivery: getting text out

### 5.1 `Output` → `deliver()` → `DeliveryReceipt`

```python
from interactions import Output
from delivery import deliver

receipt = await deliver(runtime, adapter, Output(
    channel_id, text,
    kind='utterance',          # 'utterance' | 'status' | 'error' | 'command' | 'artifact'
    visibility='public',       # 'public' | 'private' (needs recipient_id)
    recipient_id=None,
    reply_to_id=None,
    artifacts=(),              # tuple[Artifact(filename, data, content_type)]
    idempotency_key=None,      # set this for anything that must not be sent twice
    root_id=None, depth=0,     # room reply chains
    source_platform=None, source_message_id=None,   # bridge attribution
))
```

`deliver()`:

1. Checks `adapter.capabilities`. It raises `UnsupportedCapability` for artifacts or private output the adapter doesn't support, so nothing silently falls back to public text.
2. If `runtime.delivery_ledger` exists and the output has a key, **reserves** the key first:
   - a completed duplicate returns the stored receipt;
   - the same key with a different payload raises `ValueError`;
   - a reservation left by a crash or an earlier failed send raises **`DeliveryUncertain`**.
3. Calls `adapter.deliver(output)`, falling back to `send_response` for utterances or `send` for everything else.
4. Records the receipt. If the send raised, the key is marked `uncertain` and `DeliveryUncertain` is raised.

**Uncertain outcomes are never retried automatically.** The platform send and the local SQLite commit can't be atomic, so a human decides. The ledger stores keys, fingerprints and receipts only, never message bodies.

Idempotency keys in use: `{platform}:{channel}:{msg}:{agent}:response`, `discord:{msg}:command:{name}`, `discord:interaction:{id}`, `discord:{msg}:self:{i}:{name}`, `bridge:{src_platform}:{src_channel}:{msg}:{dst_platform}:{dst_surface}`.

### 5.2 `kind` matters

Local rooms treat `status`, `error` and `command` as non-stimulating lines: they are stored as status rows, and no agent replies to them. Only `utterance` is published as speech that other agents may answer. Discord sends all kinds as messages. Errors go out as `kind='error'`, so nothing has to parse an "Error:" prefix.

### 5.3 Capabilities

`Capabilities(artifacts, private_delivery, delivery_ids, edit, delete, streaming, reactions, components, voice)`. All default to `False`.

| | artifacts | private | delivery_ids | edit | delete |
|---|---|---|---|---|---|
| `PlatformAdapter` default / `TUIAdapter` | – | – | – | – | – |
| `DiscordAdapter` | ✓ | ✓ | ✓ | ✓ | ✓ |
| `DiscordInteractionDelivery` | ✓ | ✓ | ✓ | – | – |
| `RoomAdapter`, `LocalSurfaces` | ✓ | ✓ | ✓ | – | – |

Streaming, reactions, components and voice are declared but no adapter implements them yet. Only advertise a capability you actually implement.

---

## 6. Commands

### 6.1 One catalog, one policy

[`agent/agent_commands.py`](../agent/agent_commands.py):

- `COMMANDS`: the full set of names (`help`, `persona`, `think`, `attention`, `mentions`, `reranking`, `spike`, `kill`, `resume`, `dmn`, `reader`, `add_memory`, `clear_memories`, `search_memories`, `summarize`, `get_logs`, `todo`, `goal`, `todont`, `clear_todos`, `index_repo`, `ask_repo`, `repo_file_chat`).
- `command_allowed(request, settings.commands) -> bool`: the authority check.
- `execute_command(runtime, request) -> CommandResult`: does the work and returns `CommandResult(text, artifacts, visibility)`. It never sends anything itself. The host renders the result.

A host builds a `CommandRequest`:

```python
CommandRequest(name, arguments, actor: Identity, agent: Identity, surface: SurfaceRef,
               targets=(), self_action=False, operator=False, source='command')
```

Authority rules, in order:

1. The name must be in `COMMANDS`.
2. `self_action` or a bot actor can run only names in `commands.bot_action_commands`. A model can never borrow its host account's admin rights.
3. `operator=True` (the local terminal user in rooms) can run anything.
4. `help` and the TODO commands are always allowed. TODO ownership and sharing are enforced by the TODO service.
5. `ask_repo` needs a DM or the `admin` / `manage_messages` permission.
6. `general_commands`: anyone. `system_commands`: `admin`. `management_commands`: `admin` or `manager`.

The command sets live in `BotConfig.commands` (`CommandConfig` in [`agent/bot_config.py`](../agent/bot_config.py)) and can be overridden per agent.

### 6.2 How each host reaches it

- **Discord prefix commands** (`!persona 40`): `on_message` finds `ctx.command`, admits a turn, and `bot.invoke(ctx)` runs `_dispatch_ctx`, which calls `execute_command` and then delivers `kind='command'`. A private result goes to the author.
- **Discord slash commands**: `_dispatch_interaction` admits a turn keyed `interaction:{id}` and delivers privately through `DiscordInteractionDelivery`. Commands without a hand-written slash definition get a generic `/<name> arguments:` registration automatically.
- **Rooms**: a human line starting with `/` (or `@handle !cmd`) goes to `tui.chat_commands.route_command` with `operator=True`. Results go to `command_results` and are kept out of shared history. `//text` sends a literal slash.

### 6.3 Self-actions (the model running commands)

After a reply is delivered, `adapter.invoke_embedded_commands(response, msg)` runs. `interactions.embedded_commands(response, allowed)` yields lines that start with `!` and whose first word is in `bot_action_commands`. Each one runs as `CommandRequest(..., actor=agent, agent=agent, self_action=True)`. On Discord the result is delivered as `kind='command'`. In rooms it goes through `chat_commands.execute_command(..., self_action=True)`. The base adapter does nothing here, so a new platform has self-actions off until it opts in.

---

## 7. Tools, identity and bridging

### 7.1 Request-bound tools

The core calls `runtime.build_tools_for_message(msg)` (sync or async) for every foreground model call and passes the result as `tools=bundle.specs, tool_runtime=bundle.runtime, auto_execute_tools=True`. If the method is missing or returns `None`, the turn runs without tools.

`tools.factory.foreground_tools(runtime, msg)` builds:

- **TODO tools** (if `runtime.todo_service`), bound to a `TodoRequestContext` with actor = `msg.actor`, the known targets (mentions plus the reply author), the surface, and whether the actor is a manager;
- **Bookshelf tools** (if `runtime.bookshelf_service`), with any `.pdf` / `.epub` attachments under `bookshelf.max_file_bytes` preloaded.

`tools.factory.background_tools(runtime, related)` builds the same domain tools for SPIKE, with the agent as actor and `related` (identities the gateway says are relevant) as targets.

An `AgentToolBundle(specs: list[ToolSpec], runtime: dict[name, async callable])` lives in [`agent/tools/bundle.py`](../agent/tools/bundle.py). `merge_tool_bundles(*bundles)` **rejects duplicate tool names**, because the names are what the model sees. To add a tool family, write a `build_<x>_tool_bundle(...)` and merge it in the factory.

### 7.2 Identity

`Identity(id, name, platform, is_bot, principal_key, aliases, permissions)`. `identity.key` is `principal_key` or `"{platform}:{id}"`.

- **Memory ownership is per platform id** (`msg.author_id`). A Discord user and a TUI user are different memory owners.
- `interactions.principal_aliases` (config) can link principal keys **for authorization only**, e.g. so TODO ownership spans platforms. It does not merge memories. Keys must be namespaced, and cycles are rejected (`canonical_key`).
- `turns.identity_for(runtime)` returns `runtime.identity` or derives one from `agent_id`.

### 7.3 SurfaceGateway (proactive I/O)

Used when the agent starts the conversation (SPIKE) or reads a channel other than the current one (`summarize`). No SDK objects cross this port.

```python
class SurfaceGateway(Protocol):
    def surface(self, surface_id) -> SurfaceRef | None          # None = not allowed / not found
    async def history(self, surface, limit) -> list[str]        # "@name: text", oldest→newest, agent's own lines excluded
    async def normalized_history(self, surface, limit) -> (list[HistoryMessage], dict)
    async def related_users(self, source_user_id, memory) -> dict[id, Identity]
    async def send(self, surface, content) -> DeliveryReceipt
    async def message_user(self, user: Identity, content) -> DeliveryReceipt   # private outreach, humans only
    def format_response(self, surface, content) -> str
    def thinking(self, surface)                                  # async context manager
```

Implementations check access again at send time: Discord checks channel permissions, rooms check membership. Get the gateway with `adapters.surfaces.gateway_for(runtime)`. A host without one fails with `UnsupportedCapability`, except a Discord-shaped host (one with `get_channel`), which gets `DiscordSurfaces` attached lazily. `summarize` also calls `runtime.can_read_surface(actor, surface)`, because the *requester* has to be allowed to read the target too, not just the agent.

### 7.4 Bridge (opt-in mirroring)

`InteractionBridge(settings.interactions.bridge_routes)` in [`agent/bridge.py`](../agent/bridge.py). Hosts register with `bot.attach_bridge(bridge)` or `environment.attach_bridge(bridge, profile)`. `forward(msg)` copies **utterances** along matching routes as `[name via platform]\n text`, under a `bridge:` idempotency key, and records the origin so a mirrored message is never forwarded back. Requirements: destination transports must support `delivery_ids` and have a `delivery_ledger`. DMs and agent messages are skipped unless the route sets `include_private` / `include_agents`. There are no default routes, and the bridge runs inside one process only.

```json
{ "interactions": { "bridge_routes": [{
    "source_platform": "discord", "source_surface": "123456789",
    "target_platform": "tui", "target_surface": "tui:room:example",
    "include_private": false, "include_agents": false }] } }
```

---

## 8. Observation hooks (read-only)

These let a UI watch the agent. They never change what happens: exceptions inside them are swallowed.

### 8.1 Progress events

[`agent/interaction_progress.py`](../agent/interaction_progress.py). Set **`runtime.on_progress = callback`**. `process_message` and `process_files` are `@reported_turn`, so while one runs, the callback receives `ProgressEvent(event='start'|'end', id, phase, subject, current, total, outcome, context)`.

Phases emitted today: `preparing` (whole turn, plus audio/video conversion), `remembering` (search, rerank), `reading` (web pages, attachments), `updating` (memory write), `thinking` / `retrying` (inference, in `api_client.py`), `tool` (each tool call), `compressing` (chronpression). `context` carries whitelisted correlation fields from `runtime.turn_metadata`: flow, turn_id, channel_id, root_id, source_message_id, operation_id, request_id.

To emit your own phases, use `with activity('phase', subject):`, `await step('phase', coro)` or `@progress_phase('phase')`. With no observer attached they do nothing. To observe outside a turn, wrap the code in `with observing(callback, context):`, as `cli/observations.observe_api` does.

### 8.2 Other observers

| Hook | Set on | Called with | Used by |
|---|---|---|---|
| `on_memories_recalled` | runtime | `tuple(memories)` after rerank, each turn | CLI recall display |
| `logger.log(dict)` | runtime | every structured event. Wrap the logger to tap `component='inference'` events. | `cli/observations.ObservedLogger` |
| `ChatEnvironment(on_event=...)` | environment | room events: utterances, status, `membership`, `command_result` | TUI, CLI and web renderers |
| `VizLiveServer` | Discord `__main__` | localhost snapshot of memory, runtime state and themes | viz tabs |

### 8.3 Log events written by the core

`chat_interaction`, `chat_error`, `media_received`, `file_analysis`, `thought_generation`, `delivery`, `delivery_uncertain`, plus `inference_*` from the scheduler and `tui_command` from rooms. All of them are merged with `runtime.turns.metadata`. They land in `cache/<agent>/logs/` as JSONL and SQLite.

---

## 9. Reference

### 9.1 `NormalizedMessage` (adapters/base.py)

| Field | Meaning |
|---|---|
| `id`, `content` | Platform message id. Content is already mention-stripped and reply-augmented. |
| `author_id`, `author_name`, `author_is_bot` | Memory owner id, display name, and whether the author is a bot. |
| `channel_id`, `channel_name`, `guild_name`, `workspace_id`, `is_dm` | Where it was said. `guild_name` is `None` for DMs or platforms without guilds. |
| `mentions_bot`, `mentioned_ids` | Addressing evidence for `should_respond`. |
| `attachments: list[NormalizedAttachment]` | `filename`, `content_type`, `size`, `source_url`, `await read()`. |
| `reply_to: NormalizedMessage \| None` | One level deep. Its `kind` decides whether replying to it addresses the agent. |
| `actor: Identity`, `targets: list[Identity]` | Authority and tool targets. |
| `platform`, `turn_id`, `root_id`, `created_at`, `kind` | Correlation. `kind` is `'utterance'` or `'status'`. |
| `source_platform`, `source_message_id` | Set on bridged copies. |
| `raw` | The original SDK object. Only the adapter that created it may use it. |

`HistoryMessage(id, content, author_name, created_at, author_id, reactions, mentions)`: what `fetch_history` returns, **newest first**, already sanitized.

### 9.2 `PlatformAdapter` (adapters/base.py)

| Method | Required | Contract |
|---|---|---|
| `capabilities` | class attr | What `deliver` supports (5.3). |
| `normalize(raw, **kw)` | default accepts an already normalized message | Raw platform event → `NormalizedMessage`. |
| `send(channel_id, text)` | **abstract** | Plain status/progress text. Split it if the platform needs that. |
| `send_response(channel_id, text)` | default → `send` | An utterance. Override where utterances and status lines differ. |
| `deliver(output) -> DeliveryReceipt` | default: public text only | Typed delivery. Override for private messages, artifacts, real message ids, replies. |
| `edit_delivery(receipt, text)`, `delete_delivery(receipt)` | default raises | Optional. |
| `thinking(channel_id)` | **abstract** | Async context manager wrapped around inference (typing indicator, spinner, or nothing). |
| `fetch_history(channel_id, limit, skip_id)` | **abstract** | `(list[HistoryMessage], reactions_map)`, newest first, triggering message excluded. Return `([], {})` if there is no history. |
| `format_context_header(msg)` | **abstract** | First line(s) of every prompt, e.g. `Current Discord server: X, channel: #y\n`. |
| `format_response(response, msg)` | **abstract** | Model text → platform text (mentions, escaping). |
| `sanitize_content(content, msg)` | **abstract** | Platform markup → readable text before it reaches the model. Applied to user content and the assembled context. |
| `invoke_embedded_commands(response, msg)` | default no-op | Opt in to self-actions (6.3). |

### 9.3 `AgentRuntime` (runtime.py)

The protocol declares the members below. Members marked *de facto* are read by shared code through `getattr` with a fallback. They are not in the `Protocol`, but you need them for the matching feature.

**Identity and state**

| Member | Purpose |
|---|---|
| `agent_id: str` | Stable id. It is the memory owner for the agent's own thoughts and readings. Discord: the bot user id. Rooms: `tui:agent:<uuid5(name)>`. |
| `agent_name: str` | Used in memory strings (`@{agent_name}: …`). |
| `identity: Identity` | The agent as a principal (`turns.identity_for` derives one if missing). |
| `processing_enabled` + `set_processing_enabled(bool)` | Kill switch. |
| `amygdala_response: int` (0–100, settable) | Mood. Drives temperature (`/100`), rerank bandwidth and `{amygdala_response}` in prompts. DMN writes it back. |
| `settings` | This agent's `BotConfig` (section 10). |
| `logger` | `BotLogger` (has `.log(dict)`), or a stdlib logger. |
| *de facto* `attention_enabled`, `mentions_enabled` | Toggled by commands. Read by hosts and formatters. |
| *de facto* `turn_metadata` | Correlation dict used for progress context. `TUIRuntime` exposes it as a property over the coordinator's metadata. |

**Inference**

| Member | Purpose |
|---|---|
| `async call_api(**kwargs) -> str` | One LLM call. Main kwargs: `user_content`, `system_prompt`, `temperature`, `image_paths`, `audio_paths`, `tools`, `tool_runtime`, `auto_execute_tools`, `api_type_override`, `model_override`, `log_context`, `supplemental_system_context` (deliberately system-role content only, never the conversation). Implementations should merge `turns.metadata` into `log_context` and wrap the call in `scheduling.observed_inference(self, kwargs)`. Both shipped runtimes do. |
| `update_api_temperature(t)`, `update_api_top_p(p)` | Called by DMN and `!persona`. |
| `update_api_thinking(value) -> ReasoningConfig` | `!think`: `default`, `none`, a level, or a token budget. |
| *de facto* `api` or `_api.api` | Read for the current provider, model and reasoning state (`!think` with no args, inference logs). |

**Coordination and lifecycle**

| Member | Purpose |
|---|---|
| `turns: TurnCoordinator` | Created lazily by `turns.coordinator_for(runtime)` from `settings.interactions` if missing. |
| *de facto* `work_scheduler` | Created lazily by `scheduling.scheduler_for(runtime)`. |
| `track_task(task)` | Owns a task, so `close()` cancels and drains it. |
| `async set_background(which, enabled)` | `which` ∈ `{'dmn', 'reader'}`. |
| `async close()` | Stop the theme worker, self service and processors, then close the coordinator, cancelling owned tasks. |
| *de facto* `delivery_ledger` | Enables idempotent delivery. Discord: `logs/<agent>/deliveries.sqlite3`. Rooms: one per agent next to the room store. |

**Memory, users, tools, subsystems**

| Member | Purpose |
|---|---|
| `memory_index` | `UserMemoryIndex`: `search_async`, `add_memory_async`, `user_memories`, `memories`, `clear_user_memories`, `term_bags`, `close`. |
| `async resolve_user(user_id) -> str` | Stored id → display name. Must not raise. Fall back to something like `User(id)`. |
| `build_tools_for_message(msg)` | Foreground tool bundle (7.1). |
| `build_background_tools(related)` | SPIKE tool bundle. |
| `can_read_surface(actor, surface) -> bool` | Requester-side access check for cross-surface reads. |
| `surface_gateway` | Proactive port (7.3). |
| `spike_processor` | `SpikeProcessor` or `None`. The core calls `.log_engagement(channel_id)` after each reply. |
| `self_service` | `SelfService` or `None`. Optional: the core skips it when absent. |
| *de facto* `dmn_processor`, `reading_processor`, `todo_service`, `bookshelf_service`, `reader_id`, `cache` (`CacheManager`), `prompt_formats`, `system_prompts`, `github_repo`, `repo_index`, `theme_worker`, `user_names` | Read by commands, the tool factory, file processing and processors when the feature is used. |
| *de facto* `on_progress`, `on_memories_recalled` | Observers (section 8). |
| *rooms only* `environment`, `identity_for_participant(id)`, `principal(id)` | Map room participants to identities and TODO principals. |

### 9.4 Prompt keys the core reads

`prompt_formats`: `introduction`, `chat_with_memory`, `generate_thought`, `analyze_image`, `analyze_file`, `analyze_combined`, `analyze_audio`, `analyze_video`, `summarize_channel`, `ask_repo`, `repo_file_chat`, `generate_dmn_thought`.

`system_prompts`: `default_chat`, `thought_generation`, `image_analysis`, `file_analysis`, `combined_analysis`, `audio_analysis`, `video_analysis`, `channel_summarization`, `ask_repo`, `repo_file_chat`, `attention_triggers` (a list).

Two placeholders are substituted with `.replace` in system prompts: `{amygdala_response}` and `{themes}`. DMN, SPIKE, READER and self-consolidation read further keys and YAML action files. See [prompting.md](prompting.md), [defaultmode.md](defaultmode.md), [spike.md](spike.md) and [bookshelf.md](bookshelf.md).

---

## 10. Configuration that shapes the hooks

Per-agent `BotConfig` ([`agent/bot_config.py`](../agent/bot_config.py)), reached as `runtime.settings`:

| Section | Keys relevant here |
|---|---|
| `interactions` | `completed_turns` (dedup memory, 2048), `max_pending_turns` (64), `turn_timeout_seconds` (`null` = let inference finish), `pause_background_during_foreground` (true), `inference_log_interval_seconds` (30), `principal_aliases`, `bridge_routes` |
| `commands` | `system_commands`, `management_commands`, `general_commands`, `bot_action_commands` |
| `tui` | `max_chain_turns` (12), `max_chain_depth` (8), `max_pending_turns`, `turn_timeout_seconds`, `max_attachment_bytes` |
| `discord` | `bot_manager_role` (→ `manager` permission), slash sync options |
| `conversation`, `persona`, `search`, `files` | History depth, truncation, memory capacity, reranking, attachment rules |
| `dmn`, `spike`, `reading`, `bookshelf`, `todo`, `self_consolidation`, `attention` | Per-subsystem switches, models and cadences |

**Config scoping:** `agent_core`, `context` and several processors read the module-level `bot_config.config`. A process hosting several agents (rooms) must run each agent's work inside `with config_scope(runtime.settings):`. `ChatEnvironment`, `TUIRuntime.call_api`, `set_background` and `initialize_processors` already do this. Discord runs one agent per process, so it doesn't need to.

---

## 11. Building on the framework

### 11.1 Add a platform (the usual case)

Write an adapter and a host loop. Reuse an existing runtime or write one.

```python
# my_platform_adapter.py
from contextlib import asynccontextmanager
from adapters.base import PlatformAdapter, NormalizedMessage, HistoryMessage
from interactions import Capabilities, DeliveryReceipt, Identity, Output

class MyAdapter(PlatformAdapter):
    capabilities = Capabilities(delivery_ids=True)      # only what you really support

    def __init__(self, client):
        self.client = client

    async def normalize(self, raw, **_):
        actor = Identity(str(raw.user.id), raw.user.name, 'myplat', raw.user.is_bot,
                         permissions=frozenset({'admin'} if raw.user.is_owner else ()))
        return NormalizedMessage(
            id=str(raw.id), content=raw.text, author_id=actor.id, author_name=actor.name,
            channel_id=str(raw.room.id), channel_name=raw.room.name, guild_name=None,
            is_dm=raw.room.is_private, mentions_bot=raw.mentions_me, author_is_bot=actor.is_bot,
            actor=actor, platform='myplat', root_id=str(raw.id), created_at=raw.time)

    async def send(self, channel_id, text):
        await self.client.post(channel_id, text)

    async def deliver(self, output: Output) -> DeliveryReceipt:
        if output.visibility != 'public' or output.artifacts:
            return await super().deliver(output)          # raises UnsupportedCapability
        sent = await self.client.post(output.channel_id, output.text)
        return DeliveryReceipt(output.channel_id, (str(sent.id),),
                               idempotency_key=output.idempotency_key, platform='myplat')

    @asynccontextmanager
    async def thinking(self, channel_id):
        yield

    async def fetch_history(self, channel_id, limit, skip_id=None):
        rows = await self.client.history(channel_id, limit)          # newest first
        return [HistoryMessage(str(r.id), r.text, r.user.name, r.time, str(r.user.id))
                for r in rows if str(r.id) != str(skip_id)], {}

    def format_context_header(self, msg):
        return f"Current platform: MyPlatform, channel: #{msg.channel_name}\n"

    def format_response(self, response, msg):
        return response

    def sanitize_content(self, content, msg):
        return content
```

```python
# host loop
from interactions import should_respond, Output
from turns import coordinator_for, TurnBusy
from agent_core import process_message
from bot_config import config_scope

async def on_event(raw):
    msg = await adapter.normalize(raw)
    if not should_respond(msg, runtime.agent_id, attention=False,
                          enabled=runtime.processing_enabled):
        return
    try:
        async with coordinator_for(runtime).turn(msg.id, {
            'platform': msg.platform, 'channel_id': msg.channel_id,
            'turn_id': msg.id, 'source_message_id': msg.id}) as admitted:
            if admitted:
                with config_scope(runtime.settings):
                    await process_message(msg, adapter, runtime, runtime.memory_index,
                                          runtime.prompt_formats, runtime.system_prompts)
    except (TurnBusy, TimeoutError) as exc:
        await adapter.deliver(Output(msg.channel_id, str(exc), kind='status'))
```

For the runtime, `TUIRuntime(agent_name, api_type, model)` already works on any platform. It owns a private `api_client`, the logger, TODO and bookshelf services, and `initialize_processors(memory_index, prompt_formats, system_prompts)` starts themes, selves, SPIKE, DMN and READER. Before calling it, set `runtime.memory_index`, `prompt_formats`, `system_prompts`, `surface_gateway` (your own `SurfaceGateway`, or SPIKE can't reach out), and `delivery_ledger` (optional). Take a `RuntimeLease` first.

Checklist:

- [ ] `normalize` fills `actor` with **real** permissions from authenticated platform state, never from message text.
- [ ] Each `fetch_history` row is newest first and excludes `skip_id`.
- [ ] `capabilities` advertises only what you implement.
- [ ] Add a `SurfaceGateway` if you want SPIKE outreach or `summarize` on your platform.
- [ ] Override `invoke_embedded_commands` if the model should run self-actions there.
- [ ] Call `runtime.close()` and `memory_index.close()` on shutdown, then release the lease.
- [ ] Namespace your ids (`myplat:123`, not `123`) for `author_id`, `channel_id` and `agent_id`. Bare numeric ids are read as legacy Discord ids (section 12).

### 11.2 Add a command

1. Add the name to `COMMANDS` and a branch in `execute_command` that returns a `CommandResult`. Read and write state only through `runtime`.
2. Put the name in the right set in `CommandConfig` (system, management or general), and in `bot_action_commands` if the model may run it.
3. Discord gets a generic slash command automatically. Add a typed `@bot.command` / `@bot.tree.command` in `discord_bot.py` only if you want custom options; route it through `_dispatch_ctx` / `_dispatch_interaction`. Rooms pick the command up with no extra work.

### 11.3 Add a tool the model can call

Write `build_my_tool_bundle(service, context) -> AgentToolBundle` (specs as `api_schema.ToolSpec`, implementations as async callables taking `arguments: dict`). Merge it in `tools.factory.foreground_tools` and/or `background_tools`. Bind identity from the `todo_context(...)`-style request context, not from tool arguments.

### 11.4 Add a background processor

Follow `ReadingProcessor`:

```python
class MyProcessor:
    async def start(self): self.task = asyncio.create_task(self._loop())
    async def stop(self):  ...cancel and await self.task...

    async def _loop(self):
        async for _ in scheduler_for(self.runtime).periodic_ticks(interval, offbeat_of=dmn_tick):
            if self.runtime.processing_enabled:
                await self.once()

    @background_work('runtime')
    async def once(self):
        text = await self.runtime.call_api(..., log_context={'flow': 'my_processor'})
        await self.memory_index.add_memory_async(str(self.runtime.agent_id), text)
```

Hook it into `TUIRuntime.initialize_processors` / `close` and the Discord `__main__` / `_close_interactions`. To make it controllable with `!dmn`-style commands, extend `set_background`.

### 11.5 Watch the agent from a UI

Set `runtime.on_progress`, `runtime.on_memories_recalled`, wrap `runtime.logger`, or pass `on_event` to `ChatEnvironment`. `cli/host.py` and `cli/observations.py` show all four in use.

---

## 12. Gotchas and known rough edges

- **Ids: namespace everything except Discord.** One agent's memory index is shared by every host it runs on, and Discord ids were stored bare (`"123"`) before any other host existed. So a bare, all-digit id is read as a legacy Discord id: `adapters.user_names.discord_user_id`, `TUIRuntime.principal`, `selves.service.owner_key` and `selves.repository` turn it into `discord:<id>`. This is deliberate, since Discord users really do appear in TUI sessions of the same agent. Rooms namespace their ids (`tui:…`), and a new platform must do the same, or its numeric users will share principal keys with Discord users. `turns.identity_for` follows the same rule: a namespaced `agent_id` names its platform, and a bare one is Discord.
- **SPIKE engagement keys are strings.** Surface ids are stored with `str()` in `SpikeProcessor.log_engagement`. Logs saved before this fix held Discord channels as both `123` and `"123"`, which made one channel count as two surfaces and always tie with itself in `find_targets`. `_load_engagement_log` merges such pairs, keeping the newest timestamp.
- **The kill switch looks different on each host.** Discord drops messages silently (`should_respond(enabled=False)`) but still runs commands, so `!resume` works. Rooms record the delivery as `paused` without posting anything. The CLI refuses the input with an error. Inside the core, `process_message` and `process_files` both return silently.
- **Direct `adapter.send()` calls bypass `deliver()`.** URL scrape errors and per-file warnings go out through plain `send`. Every adapter treats `send` as a status line, so they display correctly, but they have no idempotency key or ledger entry.
- **`agent_commands._todo` labels non-room sources `discord_command`,** because `TodoRequestContext.source` only accepts `agent_tool`, `discord_command`, `tui` and `spike`. Extend that `Literal` when a new platform needs its own audit label.
- **The `AgentRuntime` Protocol is narrower than reality.** Section 9.3 lists the *de facto* members. Optional subsystems (`dmn_processor`, `reading_processor`, `bookshelf_service`, `todo_service`) are read with fallbacks. `prompt_formats` and `system_prompts` are required by `summarize` and the repo commands, and `SelfService` requires `runtime.cache`.
- **Memory string formats are load-bearing** (3.4). So is the `(HH:MM [DD/MM/YY])` timestamp.
- **The bridge runs in one process only.** Standalone Discord and TUI launchers are separate processes, so there is no cross-process bridge.

---

## Related documents

- [projectflow.md](projectflow.md): project-level overview
- [defaultmode.md](defaultmode.md), [defaultmode_flow.md](defaultmode_flow.md): DMN internals
- [spike.md](spike.md): orphan outreach
- [memory.md](memory.md): the memory index
- [bookshelf.md](bookshelf.md): bookshelf and READER
- [sleeptime.md](sleeptime.md): nightly training, and the lease
- [commands.md](commands.md): user-facing command reference
- [self_invocation.md](self_invocation.md): self-actions in more depth
- [tui_chatrooms.md](tui_chatrooms.md): room behaviour
- `docs/docslop/interaction_contracts.md`, `interaction_io_map.*`: historical audit from the interaction refactor (superseded by this document)
