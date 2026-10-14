# TUI chatrooms as an agent environment

Exploration and implementation proposal, 10 October 2026. This document describes the current code and a proposed extension. No application behavior, configuration, database schema, or memory data was changed to produce it.

Implementation follow-up: the initial room environment is now implemented. This document preserves the pre-implementation exploration; see [local chatrooms](tui_chatrooms.md) for actual controls, command syntax, lifecycle choices, and remaining extensions.

## Intended experience

The Chat page becomes a local environment containing persistent named rooms. A human can enter a room, add several configured agents, and address them with `@name`. Each agent participates through its own persona, multi-user memory index, emotional state, tool permissions, and logs. An agent can address another room member, causing that agent to take a turn. Switching rooms changes the conversation surface; it does not reset or replace an agent's mind.

The same agent can belong to several rooms. It should have one managed runtime and memory index within this environment, rather than a fresh copy per room. Rooms own shared conversation history. Agents own recollections, reflections, themes, todos, bookshelves, and any background processing state.

The distinction matters: room history is what happened in the environment; an agent's memory is what that agent retained and connected. A shared room must not become a shared memory index.

Tool calls and slash commands should remain real operations against the existing services. They must preserve the invoking actor, target agent, channel, and authorization context. Plain messages should use the existing foreground and reflection paths rather than a separate miniature chat implementation.

## What Discord actually establishes today

The reference is the repository's Discord implementation, not every feature of Discord as a product. The following behaviors are visible in the current source.

### Admission and response routing

`agent/discord_bot.py:setup_bot.on_message` first ignores a message authored by the receiving bot itself. It does **not** ignore every bot-authored message. It checks for a registered prefix command before ordinary chat and invokes that command without continuing into the chat path.

For ordinary messages it evaluates topic attention, when enabled, using the agent's prompt triggers and memory-derived themes. It dispatches chat when the message is a DM, contains a direct mention of the bot, contains a mention of one of the bot's guild roles, or passes attention. An ordinary unaddressed guild message does not necessarily cause a response.

Consequently, Discord currently allows another bot to trigger a response through a genuine platform mention **or attention**. The requested TUI behavior is narrower for bot authors: respond when explicitly addressed with `@name`. This is a deliberate proposed routing rule, not an existing Discord guarantee. Human attention can still mirror Discord independently. If strict parity for bot attention is later desired, it should be an explicit option with the same chain limits described below.

`dynamic_prefix` also matters. DMs accept bare `!`. Guild commands use the bot's user or role mention followed by `!`, with or without a space. The TUI must choose a target agent explicitly in a multi-agent room; broadcasting every command to all room members would not reproduce this behavior.

### Identity and mentions

Discord has stable user, message, channel, and guild IDs. Human and bot authors both have user identities. Each agent's memory ownership uses the incoming author's string user ID. Identity is not inferred from a printed display name.

`DiscordAdapter.normalize` supplies the incoming author's `.name`, channel/guild information, DM status, attachments, and whether the recipient was mentioned. For ordinary guild messages it strips the receiving bot's own mention token from the text handed to the agent. Other user, role, and channel references are sanitized into readable names.

`agent/discord_utils.py` handles inbound mention sanitization and outbound mention conversion. Output conversion is controlled by `mentions_enabled`, which starts false in setup. With conversion enabled, the formatter can convert explicit handles and even plain matching member names into platform mentions. With it disabled, names are rendered for people without necessarily creating notifications. Code annotations and some code spans receive special handling, but this is not a general platform-neutral mention parser.

A model writing `@OtherBot` therefore does not automatically mean Discord will notify OtherBot under every configuration. The TUI must make the requested bot addressing rule explicit, rather than inheriting accidental behavior from text rendering. Proposed default: explicit, resolved `@handle` addresses activate local bot routing; ordinary name display does not. Keep outbound display conversion separate from notification metadata.

### Context and history

`DiscordAdapter.fetch_history` delegates to `context.fetch_history_with_reactions`. It fetches newest-first channel history, skips the triggering message ID, and records reaction users separately. `context.process_history_dual` then produces both full reflection text and a disposable prompt representation, reversing the result for chronological presentation.

The formatter currently accesses Discord-shaped attributes: `author.name`, `mentions`, `channel_mentions`, `role_mentions`, `content`, `created_at`, and `id`. It calls Discord-specific sanitization. A `NormalizedMessage` alone is not sufficient to satisfy this history contract.

`agent_core.process_message` builds a search query from the current content, author name, and channel name for channel messages. DMs search the incoming author's memory scope; channel messages search across the receiving agent's index with `user_id=None`. Relevant memories, URL material, and current channel history form the prompt. Themes come from the same receiving agent's index, with user/global sections.

Public-channel retrieval is thus agent-wide, not limited to memories made in that channel. A room must not claim that its privacy boundary also restricts memory recall unless a separate memory access policy is implemented. This is an existing assumption to state visibly, especially for private multi-user rooms.

### Replies, media, and output

Normalization fetches the referenced Discord message, preserves its author/content and supported attachments, and adds a readable reply wrapper to the incoming text. File handling combines current-message and reply attachments and enters `agent_core.process_files` when supported files exist. URL scraping also runs through the core.

Discord output is physically split into chunks around 1,800 characters, with formatting repair and retry handling. Those chunks are separate platform messages. A local room can retain one complete logical response and wrap it visually; it should dispatch its mentions once, not once for every visual chunk.

Typing is an adapter operation. Errors and URL scrape notices also use `adapter.send`; not every send is an agent utterance intended to provoke another agent. That distinction needs an explicit output event type in the local environment.

### Memory, reflections, and logs

After a nonempty response, the core sends it, records SPIKE engagement if available, invokes allowed embedded commands, saves the full interaction under the incoming author's ID, and schedules a reflection using full conversation text. It logs the interaction and full API context through the existing SQL logging path. Thinking traces have their own memory handling.

Passive channel observation is available as history. The foreground path does not automatically add every observed channel message to every agent's memory. Bot B replying to Bot A should retain the interaction under A's stable identity in B's index; this does not write B's memory into A's index.

History compression remains a prompt projection. The current two-pass budget/temporal compression, sensitive-span protection, and truncation fallback must apply to local history without replacing canonical room text, saved interaction content, full reflection context, or full API log payloads with compressed text.

### Tools, commands, and background processing

The foreground tool hook is `AgentRuntime.build_tools_for_message`, called by `agent_core._foreground_tool_kwargs`. The returned bundle carries specs and implementations into the existing provider tool execution loop. Discord builds todo context using actor, receiving agent, guild/channel, manager status, mentioned users, and reply author; it also supplies suitable PDF/EPUB attachment bytes to the bookshelf bundle.

Todo target discovery does not grant authority. `tools/todos/policy.py` applies ownership, agent-tool access, manager status, and stored sharing grants. Agents mentioned in text must be marked `is_bot=True` and must not gain human manager privileges merely by being room members.

Discord starts DMN, initializes SPIKE, starts READER when configured, and warms themes in `on_ready`. These are runtime lifecycles, not UI selection effects. SPIKE records engaged surfaces and can examine history, seek a channel, message a related user, search memory, use allowed agent tools, or choose silence. Its current surface and action code is substantially Discord-specific.

## Current TUI gaps

| Area | Current hook | Current behavior | Required room behavior |
|---|---|---|---|
| Chat UI | `tui/chat_page.py:ChatPage` | One selected bot/API/model/user; one displayed transcript | Rooms, membership, per-agent connection status, target selection, shared transcript |
| Incoming events | `ChatPage._dispatch` | UUID; constant `tui-chat`; `is_dm=True`; `mentions_bot=True` | Persistent room/message IDs, real author identity, actual mention decisions, correct room/DM distinction |
| Agent ownership | `_load_runtime`, `_on_connect_ready` | New runtime/index on connection; one active reference | Registry owning one runtime/index per agent profile and explicit lifecycle |
| Outgoing events | `_on_send` closure | Writes RichLog directly | Commit message to room, publish UI event, resolve bot recipients, enqueue eligible turns |
| Adapter | `agent/adapters/tui_adapter.py` | Empty history; generic TUI header; name replacement; no embedded commands | Room-backed history/replies/media, surface context, structured output and command bridge |
| Runtime identity | `agent/adapters/tui_runtime.py:TUIRuntime` | Every runtime has `agent_id="tui"` | Stable distinct identity for each agent; separate profile ID and participant ID |
| Tools | `TUIRuntime.build_tools_for_message` | Todo/bookshelf only; no known targets; actor not marked as bot; no bookshelf attachment map | Full actor/recipient/reply context and attachments; preserve existing service policy |
| Names | `adapters/user_names.py`, Chat page name cache | Indexed owner names and optional Discord refresh | Environment directory across agents/users; room-visible handles; ambiguity resolution |
| Commands | TUI input dispatch | Slash/prefix text goes through ordinary chat | Parse and authorize commands before inference; explicitly target a runtime |
| SPIKE | `TUIRuntime.spike_processor` | Always `None` | Environment surface provider and local action gateway before enabling parity |
| Diagnostics | `tui/shared.py:STATE` live contexts | Keyed by bot profile; selected user attached | Runtime registry stays profile-based; active room/turn info is additional context |
| Persistence | Chat RichLog | Display only; no canonical local timeline | Shared room SQL store with complete messages and replayable history |

The existing display-name fixes should be preserved. Indexed memory owner keys remain unchanged; resolved names are a presentation layer. The current new-user field and selected historical user are useful for memory exploration, but are not an authenticated multi-user account system.

## Proposed architecture

### Environment, runtime, and view responsibilities

Introduce a local chat environment service, separate from Textual widgets. It owns rooms, membership, participant identities, canonical messages, history queries, command admission, event delivery, and turn queues. Textual renders this service's events and sends user intents to it.

A runtime registry owns each agent's runtime, memory index, prompt dictionaries, configuration snapshot, API client, tools, background processors, and pending tasks. Adding an agent to another room adds membership rather than loading a second index. Removing room membership does not clear memory or implicitly destroy a runtime still used elsewhere.

An adapter is bound to the agent and environment. Its sends identify both the source agent and destination surface. It must not capture whichever room or UI log happened to be active when the agent connected. History must be available for background actions and turns while another room is visible.

Proposed modules, names provisional: `tui/chat_environment.py`, `tui/chat_repository.py`, `tui/chat_dispatcher.py`, and `tui/chat_commands.py`. Keep the view in `tui/chat_page.py`; evolve existing adapter/runtime contracts rather than adding a second cognition pipeline.

```mermaid
flowchart TD
    UI[Chat page: room, actor, composer] --> E[Local environment service]
    E --> DB[(Shared room SQL timeline)]
    E --> CMD[Command registry and authorization]
    E --> R[Membership and mention routing]
    R --> Q[Managed per-agent turn queues]
    Q --> CORE[Shared foreground core]
    CORE --> AD[Agent-bound platform adapter]
    AD --> E
    CORE --> M[(Receiving agent's memory index)]
    CORE --> T[Receiving agent's tools]
    CORE --> L[(Receiving agent's SQL logs)]
    CORE --> REF[Tracked reflection task]
    REF --> M
    DB --> AD
    E --> UI
```

### Identity model

Store immutable participant IDs, participant kind (`human`, `agent`, `system`), display name, unique local mention handle, and optional external identity bindings. Store agent profile name separately from participant identity. Room IDs remain stable when labels change.

Use namespaced local IDs, for example `tui:user:<uuid>`, `tui:agent:<uuid>`, and `tui:room:<uuid>`. These are proposed identifiers, not a migration of existing memory keys. Preserve legacy numeric Discord owner IDs when explicitly using an indexed Discord identity. Maintain a deliberate mapping from environment participant to that agent's memory owner key and tool principal key.

Do not merge two people because their names match. Do not silently merge a local agent with a Discord snowflake identity. An explicit external binding can make the same known person or agent recognizable across surfaces without rewriting history. A local operator choosing a historical identity must remain distinguishable from that identity for administrative authorization and audit.

Current todo principals use `discord:<id>` for recognized Discord actors, `tui-user:<sanitized-id>` otherwise, and `tui:<profile>` for the agent. Colon-to-underscore sanitization can lose distinctions. Preserve existing lists through aliases or an explicit migration; do not introduce another silent key conversion. The receiving agent's principal should equal the principal used when that same agent is the author in another room turn.

Mention handles should be unique within the local environment initially. Friendly display names can duplicate. Names with spaces can have a separate simple handle, with an explicit resolved mention picker. `@SHOGGOTH` should resolve to a stored participant ID, not a case-sensitive arbitrary label lookup on every delivery.

### Room and membership semantics

Start with named group channels and one-human/one-agent DM surfaces. A group room has a workspace/environment label, channel label, members, access policy, and history. It is normalized with `is_dm=False`; otherwise the core would incorrectly restrict recall to the current author and omit channel context. A local DM uses `is_dm=True` and the existing author-scoped retrieval behavior.

Adding several agents to a room does not make that room a DM. A private group remains a group and needs an explicit description of memory recall boundaries. Initially recommend treating group rooms as shared local workspace surfaces, with the existing agent-wide recall behavior disclosed; stronger private-group guarantees require a separate design.

Membership is checked at admission and again before dispatch/send. Define how much history a joining agent may read: proposed initial behavior is the currently accessible retained room history, matching a readable Discord channel. Leaving revokes new surface access but does not erase already retained memories. Room deletion/archive and memory deletion are distinct operations.

### Canonical message and turn flow

1. Capture room, author, content, resolved mention IDs, reply ID, attachment IDs, timestamp, and kind from the user intent. Freeze these values before any asynchronous work; UI selection changes cannot change an admitted turn.
2. Validate actor access and commit the complete message to SQL. Assign a monotonic room sequence alongside a stable message ID. Publish it to the UI.
3. Recognize commands first. Commands use the command service and do not also trigger ordinary chat inference. Unknown slash commands return local help/error rather than becoming accidental prompts, with an explicit way to send literal slash text.
4. For ordinary text, choose eligible member agents. Ignore the author's own runtime. Bot authors require explicit resolved agent mentions by default. Humans use DM, explicit mention, and optional configured attention rules. Role/group mentions are a later extension, not invented Discord roles.
5. Enqueue a turn with recipient, trigger message, history cutoff, root interaction ID, parent turn ID, and chain budget. The recipient queue serializes that runtime's foreground work across rooms.
6. Normalize a recipient-specific message. Remove only that recipient's address from prompt text where appropriate, preserving other references. Fetch preceding room history using a cutoff before the triggering sequence, not just `skip_id`, to avoid incorporating later replies or concurrent future messages.
7. Run the existing core, memory retrieval, file routing, tools, and reflection logic with that agent's own state. Full representations feed persistence and reflection; compressed history feeds only the prompt projection.
8. An agent utterance is committed once, displayed once, and routed once to addressed member agents. Status/error/tool-result/command-result events are typed separately and do not generate ordinary bot reply chains.
9. Record completion/failure and release the queue. Track post-turn reflection tasks so shutdown can finish or cancel them deliberately.

A failed bot response should leave the human message in history. It must not invent a saved successful interaction. The current core catches many exceptions internally and returns `None`, so a dispatcher cannot infer successful completion solely from absence of an exception. A small structured turn outcome or explicit lifecycle callbacks will eventually be needed.

### Bot-to-bot chain policy

Example: a human posts `@SHOGGOTH compare this with @OTHER's idea`. Both agents are explicitly mentioned, so both can be admitted; recipient turns use the same frozen trigger cutoff. If SHOGGOTH later publishes `@OTHER what did you find?`, OTHER can take a new turn using that new message's author and history cutoff. OTHER's memory owner for that interaction is SHOGGOTH's identity.

Dispatch only explicit mention syntax, outside code fences/inline code and email/URL text. Preserve original text and resolved mention spans. Do not re-detect triggers from chronpressed history, retrieved memories, quoted reply bodies, or rendered display labels. A mention is not permission to invoke someone else's tools or read their private data.

Use an idempotency key per `(message_id, recipient_agent_id)` so redraws, reconnects, and event replay cannot duplicate a turn. Add a configurable root-chain turn cap, maximum depth, timeout, pending queue limit, and pause/stop control. Provider tool-loop limits already exist, but they do not bound a chain of separate agents. Count all child bot turns against a common root budget; exceeding it creates a visible local status event, not another bot utterance.

Initially use deterministic recipient order for multiple recipients to make replay/debugging straightforward. Frozen context prevents later-running recipients from gaining accidental extra context. Concurrent work across different agents can be added after configuration isolation and deterministic history rules are verified. Do not promise strict global ordering solely from per-agent queues.

## Persistence and SQL boundaries

Proposed local environment store: `cache/tui_environment/chat.sqlite3`, rooted through a validated cache/path service. This is shared room state, not an agent log or memory database. The name/path is a proposal and should be configurable. Room labels and handles must never be concatenated into filesystem paths.

Keep current per-agent stores, including `cache/<profile>/memory_index`, the agent's bookshelf cache, existing todo service storage, and `cache/<profile>/logs/bot_log_<profile>.db` subject to configured log roots. A shared timeline avoids maintaining competing room histories in every agent folder. Logs remain observations and API records; they are not the canonical source for reconstructing room conversation.

| Proposed table | Principal columns and purpose |
|---|---|
| `participants` | ID, kind, display name, unique handle, agent profile when applicable, creation/update timestamps |
| `participant_bindings` | Participant ID, platform, external ID, explicit binding provenance; uniqueness per external platform identity |
| `rooms` | ID, environment/workspace ID, label, kind, archive status, history policy, timestamps |
| `room_memberships` | Room/participant IDs, member permissions, joined/left timestamps; active membership constraints |
| `messages` | ID, room ID, room sequence, author ID, full original content, event kind, reply ID, created timestamp, root/parent correlation, revision/deletion state |
| `message_mentions` | Message/participant IDs, original span offsets, explicit mention kind; canonical resolved recipients |
| `attachments` | ID, source URL, managed local reference, original filename, MIME type, size, optional content hash, availability state |
| `message_attachments` | Message/attachment IDs and ordering; supports reply references without copying bytes |
| `reactions` | Message ID, participant ID, emoji and timestamp, if reactions are exposed |
| `agent_deliveries` | Trigger/recipient unique pair, room/cutoff/root IDs, admission reason, state, queued/started/completed timestamps, error detail |
| `command_invocations` | Actor and operator IDs, target agent, room, parsed command, validated arguments, status and result reference |

Use foreign keys, transactional sequence allocation, WAL, bounded queries, and cursor pagination. Preserve UTC timestamps. Keep content full; no JSONL append as room ground truth. Structured argument JSON can be appropriate inside a defined column, but IDs, routing state, and queryable timestamps should have dedicated columns.

Avoid claiming exactly-once external side effects. Durable delivery records can prevent duplicate admission, but a crash between a tool side effect and completion cannot safely be repaired by blindly rerunning the turn. On restart, expose interrupted work for deliberate retry; do not automatically replay completed or uncertain API/tool actions.

Attachments preserve both original URLs and managed file references. An expiring external link is not durable media availability; managed copies and availability checks are needed where retention is intended. Local uploads should be chosen explicitly, copied into managed environment storage, size/type checked using existing constraints, and exposed through `NormalizedAttachment.read`. They must not give a model unrestricted arbitrary-path read access.

Log correlation should carry platform `tui`, room/conversation ID, trigger/output message IDs, agent ID, turn ID, parent ID, and root ID. The log schema already has session/turn/platform/conversation/channel fields, but schema capacity is not proof every existing writer populates them. Audit actual writers while implementing propagation. The existing full API logs and SQL viewer remain the diagnostic ground truth for calls; the room timeline remains the interaction ground truth.

## Contract changes and sensitive hooks

| Source/symbol | Hook to preserve or extend |
|---|---|
| `agent/adapters/base.py:NormalizedMessage` | Add or associate platform, author kind, canonical mention targets, room/workspace identity, created timestamp, and turn metadata without losing current reply/attachment fields |
| `agent/adapters/base.py:PlatformAdapter` | Define normalized history and typed output; provide surface capabilities and embedded command dispatch deliberately |
| `agent/adapters/discord_adapter.py` | Populate normalized history/identity from real Discord objects; preserve mentions, replies, reactions, and chunked send behavior |
| `agent/adapters/tui_adapter.py` | Use environment repository for sends/history, context headers, identities, reply lookup, attachment reads, and local command bridge |
| `agent/adapters/tui_runtime.py` | Distinct agent identity; runtime-owned services/config/API state; request-bound targets and bot actor flags; background lifecycle hooks |
| `agent/runtime.py:AgentRuntime` | Keep cognition protocol narrow; add optional lifecycle/outcome/environment interfaces rather than making every runtime fake a Discord bot |
| `agent/context.py:process_history_dual` | Consume platform-neutral author/time/content/mention/reaction records; preserve newest-first compression age and chronological presentation |
| `agent/history_compression.py`, `agent/tools/chron_spans.py` | Preserve two passes, exposed parameters, sensitive spans, disabled-mode truncation, and full/prompt separation |
| `agent/agent_core.py:process_message`, `process_files` | Retain public-vs-DM retrieval, memory ownership, tools, media, logs and reflections; remove numeric channel conversion at SPIKE boundary |
| `agent/agent_core.py:generate_and_save_thought` | Track task ownership; carry originating surface/turn correlation without compressing reflection input |
| `agent/adapters/user_names.py` | Retain indexed-owner name recovery and legacy Discord recognition; extend with an explicit directory rather than name-based ownership |
| `tui/shared.py:AppState`, `LiveBotContext` | Publish all managed agent contexts; separate focused room/user from runtime ownership; unregister only on runtime disposal |
| `tui/chat_page.py` | Replace single-session fields/constant channel with room view and registry subscriptions; literal text rendering instead of interpolating message markup |
| `agent/bot_config.py:config`, `apply_overrides` | Global mutable config is a multi-agent hazard; derive validated per-agent snapshots and avoid overwrite by whichever profile loaded last |
| `agent/api_client.py`, private module loading | Keep API/model/credentials/settings separate per runtime; same `(profile, API)` module key currently gets reinitialized on reconnect |
| `agent/memory.py:UserMemoryIndex`, `AtomicSaver` | One managed writer per agent index; same-profile Discord subprocess plus local runtime needs explicit ownership/IPC policy |
| `agent/attention.py`, `theme_cache.py`, `theme_extraction.py` | Use receiving index and current revision; warm off UI/request path; attention should not create extra inference just to route |
| `agent/tools/todos/models.py`, `policy.py`, `service.py`, `toolset.py` | Stable actor/agent identities, authorized known targets, existing grants and confirmations; surface discovery does not grant access |
| `agent/tools/bookshelf/toolset.py`, `reading.py` | Per-agent reader/library identity, real attachment bytes and persistent cursor; lifecycle independent of selected room |
| `agent/discord_bot.py` command handlers | Extract shared actions from nested Discord handlers; do not import/setup a Discord bot to execute local commands |
| `agent/tools/discordSUMMARISER.py`, `discordGITHUB.py` | Summarizer needs a history/surface abstraction; repo commands require agent-scoped repository setup and task ownership |
| `agent/defaultmode.py:DMNProcessor` | Runtime protocol already provides useful seams; start once, stop once, correct distinct agent identity and tracked orphan handling |
| `agent/spike.py:SpikeProcessor` | Replace Discord channel/user discovery and sends with environment capabilities; retain action budget, silence, persisted outcomes/reflections |
| `agent/spike.py:log_engagement`, `get_recent_surfaces` | String/namespaced surface IDs, accessible member rooms, recency/cooldown and permission checks |
| `agent/spike.py:_related_users`, `_background_tool_bundle` | Local participant lookup, explicit external bindings, valid bot principals; no forced `int(user_id)` |
| `agent/spike.py:process_orphan`, legacy `process_spike` | Ensure active and legacy action paths do not bypass environment routing or correlation |
| `agent/logger.py`, `log_store.py`, `log_export.py`, `tui/logs_page.py` | Full SQL I/O with room/turn correlation; export/view reuse, bounded pagination and agent/source filtering |

The shared core uses global `config` and several module-level values derived from it. Moving only the TUI runtime's config into an instance will not isolate every context/search/tool setting. Trace those reads and pass a request/runtime configuration through the actual call chain, or choose process isolation with a local IPC adapter. For the current in-process path, per-runtime snapshots are the proposed direction; do not sequentially mutate a global object around awaited turns.

Likewise, memory's disk-reload support does not establish safe concurrent read-modify-write ownership across processes. The Launch page can run Discord profiles while Chat loads the same profile. Initial implementation should detect that conflict and avoid a second writable index, or deliberately route through a shared runtime service. Full simultaneous Discord/TUI participation by one mind needs a later IPC/hosting decision, not two unrelated instances writing the same pickle.

## Slash commands and tooling parity

### Command model

Use a platform-neutral command registry with typed arguments, help text, permission requirements, capability checks, and result visibility. Discord wrappers and TUI input should call the same action services where feasible. Existing nested handlers often contain both domain operations and Discord response mechanics; reuse services beneath them, then extract remaining actions gradually.

Proposed syntax: a selected command target for `/persona 75`, or an explicit `/agent SHOGGOTH persona 75` in a multi-agent room. These are design choices, not existing commands. An autocomplete picker should show registered commands and valid agent targets. Bare commands must not choose the first member silently when several targets exist.

Distinguish room/environment commands such as create/join/invite/remove/switch from agent commands. Environment commands change local membership or navigation; agent commands operate on the selected recipient runtime. Preserve prefix forms as aliases if desired, including recipient-addressed `@SHOGGOTH !persona 75`.

### Current command inventory

| Family | Present registrations / behavior | TUI implementation consequence |
|---|---|---|
| Emotional and routing state | Prefix and slash: `persona`, `attention`, `spike`, `mentions`, `reranking` | Shared validated handlers; target one runtime; make disabled/missing capabilities visible |
| Processing controls | Prefix: `kill`, `resume` | Separate pause of inference from room membership and stop of a reply chain |
| Background lifecycle | Prefix: `dmn`, `reader` | Report genuine processor state; start/stop only after local lifecycle integration |
| Memory operations | Prefix: `add_memory`, `clear_memories`, `search_memories` | Preserve owner scope and permission checks; destructive behavior retains existing confirmation/policy expectations |
| Channel summary | Prefix: `summarize` | Query accessible local room history and route private result to operator/DM; Discord channel/thread implementation needs adaptation |
| Repository operations | Prefix: `index_repo`, `repo_file_chat`, `ask_repo` | Initialize real agent repository capability or return unavailable; retain indexing and reflection paths |
| Log retrieval | Prefix: `get_logs [all|bot|api]` | Flush/query agent SQL and show/export full bounded results locally; JSONL can remain an export format |
| Todos | Prefix: `todo` (`list`, `add`), `goal`, `todont`, `clear_todos`; slash `/todo list/add/remove/goal/clear/share` | Call TodoService with proper actor/target/grants; preserve ephemeral slash-result visibility |
| Help | Custom Discord help command | Build local help from actual registry/capabilities and permissions |

`docs/commands.md` is useful context but contains drift: it lists `analyze_file`, whereas the inspected `setup_bot` registrations route attachments through the core rather than registering that name; its log wording also describes old live JSONL files while the current handler queries SQL. Use source registration as the implementation inventory. Do not silently claim every prefix command already has a slash equivalent.

Authorization comes from `DiscordConfig.has_command_permission`, wrapper checks, and service policies, not merely the documentation's role table. `ask_repo` has a special wrapper check. Local permissions need equivalent explicit capabilities: operator/admin, manager, ordinary participant, and restricted agent self-action. Historical user selection must not impersonate an administrator. Preserve private/ephemeral result visibility: a slash todo or log result should not become public room context by default.

One existing permission edge deserves explicit treatment: the shared Discord command permission function applies its bot-action allowlist to any bot author, not only the receiving bot. It also first checks membership in the system/management/general command sets; being in the action allowlist alone is not enough for a checked command. Some todo wrappers use service policy instead. Preserve these distinctions during extraction and choose a deliberate local policy for self-action versus another agent's command request; the comment calling this self-invocation does not itself enforce that distinction.

### Agent tools and embedded actions

Current model tools include `todo_list`, `todo_set_goal`, `todo_add`, `todo_remove`, `todo_clear`, `todo_share`, and `bookshelf_status`, `bookshelf_list`, `bookshelf_begin`, `bookshelf_add`. Keep provider tool specs and runtime implementations paired through `tools/bundle.py`. Construct each bundle from the incoming actor, recipient, room, explicit targets, reply author, and accessible attachments; never reuse a bundle from a different turn.

`bookshelf_add` is exposed only when the bundle receives an attachment byte map. Current TUI bundles do not supply that map. Merely adding an upload control without passing its accessible PDF/EPUB bytes through this hook would still leave the tool unavailable.

`PlatformAdapter.invoke_embedded_commands` is currently no-op for TUI. Discord scans response lines beginning `!`, checks `bot_action_commands`, and invokes a command with a fake self-authored Discord message. The current allowlist contains `help`, `dmn`, `reader`, `persona`, `add_memory`, `ask_repo`, `search_memories`, `kill`, `attention`, `todo`, `goal`, and `todont`.

Local embedded actions should call the shared registry with the emitting agent as actor and the same whitelist. This is self-action, not executing with the initiating human's admin privileges. Do not add arbitrary shell or filesystem actions. Keep existing syntax initially for compatibility; any change to code-block scanning or quoted-command execution should be a separately documented behavior choice. Result events should not recursively trigger chat.

## SPIKE, DMN, and environment parity

A room is a real environment surface only if it can be named, discovered subject to access, read for history, receive messages, and record engagement independent of whether its tab is open. Foreground multi-agent rooms can be delivered first, but they should not be advertised as full SPIKE parity while `spike_processor=None` remains.

Introduce an environment capability interface for accessible/recent surfaces, history fetch, participant resolution, channel send, private send, and engagement recording. Discord implements those capabilities using its actual objects and gateway; local TUI implements them using room SQL and membership. Keep the cognitive orphan selection, scoring, action limits, silence behavior, outcome persistence, and reflection logic shared.

SPIKE currently filters actual Discord TextChannel/DMChannel objects, calls `get_channel`/`fetch_user`, uses Discord guild information, and operates with numeric IDs. The foreground core also converts channel IDs with `int(...)` when recording engagement. A local string ID must pass through an abstraction, not be forced into a fake snowflake. Stored engagement/action IDs need a compatibility plan for existing Discord data.

DMN and READER are comparatively closer to the runtime contract. Start each once per managed runtime, preserve reader cursors and service identity, stop them on runtime shutdown, and feed their outward actions through the same environment event/routing mechanism. Surface access and chain budgets also apply to background output. No room should gain access to Discord just because an agent has an external identity binding; cross-platform actions require the appropriate live capability.

Keep the memory-density/theme logic as it stands for this feature. Adding room support does not require a new curiosity inference loop or autonomous project system. Updated interactions naturally change the recipient's existing index, current themes, DMN input, and attention behavior. The previously discussed editable private projects remain a separate feature.

## UI details and lifecycle

The sidebar should expose a room list, room members, invite/remove controls, local author selection, and a focused agent for commands/settings. Agent configuration belongs to that agent's connection panel; switching rooms must not change every member's API or model. Show offline/connecting/idle/queued/thinking/paused/error states per member.

The transcript reads complete logical messages from SQL with pagination. Switching back restores history, and sends from hidden rooms update unread/activity state. Use literal Rich/Text objects for user/model content so names and messages cannot be interpreted as arbitrary terminal markup. The existing full API log view remains available for diagnostic I/O rather than mixing entire API prompts into the room conversation.

Expose mention completion, reply selection, managed attachment picking, command completion, and a clear stop-chain action. A stopped turn leaves already committed messages intact. Archiving a room removes future routing but does not silently delete retained memories or logs.

Shutdown should stop admitting turns, pause background loops, drain or mark pending deliveries, wait for/cancel tracked tasks deliberately, request memory persistence, flush existing log stores, and close environment subscriptions. Do not unregister an agent's live context merely because a room view unmounts. Persist membership separately from whether a runtime is currently connected; re-opening a TUI must not immediately replay old bot mentions.

## Implementation stages and verification

### 1. Establish contracts and runtime ownership

Define participants, surfaces, normalized history, typed output, and turn metadata. Add a managed runtime registry and configuration isolation strategy. Resolve same-profile concurrent Discord/TUI ownership before exposing several local bots. Maintain compatibility tests for Discord normalization and the current one-to-one TUI path.

Acceptance: two distinct agent profiles can coexist with different API/model/config state; one profile in two rooms has one index/runtime; selected-room changes cannot redirect a pending response; legacy owner/principal mappings remain recoverable.

### 2. Persist and render rooms

Implement the shared room SQL repository, identities, membership, messages, reply references, and history pagination. Add room UI and route adapter sends through committed environment events. Introduce platform-neutral history formatting with identical full/prompt separation.

Acceptance: restart restores complete transcripts and membership; history excludes the trigger and later events; changing a room/name preserves IDs; attachments and original media links survive; full text is never replaced by a compressed representation.

### 3. Admit human and mentioned bot turns

Add mention parsing, recipient-specific normalization, per-agent queues, idempotent deliveries, root/depth budgets, and stop controls. Preserve human attention where enabled; default bot authors to explicit mention only. Record outcomes and correlate logs.

Acceptance: A can explicitly address B; B ignores itself and unaddressed bot messages; code/email/quoted mentions do not route; duplicate events do not duplicate turns; multiple recipients use a deterministic snapshot; failures do not strand queues; bounded bot chains terminate visibly. Each recipient saves its own full interaction under the correct incoming author identity.

### 4. Commands, tools, and media

Extract common command actions and register local slash/prefix wrappers. Reuse TodoService and bookshelf tools with proper principals, targets, grants, attachments, and result visibility. Adapt summary/repository/log commands where capabilities exist; expose unavailable commands clearly during rollout rather than substituting chat inference.

Acceptance: slash commands work without an LLM call unless their action itself requires inference; permissions and destructive confirmations match the relevant service; bots cannot inherit operator authority; ephemeral results stay private; provider tool loops receive the right per-turn bundle; SQL log export returns the target agent's actual records.

### 5. Background surface parity

Adapt SPIKE to the environment interface, namespace engagement, and start/stop managed DMN/READER processors. Route outward background messages through the same persistence, membership, mention, and chain controls. Retain Discord behavior behind its adapter and existing action-store compatibility.

Acceptance: local rooms participate in recent-surface selection without numeric casts/Discord object checks; outreach reaches only accessible rooms/participants; silence and budgets persist; reader progress survives runtime restarts; a hidden room remains a surface; external Discord access is never synthesized from a local identity alone.

Use offline repository and headless Textual tests, stub runtimes, and temporary databases for this feature. Capture actual normalized prompts and saved memories to prove name/owner/room correctness and full-versus-compressed separation. No live Discord messages or real inference are needed to verify routing, SQL history, command authorization, or queue bounds. Existing compression, name resolution, theme freshness, SPIKE DM handling, and full-log tests should remain regression coverage.

## Recommended first slice

Build persistent local group rooms, a managed registry, normalized history, and explicit bot mention routing first, with todo/bookshelf tools and a small shared command registry included in the same path. Follow with remaining command capabilities and SPIKE environment integration before calling the feature full Discord parity.

The foundational decisions are: one mind per agent profile, one shared canonical room timeline, stable participant identities separate from display names, full representations in persistence, recipient-bound turns, and commands/tools authorized through existing domain policy. These choices let room conversations contribute to the current memory graph without replacing the cognitive loop.
