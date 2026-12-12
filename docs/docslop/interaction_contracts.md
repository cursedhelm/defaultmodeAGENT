# Shared interaction contracts

Discord and TUI now use a shared interaction boundary: normalized messages/history, command authority/execution, request-bound tools, typed delivery, proactive surfaces and turn/task ownership. Platform SDKs stay in adapters and registration/rendering code. SPIKE no longer imports Discord.

Open the [current visual map and searchable index](interaction_io_map.html). The [original audit](interaction_io_map.md) remains a historical pre-refactor inventory.

## Data and routing

[`interactions.py`](../agent/interactions.py) defines `Identity`, `SurfaceRef`, `Reaction`, `InteractionEvent`, `Output`, `Artifact`, `DeliveryReceipt`, `Capabilities`, `CommandRequest` and `CommandResult`. [`adapters/base.py`](../agent/adapters/base.py) defines normalized messages, attachments/history and `PlatformAdapter`.

`normalize` is an explicit adapter method. Its default accepts an already normalized message and rejects other input. Discord now fills actor/bot identity, platform, targets, workspace, timestamp, root and turn metadata, including referenced authors and supported document attachments. TUI supplies equivalent values from canonical room storage. Raw SDK messages remain an adapter formatting escape hatch; shared tool binding does not require them.

Both hosts use `should_respond`: skip the agent's own messages; explicit addressing or a reply to the agent's utterance can trigger; human DMs/attention are eligible; unaddressed bot chatter and replies to status messages do not independently trigger.

Discord history becomes `HistoryMessage` data at the adapter boundary, including normalized reactions and mention labels. Compression preserves resolved names without SDK members. `history.py` provides structural compatibility conversion; `context.py` performs no platform history network calls. File analysis uses the adapter header, verified in the actual prompt; an obsolete unused hardcoded field/comment was removed.

## Commands and authority

[`agent_commands.py`](../agent/agent_commands.py) owns the catalog, `command_allowed` policy and execution. The main Discord prefix/slash and TUI commands delegate to it. Structured TODO slash controls remain thin adapters over the same TODO service/policy. Every shared command name has a Discord slash registration: existing typed options remain, and other commands have an `arguments` field. Normal Discord synchronization is still required.

`BotConfig.commands` owns `system_commands`, `management_commands`, `general_commands` and `bot_action_commands`. Historical overrides under `discord` migrate on load; explicit `commands` values win. The Discord role name remains transport-specific configuration.

`CommandRequest` carries actor, agent, surface, known targets and trusted host-established operator/self-action flags. Model arguments cannot grant authority. Bot/self commands remain allowlisted and cannot inherit manager privileges from the Discord bot account. TODO access still passes through ownership/grants policy. Cross-surface summaries check agent and requester access. `clear_memories` consistently requires the literal `confirm` argument.

`tools/factory.py` binds both hosts' foreground TODO/bookshelf tools from normalized identities, and background tools from agent authority plus eligible related users. Domain stores and inference remain separate services.

## Delivery and capabilities

Use `Output` with an explicit kind (`utterance`, `status`, `error`, `command`, `artifact`), visibility, optional recipient/reply reference, artifacts and idempotency key. `PlatformAdapter.deliver` returns `DeliveryReceipt`. Legacy `send`/`send_response` remain public-text compatibility entry points.

- Discord returns IDs for text chunks/files and propagates failures. Private delivery requires a recipient. Edit/delete operate on receipts; editing currently requires one remote message. A request-bound transport supplies private slash-response receipts.
- Local delivery checks membership, persists managed artifacts, and distinguishes non-stimulating status/error/command output from utterances. `RoomAdapter` preserves the current root/depth when delegating to `LocalSurfaces`.
- Unsupported private/artifact output raises `UnsupportedCapability`; it cannot silently fall back to public text. Streaming, voice, reactions and components remain unsupported unless an adapter actually implements them.

[`delivery.py`](../agent/delivery.py) provides a SQLite `DeliveryLedger`. A keyed send reserves its fingerprint before transport I/O and records its receipt afterward. Completed duplicates return the stored receipt. A changed payload with the same key is rejected. Interrupted/failed sends are **uncertain**, including reservations left by a crashed process, and are not automatically resent. Records contain IDs, status and fingerprints, not message bodies/artifact bytes.

This is not distributed exactly-once execution: platform sends cannot commit atomically with local storage, and domain command/tool effects are not one transaction with delivery. Successful foreground events are also deduplicated within a running coordinator. Operators must investigate uncertain outcomes before deciding whether to retry.

## Proactive surfaces and lifecycle

`SurfaceGateway` declares authorized surface lookup, text/normalized history, related identities, channel/private sending, formatting and typing. [`DiscordSurfaces`](../agent/adapters/discord_surfaces.py) and [`LocalSurfaces`](../tui/chat_surfaces.py) implement it. Access is rechecked at the transport boundary. SPIKE's shared paths use `SurfaceRef` and `Identity`; channel/member types, mention conversion and direct Discord I/O are adapter responsibilities.

Foreground/background tool factories and lifecycle operations are declared on `AgentRuntime`. A host missing a proactive gateway fails explicitly rather than being assumed to be Discord; old Discord-shaped hosts can still be upgraded lazily at the adapter boundary.

[`TurnCoordinator`](../agent/turns.py) provides per-agent serialization, pending-turn admission, bounded completed-event deduplication, correlation metadata, an optional execution timeout, owned reflection tasks and shutdown cancellation. `BotConfig.interactions` supplies limits. Whole-turn deadlines default to `null` so slow local inference can finish. Both hosts enter it; TUI retains its room/root/depth budgets and delivery records. Unaddressed Discord traffic is filtered before entering the queue.

Use `runtime.turns.metadata` for correlation and `runtime.track_task` for owned work. Host close stops processors and cancels/drains coordinator tasks. DMN checks `processing_enabled` between cycles. Login, connection handling, UI rendering and service cleanup remain host operations behind the declared runtime lifecycle.

## Identity aliases and optional bridging

Memory ownership remains platform-scoped. Explicit `interactions.principal_aliases` can link platform principals for domain authorization. Keys must be namespaced; cycles are rejected. This does not merge memories or change Discord role permissions.

`InteractionBridge` forwards configured routes between explicitly registered, already-authorized transports. Destination delivery IDs and a durable ledger are required. It attributes the source, deduplicates sends and records origins. Local origins persist before publication, suppressing recursive forwarding. Private conversations and agent output are excluded unless a route opts in. There are no default routes or automatic cross-platform connections.

Example per-agent override:

```json
{
  "interactions": {
    "completed_turns": 2048,
    "max_pending_turns": 64,
    "turn_timeout_seconds": null,
    "principal_aliases": {"discord:123": "person:alice"},
    "bridge_routes": [{
      "source_platform": "discord",
      "source_surface": "123456789",
      "target_platform": "tui",
      "target_surface": "tui:room:example",
      "include_private": false,
      "include_agents": false
    }]
  }
}
```

Embedding applications construct `InteractionBridge(settings.interactions.bridge_routes)` and attach their active in-process hosts with `bot.attach_bridge(bridge)` and `environment.attach_bridge(bridge, profile)`. Each attached host then forwards normalized ingress. Ordinary standalone Discord/TUI launchers run separate sessions/processes; this refactor does not add an inter-process bridge daemon or open listeners. It supplies the explicit port and in-process implementation.

## Host integration

```python
normalized = await adapter.normalize(platform_message)
if should_respond(normalized, runtime.agent_id, attention=attention):
    async with runtime.turns.turn(normalized.id, {
        "platform": normalized.platform,
        "channel_id": normalized.channel_id,
        "turn_id": normalized.turn_id,
    }) as admitted:
        if admitted:
            await process_message(
                normalized, adapter, runtime, runtime.memory_index,
                runtime.prompt_formats, runtime.system_prompts,
            )
```

Normalize reaction users and mention labels before returning history. Build `CommandRequest` authority only from authenticated host state. Return request-bound `AgentToolBundle` values. Advertise optional capabilities truthfully. Typed non-message event schemas do not automatically register live handlers.

## Audit closure matrix

| Gap | Resolution |
|---|---|
| G01 routing | Shared addressing policy used by both hosts. |
| G02 normalization | Explicit method, full metadata and raw-free tool binding. |
| G03 replies | Agent utterance replies trigger; status replies do not. |
| G04 reply documents | Referenced Discord document extensions included. |
| G05 history | Normalized history/reactions/labels; SDK reads moved into adapter. |
| G06 commands | Shared catalog/policy/main execution/self-action parsing; generic config and slash registrations. |
| G07 output kinds | Typed kinds/visibility; error detection no longer depends on text prefixes. |
| G08 outreach | Declared gateway and host implementations; no Discord imports in SPIKE. |
| G09 lifecycle | Declared operations and shared turn/task coordinator integrated into hosts. |
| G10 receipts | Real receipts, durable keyed-output admission and explicit uncertainty; no atomic-execution claim. |
| G11 rich output | Artifact/private/reply API, Discord edit/delete and private interaction transport; rejection elsewhere. |
| G12 file header | Existing adapter-header behavior verified; obsolete field/comment removed. |
| G13 drift | Current guide/index; browser validator uses `PromptSchema`. |
| G14 identity/bridge | Explicit aliases, durable origins and opt-in in-process bridge; no implicit forwarding or memory merge. |

Voice, new platforms, streaming, reactive edit/delete/reaction handlers, components, external subscriptions and arbitrary execution are extension features, not enabled by this refactor. Capability flags express these limits.

Regression coverage includes routing, normalized reply PDFs, authority isolation, raw-free binding, durable/uncertain receipts, artifact/private delivery, bounded turns/shutdown, bridge origins, aliases, schema reuse, actual file prompt context and offline Discord registration/execution. Live Discord/provider accounts were not exercised.
