# Logging I/O inventory and SQL schema

The live integration now routes BotLogger and API records to per-agent SQL and
uses SQL for the TUI log page and Discord exports. The inventory below describes
the previous boundaries and their mapping. Run the read-only
`utils/audit_logging.py` to enumerate current structured call sites and literal
fields. The initial static inventory contained 24 calls; dynamic diagnostic messages,
external libraries, retries and tool executions require the instrumentation
described below. This is an inventory of current boundaries, not a claim that
every possible runtime operation already emits a record.

## Current integration

- Database path: `cache/<bot_id>/logs/bot_log_<bot_id>.db`, honoring
  `logging.base_log_dir` and `db_pattern`. The earlier shared schema-preview
  database is not used by live agents. Existing legacy SQL tables may coexist
  in a per-agent DB; new writes/query paths use the `log_*` schema.
- `enable_sql` defaults to true and controls both persistent sinks. Older
  overrides explicitly disabling it still disable persistent logging.
  `enable_jsonl` and `jsonl_pattern` are retained as deprecated config fields;
  they no longer cause live JSONL writes.
- A shared per-path writer snapshots nested data, uses a 2048-item queue with
  backpressure, batches up to 64 records per transaction, and exposes futures
  completed only after commit. Failures roll back and are printed to stderr;
  API callers await persistence. Shutdown drains the queue. Runtime log-level
  messages respect the configured level instead of persisting every debug call.
- API success and failure records include elapsed time. Attempts/turn/session
  tables support future finer instrumentation; individual retry/tool-round
  lifecycles and compression observations are not yet emitted automatically.
  Reported tool calls have their own typed rows.
- Private Discord/TUI API clients use the configured agent identity. DMN and
  reader loggers share `bot.logger`, avoiding display-name folder splits.
- Original attachment URLs are carried through normalization and logged before
  conversion, along with filename, MIME type and byte count. API processing
  paths are marked ephemeral. The log retains links, not media binaries; remote
  signed links can expire and temporary local files can be removed.
- `get_logs [all|bot|api]` flushes bot records, queries SQL and generates bounded
  JSONL attachments (up to 1 MiB per source). No persistent export file is
  maintained. Oversized records get a notice with their event number.
- The TUI loads 25 complete events per page off-thread, follows new IDs,
  has an Older page and untruncated on-demand event details. The source selector
  filters All events, Runtime events, or API calls. API pages show full system
  prompts, supplemental context, user content, outputs, and recorded provider
  responses. Search currently matches event metadata.
  Keyword filtering is over event metadata, not the full prompt corpus.
  Polling follows committed records. Older browsing pauses follow mode until
  Refresh/search restores the latest page.
- Launch-card stdout/stderr remains available independently: incremental UTF-8
  decoding and preserves complete lines through EOF. Its RichLog retains the
  full session without a line cap and treats process output as literal text,
  preserving ANSI colors without interpreting prompt contents as Rich markup.
  API console output includes complete system/user prompts, supplemental system
  context, and responses. Full session display uses more memory than previews;
  SQL remains the durable record for browsing historical exchanges.
- `log_import.py` imports primary legacy JSONL in streaming transactions, skips
  backup copies, preserves rejected original bytes as base64 payloads, and
  records source progress. Verified append-only extensions retain the cursor;
  rewritten sources get a separate generation. Originals are not rewritten or
  deleted. `--retry-rejections` retries preserved records after a normalizer fix.

```powershell
.venv\Scripts\python.exe agent/log_import.py --bot BOT_NAME
.venv\Scripts\python.exe agent/log_import.py --bot BOT_NAME --retry-rejections
```

Restart running agents and the TUI to load the integration. Canonical memory,
conversation archives and separate tool repositories retain their own storage;
the SQL logger records observations rather than replacing their domain state.

## Existing producers, persistence and readers

| Boundary | Current behavior | SQL destination / integration work |
| --- | --- | --- |
| `logger.py` `BotLogger.log`, `_emit`, `_schedule`, `_sync_log` | Structured events and level messages; tasks/executor or daemon threads; JSONL append and optional dynamic SQL tables; full record duplicated in `data` and columns. | `log_events` plus typed detail tables. Replace dynamic ALTER TABLE with explicit migrations and one commit-aware writer. |
| `api_client.py` `_BatchedJsonlWriter`, `log_to_jsonl`, `call_api_detailed` | Separate queue, batches of 64, 0.5-second flush interval, queue capacity 2048. Emits after successful logical request; full queue can drop records. | `log_api_calls`, `log_api_messages`, payload references. Start/failure/attempt capture is new work, not existing evidence. |
| `agent_core.py` chat and file analysis | Incoming sanitized source; rendered model context; output cleaning/delivery; memory insertion; background reflection. Success and error events occur at different lifecycle points. | `log_turns`, `log_interactions`, API link, full source/output payloads. Track delivery separately from memory-save completion. |
| `agent_core.py` reflection; Discord command reflection | Full memory input, generated thought and memory insertion. | Child turn, `log_cognition`, `log_memory_operations`. Full source stays distinct from model-input rendering. |
| `defaultmode.py` | Start, related-memory processing, generated thought/error, neighbour thinning and disconnected-memory cleanup. Local chronpression can replace an API call. | `log_cognition` and `log_memory_operations`; generation method identifies local/API computation. No fictitious API record for a local cycle. |
| `spike.py` | Target scoring, orphan memory, energy accounting, prompt before request, silence, outreach/delivery, action completion and reflection. | Cognition fields, event payloads for score arrays/contexts/executions, separate external spike action ID, interaction/API links. |
| `discord_bot.py` compatibility logger | Resolves bot identity from Discord username; runtime can use configured bot name. | Resolve a single bot ID at session creation; preserve display names without creating separate stores. |
| stdlib logging and direct prints | Console handlers do not automatically produce structured BotLogger events. API `_console_preview` can print up to 256,000 characters per preview. | Optional stdlib handler to shared writer; configurable short console previews. Do not recapture persisted events through propagated handlers. |
| `tui/launch_page.py`, `tui/chat_page.py` | Capture stdout/stderr; subprocess launch combines stderr into stdout and drains a pipe for display. | Preserve live display. Structured historical views should query SQL; raw subprocess output can be a distinct optional event source. |
| `tui/logs_page.py` | Loads and parses entire bot JSONL on full/changed refresh, filters in Python, displays last 300 blocks and truncates displayed values to 1000 chars. | Cursor-based SQL pages and filters; fetch payload detail only when opened. This is the major full-file read path. |
| Discord `get_logs`, `log_export.py` | Read bounded 1-MiB tails of bot/API files and send JSONL attachments. | Query committed rows with row/byte limits; serialize exports on demand. Export does not append another persistent file. |
| `BotLogger.query_events`, user/event stats | Enumerate dynamic SQL tables, query separately, merge results in Python. No other current application caller found. | One indexed events query or SQL aggregation; provide compatible result rendering where needed. |
| `utils/fix_logs.py` | Scans JSONL; can rewrite invalid-UTF8 records and discard malformed lines. | Legacy repair/import only. SQL import must record rejected entries and provenance rather than silently changing input. |
| `api_client copy.py` | Older independent API logger. | Excluded from active inventory; no active import found in this audit. |

## Other I/O stays separate

Memory snapshots (`memory_cache.pkl`, debounced atomic save), embeddings and
retrieval, repository indexes, theme/visualization snapshots, bot config and
prompt YAML, launch PID files, and document/media temporary files remain domain
I/O. The spike, todo and bookshelf repositories already have their own SQL state.
Log records can reference these operations but do not replace their state or
become canonical memory. Temporary media may be deleted; logging a filename is
not a guarantee that binary input is retained or a request can be replayed.

Provider network requests/results, transport delivery, tool execution and file
conversion are useful observability boundaries. Currently the API success log
does not provide complete per-retry or per-tool-round history. The tables support
these records without claiming they are already collected.

## Tables and field mapping

Schema source: `agent/log_schema/001_initial.sql`. All IDs are opaque text unless
an internal database sequence is needed. User/channel/provider IDs are text to
avoid numeric assumptions. Common query fields have columns; large content has
payload references; uncommon small fields live in validated JSON metadata.

| Table | Current fields / purpose |
| --- | --- |
| `log_schema_migrations` | Version, migration name, checksum, UTC application time. |
| `log_sessions` | Bot identity, platform, runtime lifetime, code version, redacted config snapshot reference. |
| `log_turns` | Chat/file/reflection/DMN/spike/command flow, parent turn, conversation, user/channel IDs and display names, incoming message ID, lifecycle status. |
| `log_events` | Existing `event`, `timestamp`, user/channel/level/message/error fields; normalized UTC occurrence and ingestion times; raw legacy timestamp; component/source; turn/request correlations. |
| `log_payloads` | Exact full text/structured content, SHA-256, media type, encoding, byte count; shared by references rather than repeated in every event. |
| `log_event_payloads` | Existing named fields: `system_prompt`, `user_content`, `memory_context`, `conversation_context`, `themes`, `scores`, `thinned`, `owners`, `disconnected_memories`, `executions`, etc. Preserve field names and representation. |
| `log_api_calls` | `api_type`, `model`, `conversation_id`, status/times, sampling; existing locally counted tokens become **estimated** tokens; `ProviderResponse.usage` fills separate nullable provider counts, including reasoning/cache usage. Missing counts stay NULL, not invented zeroes. |
| `log_api_messages` | Ordered system/user/supplemental/tool input pieces with payload and representation; attach the actual submitted representation, not reconstructed full history. |
| `log_api_attempts` | Logical request, tool round, retry index, provider request ID, start/end/status/error, optional actual wire request/response references. Requires new lifecycle instrumentation. |
| `log_tool_calls` | Internal execution identity, provider call ID, tool call ID, tool name, arguments/results, errors and lifecycle. Provider IDs are not assumed globally unique. |
| `log_interactions` | `user_message`, `ai_response`/delivered `response`, `reply_to`, `files_processed`, related request, delivery and memory-save status. |
| `log_cognition` | `seed_memory`, thought/reflection output, amygdala, temperature, tension, location, target score/channel, threshold, counts, combination threshold, action/status/grounded/release flags. `event_id` in spike action data maps to `action_event_id`, not the log event ID. |
| `log_memory_operations` | `add_memory`, `clear_user_memories`, thinning and cleanup; memory ID/index generation/hash, affected user/count, full memory and changes references. Index-compacted numeric memory IDs are not permanent identities. |
| `log_media` | Image/audio/video/document metadata and capture status, hash/dimensions/size/duration where known. No mandatory base64 copy into every log. |
| `log_compression` | Budget/age/document/surface pass, policy version, age/strength/fuzzy/horizon, actual input/output token counts, duration/fallback, separate full-source/result references. New capture is not automatically enabled by schema creation. |
| `log_import_sources` | Source path/hash/size, bot, format, progress and counts. Separate source generations if an old file changes. |
| `log_import_records` | Source record position, imported event or rejection/error, optional original malformed bytes/text representation reference. Prevent re-importing the same source position. |

Examples of extension metadata: spike `final_n`, `memory_context_size`, arbitrary
tool-specific metrics, and diagnostic flags. Large collections go to named
payload references rather than swelling `attributes_json`. Metadata is not a
second full copy of the record. Exact content shared across representations can
reuse a payload; representation belongs to the reference. Distinct identical
events remain distinct events: content deduplication must not collapse actions.

## Correlation, ordering and integrity

Create turn/request IDs before work starts and pass them through runtime/API
calls and background tasks. Parent IDs connect reflections to originating turns.
Nullable fields permit truthful legacy imports; do not infer relationships from
similar prompt strings or nearby timestamps. Event `request_id` is an indexed
logical correlation because events can precede the API record. Other persisted
relationships use foreign keys, enabled on every connection.

UTC timestamps retain occurrence vs recorded time; monotonic timers supply
durations. Imported naive timestamps require an explicit source timezone and
keep the original timestamp; unresolved timezone assumptions belong in metadata.
Cursor sequence represents database ingestion, not causal execution order.

Config snapshots exclude credentials. Capture policy controls raw provider
bodies, full prompt payloads, ordinary diagnostics and previews independently.
The schema does not require duplicate provider-response JSON alongside every
parsed field; optional forensic raw capture is an explicit payload reference.

## Queries and database lifecycle

```sql
-- Bounded recent events; payloads are not eagerly loaded.
SELECT id, occurred_at_utc, component, event_type, level, message
FROM log_events
WHERE bot_id = :bot_id AND id < :before_id
ORDER BY id DESC LIMIT :limit;

-- API usage and latency by provider/model.
SELECT provider, model, count(*) AS calls,
       sum(provider_input_tokens) AS reported_input_tokens,
       sum(estimated_input_tokens) AS estimated_input_tokens,
       avg(duration_ms) AS mean_latency_ms
FROM log_api_calls WHERE bot_id = :bot_id
GROUP BY provider, model;

-- Load a selected event's named payloads only on demand.
SELECT r.field_name, r.representation, p.content
FROM log_event_payloads AS r
JOIN log_payloads AS p USING(payload_id)
WHERE r.event_id = :event_id;
```

Indexes support bot cursors, time, event type, user/channel, level, turn/request
and provider/model queries. Arbitrary substring search over full payloads is not
made fast by these indexes; decide on a bounded search or optional FTS index
when replacing the TUI keyword search.

Initialize with:

```powershell
.venv\Scripts\python.exe agent/log_database.py --database cache/BOT_NAME/logs/bot_log_BOT_NAME.db
```

The initializer is idempotent, checks applied migration checksums, rolls back
failed migrations and enables WAL. The database and transient WAL/SHM files are
the persistent I/O; exports are derived. Per-agent databases now contain imported
history and receive live records after restart. The original shared schema
preview is unused. Deployment should choose a local
database path deliberately, including backup/checkpoint and retention behavior.
Do not copy only the DB file while an active WAL contains uncheckpointed data.

Writer integration should snapshot records, batch transactions, expose commit
acknowledgements, use backpressure/error reporting rather than silent drops, and
drain on shutdown. Readers query committed data. Keep a single writer service
per process; do not run schema introspection/ALTER TABLE per event. Avoid routing
the writer's own failure diagnostics recursively through that writer.

Both persistent sinks, TUI/Discord readers and analytics now use SQL. Primary
JSONL archives have been imported without deleting them; see
`docs/log_migration_report.md` for counts and rejected-record provenance.
Finer turn/session correlation, retry-round instrumentation, full-text indexing,
and configurable retention remain separate follow-up work.
