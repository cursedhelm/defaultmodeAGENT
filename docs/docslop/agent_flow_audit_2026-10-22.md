# Agent intent and LOOP execution audit

Initial observation: 22 October 2026, approximately 03:01–03:07 NZDT. Follow-up
checked at 09:24 NZDT. Times below are local; SQL stores UTC. The observed
processes predate the changes described here.

**Follow-up outcome:** LOOP created its first relational self at **03:12:22** for
`cursed.helm`, after a restart using Ollama's
`hf.co/unsloth/Qwen3.5-4B-GGUF:Q4_K_M`. SQL event **960970** records the committed
revision, and `cache/LOOP/selves/627977961903226902_self.md` exists. The self API
cycle took about 9.6 seconds, following a completed DMN generation and a READER
call. This verifies the live model/tool write path independently of the new
durability changes. At the follow-up check the earlier LOOP processes had exited
and Unsloth reported no active requests.

## Intended responsibilities

| Flow | Trigger and purpose | Persistent result | Relational self interaction |
| --- | --- | --- | --- |
| Foreground | Discord/TUI input → attention/routing → recall, themes and tools → response | Conversation memory and a queued post-response reflection | Reads the current participant's self into context |
| READER | Slower configured cadence, aligned halfway between DMN beats by default; reflect on the next book section | Reading progress, reflection and agent-owned memory | Supplies experience for later DMN selection |
| DMN | Shared heartbeat grid; associate and consolidate existing memories, skipping missed beats | New thought, association thinning and disconnected-memory cleanup | Reads the seed owner's self; nominates one relationship using the new thought |
| SPIKE / SEEKING | An orphan memory needs grounding; optionally act through available surfaces/tools | Durable action record and reflection; grounded successor may return to DMN | Supplies experience for later DMN selection |
| Relational self | An eligible completed DMN thought has a unique dominant owner | Optional `selves/<userid>_self.md` revision through `self_revise` | Describes the agent in relation to that participant |

```mermaid
flowchart TD
    F[Discord or TUI input] --> C[Recall, themes, existing relational self]
    C --> Q[Shared inference admission]
    R[READER: book section and recalled priors] --> Q
    D[DMN: weighted seed and connected memories] --> Q
    O[Orphan memory] --> S[SPIKE: seek grounding, act or choose silence]
    S --> Q
    Q --> P[Provider: preparation, generation and tool rounds]
    P --> E[Foreground delivery or background reflection]
    E --> M[Memory and domain state]
    M --> D
    D --> O
    P -->|Completed DMN thought| A[Select dominant relationship using pre-insertion evidence]
    A --> J[Durable self job and completed DMN memory]
    J --> W[Self worker: current document plus frozen evidence]
    W --> Q
    P -->|Successful self_revise tool| X[Atomic per-participant self document]
    X --> C
    X --> D
```

Foreground requests take priority over queued background inference. An admitted
call finishes its provider/tool cycle before releasing the slot. This is one slot
per agent runtime, even when the server offers several slots. Server-side prompt
processing and model loading are part of this wait. `inference_started` therefore
means runtime dispatch, not proof that the server has emitted its first token.

LOOP currently has `self_consolidation.enabled=true`, LLM DMN enabled, and
`include_chronpression=false`. The updated scheduler uses `dmn.tick_rate=240`
as a shared heartbeat. READER inherits `system.tick_rate=2400` (40 minutes) and
defaults to `reading.offbeat=true`: DMN is due at minutes 0, 4, 8, ... and READER
at 2, 42, 82, ... relative to the shared clock. Queue waits can delay actual
execution; elapsed ticks are skipped without drifting this phase. The older live
processes observed below used independent sleeps after each completed cycle.
Self creation is event-driven, not a sweep over users.
Memory-weighted selection and dominant-owner attribution do not guarantee equal
coverage or a document for every user.

## What the live evidence showed

| Local time | Evidence | Consequence |
| --- | --- | --- |
| 01:25:39 | SQL event 960716: self consolidation enabled | The later absence of documents was not simply a disabled setting |
| 01:37:45 | SQL event 960740: DMN API call completed, after 719 seconds including client-side overhead | A real generated reflection existed |
| 01:37:46 | Server monitor: READER acquired inference | Other background inference waited |
| 01:37:47 | SQL event 960742: `self_consolidation_started`, selected owner `discord:1308371738933067847` | This old event was emitted before scheduler admission; it did not establish a provider request |
| 01:56:22 | Server monitor: that READER request cancelled; no self request appears in retained monitor history | Code ordering plus the server timeline indicates the self job was waiting when the process was interrupted |
| 01:57–02:03 | API records report exhausted credit / unavailable model on the selected OpenAI configurations | Those attempts could not produce a DMN reflection for consolidation |
| 02:15:49–02:45:06 | SQL event 960880: SPIKE recovery reflection took 1,757 seconds including retry/reload overhead | Startup awaited SPIKE recovery before starting DMN |
| 02:45:07–03:00:50 | READER request ran and was cancelled | Another long call occupied the shared runtime slot |
| 03:01:29 | SQL event 960901: self enabled in the latest process | Effective running configuration confirmed |
| 03:01:41–03:06:45 snapshot | Gemma DMN request active; monitor reported prompt processing, no output; direct slot inspection reported `n_decoded=0` | The latest thought had not yet been generated, so it could not trigger self selection |

No self document existed at the initial capture. That server advertised Gemma with
8,192 context tokens and four slots; the earlier LFM context change does not imply
the same settings for this model. The GPU sample showed 22,014/23,028 MiB allocated
and 100% utilization; system virtual-memory headroom was about 1.8 GiB. These
measurements show resource pressure, but do not isolate the cause of the slow or
stalled prompt processing. No server reload, model change or message delivery was
performed for this audit.

The subsequent monitor record shows the Gemma prompt eventually completed in
about 505 seconds and the request later cancelled during token generation. The
Ollama restart and its successful self revision appear in later SQL records.

The SQL reader correctly resolves `LOOP`/`loop` aliases. Current logs live in
`cache/LOOP/logs/bot_log_loop.db`; the old JSONL files have not been updated since
September. Before this change, API records appeared only at completion and the
TUI Logs page defaulted to automatic refresh off.

Sanitized evidence: `scratch/diagnostics/loop_flow_audit_2026-10-22.json`.
It contains event metadata and server timings, without prompts or credentials.

## Fixed execution and persistence boundary

Previously DMN awaited a second self model call before inserting its own thought
or emitting `dmn_thought_generated`. A queued or slow self call therefore concealed
an already completed DMN generation and made the unfinished episode vulnerable
to process interruption.

```mermaid
flowchart TD
    G[DMN model completes] --> L[Log dmn_generation_completed]
    L --> A[Capture dominant owner and evidence before insertion]
    A --> J[Commit self job with completed thought to SQLite]
    J --> M[Insert and flush ordinary DMN memory]
    M --> D[Log dmn_thought_generated; thin and finish cycle]
    J --> W[Separate background self worker]
    B[Agent restart] --> W
    W --> R[Restore missing ordinary memory; reuse captured evidence]
    R --> C{This episode already committed a self?}
    C -->|Yes| K[Acknowledge job without another model call]
    C -->|No| P[Load latest self; prepare prompt; wait for inference]
    P --> T{Model outcome}
    T -->|Valid self_revise| S[Atomic Markdown plus episode ID]
    S --> K
    T -->|Completed without revision| N[Log skipped and acknowledge job]
    T -->|Failure or interruption| V[Keep job for recovery or retry]
    V --> W
```

The outbox is `cache/<agent>/selves/consolidation.sqlite3`. Each entry preserves
the owner and evidence selected before adding the new thought. Ordinary memory
is flushed before self inference. A successful tool write records its episode
ID in the document metadata, preventing a duplicate write if the process exits
between the write and its acknowledgement. Failed work retries after 240 seconds
by default; the processing toggle and foreground priority apply. A model decision
to make no change is terminal for that episode.

The outbox protects work once its entry has been committed. It cannot recover
pre-change in-memory jobs automatically. Self selection and writing remain
optional: tied/no useful ownership evidence, empty reflections, document limits,
or a model choosing not to call `self_revise` can legitimately yield no file.

## What to look for in Logs

The Logs page now starts with a five-second refresh. Select LOOP and either
**All events** or **API calls**; API calls includes inference lifecycle events.
Full API input/output remains recorded at completion.

| Event | Meaning |
| --- | --- |
| `inference_queued` / `inference_waiting` | Request is waiting for runtime admission |
| `inference_started` | Runtime admitted and dispatched the request; includes queue wait, provider and model |
| `inference_running` | Request still active; periodic elapsed-time update, not a token stream |
| `api_call` | Full API result/error, with the same request ID |
| `inference_finished` | Success, failure or cancellation; elapsed inference time |
| `dmn_generation_completed` | Model/local distillation produced a thought |
| `self_consolidation_queued` | A durable self job was recorded and its ordinary memory saved |
| `self_consolidation_prepared` | Self prompt ready; use `flow=self_consolidation` inference events to follow admission |
| `self_revised` | Markdown committed successfully |
| `self_consolidation_skipped` | Explicit no-change/eligibility reason |
| `self_consolidation_error` | Failure; queued jobs report `pending_retained=true` |
| `self_consolidation_recovered` | A prior file commit was found and acknowledged without repeating it |

Typed controls in `bot_config.py`: `interactions.inference_log_interval_seconds`
(30; 0 disables periodic updates), `self_consolidation.retry_seconds` (240), and
`tui.log_refresh_seconds` (5; 0 disables automatic refresh).

Primary code: `agent/scheduling.py`, `agent/dmn/defaultmode.py`,
`agent/tools/selves/{service,queue,repository,toolset}.py`,
`agent/discord/discord_bot.py`, `agent/adapters/tui_runtime.py`, and
`tui/logs_page.py`. Existing self context enters chat and attachments in
`agent/agent_core.py`; READER and SPIKE retain their separate reflection paths.

Validation: all **416 tests passed**, including frozen owner attribution,
interrupted memory insertion recovery, cancelled self work, duplicate-commit
prevention, inference state/correlation, API log filtering and TUI refresh.
Runtime changes load on the next TUI/agent start.
