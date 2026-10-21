# Configuration

Visualization's disposable cache layout and retention settings are described in
[Viz cache](viz_cache.md).

`.env` contains credentials only: provider API keys, Discord tokens and GitHub tokens. Per-agent tokens retain their uppercase suffix, such as `DISCORD_TOKEN_MYBOT`. Non-secret environment variables no longer configure the application.

Defaults live in the Pydantic models in `agent/bot_config.py`. `BotConfig` groups conversation, persona, DMN, attention, SPIKE, TODO, bookshelf, reading, logging, Discord, files, search, system, TUI and embedding settings.

Shared command authority lives under `commands`; turn limits, principal aliases and optional bridge routes live under `interactions`. Historical command-policy overrides under `discord` migrate on load. See [interaction contracts](interaction_contracts.md) for delivery, lifecycle and routing semantics.

`BotConfig.providers` contains typed provider profiles. Each profile owns `model_name`, `api_base`, `require_auth`, `embedding_model`, `embedding_api_base`, `sampling` and `options`. Sampling, reasoning and server-tool options reuse the validated models in `agent/api_schema.py`. The provider `llama-server` uses the model field `llama_server`.

Per-agent changes belong in `cache/<agent>/config_overrides.json`, or the TUI Config page for supported fields. Nested overrides merge with defaults and are validated before use. For example:

```json
{
  "api": {"github_repo": "owner/repository"},
  "system": {"tick_rate": 800},
  "reading": {"reader_api_type": "ollama", "reader_model": "gemma4:12b"},
  "providers": {
    "unsloth": {
      "api_base": "http://localhost:8888",
      "sampling": {"top_k": 20, "min_p": 0.05},
      "options": {"reasoning": {"enabled": true}}
    }
  }
}
```

Effective precedence is Python model defaults, then per-agent overrides, then explicit launch/request options where supported. Restart agents to apply saved configuration changes. Credentials remain in `.env`; never put them in override files.

Slow inference has no whole-turn deadline by default: `interactions.turn_timeout_seconds` and `tui.turn_timeout_seconds` are `null`. Set a positive number of seconds to enable either deadline. A turn includes retrieval, inference, tool rounds and delivery; queue waiting before admission is separate. Stop/shutdown still cancels foreground turns.

`interactions.pause_background_during_foreground=true` gives each agent's foreground turns priority. DMN, SPIKE, reading and post-response reflections wait while foreground turns are queued or active. A model call already running finishes; new foreground inference then goes ahead of queued background calls. The host admits one model call at a time, before submission to Discord's API worker or the TUI client. Background cycle preparation already underway may finish, but its next model call waits. Periodic loops await their current cycle rather than adding a job for every missed tick. Pending work is held in process memory, and cancelled on shutdown; this is per-agent coordination, not a GPU-wide queue across independent bot processes. Set the flag to `false` to allow background cycles alongside foreground turns while retaining serialized model calls.

DMN and READER share a monotonic heartbeat clock established when the first
periodic processor runs. `dmn.tick_rate` defines the DMN beat; its first cycle can
run immediately. `reading.offbeat=true` places READER halfway between DMN beats,
while retaining its slower interval from `reading.tick_rate` or, when unset,
`system.tick_rate`. That interval rounds up to a whole number of DMN periods so
the offbeat stays aligned. With a 240-second DMN period and a 2400-second reading
interval, DMN is due at minutes 0, 4, 8, ... and READER at 2, 42, 82, ... . A
processor started later joins its next scheduled point on the same clock.
Finishing a slow or queued cycle skips elapsed ticks and preserves the original
phase; it does not generate a catch-up backlog. Turning a processor off and on
also preserves this clock for the life of the runtime. Set `reading.offbeat=false`
to use the exact independent reading interval. These are due times: foreground
priority and the existing inference queue can delay actual execution, and an
active call is allowed to finish. SPIKE and self consolidation remain event-driven.

Each provider's `timeouts` is a validated `RequestTimeoutConfig`: `read_seconds=null` allows the model response to take as long as needed, while connection, request upload and connection-pool limits remain 10, 60 and 60 seconds. Set `providers.llama_server.timeouts.read_seconds` to a positive value to impose a response limit. Model-list discovery uses its own timeout and cache settings. Discord's slash-command response-token expiry is separate from model inference and cannot be extended by these settings.

`self_consolidation.enabled` optionally lets DMN reflections revise per-user
relational selves in the agent cache. The documents become foreground and DMN
context while remaining outside the memory index. Configure the **Relational
self** tab in the TUI and restart the agent. See [relational self consolidation](relational_self.md)
for prompts, owner selection, persistence and limits.

Console logs retain agent vitals, warnings/errors, and complete model input/output.
HTTP client and provider SDK loggers use `WARNING`, suppressing routine request
status lines and SDK payload dumps. Embedding preparation counts are `DEBUG`.
Embedding servers started from the TUI use warning-level native logging; restart
an already running managed embedding server to apply this setting. These display
changes do not truncate agent I/O or remove the full SQL event records.
