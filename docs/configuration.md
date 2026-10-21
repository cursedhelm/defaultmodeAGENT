# Configuration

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

Each provider's `timeouts` is a validated `RequestTimeoutConfig`: `read_seconds=null` allows the model response to take as long as needed, while connection, request upload and connection-pool limits remain 10, 60 and 60 seconds. Set `providers.llama_server.timeouts.read_seconds` to a positive value to impose a response limit. Model-list discovery uses its own timeout and cache settings. Discord's slash-command response-token expiry is separate from model inference and cannot be extended by these settings.
