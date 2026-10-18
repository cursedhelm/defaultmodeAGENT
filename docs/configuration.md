# Configuration

`.env` contains credentials only: provider API keys, Discord tokens and GitHub tokens. Per-agent tokens retain their uppercase suffix, such as `DISCORD_TOKEN_MYBOT`. Non-secret environment variables no longer configure the application.

Defaults live in the Pydantic models in `agent/bot_config.py`. `BotConfig` groups conversation, persona, DMN, attention, SPIKE, TODO, bookshelf, reading, logging, Discord, files, search, system, TUI and embedding settings.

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
