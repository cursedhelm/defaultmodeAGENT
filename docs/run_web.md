# Browser operator interface

From the repository's virtual environment:

```powershell
python run_web.py
```

Open **http://127.0.0.1:8765**. The same Python process serves the application and its API. No Node build step or separate frontend server is required. Run one server worker; the application owns one local runtime registry.

The top selector chooses an agent profile. Pink uses the older GUI's `#ff9c9c` palette; Dark inverts pink/black; Mono uses white, black and grey. Theme selection is saved in that browser. Opening or refreshing the page does not start agents or model generations.

## Workspaces

| View | Operations |
| --- | --- |
| Launch | Discover providers/models, select independent generation/DMN/READER routes, start/stop Discord processes, inspect captured process output, and configure/check/start/stop an owned embedding server. Model inputs allow manual entry. |
| Logs | Search and filter committed SQL records, follow or page backward, open full event details and export JSONL. Process stdout remains a separate view. |
| Prompts | Edit both YAML documents, validate tokens, save with revision checks and create profiles. Existing schema omissions are shown as warnings; saves cannot introduce new omissions. New profiles fill the current schema's required tokens without changing existing templates. |
| Memory | Search by text/owner, inspect full memory text, stage update/delete/replace/owner deletion, preview affected counts and commit an offline checkpoint. Inspect relational-self documents and pending consolidation metadata. |
| Viz | Use the existing sparse graph and LSA/PCA/UMAP projection/cache hooks. Select/cycle overlapping nodes, follow connections, search, filter users, pan and zoom. Refresh State rereads the source; Rebuild Map recalculates the projection. Large views are sampled within the configured transfer budget; search and node details still use the complete graph. |
| Config | Browse schema-derived forms for nested settings, nullable fields, enums, collections and provider profiles. Save changed fields, reset a section or reload. Credential values are excluded. |
| Chat | Use existing persistent local rooms, human/historical personas and agent runtimes. Add agents, mention/reply, attach files, invoke existing commands/tools, inspect private command results, stop room reply chains, remove membership or disconnect a runtime. |

Saved configuration/prompts apply on the next launch/reconnect. Live controls in Chat dispatch existing commands through the room environment and command policy. Use `/help`, `/agent HANDLE COMMAND`, or the Command picker; TODO, bookshelf and repository functionality retains its existing capability and ownership checks.

## Ownership and lifetime

Closing a browser tab detaches the view; it does not disconnect agents. Explicit process Stop, runtime Disconnect, Stop room and server shutdown remain distinct actions. The server stops its own subprocesses/embedding server on shutdown and closes its local runtimes. It never stops an embedding server it merely discovered.

Local Chat is shared with the TUI through `cache/tui_environment/chat.sqlite3`. One UI host at a time owns that room environment. A host lease avoids marking another host's pending deliveries interrupted. Close the other Chat host before using this one. Profiles also retain their existing exclusive runtime leases across Discord and local Chat.

Active profiles are read-only in the checkpoint editor. Offline commits acquire the profile lease, check the loaded revision, apply the TUI's memory-editing functions and preserve additional checkpoint metadata. Refresh before editing a checkpoint that another operator changed.

External Discord processes expose their existing read-only snapshots and committed logs. The browser can manage discovered process lifetime, but it does not invent remote background/persona controls. Queue state and live controls are available for application-hosted local runtimes. Generation continues through the existing `call_api`, turn coordinator and per-agent scheduler; the DMN/READER offbeat rules remain unchanged.

## Configuration and credentials

`WebConfig` in `agent/bot_config.py` defines loopback host/port, default theme, page sizes, bounded event/operation history and map transfer limits. These are application defaults read at startup, shown read-only in the per-agent Config view. Per-agent settings continue to use the existing `config_overrides.json` and Pydantic validation.

Credentials remain in `.env` and are resolved by existing provider hooks. The API returns credential availability, not values. The application binds locally, enforces same-origin mutation requests and renders chat/log/prompt data as text. Uploaded files are copied into existing managed attachment storage and downloaded as attachments rather than executed as pages.

The older standalone `gui/memory_editor.py` and `gui/prompt_editor.py` entry points remain available for compatibility. The new application does not use their global cache or standalone mutation routes. The detailed [implementation plan and hook map](docslop/web_app_plan.md) records the source boundaries.
