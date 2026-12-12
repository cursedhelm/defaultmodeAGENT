# Local chatrooms

Chat now hosts persistent local rooms and several agents without a Discord connection. Create a room, select a bot/API/model and user identity, and choose **Add bot to room**. Repeat for other agents. Select a connected agent and add it to another room to reuse the same mind and connection.

The member list shows each participant's mention handle. Send `@SHOGGOTH your question`, or reply to one of its messages using the reply field. Mentions and replies address agents, including messages from other bots; humans can also activate each agent's configured topic attention. A DM room answers its human participant without a mention. Create one with `/room dm NAME`, select it, and add one agent.

Room names and display names are presentation. Stable IDs preserve history and memory ownership. Duplicate names receive distinct handles. Existing indexed user IDs remain their memory ownership keys. Choosing a historical user is a local testing persona; terminal administration remains the local operator's authority.

The shared transcript survives restart and supplies recent channel history to the ordinary agent pipeline. Every agent retains its own interactions, reflections, themes, tools, and logs. Group-room recall can use that agent's broader index, matching current Discord channels; group rooms do not establish private memory compartments. DM recall is scoped to the human author's memories.

## Conversation controls

- **Create** adds a named group room; the room picker switches the visible transcript.
- **Remove** removes the selected bot from this room without clearing its memories or disconnecting its other rooms.
- **Disconnect** shuts down the selected bot's local runtime. Reconnect to change its API/model or reload configuration.
- **Stop** cancels pending reply chains originating in the current room. Already committed messages remain.
- **Older** loads more saved transcript messages.
- The reply field accepts a message's displayed ID prefix and triggers its author if that bot is connected in the room. Explicit mentions can address additional bots. The attachment field accepts an explicitly chosen local file path; its bytes are copied into managed storage before delivery.

Code snippets, quoted lines, email addresses, and URL paths do not become mention notifications. Status messages, command results, and errors do not start new bot turns. Root chains have configurable turn, depth, queue, and timeout limits; per-agent limits can tighten the environment defaults. Already executed tool side effects are not undone by cancellation.

## Commands and tools

`/help` shows commands. In a single-agent room, `/persona 75` targets that agent. With several agents, use `/agent HANDLE persona 75` or `@HANDLE !persona 75`. Commands execute directly rather than being sent to a model as chat text; commands whose actual operation needs inference, such as summaries, still make their normal API call.

Use `//text` to send literal conversation text beginning with `/`.

| Command | Examples |
|---|---|
| Rooms | `/room list`, `/room create research`, `/room dm private`, `/room add HANDLE`, `/room remove HANDLE` |
| Arousal and attention | `/agent HANDLE persona 75`, `/agent HANDLE attention on` |
| State toggles | `mentions`, `reranking`, `spike`, each with `status`, `on`, or `off` |
| Foreground processing | `/agent HANDLE kill`, `/agent HANDLE resume` |
| Background processing | `/agent HANDLE dmn start`, `/agent HANDLE reader start`; `status` and `stop` also work |
| Memory | `add_memory TEXT`, `search_memories QUERY`, `clear_memories confirm` for the invoking persona |
| Todos | `todo list`, `todo add TEXT`, `todo remove SELECTOR`, `todo goal TEXT`, `todo clear confirm`, `todo share @HANDLE view\|edit\|revoke` |
| Todo targets | Add `--user @HANDLE` to select a mentioned participant; otherwise the command uses the invoking persona |
| Summary | `summarize [ROOM] [COUNT]`, constrained to an agent-accessible room |
| Repository | `index_repo [BRANCH]`, `index_repo list`, `index_repo status`, `ask_repo QUESTION`, `repo_file_chat FILE TASK`; requires configured GitHub capability |
| Logs | `get_logs all`, `get_logs bot`, `get_logs api`, queried from the selected agent's SQL log database |

Command results are marked private and saved separately from room messages. They stay out of shared conversation history. Switching away clears their transient display; room transcripts remain saved. Human command execution uses local operator authority, while bot-authored addressed commands and embedded self-actions are restricted by the existing bot action allowlist. Bots never inherit the operator's manager authority.

Model tool calls use existing todo ownership/sharing policies and the receiving agent's bookshelf. Reply authors and explicit mentions become resolvable tool targets, without granting access by themselves. Attached PDF/EPUB bytes enable `bookshelf_add`. Bookshelves and reading cursors stay per agent; existing shared todo storage keeps its domain ownership rules.

## Background activity and persistence

Local SPIKE uses room membership, saved history, recent engagement, participant resolution, and managed sends as its surface capabilities. It keeps the existing bounded SEEKING actions, silence behavior, and durable outcome/reflection store. Outward messages enter the same room pipeline and mention limits as foreground replies. Local private outreach is limited to a related human sharing a current accessible surface; agent outreach uses shared channels.

DMN and READER are initialized but start stopped in Chat. Start them explicitly using commands. They operate on the agent's existing index/library, independently of which room is visible. Their state is shut down with the runtime. This differs from Discord's automatic startup and avoids beginning ongoing background inference merely by adding a bot to a local room.

The canonical room store is `cache/tui_environment/chat.sqlite3`; managed attachments live beside it. Full original messages, reply references, media links, memberships, and delivery states are retained there. Agent memory caches and per-agent SQL logs remain in their existing locations. Optional temporal compression affects disposable prompt history only, preserving full room text and full reflection input.

Interrupted deliveries are marked on restart and are not automatically replayed. Offline memberships survive restart, but reconnecting agents does not replay old mentions. Chat and Launch guard against hosting a second writable runtime for the same profile; disconnect a Chat profile before starting it on Discord. Simultaneous cross-process hosting of one agent is not implemented.

An OS runtime lease also protects a profile across updated Chat/Discord processes, releasing automatically if a process exits. Restart previously running agents to pick up this protection.

The initial room UI does not yet include mention/command autocomplete, reactions, role mentions, threads, message edits, or remote-user authentication. Slash commands are local parsed commands, not Discord interaction objects. The source exploration and broader extension plan remain in [the design document](tui_chatrooms_design.md).
