# Commands

Every host shares one command catalog and permission policy (`agent/agent_commands.py`).
How you type a command depends on where you are:

| Where | Form |
|---|---|
| Discord | `!name args` (or `@agent !name args`), or the slash command `/name` |
| Local rooms (TUI, web) and the `dmn` CLI | `/name args` in a single-agent room, `/agent HANDLE name args` or `@HANDLE !name args` otherwise |

On Discord, `/persona`, `/think`, `/attention`, `/spike`, `/mentions` and `/reranking`
have typed options, and `/todo` has subcommands. Every other command is registered
as `/name` with a single `arguments` field. Replies to these slash commands are
visible only to you.
In local rooms the person at the terminal is the operator and may run any command.
Results go to a private command log, not the shared room history.

## Permissions

Defaults come from `CommandConfig` in `agent/bot_config.py`, and you can override
them per agent.

| Level | Who | Commands |
|---|---|---|
| Everyone | all users | `help`, `summarize`, `repo_file_chat`, `todo`, `goal`, `todont`, `clear_todos` |
| Everyone, restricted | DM, or Manage Messages / admin | `ask_repo` |
| Manager | admin, or the `bot_manager_role` (default `Ally`) | `add_memory`, `index_repo`, `reranking`, `clear_memories`, `attention`, `think` |
| Admin | Server Administrator or Manage Server | `kill`, `resume`, `get_logs`, `dmn`, `reader`, `mentions`, `persona`, `search_memories`, `spike` |

Admins can run manager commands. On Discord, a DM counts the roles you hold in every
server you share with the agent. Anyone can run the TODO commands, but the TODO
service checks list ownership and sharing grants.

**Self-actions.** The agent may run a command by writing a line that starts with `!`
in its reply. Only `bot_action_commands` are accepted: `help`, `dmn`, `reader`,
`persona`, `add_memory`, `ask_repo`, `search_memories`, `kill`, `attention`, `todo`,
`goal`, `todont`. A self-action runs with the agent's own identity. It never borrows
the admin rights of the account it runs under.

## Reference

### Everyone

**`help`**: lists the available command names.

**`summarize [channel] [count]`**: summarizes the last `count` messages (default 50,
maximum 150) of this channel or another one, and sends the result privately (a DM
on Discord). Both the agent and you must be able to read the target channel. The
summary is also stored as a memory under your id.

**`ask_repo <question>`**: answers a question from the indexed GitHub repository
(searches the index and reads the top files). Run `index_repo` first. Allowed in
DMs, or for users with Manage Messages or admin.

**`repo_file_chat <file_path> <task>`**: discusses one indexed file, e.g.
`repo_file_chat agent/memory.py explain the save path`.

**TODO lists**
- `todo` or `todo list`: show a list
- `todo add <text>` or `todo <text>`: add an item
- `todo remove <text>` or `todont <text>`: remove the closest matching item
- `goal [text]` or `todo goal [text]`: set the list's goal, or show the list
- `clear_todos confirm` or `todo clear confirm`: clear a list and its goal
- `todo share @HANDLE view|edit|revoke`: grant or revoke access to your list
- Add `--user @HANDLE` to work on someone else's list, if they have shared it with
  you.

### Manager

**`add_memory <text>`**: stores the text as a memory under your id.

**`index_repo [list|status|BRANCH]`**: with no argument, indexes the configured
repository's `main` branch. A branch name indexes that branch instead. `list` shows
indexed file paths and `status` shows the number of indexed terms. Needs
`GITHUB_TOKEN_<AGENT>` (or `GITHUB_TOKEN`) and `api.github_repo`.

**`reranking [status|on|off]`**: turns embedding (hippocampus) reranking of
recalled memories on or off.

**`clear_memories confirm`**: deletes all memories stored under your id. Without
`confirm` it only explains what it would do.

**`attention [status|on|off]`**: controls topic-based attention triggers. When off,
the agent still answers mentions, replies and DMs.

**`think [default|none|minimal|low|medium|high|max|<tokens>]`**: sets or shows how
much the model thinks before replying. Local servers (llama-server, Ollama,
Unsloth) accept levels only, so a token budget is sent as the nearest level. The
saved default is `persona.thinking`.

### Admin

**`kill`** / **`resume`**: pauses or resumes foreground processing. While paused, the
agent ignores messages but still accepts commands, and the DMN and READER skip their
cycles. Accumulated state is kept.

**`get_logs [all|bot|api]`**: exports the agent's committed SQL logs as JSONL
attachments (up to 1 MB each) and sends them privately.

**`dmn [status|start|stop]`**: controls the Default Mode Network loop.

**`reader [status|start|stop]`**: controls the background READER. Status also shows
the current book, position and library counts. Stopping keeps the saved cursor.

**`mentions [status|on|off]`**: whether `@name` in replies is converted into a real
Discord mention.

**`persona [0-100]`**: shows or sets the amygdala arousal level, which is the reply
temperature. The next DMN cycle recalculates it from memory density, so a manual
setting lasts only until then.

**`search_memories <query>`**: BM25 (keyword) search of stored memories. In a DM
only your memories are searched; elsewhere all are.

**`spike [status|on|off]`**: turns SPIKE / SEEKING outreach on or off. Status
reports on or off only. See [SPIKE](spike.md).

## Notes

- `index_repo`, `ask_repo` and `repo_file_chat` need GitHub configuration.
- To analyze a file, attach it to a normal message to the agent. There is no
  separate command.
- Memory and repository search are lexical (BM25). Embedding reranking applies to
  conversational recall when `reranking` is on, not to `search_memories`.
