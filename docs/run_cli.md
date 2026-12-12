# Terminal chat

Install the launcher once from the checkout:

```powershell
.venv\Scripts\python.exe install_cli.py
```

It writes `%USERPROFILE%\.local\bin\dmn.cmd`, pointing at this checkout's virtual environment, and adds that directory to the user PATH if needed. Open a new terminal after installation. Moving the checkout requires rerunning the installer. `--dry-run` shows the destination and exact wrapper without writing anything. An unrelated existing `dmn` command is never overwritten.

From any directory:

```powershell
dmn --list
dmn loop
dmn loop --provider llama-server --model "YOUR_MODEL_ID"
dmn loop --doctor
```

Without a saved provider the prompt starts disconnected. Choose a connection, then save it explicitly:

```text
/providers
/models llama-server
/use llama-server YOUR_MODEL_ID
/config save
kia ora
```

`/provider PROVIDER` uses that provider's configured default model. `/model MODEL_ID` changes the current provider's model. Manual model IDs are accepted even when discovery returns nothing. A switch waits for the current foreground turn and active inference; queued turns then use the selected runtime route. There is no extra request-snapshot or hyperparameter override policy in this interface. Model/provider changes retain the independent embedding configuration.

Enter sends; Alt+Enter inserts a line. Multiline paste, command history, Tab completion and quoted Windows file paths are supported. Ctrl+C clears input and stops foreground reply chains and queued CLI operations; Ctrl+D/EOF or `/exit` closes the runtime. Generation stays asynchronous, so `/queue`, `/status` and `/stop` remain usable. Existing configured turn/transport limits apply; the CLI adds no inference deadline.

Terminal logs default to warnings and errors, including logs written by background saver threads. Routine memory/search/save INFO messages stay out of the chat display. Existing SQL activity logging retains its configured behaviour. Progress occupies one updating line beneath the prompt, without appending timing messages to scrollback or reporting background reflection as an idle foreground turn. `/queue` still exposes delivery IDs and scheduler counts.

The shared logger applies this console policy before service construction and to new handlers created afterward. SPIKE engagement loading uses the same logger; the complete engagement list is recorded as a `spike_engagement_loaded` SQL event. Console records follow the active loading display or input prompt, including records emitted by background threads.

The activity bar shows the agent and current user, observed activity, total request time and subsequent human messages queued:

```text
LOOP · @frase │ Remembering…                    │ 3s elapsed
LOOP · @frase │ Reading notes.txt… · 2/3        │ 8s elapsed
LOOP · @frase │ Thinking…                      │ 42s elapsed · 1 message queued
LOOP · @frase │ Ready
```

Activities include Loading, Preparing, Reading, Remembering, Compressing, Waiting for model, Thinking, Searching, Updating, Saving and Retrying. Tool actions use familiar subjects such as Updating todos. File position and retry counts appear when known. Elapsed time spans the entire request, including waits, rather than restarting at each stage. Brief phases are smoothed to reduce flicker; narrower terminals prioritize activity and elapsed time.

Foreground work owns the main activity. `/background on` opts into a muted reading/reflecting suffix while otherwise ready; `/background off` restores the quiet default. Paused processing shows `/resume`, missing model selection shows `/use`, failures remain visible until a new action, and cancellation moves through Stopping to Stopped. The bar reflects actual preparation and generation: audio conversion shows Preparing audio; it does not claim transcription. No generation percentage or estimated completion time is supplied.

Presentation cadence and smoothing live in `CLIConfig`: `progress_interval_seconds` (default 0.25), `status_delay_seconds`, `status_minimum_seconds` and `status_completion_seconds`. `/status` includes the current activity. `/progress off` hides the bar.

```text
/verbosity WARNING
/progress off
/thinking on
/recall on
/config save
```

`/thinking on|off` displays thinking traces returned by the model for foreground replies; it does not enable reasoning in the provider or change trace storage. Traces are hidden by default. The display preference is independent of DMN/reflection calls. `/recall on|off` controls the `Recalled Memories:` display; displayed memory text is complete rather than the shortened prompt representation. Both preferences and the log/progress settings can be remembered with `/config save`.

## Commands and settings

`/help` lists CLI commands and the complete shared command catalog. Existing operator functions include `/persona`, `/attention`, `/mentions`, `/reranking`, `/spike`, `/kill`, `/resume`, `/dmn`, `/reader`, memory commands, TODO/goal commands, log exports and repository commands. Their configured services and permissions still apply. Model self-actions retain the existing restricted allowlist.

```text
/tools
/persona 60
/dmn start
/reader start
/queue
/set top_p 0.9
/set max_output_tokens 4096
/set conversation.max_history 24
/settings
/config diff
/config save
/reconnect
```

Bare sampling fields use the existing `SamplingConfig` validation and update the current runtime default safely between inference calls. The framework can derive or replace these defaults: ordinary chat/file generation derives temperature from persona arousal, and DMN may update it. `/set temperature` does not force a value over that policy; use `/persona` to change current arousal.

Other dotted fields are validated against `BotConfig`, staged, and applied to a recreated runtime after `/config save` and `/reconnect`. For example, reasoning defaults live at `providers.llama_server.options.reasoning.enabled`, and read timeouts at `providers.llama_server.timeouts.read_seconds`. JSON scalars are required (`true`, `null`, numbers, or quoted strings). `/settings` separates staged config from current API sampling. `/config reload` discards staged config; it does not reset a running API client until reconnect. Saving preserves unrelated config sections and rejects an externally changed config file.

The approved engine accommodations are `CLIConfig`, the synchronous `on_memories_recalled` callback, and optional progress notifications at existing processing boundaries. The progress events carry activity IDs, safe request context and optional subjects/counts; they observe recall, reading, compression, tool execution and retries. Retrieval, ranking, inference, scheduling and prompt limits retain their existing behaviour. Credentials remain in the application's `.env`; they cannot be edited with `/set`. Provider/model selections are saved under `cli`; sampling and other shared config edits affect the selected profile's other interfaces after their normal reload.

Saved terminal identity, session-directory and presentation defaults take effect on the next invocation. Use `/user`, `/new` or provider/model commands for explicit session changes now.

## Files and modalities

```text
/attach ".\notes with spaces.pdf"
/attach "C:\images\example.png"
Compare the document with this image.
/attachments
/detach all
/artifacts
/save FILE_ID ".\result.jsonl"
/open FILE_ID
```

Attachments are copied to managed storage and sent with the next message. Supported extensions and byte/duration limits come from existing `files` and `tui` models. `/save` preserves exact original bytes and refuses to replace an existing file unless `--force` is supplied. `/open` explicitly opens a managed export in its associated application. `/get_logs` and `/logs` preserve shared command artifacts as files.

The existing pipeline handles text/code/documents, images, audio files and sampled video frames, subject to the chosen model/provider. Audio/video preparation needs `ffmpeg`; `/doctor` reports its resolved path. Video analysis uses sampled frames and does not extract the audio track. Native generated audio/image/video, live microphone/camera capture and speech playback need additional framework backends; this interface provides existing multimodal file input, text output and typed file artifacts.

The current foreground tool bundle is bound to the operator, agent, room and pending files. `/tools` reports that actual bundle, including conditional PDF/EPUB bookshelf tools. Invoking from a directory does not add shell execution or automatic filesystem access.

## Sessions and scripts

```text
/sessions
/new
/resume-session SESSION_ID
/user research "Research operator"
/users
/user @username
/history 30
/reply MESSAGE_ID
/pwd
/cd "C:\work\another project"
```

The last session for the selected agent/human identity resumes by default. `--new` starts a transcript; `--session ID` explicitly resumes one. A session is not replayed on startup. Save or reload pending shared/runtime config before switching sessions; CLI display preferences can stay staged. `/new`, `/resume-session` and `/user` reconnect through the existing runtime lifecycle; background jobs stop on disconnect and periodic DMN/READER need starting again. Foreground completion does not imply all reflective/background work has finished; exiting cancels remaining owned work through the existing close hooks.

Each profile has one writable runtime across CLI, web, TUI and Discord. Disconnect the other host before starting that profile here. Each CLI session also has an exclusive host lease.

The default human identity is the same `tui:user:local` used by the local web interface. `/users` lists existing memory owners and offline names, with IDs, platforms and memory counts. `/user @username` or `/user ID` selects an existing owner, adopts the resolved username, and opens that owner's CLI session. The prompt and model-facing author use that name. Discord IDs, `discord:ID` and Discord mention syntax resolve to the exact existing memory key; a raw numeric legacy owner stays numeric, so its memories remain available. The existing principal mapping preserves linked Discord tool ownership. Ambiguous usernames require an explicit ID. An optional name overrides the offline name.

Startup equivalents are `dmn loop --users` (no provider connection) and `dmn loop --user @username`. `/config save` after `/user` remembers the selected ID/name. `--name NAME` supplies an explicit display name. Name discovery uses existing memory headers and the TUI name cache; it does not make a Discord request or send anything on that platform. Transcript isolation does not erase or partition the agent's canonical memory, relational selves or tools. Local `tui:` transport labels are retained for compatibility with the existing room adapter.

Default storage:

```text
cache/
  loop/
    config_overrides.json
    runtime.lock
    ...existing agent memory, selves, logs and domain stores...
  cli_environment/
    SESSION_ID/
      session.json
      host.lock
      chat.sqlite3
      delivery_*.sqlite3
      input.history
      attachments/HASH
      exports/FILE_ID/FILENAME
```

`cli.session_directory` controls the session directory beneath the existing cache root. The installed checkout anchors engine-relative paths and `.env` loading. The invocation directory is the logical workspace for explicit files; `/cd` changes only that workspace.

```powershell
dmn loop --provider ollama --model MODEL_ID --prompt "Summarise this" --attach .\notes.txt
Get-Content .\question.txt -Raw | dmn loop --provider ollama --model MODEL_ID --format json
```

`--format json` emits newline-delimited result events with text, message/file IDs and attachment metadata. Diagnostics and progress use stderr. Failed foreground deliveries return a nonzero exit code. CLI help and `/doctor` perform no generation. Provider connection initializes existing services, which may recover pending background work as in the TUI.

Remove the launcher to uninstall; remove its user PATH entry only if nothing else uses that directory. This does not remove agent data.
