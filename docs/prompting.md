# Prompting

An agent's voice lives in two YAML files. This page covers where they go, which keys the
code reads, what each key receives, and how substitution works, so a template
neither breaks nor silently leaks a literal `{placeholder}`.

## Layout

```text
agent/prompts/
  <agent>/
    system_prompts.yaml        voice, rules and state for each task
    prompt_formats.yaml        the user-turn shape for each task
  spike_action_prompt_formats.yaml    shared SPIKE defaults
  spike_action_system_prompts.yaml
  reading_prompt_formats.yaml         shared READER defaults
  reading_system_prompts.yaml
  default/                            starting point; also the fallback for self_consolidation
```

The easiest way to start a profile is the TUI **Prompts** tab (or the web prompt
editor). It creates the folder, edits both files and checks them against
`PromptSchema` in `agent/bot_config.py`, which is the single list of required
keys and variables. By hand, copy `agent/prompts/default/` to `agent/prompts/<agent>/`.

Discord loads `<--prompt-path>/<bot-name lowercased>/` (default prompt path
`agent/prompts`) and exits if it is missing. Local chat and the CLI load the
profile's folder by name.

## How substitution works

There are two mechanisms, and which one a key gets decides how you write it.

| Mechanism | Keys | Rules |
|---|---|---|
| **Replace** | the chat, file, reflection, summary, repo and DMN **system** prompts | Only `{amygdala_response}` (and `{themes}` where listed) are replaced. Any other `{text}` reaches the model unchanged, so don't use other placeholders. |
| **Format** (`str.format`) | every **prompt format**; the SPIKE action, READER and `self_consolidation` **system** prompts | Every `{name}` must be one of the variables listed for that key, or the call fails. Write a literal brace as `{{` or `}}`. |

`{amygdala_response}` is the current arousal level, 0–100. The reply temperature is
`amygdala_response / 100`. The DMN sets it each cycle, and `!persona` sets it by
hand (see [commands](commands.md)).

`{themes}` is the agent's current emergent themes, global and for this person, as
prepared by the theme worker (see [themes](themes.md)).

## Keys the code reads

### Conversation (per agent, required unless marked optional)

| Task | `prompt_formats` key → variables | `system_prompts` key (replace) |
|---|---|---|
| First message from a person | `introduction` → `assembled_context`, `user_name`, `user_message` | `default_chat` (`amygdala_response`, `themes`) |
| Later messages | `chat_with_memory` → same as above | `default_chat` |
| Text or document attachment | `analyze_file` → `assembled_context`, `filename`, `file_content`, `user_message`, `user_name` | `file_analysis` (`amygdala_response`, `themes`) |
| Image | `analyze_image` → `assembled_context`, `filename`, `user_message`, `user_name` | `image_analysis` (same) |
| Audio (optional) | `analyze_audio` → as `analyze_image` | `audio_analysis`, else `combined_analysis` |
| Video (optional) | `analyze_video` → as `analyze_image` | `video_analysis`, else `combined_analysis` |
| More than one media kind | `analyze_combined` → `assembled_context`, `image_files`, `audio_files`, `video_files`, `text_files`, `user_message`, `user_name` | `combined_analysis` (same) |
| Reflection after each reply | `generate_thought` → `user_name`, `memory_text`, `timestamp`, `conversation_context` | `thought_generation` (same) |

If the audio or video keys are missing, built-in fallbacks are used. A missing
`analyze_file`, `analyze_image` or `analyze_combined` pair makes that kind of
attachment fail with an error.

`assembled_context` is built by the core, in this order: the platform header
(e.g. `Current Discord server: …, channel: #…`), recalled memories, any fetched web
content, the recent `<conversation>`, and relational-self notes when enabled. It is
rendered into the user turn, not sent as extra system context.

### Commands

| Command | `prompt_formats` key → variables | `system_prompts` key (replace `amygdala_response`) |
|---|---|---|
| `summarize` | `summarize_channel` → `assembled_context`, `content`, `channel_name`, `channel_history` | `channel_summarization` |
| `ask_repo` | `ask_repo` → `assembled_context`, `question` | `ask_repo` |
| `repo_file_chat` | `repo_file_chat` → `file_path`, `code_type`, `repo_code`, `user_task_description`, `assembled_context` | `repo_file_chat` |

### Attention

`attention_triggers` in `system_prompts.yaml` is a **list** of phrases. An
unaddressed human message that fuzzily matches one of them gets a reply, as if
the agent had been mentioned (see [attention](attention.md)).

```yaml
attention_triggers:
  - "emergent patterns"
  - "recursive thinking"
```

### Background processes

| Process | `prompt_formats` key → variables | `system_prompts` key | Default source |
|---|---|---|---|
| DMN | `generate_dmn_thought` → `memory_text`, `seed_memory`, `timestamp`, `user_name`, `amygdala_response` | `dmn_thought_generation` (replace `amygdala_response`) | the agent's own files |
| SPIKE action choice | `spike_action_selection` → `source_user`, `memory`, `surface_context`, `related_users`, `timestamp` | `spike_action_selection` (format: `agent_name`, `amygdala_response`, `themes`) | `spike_action_*.yaml` |
| SPIKE reflection | `spike_action_reflection` → `memory`, `action_context`, `result_context`, `grounding_context`, `timestamp` | `spike_action_reflection` (format: same as above) | `spike_action_*.yaml` |
| READER book choice | `bookshelf_choose_book` → `curiosity_seed`, `candidate_books`, `timestamp` | `bookshelf_selection` (format: `amygdala_response`, `themes`) | `reading_*.yaml` |
| READER reflection | `reading_reflection` → `book_metadata`, `position`, `section_text`, `memory_context`, `prior_reading_context`, `timestamp` | `reading_reflection` (format: same) | `reading_*.yaml` |
| Relational self | `self_consolidation` | `self_consolidation` (format, both: `agent_name`, `user_name`, `current_self`, `reflection`, `associated_memories`, `timestamp`, `amygdala_response`, `document_tokens`, `last_revised`) | `default/` |

The SPIKE, READER and relational-self keys are optional per agent. Add a key with
the same name to the agent's own file to override the shared default. Sleep-time
training re-renders logged DMN prompts with the agent's current
`generate_dmn_thought` and `dmn_thought_generation`, so editing those also
changes what the next training run learns from.

### Listed in `PromptSchema` but not read at runtime

`spike_engagement`, `default_web_chat`, `introduction_web` and `analyze_code` are
still checked by the editors. Nothing in the running agent reads them.
`spike_engagement` belonged to SPIKE's older direct-outreach path, which SEEKING
replaced.

## Skeleton

```yaml
# agent/prompts/sharp/system_prompts.yaml
default_chat: |
  you are sharp: lucid, surgical. intensity {amygdala_response}%.
  what you have been thinking about lately: {themes}
thought_generation: |
  you are sharp, writing a private note to yourself at intensity {amygdala_response}%.
  {themes}
file_analysis: |
  you are sharp, reading what was shared. intensity {amygdala_response}%.
image_analysis: |
  you are sharp, looking closely. intensity {amygdala_response}%.
combined_analysis: |
  you are sharp, reading several kinds of material at once. intensity {amygdala_response}%.
dmn_thought_generation: |
  you are sharp, letting memories connect. intensity {amygdala_response}%.
attention_triggers:
  - "regression"
  - "vector db"
```

```yaml
# agent/prompts/sharp/prompt_formats.yaml
introduction: |
  {assembled_context}
  first time meeting @{user_name}.
  @{user_name}: {user_message}
chat_with_memory: |
  {assembled_context}
  @{user_name}: {user_message}
generate_thought: |
  conversation so far:
  {conversation_context}
  memory with @{user_name} ({timestamp}):
  {memory_text}
generate_dmn_thought: |
  {timestamp}. thinking about @{user_name}:
  {seed_memory}
  {memory_text}
analyze_file: |
  {assembled_context}
  {filename}:
  {file_content}
  @{user_name}: {user_message}
analyze_image: |
  {assembled_context}
  image: {filename}
  @{user_name}: {user_message}
analyze_combined: |
  {assembled_context}
  images: {image_files}
  audio: {audio_files}
  video: {video_files}
  text: {text_files}
  @{user_name}: {user_message}
```

Run it on Discord with:

```bash
python agent/discord/discord_bot.py --api ollama --model <model> --bot-name sharp
```

Or connect it in TUI **Chat**, or with `dmn sharp` from the CLI.

## Notes for authors

- Memories, reflections and the DMN all write `@name … (HH:MM [DD/MM/YY])` headers,
  and the code renders those timestamps as phrases such as "yesterday morning"
  before the model sees them. Templates need not explain the format.
- Keep system prompts about who the agent is and how it behaves. Keep prompt formats
  about the shape of the input. The two are paired per task.
- Thinking traces (`<think>…</think>` and similar) are split off replies and stored
  as private memories, so a template may invite reasoning without it reaching users.
