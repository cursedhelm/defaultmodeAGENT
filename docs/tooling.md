# Tools

Tools in `agent/tools/` come in three kinds:

- **Pipeline helpers** that the code calls for the agent: fetching a link, decoding
  an attachment, fitting text into a budget. The model never calls these directly.
- **Model tools** that the model can call during a reply or a background episode:
  TODO lists, the bookshelf, SPIKE's actions, and relational-self revision.
- **Repository helpers** behind the `index_repo`, `ask_repo` and `repo_file_chat`
  commands.

## Pipeline helpers

### webSCRAPE: links in messages

`agent_core` calls `scrape_webpage` for every URL in a message, in parallel with
memory search.

```python
from tools.webSCRAPE import scrape_webpage
result = await scrape_webpage(url, cache=runtime.cache, user_id=user_id)
```

It returns a dict with `url`, `title`, `description`, `content`, `content_type`,
`error_info` and `image_paths`.

- `content_type` is `text/html`, `youtube`, `twitter`, `html_preview` (raw HTML
  preview when extraction failed) or `none` (nothing fetched). It is never an error
  type, and `error_info` is always `{}`. Details go to the log.
- **YouTube**: metadata and subtitles through `yt_dlp`, de-duplicated into a
  transcript. **Twitter/X**: the tweet. **Pages**: the main article text, with a
  Playwright fallback for JavaScript-heavy pages when Playwright and Chromium are
  installed (`python -m playwright install chromium`).
- With a `cache`, thumbnails and page images are downloaded (up to 4), and the
  local paths are returned in `image_paths`. The core sends them to vision models.
- Long content is chronpressed in parallel chunks, at a strength chosen to hit its
  token target (between 0.3 and 0.92). Fields are then capped: title 50 tokens,
  description 125, content 12,500, transcript 15,000, preview 2,500. The middle is
  cut, keeping about 40% at each end.

### anyDOCER: document attachments

Decodes binary documents to Markdown so a `.pdf`, `.docx` or `.xlsx` enters context
the same way a `.txt` does. It wraps `anydoc`.

```python
from tools.anyDOCER import decode_bytes, is_document, prepare_attachment_text

if is_document(att.filename, att.content_type):
    doc = await decode_bytes(data, att.filename)
    if doc["content_type"] != "none":
        content = await prepare_attachment_text(
            doc["content"], target_chars=config.files.chronpress_target_chars,
            use_chronpression=config.files.use_chronpression)
```

- `decode_bytes` returns `filename`, `content`, `content_type` (`document` or `none`),
  `doc_format` (`pdf`, `docx`, …) and `error_info` (always `{}`). It never raises.
  Encrypted, corrupt and oversized files come back as `none`, and the agent says it
  could not read them.
- The format is detected from the bytes, so a mislabelled upload still converts.
  CSV has no signature, so its extension is used. Supported: Word, PowerPoint,
  Excel, OpenDocument, RTF, EPUB, CSV and PDF.
- Decoding is not budgeting. `prepare_attachment_text` applies the one budget,
  `files.chronpress_target_chars` (default 8,000 characters). Text within budget
  passes unchanged. Above it, text is chronpressed in blank-line chunks (so tables
  and lists stay intact) when `files.use_chronpression` is on (the default).
  Otherwise the middle is replaced with `...`. Plain-text attachments get the same
  treatment.
- CLI, from `agent/`: `python -m tools.anyDOCER -i report.pdf -c -v`.

### chronpression: fitting text into a budget

Lossy, local compression with no model call. It keeps the rarer, locally salient
words in their original order, so the model can rebuild the gist. Full description
and limits: [chronpression](chronpression.md).

```python
from tools.chronpression import chronomic_filter, fit_compressed_units, stats

short = chronomic_filter(text, compression=0.6, fuzzy_strength=1.0, horizon=6,
                         protected_labels=("@Jane Doe",))
fitted = fit_compressed_units(short, 4096)     # whole units, under a token budget
print(stats(text, short))
```

- `compression` (0–1) is a removal strength, not an exact ratio. 0 returns the input
  unchanged, and above 0.8 the output becomes telegram-style pidgin.
  `fuzzy_strength` (0–2) controls an extra pass that drops near-duplicate and
  function words. `horizon` is the word window used to judge salience.
- Code, URLs, mentions, quantities, quoted text and `protected_labels` are kept
  exactly (`chron_spans.py` masks and restores them). Surrounding prose can still lose
  meaning at high strength.
- Used by webSCRAPE, anyDOCER, conversation-history compression
  (`conversation.context_compression_enabled`), SPIKE's surface summaries, and the
  DMN's optional no-model mode (`dmn.use_chronpression`).
- CLI: `python agent/tools/chronpression.py -i in.txt -o out.txt -c 0.6 -f 1.0 -v`.

## Model tools

The model sees these as function tools. Each family builds an `AgentToolBundle`
(`tools/bundle.py`): a list of `ToolSpec`s plus the async functions that implement
them. `tools/factory.py` binds the bundles to the current speaker for each reply
(`foreground_tools`) and to the agent itself for SPIKE (`background_tools`).
`merge_tool_bundles` refuses duplicate names, because the names are what the model
sees. The binding rules are in [hooks](HOOKS.md#71-request-bound-tools).

| Family | Tools | Available in | Notes |
|---|---|---|---|
| TODO (`tools/todos/`) | `todo_list`, `todo_add`, `todo_remove`, `todo_set_goal`, `todo_clear`, `todo_share` | replies, SPIKE | One shared database (`todo.database_path`). The acting person comes from the message and cannot be set by tool arguments. Lists of other people need a sharing grant. Turned off by `todo.enabled = false`. |
| Bookshelf (`tools/bookshelf/`) | `bookshelf_status`, `bookshelf_list`, `bookshelf_begin`, and `bookshelf_add` when a PDF/EPUB is attached | replies, SPIKE (without `bookshelf_add`) | Per-agent library. READER also uses `bookshelf_begin` to choose a book. See [bookshelf](bookshelf.md). |
| SPIKE actions (`dmn/spike.py`) | `spike_reach_channel`, `spike_message_user`, `spike_search_user_memories`, `spike_choose_silence` | SPIKE only | Each is offered only when eligible, and at most one outward message goes out per episode. See [SPIKE](spike.md). |
| Relational self (`tools/selves/`) | `self_revise` | self-consolidation only | Saves a revised relational-self document. See [relational self](relational_self.md). |

To add a family:
1. Write `build_<name>_tool_bundle(service, context)` that returns an `AgentToolBundle`.
2. Merge it in `foreground_tools` and/or `background_tools`.
3. Take the acting identity from the request context, never from tool arguments.

## Repository helpers (discordGITHUB)

Despite the name, nothing here is Discord-specific. The repo commands in
`agent_commands.py` use it on every host.

- `GitHubRepo(token, "owner/name")` wraps PyGithub. `get_file_content(path)` refuses
  files over 1 MB.
- `RepoIndex(agent_name)` is a small keyword index over the repository's files,
  cached at `cache/<agent>/repo_index/repo_index.pkl`. `search_repo_async(query, k)`
  returns `[(path, score), …]`.
- `process_repo_contents(repo, "", index, branch=...)` walks the repository and
  indexes files whose extension is in `files.allowed_extensions`.
- Needs `GITHUB_TOKEN_<AGENT>` (or `GITHUB_TOKEN`) and `api.github_repo`.

## Unused

`discordSUMMARISER.py` (`ChannelSummarizer`) is no longer called. The `summarize`
command reads history through the surface gateway and prompts the model directly
in `agent_commands.py`. `discordGITHUB.start_background_processing` is also unused.
