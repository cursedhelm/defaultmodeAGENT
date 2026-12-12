# Bookshelf and READER

Each agent owns an isolated library at `cache/<agent>/bookshelf`. Drop PDF or EPUB files anywhere beneath that directory (the `inbox/` folder is provided for clarity), or ask the agent to add an attached book through its foreground tools.

The managed layout is:

```text
cache/<agent>/bookshelf/
  bookshelf.sqlite3
  inbox/
  books/<title>--<hash>/
    source.pdf|epub
    book.md
    media/
```

On boot, ingestion converts the source to Markdown, extracts available images, creates stable reading chunks, embeds them, and commits metadata plus vectors to SQLite. EPUB structure and assets use anydoc; PDF text, page locators, and images use PyMuPDF. The source and generated Markdown remain available for inspection.

EPUB package anchors and internal XHTML navigation are removed from the reading copy; headings, emphasis, lists, tables, external links, notes, and images remain Markdown. Libraries created before this cleanup are upgraded on boot, with their existing chunk IDs, reading cursors, and reflection events preserved while the cleaned chunks are re-embedded.

The READER resumes its SQLite cursor at the global tick rate. If no book is active, it takes the densest memory-graph representation as a curiosity seed, hybrid-ranks unread books with BM25 and embeddings, and chooses through a constrained `bookshelf_begin` tool call. Every section recalls normal agent memories and already-reached bookshelf chunks before the configured READER model reflects on it. It never uses future chunks as priors.

Prompts use natural temporal expressions from `TemporalParser`. The authoritative reading event and autobiographical memory retain `(HH:MM [DD/MM/YY])`, matching the rest of the memory index.

Bookshelf tools return Markdown to the agent while keeping structured input schemas. Status distinguishes the next reading position from the last committed section, including its book, page/section locator, reading time, a source excerpt of up to 150 words, and the reader's reflection (up to 250 words in the tool result). Limits prefer complete paragraphs, then sentence endings, preserving whitespace; exceptionally long sentences fall back to a word cutoff. The last-read section remains available after a book finishes; status never advances the cursor or previews unread text. Structured status data remains available through the service.

Foreground model tools are `bookshelf_status`, `bookshelf_list`, `bookshelf_begin`, and, when a PDF/EPUB is attached, `bookshelf_add`. They are available in server turns, Discord DMs, and TUI chat. Libraries are not shared between bot profiles; two agents using this tooling operate on different cache roots.

Set `ReadingConfig.reader_api_type` and `reader_model`, or launch Discord with `--reader-api` and `--reader-model`, to route background reading independently from chat and DMN. The TUI launcher exposes the same choices. See [configuration](docslop/configuration.md) and the models in `agent/bot_config.py` for indexing, retrieval, media, interval, and prior-scope settings. `ReadingConfig.prior_scope='global'` matches normal public-channel recall; use `'agent'` to restrict memory priors to the bot's own memory owner ID.

The YAML interfaces are `agent/prompts/reading_prompt_formats.yaml` and `agent/prompts/reading_system_prompts.yaml`. A persona can override their named keys in its existing prompt files.

## Operator surfaces

The TUI (tab 9, `tui/bookshelf_page.py`) and the web GUI (view 09, `gui/static/app/bookshelf.js`) show each agent's library: what it is reading now, its cursor and percentage, its recent pace and the estimated time to finish, the last section it read with that section's reflection, every book's ingestion and reading status, and inbox files that will be registered on the next launch. The reader pages through the reading chunks themselves, so each section sits beside the reflection the agent wrote for it. A scrubber marks read sections, reflected sections, and the agent's cursor. Sections the agent has not reached yet are readable but labelled. The journal lists reflections newest first, and selecting one opens its section.

Both surfaces read through `tools/bookshelf/view.py`, a read-only SQLite projection that needs no embedder and is safe while the agent's READER is running. `reader_id` is the launch `--bot-name`, so the view matches it to the profile without regard to case and offers a reader picker when a library has several. The web view renders Markdown on the server with `markdown-it-py` and raw HTML disabled, rewriting image paths to `/api/agents/<agent>/bookshelf/books/<id>/media/...`, which only serves files inside that book's folder. Both surfaces refresh when the database or its WAL changes. These surfaces are read-only; to add books, use the inbox or `bookshelf_add`.

