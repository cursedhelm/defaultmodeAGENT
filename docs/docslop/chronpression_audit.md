# Auditing YouTube chronpression

From the repository root, use the existing virtual environment:

```powershell
.venv\Scripts\python.exe tools/audit_chronpression.py "https://www.youtube.com/watch?v=VIDEO_ID_HERE" --bot LOOP --out cache/audit_baseline
```

Replace the example with a real YouTube URL recognized by the agent extractor.
The command calls `agent/tools/webSCRAPE.py:scrape_webpage`, the actual
`chronomic_filter`, and `agent_core._build_url_context`. It does not start an
agent, call an LLM or embedding model, or write to agent memory or bookshelf.
YouTube extraction needs network access and available English captions, just
like the existing agent tool. Thumbnails are retained as links; this audit does
not download them into an agent's cache.

The saved stages are:

| File | Meaning |
| --- | --- |
| `raw_transcript.txt` | Extracted caption text, already cleaned/deduplicated by the existing scraper, before chronpression |
| `compressed_transcript.txt` | Chronpression output before any transcript cap |
| `capped_transcript.txt` | Transcript after the scraper's existing middle-truncation rule |
| `scraper_content.txt` | Full returned scraped content, including description and thumbnail link |
| `scraper_result.json` | Actual scraper response, retained for offline replay |
| `agent_url_context.txt` | Final wrapped URL text block prepared for normal chat |
| `report.json` | Parameters, per-stage word/character/token counts, retention ratio and timing |

`agent_url_context.txt` is the URL portion of context, not the entire API request.
History, memory retrieval, system/persona prompts, platform sanitization and media
payloads depend on the live conversation and are outside this standalone audit.
Counts use the framework's `cl100k_base` tokenizer. They need not equal a selected
chat model's native token counts.

By default, the tool keeps the scraper's adaptive compression, fuzzy strength 1,
horizon 6, 8,000-character chunk target and 15,000-token transcript cap.
`--bot LOOP` reads LOOP's saved URL-context cap; otherwise the framework default
is used, currently 8,000 tokens per wrapped URL entry. This second cap can remove
content even when chronpression itself retained it. Both caps use the existing
middle-truncation behavior, which may produce substantially less than the cap.

Tune against the saved extraction without another network request:

```powershell
.venv\Scripts\python.exe tools/audit_chronpression.py --replay cache/audit_baseline --compression 0.8 --fuzzy 0.5 --horizon 8 --out cache/audit_tuned
```

Other controls are `--chunk-chars`, `--transcript-tokens` and `--context-tokens`.
Compression strength is a heuristic, not a guaranteed retention ratio. Inspect
the measured counts in `report.json`. Set `--compression 0` to bypass
chronpression and compare the subsequent caps alone. `--print-context` prints
the entire URL block, with the summary going to stderr. The output directory
must be empty; omitting `--out` creates a fresh timestamped directory under
`cache/chronpression_audit`.

The audit intercepts compression only inside its standalone Python process;
running agents and their settings are unaffected. Replay retains the saved
video metadata and changes the transcript stages. It cannot recover original
caption cues or text the extractor had already deduplicated.

`chronpression_seconds` measures actual filter calls. `compression_seconds`
includes chunk dispatch and audit instrumentation; `elapsed_seconds` additionally
includes extraction (or replay loading). Exit code 2 means no transcript, a
compression fallback, or context extraction failure; saved artifacts and console
logs explain the outcome. Missing transcripts are not presented as successful
compression tests.
