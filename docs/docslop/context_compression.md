# Conversation context compression

The shared history formatter produces two independent outputs: full sanitized
history for reflection (`simple_ctx`) and a disposable model-prompt history.
Compression only changes the latter. Current interaction records continue to
use the full sanitized user message and cleaned model response. Memory writes,
reflection inputs, retrieval and live memory snapshots retain their existing paths.

## Configuration

`ConversationConfig` in `agent/bot_config.py` provides:

| Setting | Default | Meaning |
| --- | --- | --- |
| `context_compression_enabled` | `False` | Enable the two-pass history view; disabled uses existing truncation exactly. |
| `compression_recent_messages` | `4` | Newest messages exempt from the age pass. |
| `compression_half_life` | `8.0` | Half-life in message distance, not hours. |
| `compression_max` | `0.8` | Maximum requested removal strength; capped at 0.8. |

For example, per-bot `cache/<bot>/config_overrides.json` can contain:

```json
{
  "conversation": {
    "context_compression_enabled": true,
    "compression_recent_messages": 4,
    "compression_half_life": 8.0,
    "compression_max": 0.8
  }
}
```

The TUI config page discovers these fields automatically. Apply configuration
before starting the bot; existing history-size/budget constants are read on module
import. Compression settings themselves are read from config during formatting.
This option is independent of `dmn.use_chronpression`.

## Two passes

1. **Budget:** If the sanitized body exceeds its existing token allowance (768 for
   normal history, 256 for file analysis by default), chronpress the full body.
   Make up to three bounded attempts at increasing strengths, always from the
   original. Check actual token counts. If still oversized, select compressed
   units by sentence rarity and restore source order. Sensitive spans stay atomic;
   code and participant units receive priority. If nothing fits, use the existing
   truncation fallback.
2. **Age:** Apply exponential compression to the budget-fitted result, based on
   its newest-first history position. Bodies in the recent window bypass this
   pass entirely. Accept only nonempty results that do not increase token count.

With age zero representing the newest history message:

```text
distance = max(0, age - recent_messages + 1)
strength = compression_max * (1 - 2 ** (-distance / half_life))
```

Strength is an algorithm parameter, not an exact token-retention guarantee.
Recent oversized messages still undergo the budget pass. These are per-body
budgets; author, timestamp and reaction framing are additional, and this does not
introduce a total model-context budget or enlarge the history window.

Sanitize mentions first. Resolved user/role/channel labels, raw Discord mention
IDs, literal handles, inline code and fenced code bypass the prose filter. Exact
quantities/units, URLs, quoted text, non-ASCII identifiers and logical qualifiers
are also protected inside otherwise compressible sentences. Author
names, timestamps and reactions are assembled afterward. If protected content
alone exceeds the budget, truncation takes priority and can omit protected text.
Compression failures fall back to truncation of the original. The enabled path
enforces the actual body-token cap even if truncation adds ellipsis/fence overhead.

History formatting runs off-thread in normal chat, file analysis and spike
engagement. Reflections continue to receive full `simple_ctx`. Repository-command
history builders and channel summarization have separate paths and are unchanged.
The TUI adapter currently supplies empty conversation history.

Chronpression remains lossy and English-oriented. Strength zero now returns the
exact input. Span protection preserves spelling, not complete relationships or
meaning; a qualifier's surrounding predicate may still be pruned at high strength.
Budget selection can omit entire protected units when they do not fit.

## Deferred logging observations

No logging behavior was changed for context compression.

### Independent sinks

- `agent/logger.py`: `BotLogger.log()` schedules structured JSONL/optional SQLite
  writes. Level methods also schedule persistent level events. Defaults: console
  and JSONL enabled, SQLite disabled. Paths are
  `cache/<bot>/logs/bot_log_<bot>.jsonl` and `.db`.
- `agent/api_client.py`: `log_to_jsonl()` uses a separate bounded, batched writer.
  `call_api_detailed()` emits its record after a successful logical call, with
  prompt fields, output, token estimates and provider response. Discord selects
  `cache/<bot>/logs/api_calls_<bot>.jsonl`; TUI uses its configured/environment
  API log path or `api_calls.jsonl`. This sink is independent of BotLogger flags.
- Ordinary stdlib logging goes to configured handlers, rather than automatically
  becoming bot JSONL events. TUI log views and Discord log exports read logs;
  they do not write memories.

### Structured event call sites (locations at implementation time)

| File and lines | Events / timing |
| --- | --- |
| `agent_core.py` 368, 387 | Chat interaction after delivery/memory insertion; chat failure. |
| `agent_core.py` 868, 954 | File analysis after success; reflection after memory insertion. |
| `discord_bot.py` 378, 749, 943, 958 | Command reflection saved; bot ready; manual memory added; memories cleared. |
| `defaultmode.py` 302, 344 | DMN process starts; similar-memory processing. |
| `defaultmode.py` 583, 588, 605, 629 | Neighbour thinning; thought generated; thought error; disconnected-memory cleanup. |
| `spike.py` 398, 416 | No target; target selected. |
| `spike.py` 570, 949 | Action energy exhausted; action completed. |
| `spike.py` 1125, 1169, 1203 | Prompt before API call; silence decision; outreach completed. |
| `spike.py` 1272, 1300 | Reflection prompt before call; reflection saved. |
| `api_client.py` 1330 | Successful logical API call, before return. |

Other diagnostics cover memory add/search/reload/save/cleanup, hippocampus
compression and embeddings, DMN loops and decay, spike targeting and cooldowns,
attention/theme refresh, reading, document/media ingestion, scraping, repository
indexing, tool-service setup, transport errors and visualization lifecycle.
`api_client copy.py` contains an older independent logger, not the active client.

### Sequencing and fidelity

- BotLogger schedules writes through tasks and a two-worker executor (or daemon
  threads without an event loop). It does not snapshot the supplied dictionary.
- API logging shallow-copies the record into a bounded queue; nested fields are
  not frozen. Full queues can drop records; shutdown draining has a time limit.
- Memory insertion requests a debounced atomic save, so insertion, log submission
  and durable persistence are separate moments.
- Reflections are background tasks. Physical log order is not execution order,
  including across the two sinks. Timestamps are not uniformly local/UTC.
- A failed API call before the successful-record site has no equivalent complete
  API record. Individual retries/tool rounds are not separate complete records.
- Some existing event fields are already truncated (such as spike orphan previews).
- The Discord compatibility logger can use the Discord username while the runtime
  logger uses the configured bot name, potentially splitting bot event paths.
- A DMN chronpression cycle logs rendered prompt fields even though that branch
  distills raw memory text locally rather than sending that prompt to a model.

### Follow-up once compression is reviewed

Keep API prompt fields faithful to the actual compressed input; keep interaction
source fields full. Consider a shared turn/request ID, parent IDs for reflections,
compression policy/version, message ages and requested strengths, token counts
before/after each pass, and fallback reasons. Snapshot queued log data and audit
shutdown/order guarantees separately. None of this metadata or logging work is
implemented here, and log records must not be used as canonical memory inputs.
