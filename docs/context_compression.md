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

History formatting runs off-thread in normal chat and file analysis. Reflections
continue to receive full `simple_ctx`. Repository commands, channel summarization
and SPIKE's surface summaries build their own context and are not affected. Local
chat rooms supply their room history; only the legacy single-chat TUI page sends
none.

Chronpression remains lossy and English-oriented. Strength zero now returns the
exact input. Span protection preserves spelling, not complete relationships or
meaning; a qualifier's surrounding predicate may still be pruned at high strength.
Budget selection can omit entire protected units when they do not fit.
