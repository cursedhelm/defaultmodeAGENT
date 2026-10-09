"""Disposable prompt-history compression; never used to construct stored memories."""

from chunker import truncate_middle
from tokenizer import count_tokens, encode_text, decode_tokens
from tools.chronpression import chronomic_filter, fit_compressed_units


def temporal_compression_rate(age, settings):
    """Age is message distance, newest=0, rather than elapsed wall-clock time."""
    distance = max(0, age - settings.compression_recent_messages + 1)
    return settings.compression_max * (1 - 2 ** (-distance / settings.compression_half_life))


def _compress_body(text, strength, mentions):
    """Protect resolved labels along with the filter's sensitive spans."""
    labels = {prefix + mention.name for mention in mentions for prefix in ("@", "#")}
    return chronomic_filter(text, compression=strength, fuzzy_strength=0.5,
                            protected_labels=labels)


def _truncate_to_budget(text, budget):
    result = truncate_middle(text, max_tokens=budget)
    # The existing formatter can add an ellipsis/code fence beyond its nominal
    # limit. Enforce the hard cap on the enabled compression path only.
    if count_tokens(result) > budget:
        result = decode_tokens(encode_text(result)[:budget])
    return result


def compress_history_body(text, budget, age, settings, mentions=()):
    """Budget pass followed by age pass, each operating on a local string.

    Budget is for the message body, as in the previous truncation step; author,
    timestamp and reaction framing are assembled separately. Oversized protected
    content or a filter failure falls back to truncation to keep the hard cap.
    """
    if not settings.context_compression_enabled:
        return truncate_middle(text, max_tokens=budget)
    if budget < 1:
        raise ValueError("History token budget must be positive")

    try:
        fitted = text
        original_tokens = count_tokens(text)
        if original_tokens > budget:
            strength = max(0.1, min(0.8, 1 - budget * 0.9 / original_tokens))
            # Retry from the original, never from an already lossy candidate.
            for _ in range(3):
                candidate = _compress_body(text, strength, mentions)
                if candidate.strip() and count_tokens(candidate) < count_tokens(fitted):
                    fitted = candidate
                if count_tokens(fitted) <= budget:
                    break
                strength = min(0.8, strength + 0.2)
            if count_tokens(fitted) > budget:
                labels = {prefix + mention.name for mention in mentions for prefix in ("@", "#")}
                selected = fit_compressed_units(fitted, budget, protected_labels=labels)
                fitted = selected if selected.strip() else _truncate_to_budget(fitted, budget)

        strength = temporal_compression_rate(age, settings)
        if strength > 0 and fitted.strip():
            candidate = _compress_body(fitted, strength, mentions)
            if candidate.strip() and count_tokens(candidate) <= count_tokens(fitted):
                fitted = candidate
        return fitted
    except Exception:
        # A compression failure must not interrupt a turn or contaminate memory.
        return _truncate_to_budget(text, budget)
