"""Small embedding passages referencing full, unchanged reading chunks."""
import re

from tokenizer import estimate_tokens as count_tokens  # agent-independent: plans are cached

PASSAGE_VERSION = 'embedding-passages-v1'


def split_passages(text: str, target_tokens: int) -> list[dict]:
    if target_tokens < 1:
        raise ValueError('Passage target must be positive')
    passages = []
    start = 0
    content_end = len(text.rstrip())
    while start < len(text):
        if start >= content_end and passages:
            passages[-1]['end_char'] = len(text)
            break
        # Inspect bounded windows instead of re-tokenizing the entire remaining chunk.
        window_end = min(len(text), start + max(256, target_tokens * 4))
        cost = count_tokens(text[start:window_end])
        while cost <= target_tokens and window_end < len(text):
            window_end = min(len(text), start + 2 * (window_end - start))
            cost = count_tokens(text[start:window_end])
        if cost <= target_tokens:
            end = len(text)
        else:
            low, high = start + 1, window_end
            end = start
            while low <= high:
                middle = (low + high) // 2
                if count_tokens(text[start:middle]) <= target_tokens:
                    end, low = middle, middle + 1
                else:
                    high = middle - 1
            if end == start:
                raise ValueError('Passage budget cannot fit one source character')
            # Prefer prose boundaries without creating tiny fragments.
            value = text[start:end]
            boundaries = [m.end() for m in re.finditer(r'(?<=[.!?。！？])\s+|\n\n+', value)]
            boundaries = [position for position in boundaries if position >= len(value) // 2]
            if not boundaries:
                boundaries = [m.end() for m in re.finditer(r'\s+', value) if m.end() >= len(value) // 2]
            if boundaries:
                end = start + boundaries[-1]
            while end > start + 1 and count_tokens(text[start:end]) > target_tokens:
                end -= 1
        passages.append({'ordinal': len(passages), 'start_char': start, 'end_char': end})
        start = end
    return passages
