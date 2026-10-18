"""Text formatting shared by reading status and its tool presentation."""

import re


def truncate_at_boundary(text: str, max_words: int) -> str:
    """Prefer paragraphs, then sentence endings, within a hard word budget.

    Sentence boundaries use punctuation heuristics, without rewriting whitespace.
    A word cutoff is needed only when no earlier boundary fits.
    """
    text = text.strip()
    if max_words <= 0:
        return ''
    words = list(re.finditer(r'\S+', text))
    if len(words) <= max_words:
        return text
    cutoff = words[max_words - 1].end()
    paragraphs = [match.start() for match in re.finditer(r'\r?\n[ \t]*\r?\n', text)
                  if 0 < match.start() <= cutoff]
    if paragraphs:
        cutoff = paragraphs[-1]
    else:
        sentences = [match.end() for match in re.finditer(r'''[.!?。！？]+["'”’)\]]*(?=\s|$)''', text)
                     if match.end() <= cutoff]
        if sentences:
            cutoff = sentences[-1]
    return text[:cutoff].rstrip() + ' …'
