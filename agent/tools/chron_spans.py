"""Opaque, collision-free spans kept outside chronpression's lossy passes."""
import re


SENSITIVE_RE = re.compile(
    r"```[\s\S]*?(?:```|$)|`[^`\n]*`"
    r"|https?://[^\s<>`]+"
    r"|<[@#][!&]?\d+>|[@#][\w.-]+"
    r"|(?<!\w)(?:\d{4}-\d{2}-\d{2}|\d{1,2}/\d{1,2}/\d{2,4}|"
    r"[+-]?\d+(?:[.,]\d+)*(?::\d+)*(?:[eE][+-]?\d+)?)"
    r"(?:\s?(?:%|percent\b|[kMGTmunμ]?Pa\b|[kmunμ]?g\b|[kmunμ]?m\b|"
    r"ms\b|seconds?\b|minutes?\b|hours?\b|Hz\b|MHz\b|GHz\b|NZDT\b|UTC\b|"
    r"Jan(?:uary)?\b|Feb(?:ruary)?\b|Mar(?:ch)?\b|Apr(?:il)?\b|May\b|Jun(?:e)?\b|"
    r"Jul(?:y)?\b|Aug(?:ust)?\b|Sep(?:tember)?\b|Oct(?:ober)?\b|Nov(?:ember)?\b|Dec(?:ember)?\b))?"
    r"|\b(?:at most|at least|no more than|no less than|do not|must not|"
    r"not|no|never|none|neither|nor|cannot|unless|until|before|after|except|"
    r"only|both|without|if|obsolete|replacement|final|instead|reject|rejected|"
    r"\w+n['’]t)\b"
    r"|(?<!\w)'[^'\n]+'|\"[^\"\n]+\""
    r"|>=|<=|==|!=|[<>]"
    r"|\b\w*[^\x00-\x7f\s\W]\w*\b",
    re.I,
)


def _letters(index):
    result = ""
    while True:
        index, remainder = divmod(index, 26)
        result = chr(65 + remainder) + result
        if not index:
            return result
        index -= 1


def mask_spans(text, labels=()):
    prefix = "ZXQPROTECTED"
    while prefix.lower() in text.lower():
        prefix += "Q"
    labels = sorted({label for label in labels if label}, key=len, reverse=True)
    alternatives = [re.escape(label) + r"(?![\w-]|\.(?=\w))" for label in labels]
    pattern = re.compile("|".join(alternatives + [SENSITIVE_RE.pattern]), re.I) if labels else SENSITIVE_RE
    spans = {}

    def replace(match):
        value = match.group()
        # Sentence punctuation belongs to prose, not a URL.
        suffix = ""
        if value.lower().startswith(("http://", "https://")):
            value = value.rstrip(".,;!?")
            suffix = match.group()[len(value):]
        marker = prefix + _letters(len(spans))
        spans[marker] = value
        return " " + marker + " " + suffix

    return pattern.sub(replace, text), spans


def restore_spans(text, spans):
    if not spans:
        return text
    return re.sub(r"\bZXQPROTECTED[A-Z]+\b",
                  lambda match: spans.get(match.group(), match.group()), text)
