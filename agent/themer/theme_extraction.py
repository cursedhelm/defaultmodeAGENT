"""Readable corpus trends weighted by surviving memory/term associations.

No inference, embeddings, or mutation of the authoritative memory index.
"""
from collections import Counter, defaultdict
import hashlib
import math
import pickle
import re
import string

VERSION = 2
_HEADER = re.compile(
    r"^(?:@[^\n]+? in [^\n]*?\):\s*|"
    r"(?:Reflections|Distillation) on priors with [^\n]*?\):\s*|"
    r"Reflections on interactions with [^\n]*?\):\s*|"
    r"Thinking trace from interaction with [^\n]*?\):\s*|"
    r"Reflections on SEEKING [^\n]*?\):\s*)", re.MULTILINE,
)


def body_text(text):
    text = _HEADER.sub("", text)
    return re.sub(r"^@[^:\n]+:\s*", "", text, flags=re.MULTILINE)


def tokens(text):
    # Match index punctuation splitting, retaining Unicode words and positions.
    return text.lower().translate(str.maketrans(string.punctuation, " " * len(string.punctuation))).split()


def candidates(text, stopwords, allowed=None):
    """Unique short phrases; one memory supplies at most one vote per phrase."""
    result = set()
    # Do not construct a phrase across sentences, headers, or speaker lines.
    for sentence in re.split(r"[\n.!?;]+", body_text(text)):
        words = tokens(sentence)
        for i in range(len(words)):
            first = words[i]
            if len(first) < 3 or not first.isalnum() or first.isdigit() or first in stopwords or (allowed is not None and first not in allowed):
                continue
            phrase = [first]
            for word in words[i + 1:i + 5]:
                if word in stopwords:
                    continue
                if len(word) < 3 or not word.isalnum() or word.isdigit() or (allowed is not None and word not in allowed):
                    break
                phrase.append(word)
                if len(set(phrase)) == len(phrase):
                    result.add(tuple(phrase))
                if len(phrase) == 3:
                    break
    return frozenset(result)


def fingerprint(snapshot, settings, checkpoint=None, batch_size=128):
    digest = hashlib.blake2b(digest_size=20)
    digest.update(pickle.dumps((VERSION, settings), protocol=5))
    # Stream rows; do not build a second string representation of a large corpus.
    parts = (snapshot.get("memories", []),
             sorted((str(k), v) for k, v in snapshot.get("user_memories", {}).items()),
             sorted(snapshot.get("inverted_index", {}).items()))
    for group in parts:
        for position, part in enumerate(group):
            if checkpoint and position % batch_size == 0:
                checkpoint()
            digest.update(pickle.dumps(part, protocol=5))
        digest.update(b"\0")
    return digest.hexdigest()


def _update_evidence(record, direction, docs, evidence):
    key, document, contributions, scopes = record
    for scope in scopes:
        count = docs.setdefault(scope, Counter())
        count[document] += direction
        if count[document] <= 0:
            del count[document]
        scoped = evidence.setdefault(scope, {})
        for phrase, strength in contributions.items():
            supported = scoped.setdefault(phrase, {})
            votes = supported.setdefault(document, Counter())
            votes[strength] += direction
            if votes[strength] <= 0:
                del votes[strength]
            if not votes:
                del supported[document]
            if not supported:
                del scoped[phrase]


def restore_records(records, checkpoint=None, batch_size=128):
    """Recreate disposable indexes from one persisted copy of each contribution."""
    document_cache, docs, evidence = {}, {}, {}
    for position, record in enumerate(records.values()):
        if checkpoint and position % batch_size == 0:
            checkpoint()
        key, document, contributions, scopes = record
        document_cache[key[0]] = (key, document, contributions)
        _update_evidence(record, 1, docs, evidence)
    return document_cache, {'records': records, 'docs': docs, 'evidence': evidence}


def extract_scopes(snapshot, stopwords, top_n=32, min_support=8, document_cache=None, aggregates=None, checkpoint=None, batch_size=128):
    """Return ranked evidence for global and owner-specific themes in one pass."""
    memories = snapshot.get("memories", [])
    surviving = defaultdict(Counter)
    for position, (term, postings) in enumerate(snapshot.get("inverted_index", {}).items()):
        if checkpoint and position % batch_size == 0:
            checkpoint()
        if term in stopwords:
            continue
        for mid, count in Counter(postings).items():
            if isinstance(mid, int) and 0 <= mid < len(memories) and memories[mid] is not None:
                surviving[mid][term] = count
    owners = defaultdict(set)
    for uid, mids in snapshot.get("user_memories", {}).items():
        for mid in mids:
            owners[mid].add(str(uid))
    aggregates = {} if aggregates is None else aggregates
    evidence = aggregates.setdefault("evidence", {})
    docs = aggregates.setdefault("docs", {})
    records = aggregates.setdefault("records", {})
    document_cache = {} if document_cache is None else document_cache
    stop_key = frozenset(stopwords)

    for position, (mid, weights) in enumerate(surviving.items()):
        if checkpoint and position % batch_size == 0:
            checkpoint()
        text = memories[mid]
        if not isinstance(text, str):
            continue
        scopes = (None, *sorted(owners[mid]))
        key = (text, tuple(sorted(weights.items())), stop_key)
        previous = records.get(mid)
        if previous is not None and previous[0] == key and previous[3] == scopes:
            continue
        cached = document_cache.get(text)
        if cached is not None and cached[0] == key:
            document, contributions = cached[1:]
        else:
            body = body_text(text)
            document = hashlib.blake2b(body.encode("utf-8"), digest_size=12).hexdigest()
            original = Counter(tokens(text))
            contributions = {}
            for phrase in candidates(text, stopwords, weights):
                strength = min(min(1.0, weights[w] / max(1, original[w])) for w in phrase)
                if strength > 0:
                    contributions[phrase] = strength
            document_cache[text] = (key, document, contributions)
        if previous is not None:
            _update_evidence(previous, -1, docs, evidence)
        record = (key, document, contributions, scopes)
        records[mid] = record
        _update_evidence(record, 1, docs, evidence)
    for position, mid in enumerate(records.keys() - surviving.keys()):
        if checkpoint and position % batch_size == 0:
            checkpoint()
        _update_evidence(records.pop(mid), -1, docs, evidence)
    active_texts = {record[0][0] for record in records.values()}
    for text in document_cache.keys() - active_texts:
        del document_cache[text]
    result = {}
    for scope in (None, *sorted(str(uid) for uid in snapshot.get("user_memories", {}))):
        # Small corpora use a lower floor, consistently on startup and refresh.
        floor = min(max(2, min_support), max(2, math.ceil(math.sqrt(len(docs.get(scope, {}))))))
        rows = []
        for position, (phrase, supported) in enumerate(evidence.get(scope, {}).items()):
            if checkpoint and position % batch_size == 0:
                checkpoint()
            if len(supported) < floor:
                continue
            rows.append({"theme": " ".join(phrase), "support": len(supported),
                         "strength": sum(max(votes) for votes in supported.values()), "terms": phrase})
        # Prefer a supported specific label over its generic two-word fragment.
        rows.sort(key=lambda r: (-r["strength"] * (1 + .5 * (len(r["terms"]) - 2)),
                                 -r["support"], -len(r["terms"]), r["theme"]))
        selected = []
        for row in rows:
            terms = set(row.pop("terms"))
            # Collapse nested labels, but permit related themes sharing a word.
            if any(terms <= set(old["theme"].split()) or set(old["theme"].split()) <= terms for old in selected):
                continue
            selected.append(row)
            if len(selected) >= top_n:
                break
        result[scope] = selected if top_n > 0 else []
    return result
