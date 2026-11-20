"""Per-index, revision-aware derived themes with compatible read-only snapshots."""
from contextlib import nullcontext
from pathlib import Path
from datetime import datetime, timezone
import hashlib
import json
import logging
import math
import os
import pickle
import threading
import time
import uuid
import weakref

from bot_config import config
from themer.theme_extraction import VERSION, extract_scopes, fingerprint, restore_records

logger = logging.getLogger(__name__)
_STATES_LOCK = threading.Lock()
_STATES = weakref.WeakValueDictionary()
CHECKPOINT_VERSION = 1


class ThemeRefreshInterrupted(Exception):
    """A stopped runtime or invalidation superseded disposable theme work."""


class _CooperativeFile:
    def __init__(self, handle, checkpoint):
        self.handle, self.checkpoint = handle, checkpoint

    def read(self, *args):
        self.checkpoint()
        return self.handle.read(*args)

    def readline(self, *args):
        self.checkpoint()
        return self.handle.readline(*args)

    def write(self, data):
        self.checkpoint()
        return self.handle.write(data)


class ThemeState:
    def __init__(self):
        # Readers take only lock. Evidence construction and persistence use build_lock.
        self.lock = threading.RLock()
        self.build_lock = threading.RLock()
        self.source = None
        self.signature = None
        self.rows = {}
        self.updated = 0.0
        self.previous = {}
        self.loaded = False
        self.document_cache = {}
        self.aggregates = {}
        self.pending_records = None
        self.managed = False
        self.generation = 0
        self.refreshing = False
        self.error = None
        self.checkpoint_saved = 0.0
        self.checkpoint_dirty = False


def state_for(mi):
    with _STATES_LOCK:
        state = getattr(mi, "_derived_theme_state", None)
        if state is None:
            state = ThemeState()
            mi._derived_theme_state = state
            _STATES[id(mi)] = state
        return state


def root_for(mi):
    cm = getattr(mi, "cache_manager", None)
    if cm is not None:
        return Path(cm.get_cache_dir("themes"))
    directory = getattr(mi, "cache_dir", None)
    return Path(directory).parent / "themes" if directory else None


def paths_for(mi, uid=None):
    root = root_for(mi)
    if root is None:
        return None, None
    if uid is not None:
        uid = str(uid)
        # Keep ordinary legacy directories; unsafe identifiers are opaque keys.
        safe = uid if uid not in {".", ".."} and not any(c in uid for c in '/\\:') else hashlib.sha256(uid.encode()).hexdigest()
        root = root / "users" / safe
    return root / "themes.pkl", root / "themes.meta.json"


def checkpoint_path(mi):
    root = root_for(mi)
    return root / "evidence.pkl" if root is not None else None


def _atomic_write(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + "." + uuid.uuid4().hex + ".tmp")
    try:
        tmp.write_bytes(data)
        os.replace(tmp, path)
    finally:
        tmp.unlink(missing_ok=True)


def _save(mi, scope, rows, signature, updated):
    cp, mp = paths_for(mi, scope)
    if cp is None:
        return
    try:
        _atomic_write(cp, pickle.dumps([r["theme"] for r in rows], protocol=5))
        _atomic_write(mp, json.dumps({"version": VERSION, "source_signature": signature,
            "updated_at_epoch": updated, "count": len(rows), "trends": rows}, ensure_ascii=False).encode("utf-8"))
    except OSError as exc:
        logger.warning("Theme persistence failed: %s", exc)


def _load(mi, scope=None):
    cp, mp = paths_for(mi, scope)
    if cp is None or not mp.exists():
        return None
    try:
        meta = json.loads(mp.read_text(encoding="utf-8"))
        return meta if isinstance(meta, dict) and meta.get("version") == VERSION else None
    except (OSError, ValueError):
        return None


def _finite_number(value):
    return type(value) in (int, float) and math.isfinite(value)


def _validate_checkpoint(data, settings, checkpoint=None):
    if (not isinstance(data, dict) or data.get('checkpoint_version') != CHECKPOINT_VERSION
            or data.get('extractor_version') != VERSION or data.get('settings') != settings):
        raise ValueError('incompatible theme evidence checkpoint')
    if (not isinstance(data.get('signature'), str) or not data['signature']
            or not _finite_number(data.get('updated')) or data['updated'] < 0
            or not isinstance(data.get('rows'), dict) or None not in data['rows']
            or not isinstance(data.get('records'), dict)):
        raise ValueError('invalid theme evidence checkpoint')
    for scope, rows in data['rows'].items():
        if (scope is not None and not isinstance(scope, str)) or not isinstance(rows, list):
            raise ValueError('invalid theme scope')
        for row in rows:
            if (not isinstance(row, dict) or not isinstance(row.get('theme'), str)
                    or not row['theme'] or type(row.get('support')) is not int or row['support'] < 0
                    or not _finite_number(row.get('strength')) or row['strength'] < 0
                    or not _finite_number(row.get('delta'))):
                raise ValueError('invalid theme row')
    stopwords = frozenset(settings[2])
    for position, (mid, record) in enumerate(data['records'].items()):
        if checkpoint and position % config.attention.theme_work_batch_size == 0:
            checkpoint()
        if type(mid) is not int or mid < 0 or not isinstance(record, tuple) or len(record) != 4:
            raise ValueError('invalid theme evidence record')
        key, document, contributions, scopes = record
        if (not isinstance(key, tuple) or len(key) != 3 or not isinstance(key[0], str)
                or not isinstance(key[1], tuple) or key[2] != stopwords
                or not isinstance(document, str) or not isinstance(contributions, dict)
                or not isinstance(scopes, tuple) or not scopes or scopes[0] is not None
                or any(not isinstance(scope, str) or scope not in data['rows'] for scope in scopes[1:])):
            raise ValueError('invalid theme evidence record')
        for phrase, strength in contributions.items():
            if (not isinstance(phrase, tuple) or len(phrase) not in (2, 3)
                    or not all(isinstance(word, str) for word in phrase)
                    or not _finite_number(strength) or not 0 < strength <= 1):
                raise ValueError('invalid theme contribution')


def _load_checkpoint(mi, settings, checkpoint=None):
    path = checkpoint_path(mi)
    if path is None:
        return None
    try:
        with path.open('rb') as handle:
            data = pickle.load(_CooperativeFile(handle, checkpoint) if checkpoint else handle)
        _validate_checkpoint(data, settings, checkpoint)
        return data
    except ThemeRefreshInterrupted:
        raise
    except FileNotFoundError:
        return None
    except Exception as exc:
        logger.warning('Theme evidence checkpoint ignored: %s', exc)
        return None


def _save_checkpoint(mi, state, settings, checkpoint=None):
    path = checkpoint_path(mi)
    if path is None:
        return False
    tmp = path.with_name(path.name + '.' + uuid.uuid4().hex + '.tmp')
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        with tmp.open('wb') as handle:
            pickle.dump({'checkpoint_version': CHECKPOINT_VERSION, 'extractor_version': VERSION,
                         'settings': settings, 'signature': state.signature, 'updated': state.updated,
                         'rows': state.rows, 'records': state.aggregates['records']},
                        _CooperativeFile(handle, checkpoint) if checkpoint else handle, protocol=5)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(tmp, path)
        state.checkpoint_saved = time.monotonic()
        state.checkpoint_dirty = False
        return True
    except (OSError, pickle.PickleError) as exc:
        logger.warning('Theme evidence checkpoint persistence failed: %s', exc)
        return False
    finally:
        tmp.unlink(missing_ok=True)


def load_published(mi):
    """Bootstrap only compact results; never open the evidence checkpoint."""
    state = state_for(mi)
    with state.build_lock:
        generation = state.generation
        meta = _load(mi)
        if not meta or not isinstance(meta.get('trends'), list):
            return state
        signature = meta.get('source_signature')
        with getattr(mi, '_mut', nullcontext()):
            owners = list(getattr(mi, 'user_memories', {}))
        rows = {None: meta['trends']}
        for uid in owners:
            scoped = _load(mi, uid)
            if scoped and scoped.get('source_signature') == signature and isinstance(scoped.get('trends'), list):
                rows[str(uid)] = scoped['trends']
        # Treat malformed metadata as a cache miss, without losing usable state.
        for values in rows.values():
            if any(not isinstance(row, dict) or not isinstance(row.get('theme'), str) for row in values):
                return state
        updated = meta.get('updated_at_epoch', 0.0)
        if not isinstance(signature, str) or not _finite_number(updated):
            return state
        with state.lock:
            if generation == state.generation and not state.rows:
                state.rows, state.signature, state.updated = rows, signature, updated
        return state


def _checkpoint_if_due(mi, state, settings, force=False, checkpoint=None):
    if (state.checkpoint_dirty and (force or not state.managed or
            time.monotonic() - state.checkpoint_saved >= config.attention.theme_checkpoint_seconds)):
        _save_checkpoint(mi, state, settings, checkpoint) if checkpoint else _save_checkpoint(mi, state, settings)


def current(mi, force=False, checkpoint=None):
    """Explicit refresh. Runtime readers use published rows via themes()."""
    state = state_for(mi)
    settings = (config.attention.default_top_n, config.attention.default_min_occ,
                tuple(sorted(config.attention.stop_words)))
    with state.build_lock:
        generation = state.generation
        def valid():
            if generation != state.generation:
                raise ThemeRefreshInterrupted()

        def check():
            valid()
            if checkpoint:
                checkpoint()
            valid()
        check()
        work = (check, config.attention.theme_work_batch_size) if checkpoint else ()
        with getattr(mi, "_mut", nullcontext()):
            revision_method = getattr(mi, "theme_source_revision", None)
            revision = revision_method() if revision_method else None
            source = (revision, settings)
            unchanged = not force and revision is not None and state.source == source
            # Text and postings must come from the same revision, including reload.
            snapshot = None if unchanged else {
                "memories": list(getattr(mi, "memories", [])),
                "user_memories": {k: list(v) for k, v in getattr(mi, "user_memories", {}).items()},
                "inverted_index": {k: list(v) for k, v in getattr(mi, "inverted_index", {}).items()},
            }
        if unchanged:
            _checkpoint_if_due(mi, state, settings, checkpoint=check if checkpoint else None)
            return state
        signature = fingerprint(snapshot, settings, *work)
        if (not force and state.signature == signature
                and set(state.rows) == {None, *map(str, snapshot['user_memories'])}):
            with state.lock:
                valid()
                state.source = source
            _checkpoint_if_due(mi, state, settings, checkpoint=check if checkpoint else None)
            return state
        if not state.loaded:
            saved = _load_checkpoint(mi, settings, check if checkpoint else None) if not force else None
            state.loaded = True
            if saved:
                state.pending_records = saved['records']
                state.checkpoint_saved = time.monotonic()
                scopes = {None, *map(str, snapshot['user_memories'])}
                if saved['signature'] == signature and set(saved['rows']) == scopes:
                    with state.lock:
                        valid()
                        state.rows = saved['rows']
                        state.signature, state.updated = saved['signature'], saved['updated']
                        state.source = source
                    return state
                if not state.rows:
                    with state.lock:
                        valid()
                        state.rows = saved['rows']
            else:
                meta = _load(mi)
                if meta and not state.rows:
                    with state.lock:
                        valid()
                        state.rows = {None: meta.get("trends", [])}
        previous = state.rows
        if state.pending_records is not None:
            state.document_cache, state.aggregates = restore_records(state.pending_records, *work)
            state.pending_records = None
        rows = extract_scopes(snapshot, config.attention.stop_words,
                              config.attention.default_top_n, config.attention.default_min_occ,
                              state.document_cache, state.aggregates, *work)
        for scope, values in rows.items():
            old = {r["theme"]: r.get("strength", 0.0) for r in previous.get(scope, [])}
            for row in values:
                row["delta"] = row["strength"] - old.get(row["theme"], 0.0)
        check()
        with state.lock:
            valid()
            state.previous, state.rows = previous, rows
            state.source, state.signature = source, signature
            state.updated = time.time()
            state.error = None
        state.checkpoint_dirty = True
        for scope, values in rows.items():
            check()
            _save(mi, scope, values, signature, state.updated)
        _checkpoint_if_due(mi, state, settings, force, check if checkpoint else None)
        return state


def themes(mi, uid=None, force=False):
    if mi is None:
        return []
    state = state_for(mi)
    if force and state.managed:
        # Supersede a paused background build before waiting for its build lock.
        invalidate(mi)
    if force or not state.managed:
        state = current(mi, force)
    with state.lock:
        return [r["theme"] for r in state.rows.get(str(uid) if uid is not None else None, [])]


def snapshot(mi=None):
    """No extraction or disk I/O. A caller must identify the agent's index."""
    empty = {"global_themes": [], "user_themes": {}, "expires_at_epoch": None,
             "source_signature": None, "trends": {"global": [], "users": {}}}
    if mi is None:
        return empty
    state = state_for(mi)
    with state.lock:
        rows = {scope: [dict(row) for row in values] for scope, values in state.rows.items()}
        return {"global_themes": [r["theme"] for r in rows.get(None, [])],
                "user_themes": {uid: [r["theme"] for r in values] for uid, values in rows.items() if uid is not None},
                "expires_at_epoch": state.updated + config.attention.refresh_interval.total_seconds() if state.updated else None,
                "source_signature": state.signature,
                "trends": {"global": rows.get(None, []), "users": {uid: values for uid, values in rows.items() if uid is not None}},
                "refreshing": state.refreshing, "refresh_error": state.error}


def invalidate(mi, clear=False):
    state = state_for(mi)
    with state.lock:
        state.source = state.signature = None
        state.generation += 1
        if clear:
            state.rows, state.previous = {}, {}
            state.updated = 0.0


def invalidate_all():
    with _STATES_LOCK:
        states = list(_STATES.values())
    for state in states:
        with state.lock:
            state.source = state.signature = None
            state.generation += 1


def info(mi=None, uid=None):
    values = snapshot(mi)
    expires = values["expires_at_epoch"]
    result = {"global_themes": {"count": len(values["global_themes"]), "refreshing": values.get('refreshing', False),
        "expires": datetime.fromtimestamp(expires, timezone.utc).isoformat() if expires else None},
        "source_signature": values["source_signature"], "trends": values["trends"],
        "refresh_error": values.get('refresh_error')}
    if uid is not None:
        result["user_themes"] = {"count": len(values["user_themes"].get(str(uid), [])),
                                 "refreshing": values.get('refreshing', False)}
    return result
