"""Per-index, revision-aware derived themes with compatible read-only snapshots."""
from contextlib import nullcontext
from pathlib import Path
from datetime import datetime, timezone
import hashlib
import json
import logging
import os
import pickle
import threading
import time
import uuid
import weakref

from bot_config import config
from themer.theme_extraction import VERSION, extract_scopes, fingerprint

logger = logging.getLogger(__name__)
_STATES_LOCK = threading.Lock()
_STATES = weakref.WeakValueDictionary()


class ThemeState:
    def __init__(self):
        self.lock = threading.RLock()
        self.source = None
        self.signature = None
        self.rows = {}
        self.updated = 0.0
        self.previous = {}
        self.loaded = False
        self.document_cache = {}
        self.aggregates = {}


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


def _load(mi):
    cp, mp = paths_for(mi)
    if cp is None or not mp.exists():
        return None
    try:
        meta = json.loads(mp.read_text(encoding="utf-8"))
        return meta if meta.get("version") == VERSION else None
    except (OSError, ValueError):
        return None


def current(mi, force=False):
    state = state_for(mi)
    settings = (config.attention.default_top_n, config.attention.default_min_occ,
                tuple(sorted(config.attention.stop_words)))
    with state.lock:
        with getattr(mi, "_mut", nullcontext()):
            revision_method = getattr(mi, "theme_source_revision", None)
            revision = revision_method() if revision_method else None
            source = (revision, settings)
            if not force and revision is not None and state.source == source:
                return state
            # Text and postings must come from the same revision, including reload.
            snapshot = {
                "memories": list(getattr(mi, "memories", [])),
                "user_memories": {k: list(v) for k, v in getattr(mi, "user_memories", {}).items()},
                "inverted_index": {k: list(v) for k, v in getattr(mi, "inverted_index", {}).items()},
            }
        signature = fingerprint(snapshot, settings)
        if not force and state.signature == signature:
            state.source = source
            return state
        previous = state.rows
        if not state.loaded:
            meta = _load(mi)
            if meta:
                previous = {None: meta.get("trends", [])}
            state.loaded = True
        rows = extract_scopes(snapshot, config.attention.stop_words,
                              config.attention.default_top_n, config.attention.default_min_occ,
                              state.document_cache, state.aggregates)
        for scope, values in rows.items():
            old = {r["theme"]: r.get("strength", 0.0) for r in previous.get(scope, [])}
            for row in values:
                row["delta"] = row["strength"] - old.get(row["theme"], 0.0)
        state.previous = previous
        state.rows = rows
        state.source = source
        state.signature = signature
        state.updated = time.time()
        for scope, values in rows.items():
            _save(mi, scope, values, signature, state.updated)
        return state


def themes(mi, uid=None, force=False):
    if mi is None:
        return []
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
                "trends": {"global": rows.get(None, []), "users": {uid: values for uid, values in rows.items() if uid is not None}}}


def invalidate(mi):
    state = state_for(mi)
    with state.lock:
        state.source = state.signature = None


def invalidate_all():
    with _STATES_LOCK:
        states = list(_STATES.values())
    for state in states:
        with state.lock:
            state.source = state.signature = None


def info(mi=None, uid=None):
    values = snapshot(mi)
    expires = values["expires_at_epoch"]
    result = {"global_themes": {"count": len(values["global_themes"]), "refreshing": False,
        "expires": datetime.fromtimestamp(expires, timezone.utc).isoformat() if expires else None},
        "source_signature": values["source_signature"], "trends": values["trends"]}
    if uid is not None:
        result["user_themes"] = {"count": len(values["user_themes"].get(str(uid), [])), "refreshing": False}
    return result
