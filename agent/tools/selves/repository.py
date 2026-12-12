from __future__ import annotations

import hashlib
import json
import os
import re
import tempfile
import threading
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import ClassVar


@dataclass(frozen=True)
class SelfDocument:
    owner_key: str
    markdown: str
    revision: str
    updated_at: str | None
    episode_id: str | None = None


class SelfRepository:
    """Atomic markdown snapshots; revisions protect against overlapping edits."""

    _locks: ClassVar[dict] = {}
    _locks_guard = threading.Lock()

    def __init__(self, root):
        self.root = Path(root)
        with self._locks_guard:
            self._lock = self._locks.setdefault(self.root.resolve(), threading.RLock())

    def path_for(self, owner_key):
        uid = owner_key.removeprefix('discord:')
        component = uid if re.fullmatch(r'[0-9]{1,30}', uid) else 'user_' + hashlib.sha256(owner_key.encode()).hexdigest()
        return self.root / f'{component}_self.md'

    def load(self, owner_key):
        with self._lock:
            path = self.path_for(owner_key)
            if not path.exists():
                return SelfDocument(owner_key, '', '', None)
            raw = path.read_bytes()
            metadata, separator, markdown = raw.decode('utf-8-sig').replace('\r\n', '\n').partition('\n-->\n')
            if not separator or not metadata.startswith('<!-- relational-self\n'):
                raise ValueError('Invalid relational self document header')
            header = json.loads(metadata.removeprefix('<!-- relational-self\n'))
            if header['owner_key'] != owner_key:
                raise ValueError('Relational self identity does not match its file')
            return SelfDocument(owner_key, markdown.strip(), hashlib.sha256(raw).hexdigest(), header['updated_at'], header.get('episode_id'))

    def replace(self, owner_key, markdown, expected_revision, *, episode_id=None):
        with self._lock:
            if self.load(owner_key).revision != expected_revision:
                raise ValueError('Self document changed; reload before revising')
            self.root.mkdir(parents=True, exist_ok=True)
            metadata = json.dumps({'owner_key': owner_key, 'updated_at': datetime.now(UTC).isoformat(), 'episode_id': episode_id})
            content = f'<!-- relational-self\n{metadata}\n-->\n{markdown.strip()}\n'
            fd, temporary = tempfile.mkstemp(prefix='.self-', suffix='.tmp', dir=self.root)
            try:
                with os.fdopen(fd, 'w', encoding='utf-8', newline='\n') as handle:
                    handle.write(content)
                    handle.flush()
                    os.fsync(handle.fileno())
                os.replace(temporary, self.path_for(owner_key))
            finally:
                if os.path.exists(temporary):
                    os.unlink(temporary)
            return self.load(owner_key)
