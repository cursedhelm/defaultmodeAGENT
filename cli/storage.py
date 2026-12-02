"""CLI-owned session metadata and validated, conflict-checked config patches."""
from __future__ import annotations

from datetime import datetime, timezone
import json
from pathlib import Path
import re
import uuid

from pydantic import BaseModel
from bot_config import BotConfig
# Overrides are written in one place for every surface; these names stay importable here.
from config_edits import (AgentOverrides, OverrideChange, atomic_write, dotted, merge,  # noqa: F401
                          public, reject_secrets)


class ConfigEdits:
    """Staged /config edits: each set() is validated now and written together by save()."""

    def __init__(self, agent, home):
        self.agent = agent
        self.store = AgentOverrides(agent, Path(home) / BotConfig().logging.base_log_dir)
        self.path = self.store.path
        self.reload()

    def reload(self):
        self.settings = self.store.settings()
        self.base_revision = self.store.revision()
        self.patch = {}

    def set(self, field, value):
        current = self.settings
        for part in field.split('.'):
            if not isinstance(current, BaseModel) or part not in type(current).model_fields:
                raise ValueError(f'Unknown configuration field: {field}')
            current = getattr(current, part)
        if isinstance(current, BaseModel):
            raise ValueError('Set a single field using its dotted name')
        patch = dotted(field, value)
        reject_secrets(patch)
        staged = json.loads(json.dumps(self.patch))
        merge(staged, patch)
        values = self.store.read()
        merge(values, json.loads(json.dumps(staged)))
        self.settings = self.store.settings(values)  # Validates now; nothing is written until save().
        self.patch = staged
        return self.settings

    def save(self):
        self.store.apply(OverrideChange(patch=self.patch, expected_revision=self.base_revision))
        self.base_revision = self.store.revision()
        self.patch = {}
        return self.path


class SessionInfo(BaseModel):
    id: str
    agent: str
    actor_id: str
    actor_name: str
    created_at: str
    workspace: str


class Sessions:
    def __init__(self, cache_root, directory):
        cache_root = Path(cache_root).resolve()
        self.root = (cache_root / directory).resolve()
        if self.root.parent != cache_root:
            raise ValueError('CLI session_directory must be one directory inside cache')

    def path(self, identifier):
        if not re.fullmatch(r'[A-Za-z0-9][A-Za-z0-9_-]{0,79}', identifier):
            raise ValueError('Session ID must contain 1–80 letters, digits, underscores or hyphens')
        path = (self.root / identifier).resolve()
        if path.parent != self.root:
            raise ValueError('Session escaped managed storage')
        return path

    def list(self, agent, actor):
        result = []
        for path in self.root.glob('*/session.json'):
            try:
                info = SessionInfo.model_validate_json(path.read_text(encoding='utf-8'))
                if info.agent.casefold() == agent.casefold() and info.actor_id == actor and self.path(info.id) == path.parent.resolve():
                    result.append(info)
            except (ValueError, OSError):
                continue
        return sorted(result, key=lambda s: s.created_at, reverse=True)

    def select(self, agent, actor, name, workspace, *, identifier=None, new=False, resume=True):
        if identifier:
            path = self.path(identifier)
            info = SessionInfo.model_validate_json((path / 'session.json').read_text(encoding='utf-8'))
            if info.id != identifier or info.agent.casefold() != agent.casefold() or info.actor_id != actor:
                raise ValueError('Session belongs to another agent or human identity')
            return info
        previous = self.list(agent, actor)
        if resume and not new and previous:
            return previous[0]
        info = SessionInfo(id=uuid.uuid4().hex[:12], agent=agent, actor_id=actor, actor_name=name,
            created_at=datetime.now(timezone.utc).isoformat(), workspace=str(workspace))
        return info

    def save(self, info):
        atomic_write(self.path(info.id) / 'session.json', info.model_dump_json(indent=2).encode())


def words(text):
    """Split quoted CLI paths without treating Windows backslashes as escapes."""
    result, token, quote, active = [], [], None, False
    for char in text:
        if quote:
            if char == quote:
                quote = None
            else:
                token.append(char)
        elif char in {'"', "'"}:
            quote, active = char, True
        elif char.isspace():
            if active:
                result.append(''.join(token))
                token, active = [], False
        else:
            token.append(char)
            active = True
    if quote:
        raise ValueError('Unclosed quote')
    if active:
        result.append(''.join(token))
    return result
