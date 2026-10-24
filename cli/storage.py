"""CLI-owned session metadata and validated, conflict-checked config patches."""
from __future__ import annotations

from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import re
import tempfile
import uuid

from pydantic import BaseModel
from bot_config import BotConfig, _merge_config, config_for_agent

SECRETS = {'api_key', 'api_keys', 'token', 'discord_token', 'github_token', 'notion_api_key', 'password', 'secret'}


def public(value):
    if isinstance(value, dict):
        return {k: public(v) for k, v in value.items() if k.casefold() not in SECRETS}
    if isinstance(value, (tuple, list, set)):
        return [public(v) for v in value]
    return value


def atomic_write(path, data):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, name = tempfile.mkstemp(prefix='.' + path.name, dir=path.parent)
    try:
        with os.fdopen(fd, 'wb') as stream:
            stream.write(data)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(name, path)
    finally:
        Path(name).unlink(missing_ok=True)


def revision(path):
    return hashlib.sha256(path.read_bytes()).hexdigest() if path.exists() else None


def merge(target, patch):
    for key, value in patch.items():
        if isinstance(value, dict) and isinstance(target.get(key), dict):
            merge(target[key], value)
        else:
            target[key] = value


class ConfigEdits:
    def __init__(self, agent, home):
        self.agent = agent
        self.path = Path(home) / BotConfig().logging.base_log_dir / agent / 'config_overrides.json'
        self.reload()

    def reload(self):
        self.settings = config_for_agent(self.agent)
        self.base_revision = revision(self.path)
        self.patch = {}

    def set(self, field, value):
        parts = field.split('.')
        if any(p.casefold() in SECRETS for p in parts):
            raise ValueError('Credentials belong in the application .env')
        # Walk actual Pydantic fields before validation: BaseModel can ignore extras.
        current = self.settings
        for part in parts:
            if not isinstance(current, BaseModel) or part not in type(current).model_fields:
                raise ValueError(f'Unknown configuration field: {field}')
            current = getattr(current, part)
        patch = cursor = {}
        for part in parts[:-1]:
            cursor = cursor.setdefault(part, {})
        cursor[parts[-1]] = value
        # Reject secret fields even when replacing a whole nested model.
        def check(item):
            if isinstance(item, dict):
                for key, val in item.items():
                    if key.casefold() in SECRETS:
                        raise ValueError('Credentials belong in the application .env')
                    check(val)
        check(patch)
        if isinstance(current, BaseModel):
            raise ValueError('Set a single field using its dotted name')
        values = self.settings.model_dump()
        merge(values, patch)
        candidate = BotConfig.model_validate(values)
        merge(self.patch, patch)
        self.settings = candidate
        return candidate

    def save(self):
        if revision(self.path) != self.base_revision:
            raise RuntimeError('Configuration changed elsewhere; /config reload before saving')
        values = json.loads(self.path.read_text(encoding='utf-8')) if self.path.exists() else {}
        merge(values, self.patch)
        effective = BotConfig().model_dump()
        _merge_config(effective, values)
        BotConfig.model_validate(effective)
        atomic_write(self.path, (json.dumps(values, indent=2, ensure_ascii=False) + '\n').encode())
        self.base_revision = revision(self.path)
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
