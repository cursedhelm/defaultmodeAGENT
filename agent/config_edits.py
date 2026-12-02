"""The one writer for an agent's config_overrides.json.

The TUI pages, the web editors and the CLI's /config all change per-agent
settings here, so key checking against the real Pydantic models, secret
rejection, conflict detection, validation and atomic writes exist once.
"""
from __future__ import annotations

import copy
import hashlib
import json
import os
import tempfile
from pathlib import Path
from typing import Any

from pydantic import BaseModel, Field

from bot_config import BotConfig, _default_config, _merge_config, apply_embedding_profile

# Credentials live in .env; no override file may carry them.
SECRETS = frozenset({'api_key', 'api_keys', 'token', 'discord_token', 'github_token', 'notion_api_key',
                     'password', 'secret', 'authorization'})


class ConfigConflict(RuntimeError):
    """The file changed after it was read; reload before saving."""


class OverrideChange(BaseModel):
    """One edit to an agent's overrides: values to merge and dotted fields to return to defaults."""
    patch: dict[str, Any] = Field(default_factory=dict)
    reset: list[str] = Field(default_factory=list)
    expected_revision: str | None = None  # Refuse to write if the file changed since this revision.


def public(value):
    """A copy with secret keys removed, for display or transport."""
    if isinstance(value, dict):
        return {k: public(v) for k, v in value.items() if k.casefold() not in SECRETS}
    if isinstance(value, (tuple, list, set)):
        return [public(v) for v in value]
    return value


def merge(target: dict, patch: dict) -> None:
    for key, value in patch.items():
        if isinstance(value, dict) and isinstance(target.get(key), dict):
            merge(target[key], value)
        else:
            target[key] = value


def atomic_write(path, data: bytes) -> None:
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


def dotted(field: str, value) -> dict:
    """``'persona.thinking', 'low'`` -> ``{'persona': {'thinking': 'low'}}``."""
    parts = field.split('.')
    patch = cursor = {}
    for part in parts[:-1]:
        cursor = cursor.setdefault(part, {})
    cursor[parts[-1]] = value
    return patch


def reject_secrets(value) -> None:
    if isinstance(value, dict):
        for key, child in value.items():
            if key.casefold() in SECRETS:
                raise ValueError('Credentials belong in the application .env')
            reject_secrets(child)
    elif isinstance(value, list):
        for child in value:
            reject_secrets(child)


def check_keys(model: BaseModel, patch: dict, prefix: str = '') -> None:
    """Every key must be a real field; BaseModel would otherwise drop unknown keys silently."""
    for key, value in patch.items():
        if key not in type(model).model_fields:
            raise ValueError(f'Unknown configuration field: {prefix}{key}')
        child = getattr(model, key)
        if isinstance(child, BaseModel) and isinstance(value, dict):
            check_keys(child, value, f'{prefix}{key}.')


def default_settings(values: dict | None = None) -> BotConfig:
    """Defaults with these overrides merged in, as a running agent would see them."""
    effective = _default_config.model_dump()
    _merge_config(effective, values or {})
    settings = BotConfig.model_validate(effective)
    apply_embedding_profile(settings)
    return settings


class AgentOverrides:
    """Read and change one agent's overrides file."""

    def __init__(self, agent: str, cache_dir: str | Path | None = None):
        self.agent = agent
        self.path = Path(cache_dir or _default_config.logging.base_log_dir) / agent / 'config_overrides.json'

    def read(self) -> dict:
        return json.loads(self.path.read_text(encoding='utf-8')) if self.path.exists() else {}

    def revision(self) -> str:
        return hashlib.sha256(self.path.read_bytes() if self.path.exists() else b'').hexdigest()

    def settings(self, values: dict | None = None) -> BotConfig:
        """This agent's effective settings (or those ``values`` would produce)."""
        return default_settings(self.read() if values is None else values)

    def apply(self, change: OverrideChange) -> BotConfig:
        if change.expected_revision is not None and change.expected_revision != self.revision():
            raise ConfigConflict('Configuration changed elsewhere; reload before saving')
        reject_secrets(change.patch)
        check_keys(BotConfig(), change.patch)
        values = self.read()
        for field in change.reset:
            parts = field.split('.')
            if any(part.casefold() in SECRETS for part in parts):
                raise ValueError('Credentials belong in the application .env')
            target = values
            for part in parts[:-1]:
                target = target.get(part, {})
            target.pop(parts[-1], None)
        merge(values, copy.deepcopy(change.patch))  # Never alias the caller's values.
        return self._write(values)

    def set(self, field: str, value, expected_revision: str | None = None) -> BotConfig:
        return self.apply(OverrideChange(patch=dotted(field, value), expected_revision=expected_revision))

    def replace(self, values: dict, expected_revision: str | None = None) -> BotConfig:
        """Write a whole overrides document (the config editor's save and clear)."""
        if expected_revision is not None and expected_revision != self.revision():
            raise ConfigConflict('Configuration changed elsewhere; reload before saving')
        reject_secrets(values)
        check_keys(BotConfig(), {k: v for k, v in values.items() if k in BotConfig.model_fields})
        return self._write(values)

    def _write(self, values: dict) -> BotConfig:
        settings = self.settings(values)  # Validate the effective result before touching the file.
        atomic_write(self.path, (json.dumps(values, indent=2, ensure_ascii=False) + '\n').encode())
        return settings
