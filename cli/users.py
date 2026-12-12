"""Resolve existing memory owners using the framework's offline identity/name hooks."""
from __future__ import annotations

import re

from pydantic import BaseModel
from adapters.user_names import discord_user_id, indexed_user_names


class User(BaseModel):
    id: str
    name: str
    platform: str
    memories: int = 0

    @property
    def label(self):
        return '@' + self.name.lstrip('@')


def directory(cache, cached_names):
    names = indexed_user_names(cache, cached_names)
    owners = {str(owner): mids for owner, mids in cache.get('user_memories', {}).items()}
    users = []
    for uid in sorted(set(owners) | set(cached_names)):
        did = discord_user_id(uid)
        name = names.get(uid) or (names.get(did) or names.get('discord:' + did) if did else None) or uid
        name = name.lstrip('@') or uid
        users.append(User(id=uid, name=name, platform='discord' if did else 'local', memories=len(owners.get(uid, ()))))
    return users


def resolve(value, users, *, name=None, fallback=None):
    mention = re.fullmatch(r'<@!?(\d+)>', value)
    value = mention[1] if mention else value
    exact = [user for user in users if user.id == value]
    did = discord_user_id(value)
    candidates = exact or ([user for user in users if discord_user_id(user.id) == did] if did else [])
    if not candidates:
        candidates = [user for user in users if user.name.lstrip('@').casefold() == value.lstrip('@').casefold()]
    if len(candidates) > 1:
        raise ValueError('Ambiguous user; select an ID from /users: ' + ', '.join(user.id for user in candidates))
    if candidates:
        user = candidates[0]
        return user.model_copy(update={'name': name.lstrip('@')}) if name else user
    if value.startswith('@'):
        raise ValueError('Unknown username; use /users or supply an explicit user ID')
    return User(id=value, name=(name or fallback or value).lstrip('@'), platform='discord' if did else 'local')


def name_map(users):
    names = {user.id: user.name for user in users}
    for user in users:
        if did := discord_user_id(user.id):
            names.setdefault(did, user.name)
            names.setdefault('discord:' + did, user.name)
    return names
