"""Transport values; runtime policy and limits come from bot_config."""
from __future__ import annotations

from typing import Literal
from pydantic import BaseModel, ConfigDict, Field


class RequestModel(BaseModel):
    model_config = ConfigDict(extra='forbid')


class LaunchRequest(RequestModel):
    provider: str
    model: str | None = None
    dmn_provider: str | None = None
    dmn_model: str | None = None
    reader_provider: str | None = None
    reader_model: str | None = None
    chronpression: bool = False


class ConfigUpdate(RequestModel):
    revision: str
    patch: dict = Field(default_factory=dict)
    reset: list[str] = Field(default_factory=list)


class PromptUpdate(RequestModel):
    revision: str
    system: str
    formats: str


class ProfileCreate(RequestModel):
    name: str = Field(pattern=r'^[A-Za-z0-9_-]{1,80}$')


class MemoryEdit(RequestModel):
    kind: Literal['update', 'delete', 'replace', 'delete_owner']
    memory_id: int | None = Field(default=None, ge=0)
    text: str = ''
    find: str = ''
    replace: str = ''
    owner: str | None = None
    case_sensitive: bool = False
    whole_words: bool = False


class MemoryCommit(RequestModel):
    revision: str
    edits: list[MemoryEdit] = Field(min_length=1, max_length=1000)


class RoomCreate(RequestModel):
    name: str = Field(min_length=1, max_length=100)
    kind: Literal['group', 'dm'] = 'group'


class Persona(RequestModel):
    id: str = Field(min_length=1, max_length=140)
    name: str = Field(min_length=1, max_length=128)


class ConnectRequest(LaunchRequest):
    room_id: str


class MessageRequest(RequestModel):
    request_id: str = Field(min_length=8, max_length=120, pattern=r'^[A-Za-z0-9_-]+$')
    actor_id: str
    text: str = Field(max_length=1000000)
    reply_id: str | None = None
    attachments: list[str] = Field(default_factory=list, max_length=32)


class Membership(RequestModel):
    participant_id: str


class SleepStart(RequestModel):
    method: Literal['sft', 'dpo'] | None = None


class SleepSelect(RequestModel):
    repo: str = Field(pattern=r'^[A-Za-z0-9][\w.-]*/[\w.-]+$', max_length=200)
    revision: str | None = Field(default=None, max_length=100)


class SleepSchedule(RequestModel):
    time: str | None = Field(default=None, pattern=r'^([01]\d|2[0-3]):[0-5]\d$')


class SleepRun(RequestModel):
    run_id: str = Field(pattern=r'^[\w-]{1,80}$')


class SleepSettings(RequestModel):
    values: dict = Field(default_factory=dict)
