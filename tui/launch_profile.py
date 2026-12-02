"""Launch choices for one agent as Pydantic data, usable from any operator surface.

A LaunchSelection is what the Launch page edits (and what web or CLI can build).
Each role is saved where the running agent already reads it: chat under
``launch.chat``; DMN under ``dmn.dmn_api_type``/``dmn_model``/``use_chronpression``;
Reader under ``reading.reader_api_type``/``reader_model``; endpoints per provider
under ``providers.<name>.api_base``; the chat output cap under that provider's sampling. It becomes one OverrideChange for config_edits.AgentOverrides and one
BotInstance for the instance manager; it touches no files and no widgets.
The embedding model has its own section and service (tui.embedding_service).
"""
from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field

import tui.shared  # noqa: F401  (puts agent/ on sys.path before bot_config is imported)
from bot_config import BotConfig, ModelChoice
from config_edits import OverrideChange
from tui.embedding_service import validate_endpoint

GenerationRole = Literal["chat", "dmn", "reader"]
GENERATION_ROLES: tuple[GenerationRole, ...] = ("chat", "dmn", "reader")
FOLLOWS_CHAT: tuple[GenerationRole, ...] = ("dmn", "reader")  # May use the chat model instead of their own.
CHRONPRESSION = "chronpression"  # DMN distillation without a model call.
EMBEDDING_PROVIDERS = tuple((name, name) for name in ("llama-server", "ollama", "openai", "openrouter", "vllm", "unsloth"))


def provider_endpoint(settings: BotConfig, provider: str | None) -> str:
    return (settings.providers.for_provider(provider).api_base or "") if provider else ""


class LaunchSelection(BaseModel):
    agent: str
    chat: ModelChoice = Field(default_factory=ModelChoice)
    dmn: ModelChoice = Field(default_factory=ModelChoice)     # Empty provider follows chat.
    reader: ModelChoice = Field(default_factory=ModelChoice)  # Empty provider follows chat.
    endpoints: dict[str, str] = Field(default_factory=dict)  # Role -> endpoint shown on that role's card.
    max_output_tokens: int | None = Field(default=None, gt=0)

    @classmethod
    def load(cls, agent: str, settings: BotConfig, fallback_provider: str) -> "LaunchSelection":
        """The agent's saved choices; chat falls back to the CLI provider, then the first provider."""
        chat = settings.launch.chat.model_copy()
        chat.provider = chat.provider or settings.cli.provider or fallback_provider
        dmn = ModelChoice(provider=settings.dmn.dmn_api_type,
                          model=CHRONPRESSION if settings.dmn.use_chronpression else settings.dmn.dmn_model)
        reader = ModelChoice(provider=settings.reading.reader_api_type, model=settings.reading.reader_model)
        selection = cls(agent=agent, chat=chat, dmn=dmn, reader=reader)
        selection.endpoints = {role: provider_endpoint(settings, selection.role(role).provider) for role in GENERATION_ROLES}
        selection.max_output_tokens = settings.providers.for_provider(chat.provider).sampling.max_output_tokens
        return selection

    def role(self, name: GenerationRole) -> ModelChoice:
        return getattr(self, name)

    def conflicts(self) -> list[str]:
        """Roles that name one provider with different endpoints; only one endpoint per provider is kept."""
        seen: dict[str, tuple[str, str]] = {}
        problems = []
        for role in GENERATION_ROLES:
            provider, endpoint = self.role(role).provider, self.endpoints.get(role, "")
            if not provider:
                continue
            if provider in seen and seen[provider][1] != endpoint:
                problems.append(f"{seen[provider][0]} and {role} use {provider} with different endpoints; "
                                "endpoints are per provider")
            seen.setdefault(provider, (role, endpoint))
        return problems

    def change(self, settings: BotConfig) -> OverrideChange:
        """The overrides to write: role models, edited endpoints and the chat output cap."""
        problems = self.conflicts()
        if problems:
            raise ValueError(problems[0])
        chronpression = self.dmn.model == CHRONPRESSION
        patch: dict = {
            "launch": {"chat": self.chat.model_dump(mode="json")},
            "dmn": {"dmn_api_type": self.dmn.provider, "use_chronpression": chronpression,
                    "dmn_model": None if chronpression else self.dmn.model},
            "reading": {"reader_api_type": self.reader.provider, "reader_model": self.reader.model},
            "providers": {},
        }
        for role in GENERATION_ROLES:
            provider, endpoint = self.role(role).provider, self.endpoints.get(role, "").strip()
            if not provider or endpoint == provider_endpoint(settings, provider):
                continue
            if endpoint:
                validate_endpoint(endpoint)
            patch["providers"][provider.replace("-", "_")] = {"api_base": endpoint or None}
        chat = self.chat.provider
        if chat:
            patch["providers"].setdefault(chat.replace("-", "_"), {})["sampling"] = {"max_output_tokens": self.max_output_tokens}
        if not patch["providers"]:
            del patch["providers"]
        return OverrideChange(patch=patch)

    def instance(self, default_model):
        """The process the instance manager starts; ``default_model(provider)`` fills an empty chat model."""
        from tui.shared import BotInstance
        chat, dmn, reader = self.chat, self.dmn, self.reader
        if not chat.provider:
            raise ValueError("Choose a chat provider")
        return BotInstance(
            bot_name=self.agent, api=chat.provider, model=chat.model or default_model(chat.provider),
            dmn_api=dmn.provider or None, dmn_model=dmn.model or None,
            reader_api=reader.provider or None, reader_model=reader.model or None,
        )

    def describe(self) -> str:
        parts = []
        for role in GENERATION_ROLES:
            choice = self.role(role)
            if role in FOLLOWS_CHAT and not choice.provider and choice.model != CHRONPRESSION:
                continue
            text = "/".join(value for value in (choice.provider, choice.model) if value)
            if text:
                parts.append(f"{role} {text}")
        return " · ".join(parts)
