"""Provider-neutral, persistable schemas for LLM requests and responses.

The public agent contract remains ``call_api(...) -> str``.  These models are
the ground-truth representation used inside the provider adapters and for
additive structured logging/testing.
"""

from __future__ import annotations

import json
from typing import Any, ClassVar, Literal, get_args

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

ProviderName = Literal[
    "openai",
    "openrouter",
    "ollama",
    "llama-server",
    "vllm",
    "unsloth",
    "anthropic",
    "gemini",
]
PROVIDERS = get_args(ProviderName)


class PersistableModel(BaseModel):
    """Strict-enough persistence base while allowing provider metadata."""

    model_config = ConfigDict(extra="forbid", validate_assignment=True)


class RequestTimeoutConfig(PersistableModel):
    """Transport limits; a null read timeout lets slow inference finish."""
    read_seconds: float | None = Field(default=None, gt=0)
    connect_seconds: float = Field(default=10, gt=0)
    write_seconds: float = Field(default=60, gt=0)
    pool_seconds: float = Field(default=60, gt=0)


class ProviderConfig(PersistableModel):
    model_name: str
    api_key: str | None = Field(default=None, exclude=True, repr=False)
    api_base: str | None = None
    timeouts: RequestTimeoutConfig = Field(default_factory=RequestTimeoutConfig)


class SamplingConfig(PersistableModel):
    temperature: float = Field(0.7, ge=0.0, le=2.0)
    top_p: float = Field(0.9, gt=0.0, le=1.0)
    frequency_penalty: float = Field(0.8, ge=-2.0, le=2.0)
    presence_penalty: float = Field(0.5, ge=-2.0, le=2.0)
    top_k: int | None = Field(default=None, ge=-1)
    min_p: float | None = Field(default=None, ge=0.0, le=1.0)
    repetition_penalty: float | None = Field(default=None, gt=0.0)
    # None sends no output cap, so the server's own limit applies (Anthropic requires one; see api_client).
    max_output_tokens: int | None = Field(default=None, gt=0)


class ReasoningConfig(PersistableModel):
    enabled: bool | None = None
    effort: str | None = None
    budget_tokens: int | None = Field(default=None, gt=0)
    capture: bool = True
    mode: Literal["adaptive", "enabled"] | None = None


THINKING_LEVELS = ("minimal", "low", "medium", "high", "max")
THINKING_USAGE = "thinking: default | none | " + " | ".join(THINKING_LEVELS) + " | <token budget>"


def thinking_reasoning(value: Any) -> dict[str, Any]:
    """One user-facing thinking setting as ReasoningConfig fields.

    default clears to the provider's behaviour, none disables thinking, a level
    sets effort, and a positive integer sets a token budget.
    """
    text = "default" if value is None else str(value).strip().casefold()
    cleared = {"enabled": None, "effort": None, "budget_tokens": None}
    if text in ("", "default", "auto"):
        return cleared
    if text in ("none", "off", "0"):
        return {**cleared, "enabled": False}
    if text in THINKING_LEVELS:
        return {**cleared, "enabled": True, "effort": text}
    if text.isdigit():
        return {**cleared, "enabled": True, "budget_tokens": int(text)}
    raise ValueError("use " + THINKING_USAGE)


def describe_thinking(reasoning: "ReasoningConfig") -> str:
    if reasoning.enabled is False:
        return "none"
    if reasoning.budget_tokens:
        return f"{reasoning.budget_tokens} tokens"
    return reasoning.effort or ("on" if reasoning.enabled else "default")


def effort_for_budget(tokens: int) -> str:
    """Nearest effort level, for servers that take levels but not per-request token budgets."""
    for level, ceiling in (("minimal", 256), ("low", 1024), ("medium", 4096), ("high", 16384)):
        if tokens <= ceiling:
            return level
    return "max"


class ProviderToolOptions(PersistableModel):
    enabled: bool = False
    enabled_tools: list[str] = Field(default_factory=list)


class ProviderOptions(PersistableModel):
    """Typed common options plus explicit provider-specific extensions."""

    reasoning: ReasoningConfig = Field(default_factory=ReasoningConfig)
    server_tools: ProviderToolOptions = Field(default_factory=ProviderToolOptions)
    extra_body: dict[str, Any] = Field(default_factory=dict)


class OpenAIModelCapabilities(PersistableModel):
    efforts: tuple[str, ...] = ()
    sampling: Literal["always", "none-only", "never"] = "always"
    penalties: bool = True
    responses_only: bool = False
    reasoning: bool = False


class APIState(PersistableModel):
    """Per-agent defaults; legacy flat controls delegate to validated nested models."""

    api_type: ProviderName | None = None
    api_base: str | None = None
    api_key: str | None = Field(default=None, exclude=True, repr=False)
    model_name: str | None = None
    timeouts: RequestTimeoutConfig = Field(default_factory=RequestTimeoutConfig)
    bot_id: str = "default"
    log_db_path: str = ""
    sampling: SamplingConfig = Field(default_factory=SamplingConfig)
    reasoning: ReasoningConfig = Field(default_factory=ReasoningConfig)

    aliases: ClassVar[dict[str, tuple[str, str]]] = {
        **{name: ("sampling", name) for name in SamplingConfig.model_fields},
        "reasoning_enabled": ("reasoning", "enabled"),
        "reasoning_effort": ("reasoning", "effort"),
        "reasoning_budget_tokens": ("reasoning", "budget_tokens"),
        "capture_reasoning": ("reasoning", "capture"),
    }

    @model_validator(mode="before")
    @classmethod
    def _legacy_controls(cls, value):
        if isinstance(value, dict):
            value = dict(value)
            for name, (group, field) in cls.aliases.items():
                if name in value:
                    nested = value.get(group, {})
                    nested = nested.model_dump() if isinstance(nested, BaseModel) else dict(nested)
                    value[group] = {**nested, field: value.pop(name)}
        return value

    def __getattr__(self, name):
        if name in self.aliases:
            group, field = self.aliases[name]
            return getattr(getattr(self, group), field)
        return super().__getattr__(name)

    def __setattr__(self, name, value):
        if name in self.aliases:
            group, field = self.aliases[name]
            setattr(getattr(self, group), field, value)
        else:
            super().__setattr__(name, value)


class MediaPart(PersistableModel):
    type: Literal["text", "image", "audio", "video"]
    path: str | None = None
    text: str | None = None
    mime_type: str | None = None

    @field_validator("path")
    @classmethod
    def _non_empty_path(cls, value: str | None) -> str | None:
        if value is not None and not value.strip():
            raise ValueError("media path cannot be empty")
        return value

    @model_validator(mode="after")
    def _required_payload(self):
        if self.type == "text" and self.text is None:
            raise ValueError("text media requires text")
        if self.type != "text" and self.path is None:
            raise ValueError(f"{self.type} media requires a path")
        return self


class ToolSpec(PersistableModel):
    name: str
    description: str
    parameters: dict[str, Any]


class ToolCall(PersistableModel):
    id: str
    provider_call_id: str | None = None
    name: str
    arguments: dict[str, Any] = Field(default_factory=dict)
    raw_arguments: str | None = None


class ToolResult(PersistableModel):
    tool_call_id: str
    provider_call_id: str | None = None
    name: str
    content: str
    is_error: bool = False


class ProviderRequest(PersistableModel):
    """Resolved request: execution needs no global defaults or environment reads."""

    provider: ProviderName
    config: ProviderConfig
    user_content: str
    system_prompt: str = ""
    supplemental_system_context: str = ""
    sampling: SamplingConfig = Field(default_factory=SamplingConfig)
    options: ProviderOptions = Field(default_factory=ProviderOptions)
    media: list[MediaPart] = Field(default_factory=list)
    tools: list[ToolSpec] = Field(default_factory=list)
    auto_execute_tools: bool = False
    max_rounds: int = Field(default=4, ge=1)

    @property
    def instructions(self) -> str:
        return "\n\n".join(filter(None, (self.system_prompt, self.supplemental_system_context)))


class PreparedMedia(PersistableModel):
    """Ephemeral SDK payload; raw media is never included in persistence."""

    content: Any = Field(exclude=True, repr=False)
    dimensions: list[tuple[int, int]] = Field(default_factory=list)
    extensions: dict[str, Any] = Field(default_factory=dict, exclude=True, repr=False)


class TokenUsage(PersistableModel):
    input_tokens: int = Field(default=0, ge=0)
    output_tokens: int = Field(default=0, ge=0)
    total_tokens: int = Field(default=0, ge=0)
    reasoning_tokens: int = Field(default=0, ge=0)
    cached_tokens: int = Field(default=0, ge=0)


class ProviderResponse(PersistableModel):
    provider: ProviderName
    model: str
    content: str = ""
    reasoning: list[str] = Field(default_factory=list)
    tool_calls: list[ToolCall] = Field(default_factory=list)
    finish_reason: str | None = None
    usage: TokenUsage | None = None
    provider_metadata: dict[str, Any] = Field(default_factory=dict)

    def as_agent_text(self, *, capture_reasoning: bool = True) -> str:
        """Render the structured result through the legacy agent string ABI."""
        content = (self.content or "").strip()
        if not capture_reasoning or not self.reasoning:
            return content

        traces = []
        for trace in dict.fromkeys(self.reasoning):
            clean = (trace or "").strip()
            if clean and clean not in content:
                traces.append(f"<think>\n{clean}\n</think>")
        if not traces:
            return content
        return "\n".join([*traces, content] if content else traces).strip()


def json_content(value: Any) -> str:
    """Convert tool output to stable text without requiring JSON-only tools."""
    if isinstance(value, str):
        return value
    try:
        return json.dumps(value, ensure_ascii=False, default=str)
    except Exception:
        return str(value)
