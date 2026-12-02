"""Validated, stateful defaults and stateless execution for eight LLM providers.

Models live in api_schema; this module keeps the complete request flow together:
configuration -> media -> provider transport/tool rounds -> observation -> embeddings.
"""

import argparse
import asyncio
import base64
import inspect
import json
import logging
import mimetypes
import os
import re
import time
from concurrent.futures import Future
from contextlib import asynccontextmanager
from datetime import UTC, datetime
from io import BytesIO
from pathlib import Path
from typing import Any
from urllib.parse import urlparse

from interaction_progress import activity

from api_schema import (
    PROVIDERS,
    APIState,
    MediaPart,
    OpenAIModelCapabilities,
    PreparedMedia,
    ProviderConfig,
    ProviderOptions,
    ProviderRequest,
    ProviderResponse,
    ReasoningConfig,
    SamplingConfig,
    TokenUsage,
    effort_for_budget,
    thinking_reasoning,
    ToolCall,
    ToolResult,
    ToolSpec,
    json_content,
)
from colorama import Fore
from colorama import init as color_init
from dotenv import load_dotenv

MAX_IMAGE_DIM = 640
PROVIDER_TOOL_STYLE = {name: name if name in ("anthropic", "gemini") else "openai" for name in PROVIDERS}
api = APIState()


# Stateful facade and compatibility


class APIClient:
    """Own defaults, not conversation history or SDK sessions."""

    def __init__(self, state: APIState | None = None):
        self.state = state if state is not None else APIState()

    def resolve(self, user_content: str, **kwargs) -> ProviderRequest:
        return resolve_request(self.state, user_content, **kwargs)

    async def call_api_detailed(
        self, user_content: str, *, conversation_id=None, tool_runtime=None, log_context=None, **kwargs
    ) -> ProviderResponse:
        request = self.resolve(user_content, **kwargs)
        started_at, clock = datetime.now(UTC).isoformat(), time.perf_counter()
        prepared, result, error = None, None, None
        try:
            _console_preview("System prompt", request.system_prompt, Fore.LIGHTMAGENTA_EX)
            if request.supplemental_system_context:
                _console_preview(
                    "Supplemental system context", request.supplemental_system_context, Fore.LIGHTMAGENTA_EX
                )
            _console_preview("User content", request.user_content, Fore.LIGHTCYAN_EX)
            prepared = prepare_media(request)
            result = await execute_request(request, tool_runtime, prepared=prepared)
            _console_preview(
                "Response",
                result.as_agent_text(capture_reasoning=request.options.reasoning.capture),
                Fore.MAGENTA,
            )
            return result
        except Exception as exc:
            error = exc
            raise
        finally:
            # Logging must never hide a provider error or discard a successful response.
            try:
                record = build_record(
                    request,
                    prepared,
                    result,
                    error,
                    conversation_id=conversation_id,
                    context=log_context,
                    started_at=started_at,
                    clock=clock,
                )
                await asyncio.wrap_future(log_api_record(record, state=self.state))
            except Exception:
                logging.exception("Unable to persist API record")

    async def call_api(self, user_content: str, **kwargs) -> str:
        result = await self.call_api_detailed(user_content, **kwargs)
        return result.as_agent_text(capture_reasoning=result.provider_metadata.get("capture_reasoning", True))


def initialize_api_client(args):
    load_dotenv()
    color_init(autoreset=True)
    from logger.logger import configure_transport_logging

    configure_transport_logging()
    config = get_api_config(args.api, args.model)
    sampling, options = provider_defaults(args.api)
    from logger.log_store import database_path

    configured = APIState(
        api_type=args.api,
        model_name=config.model_name,
        api_base=config.api_base,
        api_key=config.api_key,
        timeouts=config.timeouts,
        bot_id=getattr(args, "bot_name", None) or "default",
        sampling=sampling,
        reasoning=options.reasoning,
    )
    configured.log_db_path = str(database_path(configured.bot_id))
    # Preserve the identity of api for runtime/worker references.
    for name in APIState.model_fields:
        setattr(api, name, getattr(configured, name))
    from bot_config import config as bot_settings
    if bot_settings.persona.thinking is not None:
        # The agent's saved thinking setting overrides the provider's reasoning defaults.
        update_api_thinking(bot_settings.persona.thinking)
    from tokenizer import bind_chat_model
    # Chat budgets for this agent count with its chat model's tokenizer.
    bind_chat_model(api.api_type, api.model_name, api.api_base)
    logging.info("Initialized API client (%s, model=%s)", api.api_type, api.model_name)


async def call_api_detailed(user_content: str, **kwargs) -> ProviderResponse:
    return await APIClient(api).call_api_detailed(user_content, **kwargs)


async def call_api(*args, **kwargs) -> str:
    result = await call_api_detailed(*args, **kwargs)
    return result.as_agent_text(capture_reasoning=result.provider_metadata.get("capture_reasoning", True))


def update_api_temperature(temperature: float) -> None:
    api.sampling.temperature = temperature


def update_api_top_p(p: float) -> None:
    api.sampling.top_p = p


def update_api_frequency_penalty(penalty: float) -> None:
    api.sampling.frequency_penalty = penalty


def update_api_presence_penalty(penalty: float) -> None:
    api.sampling.presence_penalty = penalty


def update_api_top_k(value: int | None) -> None:
    api.sampling.top_k = value


def update_api_min_p(value: float | None) -> None:
    api.sampling.min_p = value


def update_api_repetition_penalty(value: float | None) -> None:
    api.sampling.repetition_penalty = value


def update_api_reasoning(**changes) -> None:
    """Update only supplied fields; explicit None clears nullable defaults."""
    api.reasoning = ReasoningConfig.model_validate({**api.reasoning.model_dump(), **changes})


def update_api_thinking(value) -> ReasoningConfig:
    """Apply one thinking setting (default, none, a level or a token budget) to this client."""
    update_api_reasoning(**thinking_reasoning(value))
    return api.reasoning


def log_api_record(data: dict, *, state: APIState | None = None):
    return log_api_record_for(state if state is not None else api, data)


def shutdown_api_logger(timeout: float = 5.0) -> None:
    """Compatibility flush; the shared writer owns process-exit shutdown."""
    from bot_config import config
    from logger.log_store import get_store

    if config.logging.enable_sql:
        get_store(api.bot_id, api.log_db_path or None).flush()


async def get_embedding_sets(texts, *, task="document", profile=None, max_passages=None):
    from embedder.embedding_service import EmbeddingService

    return await EmbeddingService(profile, get_embeddings).sets(texts, task=task, max_passages=max_passages)


# Configuration and model policy


def _require_env(var: str) -> str:
    val = os.getenv(var)
    if not val:
        raise OSError(f"Environment variable {var} is required")
    return val


def _openai_capabilities(name: str | None) -> OpenAIModelCapabilities:
    """Ordered model-family policy; narrower variants precede general families."""
    name = (name or "").lower()
    standard = ("low", "medium", "high")
    extended, modern = (*standard, "xhigh"), (*standard, "xhigh", "max")
    caps = OpenAIModelCapabilities(efforts=standard, sampling="never", penalties=False, reasoning=True)
    if name.startswith(("gpt-5", "gpt-6")):
        if "chat-latest" in name:
            return OpenAIModelCapabilities(penalties=False)
        if "-pro" in name:
            caps.efforts = (
                ("high",)
                if name == "gpt-5-pro" or name.startswith("gpt-5-pro-")
                else ("medium", "high", "xhigh")
            )
            caps.responses_only = True
        elif "codex" in name:
            caps.efforts, caps.responses_only = extended, True
        elif name.startswith(("gpt-6-sol", "gpt-6-luna", "gpt-5.6")):
            caps.efforts, caps.sampling = ("none", *modern), "none-only"
        elif name.startswith("gpt-6"):
            caps.efforts = modern
        elif name.startswith(("gpt-5.2", "gpt-5.3", "gpt-5.4", "gpt-5.5")):
            caps.efforts, caps.sampling = ("none", *extended), "none-only"
        elif name.startswith("gpt-5.1"):
            caps.efforts, caps.sampling = ("none", *standard), "none-only"
        elif name == "gpt-5" or name.startswith("gpt-5-"):
            caps.efforts = ("minimal", *standard)
    elif name.startswith(("o1", "o3", "o4")):
        caps.responses_only = "-pro" in name
        if name.startswith(("o1-preview", "o1-mini", "o1-pro", "o3-pro")):
            caps.efforts = ()
    else:
        return OpenAIModelCapabilities()
    return caps


def _openai_effective_effort(model: str, options: ProviderOptions) -> str | None:
    caps = _openai_capabilities(model)
    if not caps.efforts:
        if options.reasoning.effort:
            raise ValueError(f"{model} does not expose a reasoning effort control")
        return None
    requested = options.reasoning.effort
    if (
        options.reasoning.enabled is False
        or requested == "none"
        or (requested is None and options.reasoning.enabled is not True)
    ):
        return caps.efforts[0]
    if requested is None:
        return "medium" if "medium" in caps.efforts else caps.efforts[0]
    if requested not in caps.efforts:
        raise ValueError(
            f"Unsupported reasoning effort {requested!r} for {model}; choose {', '.join(caps.efforts)}"
        )
    return requested


def _openai_request_controls(
    model: str, sampling: SamplingConfig, options: ProviderOptions, *, responses: bool
) -> dict[str, Any]:
    caps = _openai_capabilities(model)
    effort = _openai_effective_effort(model, options)
    controls: dict[str, Any] = {}
    if effort is not None:
        if responses:
            controls["reasoning"] = {"effort": effort}
            explicitly_reasoning = options.reasoning.enabled is True or options.reasoning.effort not in (
                None,
                "none",
            )
            if (
                effort != "none"
                and explicitly_reasoning
                and options.reasoning.capture
                and options.reasoning.enabled is not False
            ):
                controls["reasoning"]["summary"] = "auto"
        else:
            controls["reasoning_effort"] = effort
    if caps.sampling == "always" or (caps.sampling == "none-only" and effort == "none"):
        controls.update(temperature=sampling.temperature, top_p=sampling.top_p)
    if caps.penalties and not responses:
        controls.update(
            frequency_penalty=sampling.frequency_penalty, presence_penalty=sampling.presence_penalty
        )
    return controls


def _openai_request_metadata(kwargs: dict[str, Any], sampling: SamplingConfig) -> dict[str, Any]:
    keys = set(SamplingConfig.model_fields) | {"max_completion_tokens", "reasoning_effort", "reasoning"}
    effective = {key: value for key, value in kwargs.items() if key in keys}
    omitted = [
        key
        for key, value in sampling.model_dump().items()
        if value is not None and key != "max_output_tokens" and key not in effective
    ]
    return {"effective_parameters": effective, "omitted_sampling_parameters": omitted}


def _validate_openai_extensions(options: ProviderOptions) -> None:
    managed = set(SamplingConfig.model_fields) | {
        "model",
        "reasoning",
        "reasoning_effort",
        "max_tokens",
        "max_completion_tokens",
    }
    conflicts = managed.intersection(options.extra_body)
    if conflicts:
        raise ValueError(
            "Use typed OpenAI controls instead of extra_body for: " + ", ".join(sorted(conflicts))
        )


def _anthropic_prefers_adaptive(name: str | None) -> bool:
    name = (name or "").lower()
    return _anthropic_rejects_sampling(name) or any(marker in name for marker in ("opus-4-6", "sonnet-4-6"))


def _anthropic_rejects_sampling(name: str | None) -> bool:
    value = (name or "").lower()
    return any(
        marker in value
        for marker in (
            "opus-4-7",
            "sonnet-4-7",
            "opus-4-8",
            "sonnet-4-8",
            "claude-opus-5",
            "claude-sonnet-5",
            "claude-fable-5",
            "claude-mythos",
        )
    )


def _with_v1_base(api_base: str | None) -> str:
    base = (api_base or "").rstrip("/")
    return base if base.endswith("/v1") else f"{base}/v1"


def _is_loopback_url(api_base: str | None) -> bool:
    hostname = (urlparse(api_base or "").hostname or "").lower()
    return hostname in {"127.0.0.1", "localhost", "::1"}


def _openai_compat_base(provider: str, api_base: str | None) -> str | None:
    if provider in ("ollama", "llama-server", "vllm", "unsloth"):
        return _with_v1_base(api_base)
    return api_base


def _openai_compat_key(provider: str, api_key: str | None) -> str:
    if provider == "ollama":
        return api_key or provider
    if provider == "llama-server":
        return api_key or "not-needed"
    return api_key or ""


def get_api_config(api_type: str, model_override: str | None = None) -> ProviderConfig:
    from bot_config import config
    defaults = config.providers.for_provider(api_type)
    prefix = api_type.upper().replace("-", "_")
    base = defaults.api_base
    key = os.getenv(f"{prefix}_API_KEY")
    if api_type == "ollama":
        key = "ollama"
    elif api_type == "llama-server":
        key = key or (_require_env(f"{prefix}_API_KEY") if defaults.require_auth else "not-needed")
    elif api_type == "unsloth" and _is_loopback_url(base) and not defaults.require_auth:
        key = "not-needed"
    elif not key:
        key = _require_env(f"{prefix}_API_KEY")
    return ProviderConfig(model_name=model_override or defaults.model_name, api_base=base, api_key=key,
                          timeouts=defaults.timeouts.model_copy(deep=True))


def provider_defaults(provider: str) -> tuple[SamplingConfig, ProviderOptions]:
    from bot_config import config
    settings = config.providers.for_provider(provider)
    return settings.sampling.model_copy(deep=True), settings.options.model_copy(deep=True)


def resolve_request(
    state: APIState,
    user_content: str,
    *,
    system_prompt="",
    supplemental_system_context="",
    api_type_override=None,
    model_override=None,
    provider_options=None,
    image_paths=None,
    audio_paths=None,
    media_parts=None,
    tools=None,
    auto_execute_tools=False,
    max_rounds=4,
    **controls,
) -> ProviderRequest:
    """Resolve once; never mutate defaults or caller-owned option/media/tool values."""
    provider = api_type_override or state.api_type
    if provider not in PROVIDERS:
        raise ValueError(f"Unsupported API type: {provider}")
    same_provider = provider == state.api_type
    sampling, defaults = provider_defaults(provider)
    if same_provider:
        sampling = state.sampling
        defaults.reasoning = state.reasoning
    config = (
        ProviderConfig(
            model_name=model_override or state.model_name, api_key=state.api_key, api_base=state.api_base,
            timeouts=state.timeouts,
        )
        if same_provider and state.model_name
        else get_api_config(provider, model_override)
    )
    options = defaults.model_copy(deep=True)
    if provider_options is not None:
        supplied = ProviderOptions.model_validate(provider_options)
        options = supplied.model_copy(deep=True)
        options.reasoning = ReasoningConfig.model_validate(
            {**defaults.reasoning.model_dump(), **supplied.reasoning.model_dump(exclude_unset=True)}
        )
    sample_values, reasoning_values = sampling.model_dump(), options.reasoning.model_dump()
    for name, value in controls.items():
        alias = "max_output_tokens" if name == "max_tokens" else name
        target = APIState.aliases.get(alias)
        if target is None:
            raise TypeError(f"Unexpected API request option: {name}")
        if value is not None:
            (sample_values if target[0] == "sampling" else reasoning_values)[target[1]] = value
    options.reasoning = ReasoningConfig.model_validate(reasoning_values)
    return ProviderRequest(
        provider=provider,
        config=config,
        user_content=user_content,
        system_prompt=system_prompt,
        supplemental_system_context=supplemental_system_context,
        sampling=SamplingConfig.model_validate(sample_values),
        options=options,
        media=normalize_media(user_content, image_paths, audio_paths, media_parts),
        tools=tools or [],
        auto_execute_tools=auto_execute_tools,
        max_rounds=max_rounds,
    ).model_copy(deep=True)


# Media normalization and codecs


def normalize_media(user_content, image_paths=(), audio_paths=(), media_parts=()) -> list[MediaPart]:
    parts = [MediaPart.model_validate(item).model_copy(deep=True) for item in media_parts or ()]
    parts.extend(
        MediaPart(type=kind, path=str(path))
        for kind, paths in (("image", image_paths or ()), ("audio", audio_paths or ()))
        for path in paths
    )
    if not any(part.type == "text" and part.text == user_content for part in parts):
        parts.insert(0, MediaPart(type="text", text=user_content))
    return parts


def image_bytes(path: str) -> tuple[bytes, tuple[int, int]]:
    from PIL import Image

    with Image.open(path) as image:
        if max(image.size) > MAX_IMAGE_DIM:
            ratio = MAX_IMAGE_DIM / max(image.size)
            image = image.resize(tuple(max(1, int(d * ratio)) for d in image.size), Image.Resampling.LANCZOS)
        image = image.convert("RGB")
        buffer = BytesIO()
        image.save(buffer, format="JPEG", quality=75)
        return buffer.getvalue(), image.size


def encode_image(path: str) -> tuple[str, tuple[int, int]]:
    data, size = image_bytes(path)
    return base64.b64encode(data).decode(), size


def prepare_media(request: ProviderRequest) -> PreparedMedia:
    provider, model = request.provider, request.config.model_name.lower()
    parts = normalize_media(request.user_content, media_parts=request.media)
    if len(parts) == 1 and parts[0].type == "text":
        return PreparedMedia(content=parts[0].text)
    media_first = provider == "gemini" or (
        provider in ("ollama", "llama-server", "unsloth") and ("gemma-4" in model or "gemma4" in model)
    )
    if media_first:
        parts.sort(key=lambda part: {"image": 0, "video": 0, "text": 1, "audio": 2}[part.type])
    result = PreparedMedia(content=[])
    for part in parts:
        if part.type == "text":
            result.content.append(part.text if provider == "gemini" else {"type": "text", "text": part.text})
            continue
        if provider == "anthropic" and part.type != "image":
            raise ValueError(
                f"{part.type.title()} input is not supported for anthropic; pass extracted text/images"
            )
        if part.type == "video" and provider in ("openai", "ollama"):
            raise ValueError(f"Video input is not supported by the {provider} chat adapter")
        if part.type == "image":
            data, size = image_bytes(part.path)
            result.dimensions.append(size)
            mime = "image/jpeg"
        else:
            data = Path(part.path).read_bytes()
            mime = part.mime_type or mimetypes.guess_type(part.path)[0] or "application/octet-stream"
        if provider == "gemini":
            from google.genai import types

            result.content.append(types.Part.from_bytes(data=data, mime_type=mime))
            continue
        encoded = base64.b64encode(data).decode()
        if provider == "unsloth" and part.type in ("audio", "video"):
            field = f"{part.type}_base64"
            if field in result.extensions:
                raise ValueError(f"Unsloth Studio accepts one {part.type} input per request")
            result.extensions[field] = encoded
        elif provider == "anthropic":
            result.content.append(
                {"type": "image", "source": {"type": "base64", "media_type": mime, "data": encoded}}
            )
        elif part.type == "audio":
            format = Path(part.path).suffix.lower().lstrip(".")
            if format not in ("wav", "mp3"):
                raise ValueError(
                    "Compatible input_audio requires a WAV or MP3 file; transcode other formats first"
                )
            result.content.append({"type": "input_audio", "input_audio": {"data": encoded, "format": format}})
        elif part.type == "video" and provider == "llama-server":
            result.content.append({"type": "input_video", "input_video": {"data": encoded}})
        else:
            field = "image_url" if part.type == "image" else "video_url"
            result.content.append({"type": field, field: {"url": f"data:{mime};base64,{encoded}"}})
    return result


def prepare_multimodal_content(
    user_content, image_paths, audio_paths, api_type, model_name=None, media_parts=None
):
    request = ProviderRequest(
        provider=api_type,
        config={"model_name": model_name or ""},
        user_content=user_content,
        media=normalize_media(user_content, image_paths, audio_paths, media_parts),
    )
    prepared = prepare_media(request)
    return prepared.content, prepared.dimensions


def prepare_image_content(user_content, image_paths, api_type):
    return prepare_multimodal_content(user_content, image_paths, [], api_type)


# Provider serialization and tool conversations


def _usage(value: Any, protocol: str) -> TokenUsage | None:
    if value is None:
        return None
    fields = {
        "chat": (
            "prompt_tokens",
            "completion_tokens",
            "total_tokens",
            "prompt_tokens_details.cached_tokens",
            "completion_tokens_details.reasoning_tokens",
        ),
        "responses": (
            "input_tokens",
            "output_tokens",
            "total_tokens",
            "input_tokens_details.cached_tokens",
            "output_tokens_details.reasoning_tokens",
        ),
        "anthropic": ("input_tokens", "output_tokens", "", "cache_read_input_tokens", ""),
        "gemini": (
            "prompt_token_count",
            "candidates_token_count",
            "total_token_count",
            "cached_content_token_count",
            "thoughts_token_count",
        ),
    }

    def count(path):
        current = value
        for key in path.split("."):
            current = _field(current, key)
        return int(current or 0)

    names = ("input_tokens", "output_tokens", "total_tokens", "cached_tokens", "reasoning_tokens")
    counts = dict(zip(names, map(count, fields[protocol])))
    total_field = fields[protocol][2]
    if not total_field or _field(value, total_field) is None:
        counts["total_tokens"] = counts["input_tokens"] + counts["output_tokens"]
    return TokenUsage(**counts)


def adapt_tools(tools: list[ToolSpec] | None, provider: str) -> dict:
    definitions = [tool.model_dump() for tool in tools or ()]
    if not definitions or provider not in PROVIDERS:
        return {}
    if provider == "anthropic":
        return {
            "tools": [
                {"name": item["name"], "description": item["description"], "input_schema": item["parameters"]}
                for item in definitions
            ]
        }
    if provider == "gemini":
        return {"tools": [{"function_declarations": definitions}]}
    return {"tools": [{"type": "function", "function": item} for item in definitions], "tool_choice": "auto"}


def adapt_openai_responses_tools(tools: list[ToolSpec] | None) -> list[dict[str, Any]]:
    # Imported tools use ordinary JSON Schema, not Responses' stricter required-property rules.
    return [{"type": "function", **tool.model_dump(), "strict": False} for tool in tools or ()]


def build_chat_messages(
    system_prompt: str,
    supplemental_system_context: str,
    user_content,
):
    """Build one provider-neutral turn from already-rendered user content.

    The agent's assembled conversation context normally lives inside
    ``user_content``. ``supplemental_system_context`` exists only for callers
    that deliberately need an additional system-role message.
    """
    msgs = []
    if system_prompt:
        msgs.append({"role": "system", "content": system_prompt})
    if supplemental_system_context:
        msgs.append({"role": "system", "content": supplemental_system_context})
    msgs.append({"role": "user", "content": user_content})
    return msgs


ANTHROPIC_DEFAULT_MAX_TOKENS = 16_000  # Used only when max_output_tokens is None; Anthropic requires a value.

_DROPPED_CONNECTION = frozenset({"APIConnectionError", "ConnectError", "RemoteProtocolError"})


def _dropped_connection(error: Exception) -> bool:
    """A server that restarted or swapped models mid-request; timeouts are not retried."""
    names = {cls.__name__ for cls in type(error).__mro__}
    return bool(names & _DROPPED_CONNECTION) and "APITimeoutError" not in names


async def retry_api_call(func, *a, max_retries=3, retry_delay=2, **kw):
    for attempt in range(max_retries):
        try:
            with activity('thinking' if attempt == 0 else 'retrying',
                    current=attempt + 1 if attempt else None, total=max_retries if attempt else None):
                return await func(*a, **kw)
        except Exception as e:
            status = getattr(e, "status_code", None)
            retryable = status == 429 or (status and 500 <= status < 600) or _dropped_connection(e)
            if retryable and attempt < max_retries - 1:
                # 2s then 8s: long enough for a local server to finish reloading a model.
                delay = retry_delay * (4**attempt)
                logging.warning(
                    "Provider %s, retry %d/%d in %.1fs",
                    f"HTTP {status}" if status else type(e).__name__, attempt + 1, max_retries, delay,
                )
                with activity('retrying', current=attempt + 2, total=max_retries):
                    await asyncio.sleep(delay)
                continue
            raise


def _model_dump(value: Any) -> Any:
    if hasattr(value, "model_dump"):
        return value.model_dump(exclude_none=True, by_alias=True)
    return value


def _normalise_arguments(value: Any) -> tuple[dict[str, Any], str | None]:
    if isinstance(value, dict):
        return value, json.dumps(value, ensure_ascii=False)
    raw = value if isinstance(value, str) else json_content(value)
    try:
        parsed = json.loads(raw or "{}")
        return (parsed if isinstance(parsed, dict) else {"value": parsed}), raw
    except Exception:
        return {}, raw


def _extract_openai_tool_calls(msg) -> list[ToolCall]:
    tcs = getattr(msg, "tool_calls", None) or []
    out: list[ToolCall] = []
    for tc in tcs:
        fn = getattr(tc, "function", None)
        name = getattr(fn, "name", None)
        if not name:
            continue
        arguments, raw = _normalise_arguments(getattr(fn, "arguments", None) or "{}")
        out.append(
            ToolCall(
                id=getattr(tc, "id", None) or f"call_{len(out)}",
                provider_call_id=getattr(tc, "id", None),
                name=name,
                arguments=arguments,
                raw_arguments=raw,
            )
        )
    return out


def _field(value: Any, name: str, default: Any = None) -> Any:
    if isinstance(value, dict):
        return value.get(name, default)
    return getattr(value, name, default)


def _add_usage(total: TokenUsage | None, current: TokenUsage | None) -> TokenUsage | None:
    if current is None:
        return total
    if total is None:
        return current.model_copy(deep=True)
    for field in ("input_tokens", "output_tokens", "total_tokens", "cached_tokens", "reasoning_tokens"):
        setattr(total, field, getattr(total, field) + getattr(current, field))
    return total


def _openai_responses_input(user_content: Any) -> list[dict[str, Any]]:
    """Translate the harness' OpenAI-compatible media blocks to Responses input."""
    if isinstance(user_content, str):
        return [{"role": "user", "content": user_content}]
    if not isinstance(user_content, list):
        return [{"role": "user", "content": str(user_content)}]

    content: list[dict[str, Any]] = []
    for part in user_content:
        if not isinstance(part, dict):
            raise ValueError("OpenAI Responses input parts must be objects")
        part_type = part.get("type")
        if part_type == "text":
            content.append({"type": "input_text", "text": part.get("text", "")})
        elif part_type == "image_url":
            image = part.get("image_url") or {}
            image_url = image.get("url") if isinstance(image, dict) else image
            item = {
                "type": "input_image",
                "image_url": image_url,
                "detail": image.get("detail", "auto") if isinstance(image, dict) else "auto",
            }
            content.append(item)
        elif part_type == "input_audio":
            raise ValueError(
                "OpenAI Responses does not accept the Chat Completions input_audio block. "
                "Use an audio-capable Chat Completions model, or transcribe the audio before "
                "calling a reasoning model with function tools."
            )
        else:
            raise ValueError(f"Unsupported OpenAI Responses input part: {part_type!r}")
    return [{"role": "user", "content": content}]


def _parse_openai_responses(value: Any, model: str) -> ProviderResponse:
    text_parts: list[str] = []
    reasoning: list[str] = []
    tool_calls: list[ToolCall] = []

    for item in _field(value, "output", []) or []:
        item_type = _field(item, "type")
        if item_type == "message":
            for part in _field(item, "content", []) or []:
                part_type = _field(part, "type")
                if part_type == "output_text":
                    text = _field(part, "text")
                    if text:
                        text_parts.append(str(text))
                elif part_type == "refusal":
                    refusal = _field(part, "refusal")
                    if refusal:
                        text_parts.append(str(refusal))
        elif item_type == "reasoning":
            for summary in _field(item, "summary", []) or []:
                text = _field(summary, "text")
                if text:
                    reasoning.append(str(text).strip())
        elif item_type == "function_call":
            name = _field(item, "name")
            if not name:
                continue
            arguments, raw = _normalise_arguments(_field(item, "arguments", "{}"))
            call_id = _field(item, "call_id")
            item_id = _field(item, "id")
            tool_calls.append(
                ToolCall(
                    id=call_id or item_id or f"call_{len(tool_calls)}",
                    provider_call_id=call_id,
                    name=name,
                    arguments=arguments,
                    raw_arguments=raw,
                )
            )

    status = _field(value, "status")
    incomplete = _field(value, "incomplete_details")
    incomplete_reason = _field(incomplete, "reason")
    return ProviderResponse(
        provider="openai",
        model=_field(value, "model") or model,
        content="\n".join(text_parts).strip(),
        reasoning=[trace for trace in reasoning if trace],
        tool_calls=tool_calls,
        finish_reason=incomplete_reason or ("stop" if status == "completed" else status),
        usage=_usage(_field(value, "usage"), "responses"),
        provider_metadata={
            "id": _field(value, "id"),
            "status": status,
            "endpoint": "responses",
            **({"incomplete_details": _model_dump(incomplete)} if incomplete else {}),
        },
    )


def _message_extra(msg: Any) -> dict[str, Any]:
    extra = getattr(msg, "model_extra", None)
    return extra if isinstance(extra, dict) else {}


def _extract_openai_reasoning(msg: Any) -> list[str]:
    extra = _message_extra(msg)
    candidates = [
        getattr(msg, "reasoning_content", None),
        getattr(msg, "reasoning", None),
        extra.get("reasoning_content"),
        extra.get("reasoning"),
    ]
    details = getattr(msg, "reasoning_details", None) or extra.get("reasoning_details")
    if isinstance(details, list):
        for detail in details:
            if isinstance(detail, dict):
                candidates.append(detail.get("text") or detail.get("content"))
            else:
                candidates.append(getattr(detail, "text", None) or getattr(detail, "content", None))
    return [str(item).strip() for item in candidates if isinstance(item, str) and item.strip()]


async def _execute_tool_call(call: ToolCall, tool_runtime: dict[str, Any] | None) -> ToolResult:
    result = ToolResult(
        tool_call_id=call.id, provider_call_id=call.provider_call_id, name=call.name, content=""
    )
    try:
        if call.raw_arguments:
            json.loads(call.raw_arguments)  # Malformed arguments must not execute as an empty dictionary.
        function = (tool_runtime or {}).get(call.name)
        if function is None:
            result.is_error, output = True, {"error": "tool_not_found", "name": call.name}
        else:
            with activity('tool', call.name):
                output = function(call.arguments)
                if inspect.isawaitable(output):
                    output = await output
    except Exception as error:
        result.is_error, output = True, {"error": "tool_exception", "detail": str(error)}
    result.content = json_content(output)
    return result


def _content_text(value: Any) -> str:
    if isinstance(value, str):
        return value
    if isinstance(value, list):
        texts = []
        for part in value:
            if isinstance(part, dict):
                text = part.get("text") or part.get("content")
            else:
                text = getattr(part, "text", None) or getattr(part, "content", None)
            if text:
                texts.append(str(text))
        return "\n".join(texts)
    return "" if value is None else str(value)


def _local_reasoning_effort(provider: str, reasoning: ReasoningConfig) -> str | None:
    """Effort level for local servers, which take levels but ignore per-request token budgets.

    Thinking off is sent as enable_thinking only: on llama.cpp templates an effort of
    "none" makes models write their thinking inline into the reply. Ollama accepts it.
    """
    if reasoning.effort:
        return reasoning.effort
    if reasoning.budget_tokens:
        return effort_for_budget(reasoning.budget_tokens)
    if reasoning.enabled is False:
        return "none" if provider == "ollama" else None
    # Unsloth Studio takes enable_thinking on its own; the others need a level to turn thinking on.
    return "medium" if reasoning.enabled and provider != "unsloth" else None


def _openai_extra_body(provider: str, sampling: SamplingConfig, options: ProviderOptions) -> dict[str, Any]:
    body: dict[str, Any] = {}
    if provider in ("llama-server", "vllm", "unsloth"):
        if sampling.top_k is not None:
            body["top_k"] = sampling.top_k
        if sampling.min_p is not None:
            body["min_p"] = sampling.min_p
        if sampling.repetition_penalty is not None:
            body["repetition_penalty"] = sampling.repetition_penalty
    if provider == "llama-server" and options.reasoning.enabled is not None:
        body["chat_template_kwargs"] = {"enable_thinking": options.reasoning.enabled}
    if provider == "unsloth":
        if options.reasoning.enabled is not None:
            body["enable_thinking"] = options.reasoning.enabled
        effort = _local_reasoning_effort(provider, options.reasoning)
        if effort:
            body["reasoning_effort"] = effort
        if options.server_tools.enabled:
            body["enable_tools"] = True
            if options.server_tools.enabled_tools:
                body["enabled_tools"] = options.server_tools.enabled_tools
    if provider == "openrouter" and (
        options.reasoning.effort
        or options.reasoning.budget_tokens is not None
        or options.reasoning.enabled is not None
    ):
        reasoning: dict[str, Any] = {}
        if options.reasoning.budget_tokens is not None:
            reasoning["max_tokens"] = options.reasoning.budget_tokens
        elif options.reasoning.effort:
            reasoning["effort"] = options.reasoning.effort
        elif options.reasoning.enabled is not None:
            reasoning["enabled"] = options.reasoning.enabled
        reasoning["exclude"] = not options.reasoning.capture
        body["reasoning"] = reasoning
    body.update(options.extra_body)
    return body


def _http_timeout(config: ProviderConfig):
    import httpx2
    limits = config.timeouts
    return httpx2.Timeout(
        read=limits.read_seconds, connect=limits.connect_seconds,
        write=limits.write_seconds, pool=limits.pool_seconds,
    )


@asynccontextmanager
async def _client(provider: str, config: ProviderConfig):
    timeout = _http_timeout(config)
    if provider == "gemini":
        from google import genai
        from google.genai import types

        http = {"http_options": types.HttpOptions(base_url=config.api_base,
            timeout=int(config.timeouts.read_seconds * 1000) if config.timeouts.read_seconds else None)}
        client = genai.Client(api_key=config.api_key, **http)
    elif provider == "anthropic":
        import anthropic

        base = {"base_url": config.api_base} if config.api_base else {}
        client = anthropic.AsyncAnthropic(api_key=config.api_key, max_retries=0, timeout=timeout, **base)
    else:
        import openai

        base = _openai_compat_base(provider, config.api_base)
        client = openai.AsyncOpenAI(
            api_key=_openai_compat_key(provider, config.api_key),
            max_retries=0,
            timeout=timeout,
            **({"base_url": base} if base is not None else {}),
        )
    try:
        yield client
    finally:
        await (client.aio.aclose() if provider == "gemini" else client.close())


async def _tool_loop(step, continue_with, request: ProviderRequest, runtime):
    """Shared execution policy; adapters retain opaque native continuation state."""
    reasoning, usage = [], None
    for round_index in range(request.max_rounds):
        current, native = await step()
        reasoning.extend(current.reasoning)
        usage = _add_usage(usage, current.usage)
        current.reasoning, current.usage = list(dict.fromkeys(reasoning)), usage
        if not current.tool_calls or not request.auto_execute_tools or not runtime:
            return current
        if round_index + 1 == request.max_rounds:
            current.finish_reason = "tool_round_limit"
            return current
        results = await asyncio.gather(*(_execute_tool_call(call, runtime) for call in current.tool_calls))
        continue_with(native, results)


async def execute_request(
    request: ProviderRequest, tool_runtime=None, *, prepared: PreparedMedia | None = None
) -> ProviderResponse:
    """Stateless execution: neither reads defaults nor mutates the caller's request."""
    request = request.model_copy(deep=True)
    prepared = prepared if prepared is not None else prepare_media(request)
    request.options.extra_body = {**prepared.extensions, **request.options.extra_body}
    adapter = {"anthropic": _call_anthropic, "gemini": _call_gemini}.get(
        request.provider, _openai_compat_call_with_auto_tools
    )
    caps = _openai_capabilities(request.config.model_name)
    if request.provider == "openai" and (caps.responses_only or (request.tools and caps.reasoning)):
        adapter = _openai_responses_call
    result = await adapter(request, prepared.content, tool_runtime)
    result.provider_metadata["capture_reasoning"] = request.options.reasoning.capture
    return result


async def _openai_compat_chat(request: ProviderRequest, msgs: list) -> tuple[ProviderResponse, dict]:
    provider, model = request.provider, request.config.model_name
    sampling, options = request.sampling, request.options
    max_tokens_key = (
        "max_completion_tokens" if provider in ("openai", "openrouter", "vllm", "unsloth") else "max_tokens"
    )
    kwargs: dict[str, Any] = {"model": model, "messages": msgs}
    if sampling.max_output_tokens is not None:
        kwargs[max_tokens_key] = sampling.max_output_tokens
    kwargs.update(adapt_tools(request.tools, provider))

    if provider == "openai":
        _validate_openai_extensions(options)
        kwargs.update(_openai_request_controls(model, sampling, options, responses=False))
        logging.info("OpenAI effective controls: %s", _openai_request_metadata(kwargs, sampling))
    else:
        kwargs.update(
            temperature=sampling.temperature,
            top_p=sampling.top_p,
            frequency_penalty=sampling.frequency_penalty,
            presence_penalty=sampling.presence_penalty,
        )
    if provider in ("ollama", "llama-server"):
        effort = _local_reasoning_effort(provider, options.reasoning)
        if effort:
            kwargs["reasoning_effort"] = effort

    extra_body = _openai_extra_body(provider, sampling, options)
    if extra_body:
        kwargs["extra_body"] = extra_body
    async with _client(provider, request.config) as client:
        r = await retry_api_call(client.chat.completions.create, **kwargs)
    choice = r.choices[0]
    msg = choice.message
    tool_calls = _extract_openai_tool_calls(msg)
    message_extra = _message_extra(msg)
    raw_reasoning_details = getattr(msg, "reasoning_details", None) or message_extra.get("reasoning_details")
    response = ProviderResponse(
        provider=provider,
        model=getattr(r, "model", None) or model,
        content=_content_text(getattr(msg, "content", None)).strip(),
        reasoning=_extract_openai_reasoning(msg),
        tool_calls=tool_calls,
        finish_reason=getattr(choice, "finish_reason", None),
        usage=_usage(getattr(r, "usage", None), "chat"),
        provider_metadata={
            **(_openai_request_metadata(kwargs, sampling) if provider == "openai" else {}),
            "id": getattr(r, "id", None),
            "system_fingerprint": getattr(r, "system_fingerprint", None),
            **({"reasoning_details": _model_dump(raw_reasoning_details)} if raw_reasoning_details else {}),
        },
    )
    assistant_payload = {
        "role": "assistant",
        "content": getattr(msg, "content", None),
        "tool_calls": [_model_dump(tc) for tc in (getattr(msg, "tool_calls", None) or [])],
    }
    for field in ("reasoning_content", "reasoning", "reasoning_details"):
        value = getattr(msg, field, None)
        if value is None:
            value = message_extra.get(field)
        if value is not None:
            assistant_payload[field] = _model_dump(value)
    return response, assistant_payload


async def _openai_compat_call_with_auto_tools(
    request: ProviderRequest, user_content: Any, tool_runtime=None
) -> ProviderResponse:
    messages = build_chat_messages(request.system_prompt, request.supplemental_system_context, user_content)

    async def step():
        return await _openai_compat_chat(request, messages)

    def continue_with(native, results):
        messages.append(native)
        messages.extend(
            {"role": "tool", "tool_call_id": result.tool_call_id, "content": result.content}
            for result in results
        )

    return await _tool_loop(step, continue_with, request, tool_runtime)


async def _openai_responses_call(
    request: ProviderRequest, user_content: Any, tool_runtime=None
) -> ProviderResponse:
    config, sampling, options = request.config, request.sampling, request.options
    tools = adapt_openai_responses_tools(request.tools)
    input_items = _openai_responses_input(user_content)
    _validate_openai_extensions(options)
    kwargs = {
        "model": config.model_name,
        "input": input_items,
        "tools": tools,
        "tool_choice": "auto",
        "store": False,
        "include": ["reasoning.encrypted_content"],
    }
    if sampling.max_output_tokens is not None:
        kwargs["max_output_tokens"] = sampling.max_output_tokens
    instructions = request.instructions
    if instructions:
        kwargs["instructions"] = instructions
    kwargs.update(_openai_request_controls(config.model_name, sampling, options, responses=True))
    if options.extra_body:
        kwargs["extra_body"] = options.extra_body

    def continue_with(native, results):
        input_items.extend(native)
        input_items.extend(
            {
                "type": "function_call_output",
                "call_id": result.provider_call_id or result.tool_call_id,
                "output": result.content,
            }
            for result in results
        )

    async with _client("openai", config) as client:

        async def step():
            raw = await retry_api_call(client.responses.create, **kwargs)
            current = _parse_openai_responses(raw, config.model_name)
            current.provider_metadata.update(_openai_request_metadata(kwargs, sampling))
            return current, _field(raw, "output", []) or []

        return await _tool_loop(step, continue_with, request, tool_runtime)


async def _call_anthropic(request: ProviderRequest, user_content: Any, tool_runtime=None) -> ProviderResponse:
    config, sampling, options = request.config, request.sampling, request.options
    tools_payload = adapt_tools(request.tools, request.provider)
    sys = request.instructions or None
    messages = [{"role": "user", "content": user_content}]
    # Anthropic requires max_tokens; an unset cap falls back to a fixed default.
    max_tokens = sampling.max_output_tokens or ANTHROPIC_DEFAULT_MAX_TOKENS
    kwargs: dict[str, Any] = {
        "model": config.model_name,
        "messages": messages,
        "max_tokens": max_tokens,
    }
    if not _anthropic_rejects_sampling(config.model_name):
        kwargs["temperature"] = sampling.temperature
        kwargs["top_p"] = sampling.top_p
    if sys:
        kwargs["system"] = sys
    if (
        not _anthropic_rejects_sampling(config.model_name)
        and sampling.top_k is not None
        and sampling.top_k >= 0
    ):
        kwargs["top_k"] = sampling.top_k
    if tools_payload.get("tools"):
        kwargs["tools"] = tools_payload["tools"]
        kwargs["tool_choice"] = {"type": "auto"}
    if options.reasoning.effort:
        kwargs["output_config"] = {"effort": options.reasoning.effort}
    if options.reasoning.enabled is False:
        kwargs["thinking"] = {"type": "disabled"}
    elif options.reasoning.enabled:
        configured_type = options.reasoning.mode
        thinking_type = configured_type or (
            "adaptive" if _anthropic_prefers_adaptive(config.model_name) else "enabled"
        )
        display = "summarized" if options.reasoning.capture else "omitted"
        if thinking_type == "adaptive":
            kwargs["thinking"] = {"type": "adaptive", "display": display}
        else:
            budget = options.reasoning.budget_tokens or 2048
            if budget < 1024 or budget >= max_tokens:
                raise ValueError(
                    "Anthropic manual thinking budget must be at least 1024 and less than max_tokens"
                )
            kwargs["thinking"] = {
                "type": "enabled",
                "budget_tokens": budget,
                "display": display,
            }
        if "temperature" in kwargs:
            kwargs["temperature"] = 1.0

    def continue_with(native, results):
        messages.append({"role": "assistant", "content": native})
        messages.append(
            {
                "role": "user",
                "content": [
                    {
                        "type": "tool_result",
                        "tool_use_id": result.provider_call_id or result.tool_call_id,
                        "content": result.content,
                        **({"is_error": True} if result.is_error else {}),
                    }
                    for result in results
                ],
            }
        )

    async with _client("anthropic", config) as client:

        async def step():
            res = await retry_api_call(client.messages.create, **kwargs)
            text_parts: list[str] = []
            reasoning_parts: list[str] = []
            tool_calls: list[ToolCall] = []
            assistant_blocks: list[dict[str, Any]] = []
            for block in res.content or []:
                assistant_blocks.append(_model_dump(block))
                block_type = getattr(block, "type", None)
                if block_type == "text" and getattr(block, "text", None):
                    text_parts.append(block.text)
                elif block_type == "thinking" and getattr(block, "thinking", None):
                    reasoning_parts.append(block.thinking)
                elif block_type == "tool_use":
                    args, raw = _normalise_arguments(getattr(block, "input", {}) or {})
                    tool_calls.append(
                        ToolCall(
                            id=getattr(block, "id", None) or f"toolu_{len(tool_calls)}",
                            provider_call_id=getattr(block, "id", None),
                            name=getattr(block, "name", None) or "unknown_tool",
                            arguments=args,
                            raw_arguments=raw,
                        )
                    )

            current = ProviderResponse(
                provider="anthropic",
                model=getattr(res, "model", None) or config.model_name,
                content="\n".join(text_parts).strip(),
                reasoning=reasoning_parts,
                tool_calls=tool_calls,
                finish_reason=getattr(res, "stop_reason", None),
                usage=_usage(getattr(res, "usage", None), "anthropic"),
                provider_metadata={"id": getattr(res, "id", None)},
            )
            return current, assistant_blocks

        return await _tool_loop(step, continue_with, request, tool_runtime)


async def _call_gemini(request: ProviderRequest, user_content: Any, tool_runtime=None) -> ProviderResponse:
    from google.genai import types

    config, sampling, options = request.config, request.sampling, request.options
    tools_payload = adapt_tools(request.tools, request.provider)
    sys = request.instructions or None
    raw_parts = user_content if isinstance(user_content, list) else [str(user_content)]
    input_parts = [part if isinstance(part, types.Part) else types.Part(text=str(part)) for part in raw_parts]
    contents: list[types.Content] = [types.Content(role="user", parts=input_parts)]

    tool_defs = None
    if tools_payload.get("tools"):
        tool_defs = [
            item if isinstance(item, types.Tool) else types.Tool.model_validate(item)
            for item in tools_payload["tools"]
        ]

    thinking_config = None
    if options.reasoning.enabled is not None:
        thinking_kwargs: dict[str, Any] = {"include_thoughts": options.reasoning.capture}
        is_gemini_3 = "gemini-3" in config.model_name.lower()
        if is_gemini_3:
            thinking_kwargs["thinking_level"] = options.reasoning.effort or (
                "medium" if options.reasoning.enabled else "minimal"
            )
        elif options.reasoning.budget_tokens is not None:
            thinking_kwargs["thinking_budget"] = options.reasoning.budget_tokens
        elif not options.reasoning.enabled:
            thinking_kwargs["thinking_budget"] = 0
        thinking_config = types.ThinkingConfig(**thinking_kwargs)

    config_kwargs: dict[str, Any] = {
        "system_instruction": sys,
        "temperature": sampling.temperature,
        "top_p": sampling.top_p,
        "max_output_tokens": sampling.max_output_tokens,
        "frequency_penalty": sampling.frequency_penalty,
        "presence_penalty": sampling.presence_penalty,
        "response_mime_type": "text/plain",
    }
    if sampling.top_k is not None and sampling.top_k >= 0:
        config_kwargs["top_k"] = sampling.top_k
    if tool_defs:
        config_kwargs["tools"] = tool_defs
        config_kwargs["automatic_function_calling"] = types.AutomaticFunctionCallingConfig(disable=True)
    if thinking_config is not None:
        config_kwargs["thinking_config"] = thinking_config
    cfg = types.GenerateContentConfig(**config_kwargs)

    def continue_with(native, results):
        if native is not None:
            contents.append(native)
        response_parts_for_tools = []
        for result in results:
            try:
                parsed_content = json.loads(result.content)
            except Exception:
                parsed_content = {"result": result.content}
            if not isinstance(parsed_content, dict):
                parsed_content = {"result": parsed_content}
            if result.is_error:
                parsed_content.setdefault("error", True)
            response_parts_for_tools.append(
                types.Part(
                    function_response=types.FunctionResponse(
                        id=result.provider_call_id,
                        name=result.name,
                        response=parsed_content,
                    )
                )
            )
        contents.append(types.Content(role="user", parts=response_parts_for_tools))

    async with _client("gemini", config) as client:

        async def step():
            response = await retry_api_call(
                client.aio.models.generate_content, model=config.model_name, contents=contents, config=cfg
            )
            candidates = getattr(response, "candidates", None) or []
            candidate = candidates[0] if candidates else None
            candidate_content = getattr(candidate, "content", None)
            response_parts = getattr(candidate_content, "parts", None) or []
            text_parts: list[str] = []
            reasoning_parts: list[str] = []
            tool_calls: list[ToolCall] = []
            signatures: list[str] = []
            for part in response_parts:
                text_value = getattr(part, "text", None)
                if text_value:
                    if getattr(part, "thought", False):
                        reasoning_parts.append(text_value)
                    else:
                        text_parts.append(text_value)
                signature = getattr(part, "thought_signature", None)
                if signature:
                    signatures.append(
                        base64.b64encode(signature).decode()
                        if isinstance(signature, bytes)
                        else str(signature)
                    )
                function_call = getattr(part, "function_call", None)
                if function_call:
                    provider_call_id = getattr(function_call, "id", None)
                    args, raw = _normalise_arguments(getattr(function_call, "args", {}) or {})
                    tool_calls.append(
                        ToolCall(
                            id=provider_call_id or f"gemini_{len(tool_calls)}",
                            provider_call_id=provider_call_id,
                            name=getattr(function_call, "name", None) or "unknown_tool",
                            arguments=args,
                            raw_arguments=raw,
                        )
                    )

            current = ProviderResponse(
                provider="gemini",
                model=getattr(response, "model_version", None) or config.model_name,
                content="\n".join(text_parts).strip(),
                reasoning=reasoning_parts,
                tool_calls=tool_calls,
                finish_reason=str(getattr(candidate, "finish_reason", "") or "") or None,
                usage=_usage(getattr(response, "usage_metadata", None), "gemini"),
                provider_metadata={"thought_signatures": signatures},
            )
            return current, candidate_content

        return await _tool_loop(step, continue_with, request, tool_runtime)


# Observation and SQL logging


def preview(label: str, text: str | None, color: str) -> None:
    text = text or ""
    print(color + f"{label} ({len(text)} chars)\n{text}")


def log_api_record_for(state: APIState, data: dict):
    from bot_config import config
    from logger.log_store import get_store

    if config.logging.enable_sql:
        return get_store(state.bot_id, state.log_db_path or None).submit(data, source="api")
    future = Future()
    future.set_result(None)
    return future


def build_record(
    request: ProviderRequest,
    prepared: PreparedMedia | None,
    result: ProviderResponse | None,
    error: Exception | None,
    *,
    conversation_id,
    context,
    started_at,
    clock,
) -> dict:
    record = {
        **(context or {}),
        "timestamp": datetime.now(UTC).isoformat(),
        "started_at": started_at,
        "duration_ms": (time.perf_counter() - clock) * 1000,
        "conversation_id": conversation_id,
        "api_type": request.provider,
        "model": request.config.model_name,
        "system_prompt": request.system_prompt,
        "supplemental_system_context": request.supplemental_system_context,
        "user_content": request.user_content,
        "sampling": request.sampling.model_dump(mode="json"),
    }
    if error is not None:
        return {**record, "status": "failed", "error_type": type(error).__name__, "error": str(error)}
    if result is None:
        return {**record, "status": "cancelled"}
    from tokenizer import calculate_image_tokens, count_tokens

    output = result.as_agent_text(capture_reasoning=request.options.reasoning.capture)
    text = "\n".join(
        [
            request.system_prompt,
            request.supplemental_system_context,
            *(part.text for part in request.media if part.type == "text"),
        ]
    )
    input_tokens = count_tokens(text) + sum(calculate_image_tokens(*size) for size in prepared.dimensions)
    output_tokens = count_tokens(output)
    metadata = result.provider_metadata
    counts = {kind: sum(part.type == kind for part in request.media) for kind in ("image", "audio")}
    return {
        **record,
        "ai_output": output,
        "effective_parameters": metadata.get("effective_parameters"),
        "omitted_sampling_parameters": metadata.get("omitted_sampling_parameters"),
        "media": [
            {
                "kind": part.type,
                "source_uri": part.path,
                "mime_type": part.mime_type,
                "capture_status": "ephemeral",
            }
            for part in request.media
            if part.path
        ],
        "is_image": bool(counts["image"]),
        "is_audio": bool(counts["audio"]),
        "num_images": counts["image"],
        "num_audio": counts["audio"],
        "input_tokens": input_tokens,
        "output_tokens": output_tokens,
        "total_tokens": input_tokens + output_tokens,
        "provider_response": result.model_dump(mode="json"),
    }


# Embedding transport


def ollama_keep_alive() -> int | str:
    """Ollama takes seconds as a number or a duration with a unit; a bare "-1" string is rejected."""
    from bot_config import config as bot_settings
    value = str(bot_settings.compute.keep_alive).strip()
    try:
        return int(value)
    except ValueError:
        return value


async def ollama_embed(model: str, inputs: list[str], api_base: str | None) -> list[list[float]]:
    """Native /api/embed, the only Ollama route that carries keep_alive and num_gpu.

    Ollama has no per-model placement setting, so num_gpu: 0 on each request is how
    the embedder stays on the CPU while generation keeps the GPU.
    """
    import httpx
    from bot_config import config as bot_settings
    base = (api_base or "http://localhost:11434").rstrip("/").removesuffix("/v1")
    body = {"model": model, "input": inputs, "keep_alive": ollama_keep_alive(),
            "options": {"num_gpu": 0} if bot_settings.compute.embedding_on_cpu else {}}
    async with httpx.AsyncClient(timeout=120, trust_env=False) as client:
        response = await client.post(base + "/api/embed", json=body)
    if response.status_code != 200:
        raise RuntimeError(f"{base}/api/embed failed ({response.status_code}): {response.text[:300]}")
    return response.json()["embeddings"]


async def get_embeddings(
    text: str | list[str],
    provider: str | None = None,
    model: str | None = None,
    max_tokens: int | None = None,
    api_base: str | None = None,
    task: str = "similarity",
    titles: list[str | None] | None = None,
    allow_compression: bool = True,
    *,
    state=None,
):
    """Create embeddings through each provider's documented native route.

    The return ABI is intentionally unchanged: one vector for a string input,
    or a list of vectors for a list input.
    """
    active = state if state is not None else api
    single = isinstance(text, str)
    original_items = [text] if single else list(text)
    if not original_items:
        return []
    item_titles = titles if titles is not None else [None] * len(original_items)

    from bot_config import config as bot_settings

    selected = bot_settings.embedding
    if provider is None:
        provider, model = selected.provider, model or selected.model
        api_base = api_base or selected.api_base
        max_tokens = max_tokens or selected.max_embed_tokens
    max_tokens = max_tokens or 256
    if provider not in PROVIDERS:
        raise ValueError(f"Unsupported API type: {provider}")

    state_applies = provider == active.api_type and bool(active.model_name)
    cfg = (
        ProviderConfig(model_name=active.model_name, api_key=active.api_key, api_base=active.api_base,
                       timeouts=active.timeouts)
        if state_applies
        else get_api_config(provider)
    )
    profile = bot_settings.providers.for_provider(provider)
    embedding_base = api_base or profile.embedding_api_base or cfg.api_base

    if provider == "anthropic":
        raise ValueError("Anthropic does not expose an embeddings endpoint")

    from embedder.embedding_preparation import prepare_embedding_inputs

    embed_model = model or profile.embedding_model or cfg.model_name
    preparation = dict(
        provider=provider,
        model=embed_model,
        api_base=embedding_base,
        api_key=cfg.api_key,
        max_tokens=max_tokens,
        task=task,
        titles=item_titles,
        allow_compression=allow_compression,
    )
    prepared = await prepare_embedding_inputs(original_items, **preparation)
    text = prepared.inputs[0] if single else prepared.inputs
    if provider == "gemini":
        from google import genai
        from google.genai import types

        http = {"http_options": types.HttpOptions(base_url=embedding_base,
            timeout=int(cfg.timeouts.read_seconds * 1000) if cfg.timeouts.read_seconds else None)}
        client = genai.Client(api_key=cfg.api_key, **http)
        try:
            res = await client.aio.models.embed_content(model=embed_model, contents=text)
            vectors = [embedding.values for embedding in res.embeddings or []]
        finally:
            await client.aio.aclose()
        if len(vectors) != len(original_items):
            raise RuntimeError("Gemini returned an unexpected embedding vector count")
        return vectors[0] if single else vectors
    if provider == "ollama":
        # Native route always: /v1 cannot carry keep_alive, so it would reset warm-up's residency.
        vectors = await ollama_embed(embed_model, [text] if single else list(text), embedding_base)
        if len(vectors) != len(original_items):
            raise RuntimeError("ollama returned an unexpected embedding vector count")
        return vectors[0] if single else vectors
    import openai

    client = openai.AsyncOpenAI(
        api_key=_openai_compat_key(provider, cfg.api_key),
        max_retries=0,  # Size errors need preparation, not repeated identical requests.
        timeout=_http_timeout(cfg),
        **({"base_url": _openai_compat_base(provider, embedding_base)} if embedding_base else {}),
    )
    try:
        try:
            res = await client.embeddings.create(model=embed_model, input=text)
        except openai.APIStatusError as error:
            match = re.search(
                r"(?:current batch size:\s*|max context size\s*\(|available context size\s*\()(\d+)",
                str(error),
            )
            if provider != "llama-server" or not match or int(match[1]) >= prepared.budget:
                raise
            runtime_limit = int(match[1])
            if not allow_compression:
                from embedder.embedding_preparation import EmbeddingCapacityError

                raise EmbeddingCapacityError(runtime_limit) from error
            logging.warning(
                "Embedding server limit %d is below budget %d; fitting original items and retrying once",
                runtime_limit,
                max_tokens,
            )
            prepared = await prepare_embedding_inputs(
                original_items, **preparation, server_limit=runtime_limit
            )
            text = prepared.inputs[0] if single else prepared.inputs
            res = await client.embeddings.create(model=embed_model, input=text)
    finally:
        await client.close()
    ordered = sorted(res.data, key=lambda item: getattr(item, "index", 0))
    vectors = [item.embedding for item in ordered]
    if len(vectors) != len(original_items):
        raise RuntimeError(f"{provider} returned an unexpected embedding vector count")
    return vectors[0] if isinstance(text, str) else vectors


get_embeddings.lossless_passages = True


# Interactive CLI


def main():
    parser = argparse.ArgumentParser(description="Multi-provider LLM client")
    parser.add_argument("--api", required=True, choices=PROVIDERS)
    parser.add_argument("--model")
    parser.add_argument("--tools", action="store_true")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO)
    initialize_api_client(args)
    tools = (
        [
            ToolSpec(
                name="get_time",
                description="Return current UTC time",
                parameters={"type": "object", "properties": {}, "required": []},
            )
        ]
        if args.tools
        else []
    )
    runtime = {"get_time": lambda _: {"utc_time": datetime.now(UTC).isoformat()}}
    while True:
        try:
            content = input(">>> ")
            if content.lower() in ("quit", "exit"):
                break
            asyncio.run(call_api(content, tools=tools, tool_runtime=runtime, auto_execute_tools=args.tools))
        except (KeyboardInterrupt, EOFError):
            break


_console_preview = preview


if __name__ == "__main__":
    main()
