import asyncio
import json
import sys
import threading
from contextlib import asynccontextmanager
from pathlib import Path
from unittest.mock import patch

import yaml


AGENT_DIR = Path(__file__).resolve().parents[1] / "agent"
if str(AGENT_DIR) not in sys.path:
    sys.path.insert(0, str(AGENT_DIR))

from adapters.base import NormalizedMessage, PlatformAdapter
from agent_core import process_message
import api_client
from api_client import build_chat_messages


class StubAdapter(PlatformAdapter):
    async def send(self, channel_id: str, text: str) -> None:
        raise AssertionError("An empty model response should not be sent")

    @asynccontextmanager
    async def thinking(self, channel_id: str):
        yield

    async def fetch_history(self, channel_id: str, limit: int, skip_id=None):
        return [], {}

    def format_context_header(self, msg: NormalizedMessage) -> str:
        return "Current channel: #test\n"

    def format_response(self, response: str, msg: NormalizedMessage) -> str:
        return response

    def sanitize_content(self, content: str, msg: NormalizedMessage) -> str:
        return content


class StubMemoryIndex:
    user_memories = {}

    async def search_async(self, query, k, user_id=None):
        return []


class StubLogger:
    def debug(self, message):
        pass

    def info(self, message):
        pass

    def error(self, message):
        pass

    def log(self, data):
        pass


class StubRuntime:
    processing_enabled = True
    amygdala_response = 50
    agent_id = "agent"
    agent_name = "loop"
    spike_processor = None
    logger = StubLogger()

    def __init__(self):
        self.call = None

    async def call_api(self, **kwargs):
        self.call = kwargs
        return ""


def test_build_chat_messages_keeps_transport_fields_distinct():
    messages = build_chat_messages("persona", "explicit system note", "current turn")

    assert messages == [
        {"role": "system", "content": "persona"},
        {"role": "system", "content": "explicit system note"},
        {"role": "user", "content": "current turn"},
    ]


def test_foreground_turn_embeds_assembled_context_once_in_user_content():
    runtime = StubRuntime()
    msg = NormalizedMessage(
        id="message-1",
        content="hello",
        author_id="user-1",
        author_name="user",
        channel_id="channel-1",
        channel_name="test",
        guild_name="guild",
        is_dm=False,
        mentions_bot=True,
    )
    prompt_formats = {
        "introduction": "{assembled_context}<user_message>{user_message}</user_message>",
        "chat_with_memory": "{assembled_context}<user_message>{user_message}</user_message>",
    }
    system_prompts = {"default_chat": "loop {amygdala_response} {themes}"}

    with patch("agent_core._themes_memoized", return_value=""):
        asyncio.run(
            process_message(
                msg=msg,
                adapter=StubAdapter(),
                runtime=runtime,
                memory_index=StubMemoryIndex(),
                prompt_formats=prompt_formats,
                system_prompts=system_prompts,
            )
        )

    assembled_context = "Current channel: #test\n**Ongoing Channel Conversation:**\n\n<conversation>\n</conversation>\n"
    user_content = runtime.call["user_content"]
    messages = build_chat_messages(
        runtime.call["system_prompt"],
        runtime.call.get("supplemental_system_context", ""),
        user_content,
    )

    assert runtime.call.get("supplemental_system_context", "") == ""
    assert [message["role"] for message in messages] == ["system", "user"]
    assert user_content.count(assembled_context) == 1
    assert sum(message["content"].count(assembled_context) for message in messages) == 1


def test_loop_templates_use_explicit_assembled_context_name():
    prompt_path = AGENT_DIR / "prompts" / "loop" / "prompt_formats.yaml"
    prompt_formats = yaml.safe_load(prompt_path.read_text(encoding="utf-8"))

    separately_contextualized = {
        "chat_with_memory",
        "introduction",
        "analyze_image",
        "analyze_audio",
        "analyze_video",
        "analyze_file",
        "analyze_combined",
        "repo_file_chat",
        "ask_repo",
    }

    for prompt_name in separately_contextualized:
        assert "{context}" not in prompt_formats[prompt_name]
        assert "{assembled_context}" in prompt_formats[prompt_name]


def test_relational_self_reaches_both_introduction_and_regular_foreground_context():
    for returning in (False, True):
        runtime = StubRuntime()

        class Selves:
            async def context_for(self, uids, hints):
                assert uids == ['user-1'] and hints == {'user-1': 'user'}
                return '<relational_selves>I enjoy building things with @user.</relational_selves>\n'

        runtime.self_service = Selves()
        memory = StubMemoryIndex()
        memory.user_memories = {'user-1': [0]} if returning else {}
        msg = NormalizedMessage(id='self-test', content='hello', author_id='user-1', author_name='user',
            channel_id='room', channel_name='test', guild_name=None, is_dm=True, mentions_bot=True)
        formats = {'introduction': '{assembled_context}{user_message}', 'chat_with_memory': '{assembled_context}{user_message}'}
        with patch('agent_core._themes_memoized', return_value=''):
            asyncio.run(process_message(msg, StubAdapter(), runtime, memory, formats, {'default_chat': 'agent {amygdala_response}'}))
        assert runtime.call['user_content'].count('I enjoy building things with @user.') == 1


def test_attachment_analysis_receives_relational_self():
    from adapters.base import NormalizedAttachment
    from agent_core import process_files

    runtime = StubRuntime()

    class Selves:
        async def context_for(self, uids, hints):
            return '<relational_selves>I explore code with @user.</relational_selves>\n'

    async def read():
        return b'print(42)'

    runtime.self_service = Selves()
    attachment = NormalizedAttachment('example.py', 'text/x-python', 9, read)
    msg = NormalizedMessage(id='attachment-self', content='explain', author_id='user-1', author_name='user',
        channel_id='room', channel_name='test', guild_name=None, is_dm=True, mentions_bot=True,
        attachments=[attachment])
    with patch('agent_core._themes_memoized', return_value=''):
        asyncio.run(process_files(msg, StubAdapter(), runtime, StubMemoryIndex(),
            {'analyze_file': '{assembled_context}{file_content}{user_message}'}, {'file_analysis': 'analyze {amygdala_response}'}))
    assert 'I explore code with @user.' in runtime.call['user_content']
    assert 'print(42)' in runtime.call['user_content']


def test_compressed_foreground_history_never_replaces_memory_or_reflection(monkeypatch):
    from datetime import datetime, timezone
    from types import SimpleNamespace
    import agent_core
    from bot_config import config, ConversationConfig

    monkeypatch.setattr(config, "conversation", ConversationConfig(context_compression_enabled=True))
    monkeypatch.setattr(agent_core, "_themes_memoized", lambda *a, **k: "")
    history_body = "The original history describes every important experimental measurement. " * 300
    current_body = "Preserve this full current message. " * 300
    response_body = "Preserve this full response. " * 300
    reflections = []

    class Adapter(StubAdapter):
        async def fetch_history(self, channel_id, limit, skip_id=None):
            return [SimpleNamespace(
                id="old", content=history_body, author=SimpleNamespace(name="historian"),
                mentions=[], channel_mentions=[], role_mentions=[],
                created_at=datetime.now(timezone.utc),
            )], {}

        async def send(self, channel_id, text):
            assert text == response_body.strip()

    class Memory(StubMemoryIndex):
        def __init__(self):
            self.writes = []

        async def add_memory_async(self, user_id, text):
            self.writes.append(text)

    class Runtime(StubRuntime):
        async def call_api(self, **kwargs):
            self.call = kwargs
            return response_body

    async def reflect(**kwargs):
        reflections.append(kwargs)

    monkeypatch.setattr(agent_core, "generate_and_save_thought", reflect)
    runtime, memory = Runtime(), Memory()
    msg = NormalizedMessage(
        id="current", content=current_body, author_id="user", author_name="user",
        channel_id="1", channel_name="test", guild_name="guild", is_dm=False, mentions_bot=True,
    )

    async def turn():
        await process_message(
            msg, Adapter(), runtime, memory,
            {"introduction": "{assembled_context}\n@{user_name}: {user_message}"},
            {"default_chat": "persona"},
        )
        await asyncio.sleep(0)  # Let the scheduled reflection capture its inputs.

    asyncio.run(turn())
    assert history_body not in runtime.call["user_content"]
    assert current_body in runtime.call["user_content"]
    assert len(memory.writes) == 1
    assert current_body in memory.writes[0]
    assert response_body.strip() in memory.writes[0]
    assert reflections[0]["memory_text"] == memory.writes[0]
    assert history_body in reflections[0]["conversation_context"]


def test_no_persona_uses_the_ambiguous_context_placeholder():
    for prompt_path in (AGENT_DIR / "prompts").glob("*/prompt_formats.yaml"):
        assert "{context}" not in prompt_path.read_text(encoding="utf-8"), prompt_path


def test_api_sql_logging_is_off_thread_and_ordered(tmp_path, monkeypatch):
    import logger.log_store as log_store
    writer = log_store.SQLLogStore(tmp_path / "api.db", "test")
    caller = threading.get_ident()
    threads = []
    original = log_store.write_record

    def tracked(*args):
        threads.append(threading.get_ident())
        return original(*args)

    monkeypatch.setattr(log_store, "write_record", tracked)
    monkeypatch.setattr(api_client, "log_api_record", lambda data: writer.submit(data, "api"))
    futures = [api_client.log_api_record({"index": index}) for index in range(5)]
    writer.shutdown()
    assert all(future.result() for future in futures)
    rows = log_store.query_records(writer.path, "test", after_id=0)
    assert [row["index"] for row in rows] == list(range(5))
    assert all(thread != caller for thread in threads)
    assert not list(tmp_path.glob("*.jsonl"))


def test_api_sql_logger_rejects_records_after_shutdown(tmp_path):
    import pytest
    from logger.log_store import SQLLogStore
    writer = SQLLogStore(tmp_path / "api.db", "test")
    writer.shutdown()
    with pytest.raises(RuntimeError, match="closed"):
        writer.submit({"late": True})
