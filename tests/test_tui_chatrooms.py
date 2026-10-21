import asyncio
import sys
import threading
from contextvars import ContextVar
from pathlib import Path
from types import SimpleNamespace

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'agent'))
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from adapters.tui_runtime import TUIRuntime
from bot_config import BotConfig, config, config_scope
from tui.chat_environment import ChatEnvironment, RoomAdapter, mentioned_participants
from tui.chat_repository import ChatRepository


def test_agent_config_snapshot_accepts_absent_optional_settings(tmp_path, monkeypatch):
    import json
    import pytest
    import bot_config
    from pydantic import ValidationError

    defaults = BotConfig()
    for field in ('discord_token', 'github_token', 'github_repo', 'notion_api_key'):
        setattr(defaults.api, field, None)
    defaults.discord.channel_id = defaults.discord.slash_guild_id = None
    defaults.dmn.dmn_api_type = defaults.dmn.dmn_model = None
    defaults.logging.base_log_dir = str(tmp_path)
    monkeypatch.setattr(bot_config, '_default_config', defaults)
    BotConfig.model_validate(defaults.model_dump())
    folder = tmp_path / 'A'
    folder.mkdir()
    overrides = folder / 'config_overrides.json'
    overrides.write_text(json.dumps({'dmn': {'dmn_model': 'local-model'}}))
    a = bot_config.config_for_agent('A')
    b = bot_config.config_for_agent('B')
    assert a.dmn.dmn_model == 'local-model'
    assert b.dmn.dmn_model is None
    assert a.api.notion_api_key is None
    a.providers.ollama.model_name = 'another-model'
    assert defaults.providers.ollama.model_name != 'another-model'
    overrides.write_text(json.dumps({'dmn': {'dmn_model': 123}}))
    with pytest.raises(ValidationError):
        bot_config.config_for_agent('A')


def test_connection_failure_status_is_literal_and_releases_reservation(tmp_path, monkeypatch):
    from textual.app import App
    from textual.widgets import Button, Label
    from tui.chat_page import ChatPage
    from tui.shared import PATHS, STATE
    monkeypatch.setattr(PATHS, 'root', tmp_path)
    monkeypatch.setattr(ChatPage, '_populate_bots', lambda self: None)
    monkeypatch.setattr(ChatPage, '_populate_apis', lambda self: None)

    class ChatApp(App):
        def compose(self):
            yield ChatPage()

    async def check():
        app = ChatApp()
        async with app.run_test() as pilot:
            page = app.query_one(ChatPage)
            assert STATE.reserve_chat('FAILED-CONNECTION')
            page._pending_connections['failed-connection'] = {'room_id': page._room_id}
            page.query_one('#chat-connect-btn', Button).disabled = True
            error = "Input should be a valid string [input_value=None, input_type=NoneType]\n[bold]literal[/bold]"
            page._on_connect_failed(error, 'FAILED-CONNECTION')
            await pilot.pause()
            content = page.query_one('#chat-status', Label).render()
            assert content.plain == 'connect failed: ' + error
            assert not page.query_one('#chat-connect-btn', Button).disabled
            assert 'failed-connection' not in page._pending_connections
            assert STATE.reserve_chat('FAILED-CONNECTION')
            STATE.release_chat_reservation('FAILED-CONNECTION')
    asyncio.run(check())


class Memory:
    def __init__(self):
        self.user_memories = {}
        self.saved = []
        self.queries = []
        self.max_tokens = 8000

    async def search_async(self, query, **kwargs):
        self.queries.append((query, kwargs))
        return []

    async def add_memory_async(self, owner, text):
        self.saved.append((owner, text))
        self.user_memories.setdefault(owner, []).append(text)

    def _save_cache_sync(self):
        pass


def runtime(name, responder):
    rt = TUIRuntime.__new__(TUIRuntime)
    rt._agent_name, rt._agent_id = name, 'unregistered'
    rt.settings = BotConfig()
    rt.settings.persona.use_hippocampus_reranking = False
    rt.settings.conversation.context_compression_enabled = True
    rt.settings.conversation.truncation_length = 50
    rt._amygdala, rt._processing = 50, True
    rt._spike = None
    rt._tasks = set()
    rt._turn_metadata = ContextVar(name, default={})
    rt._module_key = 'test-module-' + name
    rt.todo_service = rt.bookshelf_service = None
    rt.dmn_processor = rt.reading_processor = None
    rt.user_names, rt.environment = {}, None
    rt.reader_id = name
    rt.attention_enabled = rt.mentions_enabled = True
    rt.calls = []
    async def call_api(**kwargs):
        rt.calls.append(kwargs)
        return await responder(kwargs)
    rt._api = SimpleNamespace(call_api=call_api, update_api_temperature=lambda *_: None)
    rt._log = SimpleNamespace(log=lambda *a, **k: None, debug=lambda *_: None,
        error=lambda *_: None, info=lambda *_: None, flush=lambda: None)
    return rt


def setup_environment(tmp_path, monkeypatch, names=('A','B'), **limits):
    import agent_core
    import dmn.attention as attention
    monkeypatch.setattr(agent_core, '_themes_memoized', lambda *a, **k: '')
    monkeypatch.setattr(attention, 'check_attention_triggers_fuzzy', lambda *a, **k: False)
    reflections = []
    async def reflect(**kwargs):
        reflections.append(kwargs)
    monkeypatch.setattr(agent_core, 'generate_and_save_thought', reflect)
    repo = ChatRepository(tmp_path / 'chat.sqlite3')
    events = []
    env = ChatEnvironment(repo, events.append, **limits)
    room = repo.create_room('general')
    repo.ensure_participant('123', 'Alice')
    repo.join(room['id'], '123')
    for name in names:
        async def answer(kwargs, name=name):
            return f'{name} reply'
        rt = runtime(name, answer)
        session = env.register(rt, Memory(), {'introduction':'{assembled_context}\n@{user_name}: {user_message}',
             'chat_with_memory':'{assembled_context}\n@{user_name}: {user_message}'},
             {'default_chat':'You are an agent {amygdala_response} {themes}'})
        repo.join(room['id'], session.participant['id'])
    return env, room['id'], events, reflections


def test_canonical_history_mentions_replies_and_media_survive_restart(tmp_path):
    repo = ChatRepository(tmp_path / 'chat.sqlite3')
    room = repo.create_room('one')
    alice = repo.ensure_participant('123','Alice')
    bot = repo.ensure_participant('tui:agent:a','A','agent','A')
    repo.join(room['id'],alice['id'])
    repo.join(room['id'],bot['id'])
    text = 'full [bold] representation ' * 1000
    media = tmp_path / 'document.txt'
    media.write_text(text,encoding='utf-8')
    asset = repo.add_attachment(media,200000,source_url='https://example.org/media')
    first = repo.append(room['id'],'123',text,attachment_ids=[asset])
    second = repo.append(room['id'],bot['id'],'reply',reply_id=first['id'],mentions=['123'])
    restored = ChatRepository(repo.path)
    assert restored.history(room['id'])[1]['content'] == text
    assert restored.message(second['id'])['reply_id'] == first['id']
    assert restored.mention_ids(second['id']) == ['123']
    attachment = restored.attachments(first['id'])[0]
    assert restored.read_attachment(attachment).decode('utf-8') == text
    assert attachment['source_url'] == 'https://example.org/media'
    dm = repo.create_room('private','dm')
    repo.join(dm['id'],'123')
    repo.join(dm['id'],bot['id'])
    repo.ensure_participant('456','Bob')
    import pytest
    with pytest.raises(ValueError):
        repo.join(dm['id'],'456')
    members = repo.members(room['id'])
    assert mentioned_participants('@A. email@A https://x/@A `@A`\n> @Alice',members) == [bot['id']]


def test_bot_chain_uses_recipient_memory_and_frozen_full_history(tmp_path, monkeypatch):
    async def check():
        env, room, events, reflections = setup_environment(tmp_path,monkeypatch)
        a,b = env.sessions['a'],env.sessions['b']
        original = 'old rare detail ' * 500
        env.repository.append(room,'123',original)
        async def a_answer(**kwargs):
            return '@B question from A'
        a.runtime._api.call_api = a_answer
        event = await env.publish(room,'123','@A hello')
        # This message is too new to leak into A's trigger snapshot.
        env.repository.append(room,'123','LATER_SENTINEL')
        await env.wait_idle()
        await asyncio.sleep(0)
        assert len(b.runtime.calls) == 1, [e.get('content') for e in events if e.get('kind') == 'status']
        assert b.memory_index.saved[0][0] == a.participant['id']
        assert a.memory_index.saved[0][0] == '123'
        assert a.memory_index.queries[0][1]['user_id'] is None
        assert 'Local workspace #general' in a.memory_index.saved[0][1]
        assert reflections[0]['conversation_context'] == '@Alice: ' + original
        assert 'LATER_SENTINEL' not in reflections[0]['conversation_context']
        assert b.memory_index.saved[0][1].endswith('@B: B reply')
        before = len(b.runtime.calls)
        await env.publish(room,a.participant['id'],'unaddressed bot content')
        await env.publish(room,a.participant['id'],'`@B`\n> @B')
        await env.wait_idle()
        assert len(b.runtime.calls) == before
        env.enqueue(a,event)
        await env.wait_idle()
        assert len(a.memory_index.saved) == 1
        assert env.repository.history(room)[-1]['content'] == original
        await env.close()
    asyncio.run(check())


def test_replies_address_original_bot_and_additional_mentions_once(tmp_path, monkeypatch):
    async def check():
        env, room, _, _ = setup_environment(tmp_path, monkeypatch)
        a, b = env.sessions['a'], env.sessions['b']
        original = env.repository.append(room, a.participant['id'], 'Original answer')
        reply = await env.publish(room, '123', 'Please elaborate', reply_id=original['id'])
        await env.wait_idle()
        assert len(a.runtime.calls) == 1
        assert not b.runtime.calls
        assert env.repository.mention_ids(reply['id']) == []
        assert env.normalized(reply, a).reply_to.content == 'Original answer'
        assert a.memory_index.saved[-1][0] == '123'

        reply = await env.publish(room, '123', '@A @B compare this', reply_id=original['id'])
        await env.wait_idle()
        assert len(a.runtime.calls) == 2
        assert len(b.runtime.calls) == 1
        assert len(env.repository.query('SELECT * FROM deliveries WHERE message_id=?', (reply['id'],))) == 2

        await env.publish(room, b.participant['id'], 'Bot follow-up', reply_id=original['id'])
        await env.wait_idle()
        assert len(a.runtime.calls) == 3
        assert len(b.runtime.calls) == 1
        assert a.memory_index.saved[-1][0] == b.participant['id']
        await env.close()
    asyncio.run(check())


def test_replies_do_not_address_self_status_humans_or_departed_bots(tmp_path, monkeypatch):
    import pytest
    async def check():
        env, room, _, _ = setup_environment(tmp_path, monkeypatch)
        a, b = env.sessions['a'], env.sessions['b']
        original = env.repository.append(room, a.participant['id'], 'Original answer')
        human = env.repository.append(room, '123', 'Human message')
        status = env.repository.append(room, a.participant['id'], 'Status', kind='status')
        await env.publish(room, a.participant['id'], 'Self reply', reply_id=original['id'])
        await env.publish(room, '123', 'Human reply', reply_id=human['id'])
        await env.publish(room, '123', 'Status reply', reply_id=status['id'])
        env.repository.leave(room, a.participant['id'])
        await env.publish(room, '123', 'Reply after departure', reply_id=original['id'])
        other = env.repository.create_room('other')['id']
        env.repository.join(other, '123')
        with pytest.raises(ValueError, match='this room'):
            await env.publish(other, '123', 'Cross-room reply', reply_id=original['id'])
        await env.wait_idle()
        assert not a.runtime.calls
        assert not b.runtime.calls
        assert not env.repository.query('SELECT * FROM deliveries')
        await env.close()
    asyncio.run(check())


def test_room_queues_dm_scope_and_chain_budget(tmp_path,monkeypatch):
    async def check():
        env,room,events,_ = setup_environment(tmp_path,monkeypatch,max_chain_turns=3)
        a,b = env.sessions['a'],env.sessions['b']
        async def a_answer(**kwargs):
            return '@B next'
        async def b_answer(**kwargs):
            return '@A next'
        a.runtime._api.call_api,b.runtime._api.call_api = a_answer,b_answer
        await env.publish(room,'123','@A start')
        await env.wait_idle()
        assert len(env.repository.query('SELECT * FROM deliveries')) == 3, [e.get('content') for e in events if e.get('kind') == 'status']
        assert any('budget reached' in e.get('content','') for e in events)
        dm = env.repository.create_room('Alice and A','dm')
        env.repository.join(dm['id'],'123')
        env.repository.join(dm['id'],a.participant['id'])
        async def quiet(**kwargs):
            return 'hello'
        a.runtime._api.call_api = quiet
        await env.publish(dm['id'],'123','no mention necessary')
        await env.wait_idle()
        assert a.memory_index.queries[-1][1]['user_id'] == '123'
        await env.close()
    asyncio.run(check())


def test_commands_are_private_targeted_and_do_not_call_model(tmp_path,monkeypatch):
    async def check():
        env,room,events,_ = setup_environment(tmp_path,monkeypatch)
        await env.publish(room,'123','/persona 80')
        assert 'choose one' in events[-1]['content']
        await env.publish(room,'123','/agent A persona 80')
        assert env.sessions['a'].runtime.amygdala_response == 80
        assert env.sessions['b'].runtime.amygdala_response == 50
        await env.publish(room,'123','@A !attention off')
        assert env.sessions['a'].runtime.attention_enabled is False
        assert env.repository.history(room) == []
        assert not env.sessions['a'].runtime.calls
        assert env.repository.query('SELECT * FROM command_results')
        await env.publish(room,'123','/agent A definitely_missing')
        assert 'unknown command' in events[-1]['content']
        await env.publish(room,'123','/room remove B')
        assert len(env.connected_members(room)) == 1
        await env.close()
    asyncio.run(check())


def test_queue_serializes_agent_across_rooms_and_stop_cancels(tmp_path,monkeypatch):
    import agent_core
    async def check():
        env,room,events,_ = setup_environment(tmp_path,monkeypatch,names=('A',))
        session = env.sessions['a']
        other = env.repository.create_room('other')['id']
        env.repository.join(other,'123')
        env.repository.join(other,session.participant['id'])
        active, maximum = 0,0
        entered = asyncio.Event()
        release = asyncio.Event()
        async def process(**kwargs):
            nonlocal active,maximum
            active += 1
            maximum = max(maximum,active)
            entered.set()
            try:
                await release.wait()
            finally:
                active -= 1
        monkeypatch.setattr(agent_core,'process_message',process)
        await env.publish(room,'123','@A first')
        await entered.wait()
        await env.publish(other,'123','@A second')
        env.stop(room)
        release.set()
        await env.wait_idle()
        assert maximum == 1
        assert env.repository.query("SELECT status FROM deliveries ORDER BY rowid")[0]['status'] == 'cancelled'
        await env.close()
    asyncio.run(check())


def test_runtime_tool_identity_reply_attachments_and_local_spike_surfaces(tmp_path,monkeypatch):
    from tui.chat_surfaces import LocalSurfaces
    from dmn.spike import SpikeProcessor, channel_location
    async def check():
        env,room,_,_ = setup_environment(tmp_path,monkeypatch)
        a,b = env.sessions['a'],env.sessions['b']
        asset_path = tmp_path / 'book.pdf'
        asset_path.write_bytes(b'pdf bytes')
        asset = env.repository.add_attachment(asset_path,100)
        original = env.repository.append(room,'123','book',attachment_ids=[asset])
        event = env.repository.append(room,a.participant['id'],'@B consider this',reply_id=original['id'],mentions=[b.participant['id']])
        msg = env.normalized(event,b)
        context = b.runtime.todo_context(msg)
        assert context.actor.is_bot
        assert context.actor.key == a.runtime.todo_context(env.normalized(original,a)).agent.key
        assert context.target('Alice').key == 'discord:123'
        assert await msg.reply_to.attachments[0].read() == b'pdf bytes'
        gateway = LocalSurfaces(env,b.runtime)
        b.runtime.surface_gateway = gateway
        processor = SpikeProcessor.__new__(SpikeProcessor)
        processor.bot,processor._mut = b.runtime,threading.RLock()
        processor.config = SimpleNamespace(recency_window_hours=24,max_surfaces=8)
        from datetime import datetime
        processor.engagement_log = {room:datetime.now()}
        surfaces = processor.get_recent_surfaces()
        assert surfaces[0].channel.id == room
        assert channel_location(surfaces[0].channel) == 'Local workspace #general'
        text = await processor.fetch_channel_messages(surfaces[0].channel,50)
        assert any('@Alice: book' in line for line in text)
        env.repository.leave(room,b.participant['id'])
        assert processor.get_recent_surfaces() == []
        await env.close()
    asyncio.run(check())


def test_config_context_isolation_in_tasks_and_threads():
    async def check():
        a,b = BotConfig(),BotConfig()
        a.conversation.truncation_length,b.conversation.truncation_length = 11,22
        async def read(settings):
            with config_scope(settings):
                await asyncio.sleep(0)
                return await asyncio.to_thread(lambda:config.conversation.truncation_length)
        assert await asyncio.gather(read(a),read(b)) == [11,22]
        assert config.conversation.truncation_length != 11
    asyncio.run(check())


def test_addressed_bot_commands_cannot_inherit_operator_permissions(tmp_path,monkeypatch):
    async def check():
        env,room,events,_ = setup_environment(tmp_path,monkeypatch)
        a,b = env.sessions['a'],env.sessions['b']
        await env.publish(room,a.participant['id'],'@B !persona 25')
        await env.wait_idle()
        assert b.runtime.amygdala_response == 25
        assert not b.runtime.calls
        await env.publish(room,a.participant['id'],'@B !clear_memories confirm')
        await env.wait_idle()
        assert b.memory_index.saved == []
        await env.close()
    asyncio.run(check())


def test_headless_room_controls_dispatch_and_restore(tmp_path,monkeypatch):
    from textual.app import App
    from textual.widgets import Input, Select, RichLog
    from tui.chat_page import ChatPage
    from tui.shared import PATHS, STATE
    monkeypatch.setattr(PATHS,'root',tmp_path)
    monkeypatch.setattr(ChatPage,'_populate_bots',lambda self:None)
    monkeypatch.setattr(ChatPage,'_populate_apis',lambda self:None)
    import agent_core,dmn.attention as attention
    monkeypatch.setattr(agent_core,'_themes_memoized',lambda *a,**k:'')
    monkeypatch.setattr(attention,'check_attention_triggers_fuzzy',lambda *a,**k:False)
    async def reflect(**kwargs):
        pass
    monkeypatch.setattr(agent_core,'generate_and_save_thought',reflect)
    class ChatApp(App):
        CSS_PATH = Path(__file__).resolve().parents[1] / 'tui' / 'run_bot.css'
        def compose(self):
            yield ChatPage()
    async def check():
        app = ChatApp()
        async with app.run_test(size=(120,44)) as pilot:
            page = app.query_one(ChatPage)
            page._selected_bot,page._selected_user = 'A','123'
            async def reply(kwargs):
                return '[bold]literal output[/bold]'
            rt = runtime('A',reply)
            async def initialize(*args):
                pass
            rt.initialize_processors = initialize
            page._on_connect_ready(rt,Memory(),{'introduction':'{assembled_context} {user_name} {user_message}',
                'chat_with_memory':'{assembled_context} {user_name} {user_message}'},{'default_chat':'{amygdala_response} {themes}'})
            await pilot.pause()
            general = page._room_id
            page.query_one('#chat-input',Input).value = '@A hello'
            page._do_send()
            await pilot.pause()
            await page._environment.wait_idle()
            assert rt.calls
            assert page.query_one('#chat-log',RichLog).size.height > 4
            page.query_one('#chat-room-name',Input).value = 'second'
            page._create_room()
            await pilot.pause()
            second = page._room_id
            assert second != general
            page.on_connect_pressed()  # same runtime invited to another room
            await pilot.pause()
            assert len(page._environment.sessions) == 1
            assert len(page._environment.connected_members(second)) == 1
            page.query_one('#chat-room',Select).value = general
            await pilot.pause()
            assert page._room_id == general
            assert page._environment.repository.history(general)[0]['content'] == '[bold]literal output[/bold]'
            page.query_one('#chat-input',Input).value = '/persona 70'
            page._do_send()
            await pilot.pause()
            assert rt.amygdala_response == 70
        assert STATE.get_live_context('A') is None
        assert ChatRepository(tmp_path/'cache'/'tui_environment'/'chat.sqlite3').history(general)
    asyncio.run(check())


def test_namespaced_user_temp_path_is_safe_and_identity_stays_in_metadata(tmp_path):
    from dmn.memory import CacheManager
    import json
    manager = CacheManager.__new__(CacheManager)
    manager.base_cache_dir = str(tmp_path)
    manager.logger = SimpleNamespace(info=lambda *_:None)
    user_id = 'tui:user:abc'
    path,file_id = manager.create_temp_file(user_id,content='complete')
    assert Path(path).is_relative_to(tmp_path)
    assert ':' not in Path(path).parent.name
    assert json.loads(Path(path+'.meta').read_text())['user_id'] == user_id
    assert manager.get_temp_file(user_id,file_id) == path


def test_local_spike_action_reaches_room_and_retains_durable_outcome(tmp_path,monkeypatch):
    from dmn.spike import SpikeProcessor,Surface
    from tui.chat_surfaces import LocalSurfaces
    from datetime import datetime
    async def check():
        env,room,events,_ = setup_environment(tmp_path,monkeypatch)
        a,b = env.sessions['a'],env.sessions['b']
        a.runtime.surface_gateway = LocalSurfaces(env,a.runtime)
        a.runtime.prompt_formats = a.prompt_formats
        a.runtime.system_prompts = a.system_prompts
        with config_scope(a.runtime.settings):
            processor = SpikeProcessor(a.runtime,a.memory_index,str(tmp_path/'spike'))
        a.runtime._spike = processor
        processor.log_engagement(room)
        surface = Surface(a.runtime.surface_gateway.surface(room),datetime.now(),compressed='Alice seeking',score=1.0)
        async def find_targets(memory):
            return [surface]
        processor.find_targets = find_targets
        async def answer(**kwargs):
            tools = kwargs.get('tool_runtime') or {}
            if 'spike_reach_channel' in tools:
                await tools['spike_reach_channel']({'channel_id':room,'content':'@B a grounded thought'})
            return 'I grounded this association.'
        a.runtime._api.call_api = answer
        with config_scope(a.runtime.settings):
            outcome = await processor.process_orphan('unresolved memory about Alice',source_user_id='123')
        await env.wait_idle()
        assert outcome.grounded
        assert outcome.action == 'reach_channel'
        assert b.memory_index.saved[0][0] == a.participant['id']
        assert processor.repository.get(outcome.event_id).grounded
        assert any('grounded thought' in e.get('content','') for e in events)
        await env.close()
    asyncio.run(check())


def test_runtime_constructor_owns_distinct_api_modules_without_network(monkeypatch):
    import importlib.util
    import importlib.abc
    import logger.logger as logger,bot_config
    original = importlib.util.find_spec
    class Loader(importlib.abc.Loader):
        def create_module(self,spec):
            return None
        def exec_module(self,module):
            def initialize(args):
                module.model = args.model
            async def call_api(**kwargs):
                return module.model
            module.initialize_api_client = initialize
            module.call_api = call_api
            module.get_embeddings = lambda *a,**k:[]
    def find_spec(name,*args,**kwargs):
        return importlib.util.spec_from_loader(name,Loader()) if name == 'api_client' else original(name,*args,**kwargs)
    monkeypatch.setattr(importlib.util,'find_spec',find_spec)
    def settings(name):
        value = BotConfig()
        value.todo.enabled = value.bookshelf.enabled = False
        return value
    monkeypatch.setattr(bot_config,'config_for_agent',settings)
    monkeypatch.setattr(logger,'BotLogger',lambda *a,**k:SimpleNamespace(flush=lambda:None))
    async def check():
        a,b = TUIRuntime('same','openai','model-a'),TUIRuntime('same','openai','model-b')
        assert a._api is not b._api
        assert await a.call_api(user_content='hi') == 'model-a'
        assert await b.call_api(user_content='hi') == 'model-b'
        assert a.settings is not b.settings
        await a.close()
        await b.close()
    asyncio.run(check())


def test_runtime_lease_exclusion_and_snapshot_writer_shutdown(tmp_path):
    import pytest,pickle
    from runtime_lease import RuntimeLease
    from dmn.memory import AtomicSaver
    path = tmp_path/'runtime.lock'
    lease = RuntimeLease(path)
    with pytest.raises(RuntimeError):
        RuntimeLease(path)
    state = {'memories':['full'],'user_memories':{'123':[0]},'extra_metadata':'retained'}
    saver = AtomicSaver(str(tmp_path/'dmn.memory.pkl'),lambda:state,debounce=100)
    saver.request()
    saver.close()
    assert not saver._thread.is_alive()
    assert pickle.loads((tmp_path/'dmn.memory.pkl').read_bytes()) == state
    lease.close()
    next_owner = RuntimeLease(path)
    next_owner.close()


def test_summary_accepts_current_persona_template_and_literal_slash(tmp_path,monkeypatch):
    async def check():
        env,room,events,_ = setup_environment(tmp_path,monkeypatch,names=('A',))
        session = env.sessions['a']
        session.prompt_formats['summarize_channel'] = 'Channel: {channel_name}\n{channel_history}'
        session.system_prompts['channel_summarization'] = 'Summarize {amygdala_response}'
        await env.publish(room,'123','//literal [bold] content')
        await env.publish(room,'123','/summarize')
        assert session.runtime.calls[0]['user_content'] == 'Channel: general\n@Alice: /literal [bold] content'
        assert session.runtime.calls[0]['log_context']['channel_id'] == room
        assert env.repository.history(room)[0]['content'] == '/literal [bold] content'
        await env.close()
    asyncio.run(check())
