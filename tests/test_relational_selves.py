import asyncio
import sys
import threading
from collections import defaultdict
from datetime import datetime, timedelta
from pathlib import Path
from types import SimpleNamespace

import pytest
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'agent'))

import api_client
from api_schema import ProviderConfig, ProviderRequest, ProviderResponse, ToolCall
from bot_config import BotConfig
from dmn.memory import UserMemoryIndex
from scheduling import scheduler_for
from tools.selves.repository import SelfRepository
from tools.selves.service import SelfService, owner_key
from tools.selves.toolset import build_self_tool_bundle


class Logger:
    def __init__(self):
        self.events = []

    def log(self, event):
        self.events.append(event)

    def info(self, *args):
        pass

    def error(self, *args):
        pass


def memory_index(records):
    index = UserMemoryIndex.__new__(UserMemoryIndex)
    index._mut = threading.RLock()
    index._check_and_reload = lambda: None
    index.user_memories = defaultdict(list)
    index.memories = []
    index.inverted_index = defaultdict(list)
    index._user_stops = {}
    index._global_stops = set()
    index.stopwords = set()
    index.logger = Logger()
    index.max_tokens = 4096
    for uid, text in records:
        mid = len(index.memories)
        index.memories.append(text)
        index.user_memories[uid].append(mid)
        for term in index.clean_text(text).split():
            index.inverted_index[term].append(mid)
    return index


def service(tmp_path, records=None):
    index = memory_index(records or [('1', 'wood cabinet practical'), ('2', 'music cello duet')])
    settings = BotConfig()
    settings.self_consolidation.enabled = True
    runtime = SimpleNamespace(settings=settings, cache=SimpleNamespace(base_cache_dir=tmp_path),
        agent_id='99', agent_name='ache', amygdala_response=30, logger=Logger())

    async def resolve(uid):
        return {'1': 'alice', '2': 'bob', '99': 'ache'}.get(uid, uid)

    runtime.resolve_user = resolve
    result = SelfService(runtime, index, {}, {})
    runtime.self_service = result
    return result


def test_owner_search_snapshots_duplicate_text_ownership_without_changing_legacy_results():
    index = memory_index([('1', 'music cello'), ('2', 'music cello'), ('2', 'music duet')])
    hits = index.search_owned('music', k=5, dedup_threshold=1.1)
    assert {hit['memory_id']: hit['owners'] for hit in hits} == {0: ('1',), 1: ('2',), 2: ('2',)}
    assert index.search('music', k=5, dedup_threshold=1.1) == [(hit['text'], hit['score']) for hit in hits]
    index.user_memories.clear()
    index.memories[:] = ['compacted']
    assert hits[0]['text'].startswith('music')
    assert hits[0]['owners']


def test_repository_uses_stable_safe_paths_and_rejects_stale_edits(tmp_path):
    repository = SelfRepository(tmp_path)
    first = repository.replace('discord:123', 'I explore ideas with @alice.', '')
    assert repository.path_for('discord:123').name == '123_self.md'
    assert repository.load('discord:123') == first
    assert repository.path_for('tui:../../elsewhere').parent == tmp_path
    assert ':' not in repository.path_for('tui:../../elsewhere').name
    second = repository.replace('discord:123', 'I listen to @alice.', first.revision)
    assert second.revision != first.revision
    with pytest.raises(ValueError, match='changed'):
        repository.replace('discord:123', 'stale', first.revision)
    assert repository.load('discord:123').markdown == 'I listen to @alice.'
    path = repository.path_for('discord:123')
    path.write_bytes(path.read_bytes().replace(b'\n', b'\r\n'))
    assert repository.load('discord:123').markdown == 'I listen to @alice.'


def test_repository_instances_share_revision_check_and_tool_can_clear_self(tmp_path):
    repositories = [SelfRepository(tmp_path), SelfRepository(tmp_path)]
    original = repositories[0].replace('discord:1', 'I learn with @alice.', '')

    async def run():
        return await asyncio.gather(*(asyncio.to_thread(repo.replace, 'discord:1', f'new {i}', original.revision)
            for i, repo in enumerate(repositories)), return_exceptions=True)

    results = asyncio.run(run())
    assert sum(isinstance(result, ValueError) for result in results) == 1
    bundle = build_self_tool_bundle(repositories[0], repositories[0].load('discord:1'), 64, lambda text: text, lambda *args: None)
    asyncio.run(bundle.runtime['self_revise']({'markdown': '', 'reason': 'I no longer identify with these statements.'}))
    assert repositories[0].load('discord:1').markdown == ''


def test_consolidation_uses_reflection_owner_and_real_tool_loop_without_nested_inference(tmp_path, monkeypatch):
    selves = service(tmp_path)
    calls = []
    native_calls = []

    async def chat(request, messages):
        calls.append(request)
        native_calls.append(list(messages))
        if messages[-1]['role'] != 'tool':
            call = ToolCall(id='revise-1', name='self_revise', arguments={
                'markdown': 'I enjoy playing music with <@2>.', 'reason': 'Our duet shaped my interests.'})
            return ProviderResponse(provider='llama-server', model='m', tool_calls=[call]), {
                'role': 'assistant', 'content': None, 'tool_calls': [{
                    'id': call.id, 'type': 'function', 'function': {'name': call.name, 'arguments': '{}'}}]}
        assert messages[-1]['tool_call_id'] == 'revise-1'
        assert messages[-1]['content'] == '{"updated": true}'
        return ProviderResponse(provider='llama-server', model='m', content='This prose must not become the self.'), {
            'role': 'assistant', 'content': 'done'}

    monkeypatch.setattr(api_client, '_openai_compat_chat', chat)

    async def call_api(**kwargs):
        runtime = kwargs.pop('tool_runtime')
        kwargs.pop('log_context', None)  # APIClient consumes this before resolving ProviderRequest.
        async with scheduler_for(selves.runtime).inference():
            request = ProviderRequest(provider='llama-server', config=ProviderConfig(model_name='m'),
                **{key: value for key, value in kwargs.items() if key != 'temperature'})
            return (await api_client.execute_request(request, runtime)).as_agent_text()

    selves.runtime.call_api = call_api
    original = list(selves.memory_index.memories)
    asyncio.run(asyncio.wait_for(selves.consolidate('music cello duet'), 5))
    assert not selves.repository.path_for('discord:1').exists()
    doc = selves.repository.load('discord:2')
    assert doc.markdown == 'I enjoy playing music with @bob.'
    assert '@bob' in calls[0].user_content
    assert '@ache' in calls[0].system_prompt
    assert 'self_revise' in calls[0].system_prompt
    assert selves.memory_index.memories == original  # Selves never enter the index.
    assert any(event['event'] == 'self_revised' for event in selves.runtime.logger.events)
    assert native_calls[-1][-1]['role'] == 'tool'


def test_model_prose_and_skipping_do_not_persist_a_self(tmp_path):
    selves = service(tmp_path)

    async def call(**kwargs):
        return '{"action":"self_revise","markdown":"pretend update"}'

    selves.runtime.call_api = call
    asyncio.run(selves.consolidate('music cello duet'))
    assert not selves.repository.path_for('discord:2').exists()
    assert selves.runtime.logger.events[-1]['reason'] == 'model_did_not_commit'


def test_duplicate_shared_evidence_splits_votes_and_ties_skip(tmp_path):
    selves = service(tmp_path, [('1', 'music cello'), ('2', 'music cello')])

    async def unexpected(**kwargs):
        pytest.fail('A tied owner must not select an arbitrary self')

    selves.runtime.call_api = unexpected
    asyncio.run(selves.consolidate('music cello'))
    assert selves.runtime.logger.events[-1]['reason'] == 'no_unique_dominant_owner'


def test_tool_allows_one_write_and_returns_validation_errors_without_overwriting(tmp_path):
    repository = SelfRepository(tmp_path)
    events = []
    bundle = build_self_tool_bundle(repository, repository.load('discord:1'), 64, lambda text: text, lambda *args: events.append(args))

    async def run():
        bad = await api_client._execute_tool_call(ToolCall(id='bad', name='self_revise', arguments={
            'markdown': 'word ' * 1000, 'reason': 'too long'}), bundle.runtime)
        assert bad.is_error
        calls = [ToolCall(id=str(i), name='self_revise', arguments={'markdown': f'I learn with @alice {i}.', 'reason': 'experience'}) for i in range(2)]
        return await asyncio.gather(*(api_client._execute_tool_call(call, bundle.runtime) for call in calls))

    results = asyncio.run(run())
    assert sum(not result.is_error for result in results) == 1
    assert len(events) == 1


def test_context_resolves_names_dates_and_metadata_and_honours_disabled_config(tmp_path):
    selves = service(tmp_path)
    old = (datetime.now() - timedelta(days=15)).strftime('(%H:%M [%d/%m/%y])')
    selves.repository.replace('discord:2', f'I explored music with <@2> {old}.', '')
    context = asyncio.run(selves.context_for(['2']))
    assert '@bob' in context
    assert '<@2>' not in context
    assert old not in context
    assert 'owner_key' not in context
    assert 'relational_selves' in context
    selves.config.enabled = False
    assert asyncio.run(selves.context_for(['2'])) == ''


def test_identity_aliases_and_local_user_names_keep_one_document(tmp_path):
    selves = service(tmp_path)
    selves.runtime.settings.interactions.principal_aliases = {'discord:1': 'person:alice'}
    assert owner_key(selves.runtime, '1') == owner_key(selves.runtime, 'discord:1') == 'person:alice'
    selves.repository.replace('person:alice', 'I learn with @alice.', '')
    assert '@alice' in asyncio.run(selves.context_for(['1']))
    selves.runtime.environment = SimpleNamespace(repository=SimpleNamespace(participant=lambda uid: {'name': 'Alice'} if uid == 'local-1' else None))
    selves.runtime.identity_for_participant = lambda uid: SimpleNamespace(key='person:alice')
    assert owner_key(selves.runtime, 'local-1') == 'person:alice'
    context = asyncio.run(selves.context_for(['local-1'], {'local-1': 'Alice'}))
    assert 'relation to @Alice' in context


def test_existing_agent_prompt_files_all_define_consolidation():
    prompt_root = Path(__file__).resolve().parents[1] / 'agent' / 'prompts'
    values = {'agent_name': 'agent', 'user_name': 'alice', 'amygdala_response': 50, 'document_tokens': 1024,
        'current_self': '', 'reflection': 'new thought', 'associated_memories': 'experience', 'timestamp': 'just now', 'last_revised': 'yesterday'}
    for directory in prompt_root.iterdir():
        if not (directory / 'system_prompts.yaml').exists():
            continue
        for name in ('system_prompts.yaml', 'prompt_formats.yaml'):
            prompts = yaml.safe_load((directory / name).read_text(encoding='utf-8'))
            assert prompts['self_consolidation'].format(**values)


def test_disabled_consolidation_does_not_search_or_call_model(tmp_path):
    selves = service(tmp_path)
    selves.config.enabled = False
    selves.memory_index.search_owned = lambda *a, **k: pytest.fail('Disabled service searched memory')
    asyncio.run(selves.consolidate('music'))
    assert not (tmp_path / 'selves').exists()
    assert selves.runtime.logger.events[-1]['reason'] == 'disabled'


def test_service_reports_effective_configuration_and_empty_reflection(tmp_path):
    selves = service(tmp_path)
    assert selves.runtime.logger.events[-1] == {
        'event': 'self_consolidation_configured', 'enabled': True,
        'include_chronpression': False, 'document_tokens': 1024,
    }
    selves.memory_index.search_owned = lambda *a, **k: pytest.fail('Empty reflection searched memory')
    asyncio.run(selves.consolidate('   '))
    assert selves.runtime.logger.events[-1]['reason'] == 'empty_reflection'


@pytest.mark.parametrize('fail_consolidation', [False, True])
def test_dmn_captures_evidence_before_insertion_and_saves_without_waiting_for_self(tmp_path, monkeypatch, fail_consolidation):
    from dmn.defaultmode import DMNProcessor

    selves = service(tmp_path, [('1', 'shared wood cabinet'), ('1', 'shared wood workshop'), ('2', 'music cello duet')])
    selves.repository.replace('discord:1', 'I make things with @alice.', '')
    runtime, index = selves.runtime, selves.memory_index
    runtime.update_api_temperature = lambda value: None
    runtime.update_api_top_p = lambda value: None
    runtime.settings.dmn.decay_rate = 0
    calls = []
    original = list(index.memories)
    search_owned = index.search_owned

    def search_before_insert(*args, **kwargs):
        assert index.memories == original
        return search_owned(*args, **kwargs)

    index.search_owned = search_before_insert

    async def add(uid, text):
        index.user_memories[uid].append(len(index.memories))
        index.memories.append(text)

    index.add_memory_async = add

    async def call(**kwargs):
        calls.append(kwargs)
        if len(calls) == 1:
            assert 'I make things with @alice.' in kwargs['user_content']
            return '<think>private reasoning</think>music cello duet'
        assert any(text.endswith('music cello duet') for text in index.memories[len(original):])
        assert 'Relationship: @bob' in kwargs['user_content']
        assert kwargs['model_override'] == 'dmn-model'
        if fail_consolidation:
            raise RuntimeError('inference unavailable')
        await kwargs['tool_runtime']['self_revise']({'markdown': 'I explore music with @bob.', 'reason': 'duet experience'})
        return 'saved'

    runtime.call_api = call
    processor = DMNProcessor(index, {'generate_dmn_thought': '{seed_memory}\n{memory_text}'},
        {'dmn_thought_generation': 'reflect {amygdala_response}'}, runtime,
        dmn_config=runtime.settings.dmn, dmn_model='dmn-model')
    monkeypatch.setattr(processor, '_select_random_memory', lambda: ('1', 0, original[0]))
    monkeypatch.setattr(processor, '_thin_overlapping_associations', lambda state: {})
    monkeypatch.setattr(processor, '_cleanup_disconnected_memories', lambda: None)
    async def run():
        await processor._generate_thought()
        assert len(calls) == 1  # The second inference no longer delays DMN memory/logging.
        assert len(selves.queue.pending()) == 1
        assert any(event['event'] == 'dmn_thought_generated' for event in runtime.logger.events)
        await selves.process_pending()

    asyncio.run(run())
    assert len(calls) == 2
    assert any('Thinking trace' in text for text in index.memories[len(original):])
    assert any(text.endswith('music cello duet') for text in index.memories[len(original):])
    assert selves.repository.load('discord:1').markdown == 'I make things with @alice.'
    if fail_consolidation:
        assert not selves.repository.path_for('discord:2').exists()
        assert any(event['event'] == 'self_consolidation_error' for event in runtime.logger.events)
        assert len(selves.queue.pending()) == 1
    else:
        assert selves.repository.load('discord:2').markdown == 'I explore music with @bob.'
        assert selves.queue.pending() == []


def test_durable_self_worker_recovers_reflection_and_uses_frozen_evidence(tmp_path):
    selves = service(tmp_path)
    episode = asyncio.run(selves.prepare('music cello duet'))
    episode.memory_owner, episode.memory_text = '1', 'A completed DMN reflection'
    selves.queue.put(episode)  # Simulate shutdown between outbox commit and memory save.
    resumed = service(tmp_path)
    index = resumed.memory_index
    index.search_owned = lambda *a, **k: pytest.fail('Recovery must reuse pre-insertion evidence')
    saves = []
    index._saver = SimpleNamespace(save_now=lambda *, strict: saves.append(strict))

    async def add(uid, text):
        index.user_memories[uid].append(len(index.memories))
        index.memories.append(text)

    index.add_memory_async = add

    async def call(**kwargs):
        assert episode.memory_text in index.memories
        assert saves == [True]
        assert 'Relationship: @bob' in kwargs['user_content']
        await kwargs['tool_runtime']['self_revise']({'markdown': 'I make music with @bob.', 'reason': 'duet'})
        return 'done'

    resumed.runtime.call_api = call

    async def run():
        await resumed.start()
        # Wait for the worker's durable acknowledgement, then close it cleanly.
        async with asyncio.timeout(3):
            while resumed.queue.pending():
                await asyncio.sleep(.01)
        await resumed.stop()

    asyncio.run(run())
    assert resumed.repository.load('discord:2').episode_id == episode.id
    assert index.memories.count(episode.memory_text) == 1


@pytest.mark.parametrize('commit_before_cancel', [False, True])
def test_cancelled_self_episode_survives_restart_without_duplicate_commits(tmp_path, commit_before_cancel):
    selves = service(tmp_path)
    episode = asyncio.run(selves.prepare('music cello duet'))
    selves.queue.put(episode)

    async def interrupted(**kwargs):
        if commit_before_cancel:
            await kwargs['tool_runtime']['self_revise']({'markdown': 'I make music with @bob.', 'reason': 'duet'})
        raise asyncio.CancelledError

    selves.runtime.call_api = interrupted
    with pytest.raises(asyncio.CancelledError):
        asyncio.run(selves.process_pending())
    assert len(selves.queue.pending()) == 1
    revision = selves.repository.load('discord:2').revision
    resumed = service(tmp_path)
    calls = []

    async def finish(**kwargs):
        calls.append(True)
        await kwargs['tool_runtime']['self_revise']({'markdown': 'I make music with @bob.', 'reason': 'duet'})
        return 'done'

    resumed.runtime.call_api = finish
    asyncio.run(resumed.process_pending())
    assert resumed.queue.pending() == []
    if commit_before_cancel:
        assert not calls
        assert resumed.repository.load('discord:2').revision == revision
    else:
        assert calls == [True]
    assert resumed.repository.load('discord:2').episode_id == episode.id


def test_new_prompt_editor_agents_include_self_prompts():
    from gui.prompt_editor import stub_formats, stub_system
    assert '{current_self}' in stub_formats()['self_consolidation']
    assert 'self_revise' in stub_system()['self_consolidation']
