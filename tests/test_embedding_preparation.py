import asyncio
import json
import sys
from pathlib import Path
from types import SimpleNamespace

import httpx
import pytest
import openai

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'agent'))
import api_client
import embedder.embedding_preparation as preparation
from tokenizer import count_tokens
HTTPX_CLIENT = httpx.Client


def native_transport(monkeypatch, *, context=262144, native_count=None, model_path='embeddinggemma-2.gguf', fail=False):
    native_count = native_count or (lambda text: len(text.split()) + 1)
    seen = []
    original_client = HTTPX_CLIENT
    def handler(request):
        if request.url.path == '/props':
            return httpx.Response(200, json={'default_generation_settings': {'n_ctx': context}, 'model_path': model_path})
        assert request.url.path == '/tokenize'
        values = json.loads(request.content)
        assert values['add_special'] is True
        assert values['parse_special'] is True
        seen.append(values['content'])
        return httpx.Response(404 if fail else 200, json={'tokens': [0] * native_count(values['content'])})
    transport = httpx.MockTransport(handler)
    monkeypatch.setattr(preparation.httpx, 'Client', lambda **kwargs: original_client(transport=transport, **kwargs))
    return seen


def prepare(texts, **overrides):
    values = dict(provider='llama-server', model='unsloth/embeddinggemma-2-GGUF:Q4',
        api_base='http://127.0.0.1:9931/v1', api_key=None, max_tokens=2048,
        task='document', titles=[None] * len(texts))
    values.update(overrides)
    return asyncio.run(preparation.prepare_embedding_inputs(texts, **values))


def test_native_counts_keep_long_fitting_items_intact_and_apply_prefixes(monkeypatch):
    texts = ['The trees in the forest grow alongside a winding river. ' * 125,
             '你好世界，这是一次嵌入测试。' * 200]
    seen = native_transport(monkeypatch, native_count=lambda text: count_tokens(text) // 2 + 1)
    def unexpected(*_, **__): raise AssertionError('Fitting inputs should not be compressed')
    monkeypatch.setattr(preparation, 'chronomic_filter', unexpected)
    result = prepare(texts)
    assert result.inputs == ['title: none | text: ' + text for text in texts]
    assert all(report['method'] == 'unchanged' for report in result.reports)
    assert result.tokenizer == 'llama.cpp'
    assert len(texts[0]) > 2048 * 3
    assert result.inputs[0] in seen
    assert texts[0].endswith('river. ')


def test_each_batch_item_is_fitted_and_native_counts_are_rechecked(monkeypatch):
    native_transport(monkeypatch)
    short = 'Brief forests description.'
    long = 'The forest grows near the river and animals travel through the trees. ' * 100
    originals = [short, long, short]
    result = prepare(originals, max_tokens=64)
    assert result.inputs[0] == 'title: none | text: ' + short
    assert result.inputs[2] == result.inputs[0]
    assert result.reports[1]['method'] in ('chronpression', 'guarded-hybrid')
    assert all(len(text.split()) + 1 <= 60 for text in result.inputs)
    assert result.reports[1]['input_tokens'] > result.reports[1]['output_tokens']
    assert originals == [short, long, short]


def test_guarded_fitting_keeps_retained_sensitive_spans_whole(monkeypatch):
    native_transport(monkeypatch)
    monkeypatch.setattr(preparation, 'chronomic_filter', lambda text, **_: text)
    url = 'https://example.com/path?amount=12345'
    text = f'@Alice must not exceed 42 kg; see {url}.\n\n' + '\n\n'.join(
        f'Paragraph {index} describes unique trees animals weather and habitat.' for index in range(40))
    result = prepare([text], max_tokens=50)
    assert result.reports[0]['method'] == 'guarded-hybrid'
    output = result.inputs[0]
    assert len(output.split()) + 1 <= 46
    assert '@Alice' in output
    assert '42 kg' in output and 'must not' in output
    assert url in output


def test_oversized_atomic_code_fails_without_cutting_it(monkeypatch):
    native_transport(monkeypatch)
    code = '```python\n' + 'important_protected_identifier = 42\n' * 100 + '```'
    with pytest.raises(ValueError, match='without cutting protected spans'):
        prepare([code], max_tokens=32)
    assert code.count('important_protected_identifier') == 100


def test_model_limit_and_runtime_limit_both_bound_the_input(monkeypatch):
    native_transport(monkeypatch)
    result = prepare(['small item'], max_tokens=20000)
    assert result.budget == 8192
    native_transport(monkeypatch, context=80)
    assert prepare(['small item'], max_tokens=20000).budget == 80
    assert prepare(['small item'], max_tokens=20000, server_limit=64).budget == 64


def test_query_document_and_similarity_tasks_have_distinct_prefixes(monkeypatch):
    native_transport(monkeypatch)
    assert prepare(['forest'], task='query').inputs == ['task: search result | query: forest']
    assert prepare(['forest'], titles=['Ecology']).inputs == ['title: Ecology | text: forest']
    assert prepare(['forest'], task='similarity').inputs == ['task: sentence similarity | query: forest']
    # A custom server alias can still be identified through the model's file path.
    assert prepare(['forest'], model='my-model', task='query').inputs[0].startswith('task: search result')
    with pytest.raises(ValueError, match='titles must align'):
        prepare(['forest', 'river'], titles=[None])


def test_unavailable_native_tokenizer_does_not_silently_use_a_different_one(monkeypatch):
    native_transport(monkeypatch, fail=True)
    with pytest.raises(ValueError, match='preparation failed'):
        prepare(['small item'])


@pytest.mark.parametrize('message,retries', [
    ('input (100 tokens) is too large to process. increase the physical batch size (current batch size: 64)', 2),
    ('This server does not support embeddings', 1),
    ('Authentication failed', 1),
])
def test_only_explicit_size_errors_retry_original_items_once(monkeypatch, message, retries):
    native_transport(monkeypatch)
    captured = []
    monkeypatch.setattr(api_client, 'api', api_client.APIState(api_type='llama-server',
        model_name='chat', api_base='http://127.0.0.1:9931'))
    text = 'Forests communicate through fungi and sustain animals in their ecosystem. ' * 12
    class Client:
        def __init__(self, **_):
            async def create(**kwargs):
                captured.append(kwargs['input'])
                if len(captured) == 1:
                    response = httpx.Response(500, request=httpx.Request('POST', 'http://localhost/v1/embeddings'))
                    raise openai.InternalServerError(message, response=response, body={'error': {'message': message}})
                return SimpleNamespace(data=[SimpleNamespace(index=0, embedding=[1., 2.])])
            self.embeddings = SimpleNamespace(create=create)
        async def close(self): pass
    monkeypatch.setattr(openai, 'AsyncOpenAI', Client)
    if retries == 2:
        assert asyncio.run(api_client.get_embeddings(text, provider='llama-server',
            model='embeddinggemma-2', max_tokens=200, task='document')) == [1., 2.]
        assert captured[0] == 'title: none | text: ' + text
        assert len(captured[1].split()) + 1 <= 60
    else:
        with pytest.raises(openai.InternalServerError):
            asyncio.run(api_client.get_embeddings(text, provider='llama-server',
                model='embeddinggemma-2', max_tokens=200, task='document'))
    assert len(captured) == retries


def test_tasks_propagate_and_persistent_caches_use_new_preparation_version(tmp_path):
    from tools.todos.embeddings import TodoEmbeddings
    from tools.todos.repository import TodoRepository
    repository = TodoRepository(tmp_path / 'todos.sqlite3')
    seen = []
    async def embed(texts, **kwargs):
        seen.append((texts, kwargs))
        return [[1., 2.] for _ in texts]
    embeddings = TodoEmbeddings(repository, embed, provider='llama-server', model='embeddinggemma-2')
    repository.put_embedding('llama-server', 'embeddinggemma-2', 'full original', [9., 9.], version='v1:max_tokens=256')
    assert asyncio.run(embeddings.get_many(['full original'])) == [[1., 2.]]
    assert seen[0][0] == ['full original']
    assert seen[0][1]['task'] == 'similarity'
    assert preparation.EMBEDDING_PREPARATION_VERSION in embeddings.cache_version


@pytest.mark.parametrize('text', [
    ('A forest passage preserves its source sentence.\n\n' * 80).rstrip(),
    '你好世界，这是阅读文本。' * 200,
    '```python\n' + 'important_identifier = 12345\n' * 80 + '```\n\n',
])
def test_passage_ranges_cover_full_source_without_changing_reading_text(text):
    from tools.bookshelf.passages import split_passages
    passages = split_passages(text, 64)
    assert len(passages) > 1
    assert ''.join(text[p['start_char']:p['end_char']] for p in passages) == text
    assert [p['ordinal'] for p in passages] == list(range(len(passages)))
    assert all(count_tokens(text[p['start_char']:p['end_char']].rstrip()) <= 64 for p in passages)


def test_book_has_multiple_passage_vectors_and_one_full_reading_chunk(tmp_path, monkeypatch):
    import copy
    import runpy
    from tools.bookshelf.repository import BookshelfRepository
    helper = runpy.run_path(str(Path(__file__).with_name('test_bookshelf.py')))['make_service']
    text = ('Machines form networks across the planet. ' * 100) + 'A forest contains fungi and animals.'
    service = helper(tmp_path / 'library', monkeypatch, text=text)
    service.config.chunk_target_tokens = 1200
    service.config.max_embed_tokens = 512
    service.config.embedding_passage_tokens = 96
    seen = []
    async def embed(value, **kwargs):
        seen.append((value, kwargs))
        def vector(item): return [1., 0.] if 'forest' in item.casefold() else [0., 1.]
        return vector(value) if isinstance(value, str) else [vector(item) for item in value]
    service.embedder = embed
    async def check():
        await service.add_bytes('large.epub', b'epub')
        book = (await service.ingest_pending())[0]
        assert book.status == 'ready'
        chunks = service.repository.chunks_for_book(book.id)
        assert len(chunks) == book.chunk_count == 1
        assert chunks[0].text == text
        assert Path(book.markdown_path).read_text(encoding='utf-8') == text + '\n'
        original_profile = service.embedding_profile
        stored = service.repository.get_passage_embeddings([chunks[0].id], *original_profile)
        assert len(stored[chunks[0].id]) > 4
        assert ''.join(text[p['start_char']:p['end_char']] for p in stored[chunks[0].id]) == text
        assert all(call[1]['max_tokens'] == 512 for call in seen)
        assert all(call[1]['task'] == 'document' for call in seen)
        reopened = BookshelfRepository(service.repository.path)
        assert reopened.get_passage_embeddings([chunks[0].id], *original_profile) == stored
        await service.start_book('reader', book.id)
        before = service.repository.current('reader')[1]
        # A changed passage size builds a new vector profile without rewriting reading chunks/cursors.
        service.config.embedding_passage_tokens = 64
        ranked = await service.search_chunks('forest', chunks, 1)
        assert ranked[0][0].text == text
        assert service.repository.current('reader')[1] == before
        assert service.repository.chunks_for_book(book.id) == chunks
        assert service.repository.get_passage_embeddings([chunks[0].id], *original_profile) == stored
        assert service.repository.get_passage_embeddings([chunks[0].id], *service.embedding_profile)
        # Invalid replacement ranges roll back, preserving the prior complete vector set.
        invalid = copy.deepcopy(stored)
        invalid[chunks[0].id][1]['start_char'] += 1
        with pytest.raises(ValueError, match='ranges must cover'):
            service.repository.put_passage_embeddings(original_profile, invalid)
        assert reopened.get_passage_embeddings([chunks[0].id], *original_profile) == stored
    asyncio.run(check())


def test_best_passage_match_returns_its_larger_parent_chunk():
    from tools.bookshelf.models import BookChunk
    from tools.bookshelf.index import hybrid_rank
    a = BookChunk(id='a', book_id='book', ordinal=0, text='Full long reading text', locator='chapter one')
    b = BookChunk(id='b', book_id='book', ordinal=1, text='Another section', locator='chapter two')
    ranked = hybrid_rank([(a, 0.), (b, 0.)], [1., 0.],
        {'a': [[0., 1.]] * 10 + [[1., 0.]], 'b': [[.8, .6]]}, blend=0., limit=2)
    assert ranked[0] == (a, 1.)
    assert ranked[0][0].text == 'Full long reading text'


def test_shared_passages_budget_dedup_and_localized_recall(monkeypatch):
    import dmn.hippocampus as hippocampus
    from bot_config import EmbeddingConfig, HippocampusConfig
    from embedder.embedding_service import EmbeddingService, coverage
    seen = []
    async def embed(texts, **kwargs):
        seen.append((texts, kwargs))
        return [[1., 0.] if 'fungi' in text else [0., 1.] for text in texts]
    profile = EmbeddingConfig(provider='test', model='test', dimensions=2,
                              max_embed_tokens=128, passage_tokens=32, batch_items=2,
                              batch_tokens=256, max_work_passages=100)
    service = EmbeddingService(profile, embed)
    text = 'Machinery forms networks. ' * 50 + 'A forest grows fungi.'
    async def check():
        sets = await service.sets([text, text])
        assert sets[0] == sets[1]
        assert ''.join(text[p['start_char']:p['end_char']] for p in sets[0]) == text
        assert all(len(batch) <= 2 for batch, _ in seen)
        assert all(sum(count_tokens(body) + 64 for body in batch) <= profile.batch_tokens for batch, _ in seen)
        bodies = [body for batch, _ in seen for body in batch]
        assert len(bodies) == len(set(bodies))
        count = len(seen)
        await service.sets([text])
        assert len(seen) == count
        query = (await service.sets(['fungi'], task='query'))[0]
        assert coverage(query, sets[0]) == 1
        assert coverage(query, sets[0], symmetric=True) < 1
        monkeypatch.setattr(hippocampus, 'get_embeddings', embed)
        recall = hippocampus.Hippocampus(HippocampusConfig(blend_factor=0), embedding_config=profile)
        ranked = await recall.rerank_memories('fungi', [(text, .8), ('only machines', .8)])
        assert ranked[0][0] == text
        assert ranked[0][1] == 1
    asyncio.run(check())


def test_warm_native_recall_reuses_plans_without_any_tokenizer_or_embedding_requests(monkeypatch):
    from contextlib import asynccontextmanager
    from bot_config import EmbeddingConfig
    import embedder.embedding_service as module

    calls = []
    original_client = HTTPX_CLIENT

    def handler(request):
        calls.append(request.url.path)
        if request.url.path == '/props':
            return httpx.Response(200, json={'default_generation_settings': {'n_ctx': 128}})
        assert request.url.path == '/tokenize'
        return httpx.Response(200, json={'tokens': [0] * (len(json.loads(request.content)['content'].split()) + 1)})

    monkeypatch.setattr(module.httpx, 'Client', lambda **kwargs: original_client(transport=httpx.MockTransport(handler), **kwargs))

    @asynccontextmanager
    async def slot(*args):
        yield

    monkeypatch.setattr(module, 'EndpointSlot', slot)
    batches = []

    async def embed(texts, **kwargs):
        batches.append(list(texts))
        return [[1., 0.] for _ in texts]

    embed.lossless_passages = True
    profile = EmbeddingConfig(provider='llama-server', model='test', api_base='http://embedding.test',
        dimensions=2, max_embed_tokens=128, passage_tokens=32, batch_tokens=256)
    service = module.EmbeddingService(profile, embed)
    text = 'A forest grows beside a winding river. ' * 20

    async def check():
        initial = await service.sets([text, text])
        assert initial[0] == initial[1]
        assert ''.join(text[p['start_char']:p['end_char']] for p in initial[0]) == text
        request_count, batch_count = len(calls), len(batches)
        assert request_count > 1 and batch_count
        again = await service.sets([text])
        assert again[0] == initial[0]
        assert len(calls) == request_count
        assert len(batches) == batch_count
        # Each task has a different prefix; its plan must not leak across tasks.
        await service.sets([text], task='query')
        assert len(calls) > request_count
        # Returned plans are disposable; consumers cannot corrupt cached offsets.
        again[0][0]['start_char'] = -1
        assert (await service.sets([text]))[0][0]['start_char'] == 0

    asyncio.run(check())


def test_native_plan_cache_is_bounded_and_remembers_lower_server_capacity(monkeypatch):
    from contextlib import asynccontextmanager
    from bot_config import EmbeddingConfig
    import embedder.embedding_service as module

    @asynccontextmanager
    async def slot(*args):
        yield

    monkeypatch.setattr(module, 'EndpointSlot', slot)
    budgets, requests = [], []

    def plan(texts, profile, task):
        budgets.append(profile.max_embed_tokens)
        return [[{'ordinal': 0, 'start_char': 0, 'end_char': len(text), 'token_count': 10}] for text in texts]

    monkeypatch.setattr(module, '_plan', plan)

    async def embed(texts, **kwargs):
        requests.append(kwargs['max_tokens'])
        if kwargs['max_tokens'] > 64:
            raise preparation.EmbeddingCapacityError(64)
        return [[1., 0.] for _ in texts]

    embed.lossless_passages = True
    profile = EmbeddingConfig(provider='llama-server', model='test', dimensions=2,
        max_embed_tokens=128, passage_tokens=32, cache_vectors=2)
    service = module.EmbeddingService(profile, embed)

    async def check():
        await service.sets(['first'])
        assert budgets == [128, 64]
        await service.sets(['second'])
        await service.sets(['third'])
        assert requests == [128, 64, 64, 64]
        assert budgets == [128, 64, 64, 64]
        assert len(service.plan_cache) <= 2
        assert sum(map(len, service.plan_cache.values())) <= profile.cache_vectors
        await service.sets(['first'])  # An evicted source is replanned losslessly.
        assert budgets[-1] == 64 and requests[-1] == 64

    asyncio.run(check())


def test_native_passages_subdivide_without_compression(monkeypatch):
    import embedder.embedding_service as embedding_service
    from bot_config import EmbeddingConfig
    from embedder.embedding_service import EmbeddingService
    def counter(client, base, model):
        return lambda text: len(text)
    class Client:
        def __init__(self, **kwargs): pass
        def __enter__(self): return self
        def __exit__(self, *_): pass
        def get(self, *_): raise preparation.httpx.ConnectError('no props')
    monkeypatch.setattr(embedding_service, 'NativeCounter', counter)
    monkeypatch.setattr(embedding_service.httpx, 'Client', Client)
    seen = []
    async def embed(texts, **kwargs):
        assert kwargs['allow_compression'] is False
        assert all(len(text) <= 60 for text in texts)
        seen.extend(texts)
        return [[1., 1.] for _ in texts]
    embed.lossless_passages = True
    profile = EmbeddingConfig(provider='llama-server', model='test', dimensions=2,
                              max_embed_tokens=64, passage_tokens=64, batch_tokens=128)
    text = '你好世界🌱' * 100
    groups = asyncio.run(EmbeddingService(profile, embed).sets([text]))
    assert ''.join(text[p['start_char']:p['end_char']] for p in groups[0]) == text
    assert len(groups[0]) > 8


def test_embedding_outage_keeps_book_readable_and_reindex_resumes(tmp_path, monkeypatch):
    import runpy
    helper = runpy.run_path(str(Path(__file__).with_name('test_bookshelf.py')))['make_service']
    service = helper(tmp_path / 'library', monkeypatch)
    async def unavailable(*args, **kwargs): raise RuntimeError('offline')
    async def available(texts, **kwargs): return [[1., 0.] for _ in texts]
    async def check():
        service.embedder = unavailable
        await service.add_bytes('networks.epub', b'epub')
        book = (await service.ingest_pending())[0]
        assert book.status == 'ready'
        assert book.metadata['embedding_status'] == 'pending'
        chunks = service.repository.chunks_for_book(book.id)
        await service.start_book('reader', book.id)
        progress = service.repository.current('reader')[1]
        service.embedder = available
        result = await service.reindex_book(book.id)
        assert result.metadata['embedding_status'] == 'ready'
        assert service.repository.chunks_for_book(book.id) == chunks
        assert service.repository.current('reader')[1] == progress
    asyncio.run(check())


def test_todo_passage_sets_survive_restart_and_protect_broad_removal(tmp_path):
    from bot_config import EmbeddingConfig
    from tools.todos.embeddings import TodoEmbeddings
    from tools.todos.repository import TodoRepository
    seen = []
    async def embed(texts, **kwargs):
        seen.extend(texts)
        return [[1., 0.] if 'fungi' in text else [0., 1.] for text in texts]
    profile = EmbeddingConfig(provider='test', model='test', dimensions=2,
                              max_embed_tokens=128, passage_tokens=32)
    repository = TodoRepository(tmp_path / 'todos.sqlite3')
    instance = TodoEmbeddings(repository, embed, provider='test', model='test', embedding_config=profile)
    text = 'Machinery forms networks. ' * 30 + 'fungi'
    groups = asyncio.run(instance.get_sets(['fungi', text, text]))
    assert groups[1] == groups[2]
    assert instance.similarity(groups[0], groups[1]) == 1
    assert instance.similarity(groups[0], groups[1], symmetric=True) < .55
    count = len(seen)
    restarted = TodoEmbeddings(TodoRepository(repository.path), embed, provider='test', model='test', embedding_config=profile)
    assert asyncio.run(restarted.get_sets(['fungi', text])) == groups[:2]
    assert len(seen) == count


def test_work_budget_retains_lexical_memories(monkeypatch):
    import dmn.hippocampus as hippocampus
    from bot_config import EmbeddingConfig, HippocampusConfig
    async def embed(texts, **kwargs): return [[1., 0.] for _ in texts]
    monkeypatch.setattr(hippocampus, 'get_embeddings', embed)
    profile = EmbeddingConfig(provider='test', model='test', dimensions=2,
                              max_embed_tokens=128, passage_tokens=32, max_work_passages=1)
    text = 'Unique source words ' + ' '.join(str(i) for i in range(1000))
    instance = hippocampus.Hippocampus(HippocampusConfig(), embedding_config=profile)
    assert asyncio.run(instance.rerank_memories('source', [(text, .9)])) == [(text, .9)]


def test_endpoint_queue_prioritizes_interactive_and_releases_cancelled_waiters(tmp_path):
    from bot_config import BotConfig, EmbeddingConfig, config_scope
    from embedder.embedding_service import EndpointSlot
    settings = BotConfig()
    settings.logging.base_log_dir = str(tmp_path)
    profile = EmbeddingConfig(api_base='http://localhost:9931', queue_limit=3)
    order = []
    async def check():
        hold = EndpointSlot(profile, 0)
        await hold.__aenter__()
        async def wait(name, priority):
            async with EndpointSlot(profile, priority):
                order.append(name)
        background = asyncio.create_task(wait('background', 1))
        await asyncio.sleep(.01)
        cancelled = asyncio.create_task(wait('cancelled', 0))
        await asyncio.sleep(.01)
        cancelled.cancel()
        with pytest.raises(asyncio.CancelledError):
            await cancelled
        interactive = asyncio.create_task(wait('interactive', 0))
        await asyncio.sleep(.01)
        await hold.__aexit__(None, None, None)
        await asyncio.gather(background, interactive)
        assert order == ['interactive', 'background']
        limited = profile.model_copy(update={'queue_limit': 1})
        async with EndpointSlot(limited, 0):
            with pytest.raises(RuntimeError, match='queue is full'):
                async with EndpointSlot(limited, 0):
                    pass
        async with EndpointSlot(limited, 0):
            pass
    with config_scope(settings):
        asyncio.run(check())


def test_loaded_profile_is_ground_truth_for_all_consumer_factories(tmp_path, monkeypatch):
    from bot_config import BotConfig, EmbeddingConfig, HippocampusConfig
    from embedder.embedding_service import EmbeddingService
    from dmn.hippocampus import Hippocampus
    from tools.bookshelf.factory import create_bookshelf_service
    from tools.todos.factory import create_todo_service
    settings = BotConfig()
    profile = EmbeddingConfig(enabled=False, provider='llama-server', model='chosen',
                              api_base='http://127.0.0.1:9931', dimensions=None, passage_tokens=96)
    async def embed(*args, **kwargs): return []
    settings.todo.database_path = str(tmp_path / 'todos.sqlite3')
    bookshelf = create_bookshelf_service(tmp_path / 'books', settings.bookshelf, embed, embedding_config=profile)
    todos = create_todo_service(settings.todo, embed, embedding_config=profile)
    recall = Hippocampus(HippocampusConfig(), embedding_config=profile)
    assert bookshelf.embeddings.profile == todos.embeddings.service.profile == recall.embeddings.profile == profile
    assert bookshelf.embeddings.version == todos.embeddings.service.version == recall.embeddings.version
    # Queue and cache controls do not invalidate vectors; effective capacity does.
    assert EmbeddingService(profile.model_copy(update={'queue_limit': 8}), embed).version == bookshelf.embeddings.version
    assert EmbeddingService(profile.model_copy(update={'batch_tokens': 64}), embed).version != bookshelf.embeddings.version


def test_chronpression_audit_uses_real_scraper_and_context_with_offline_replay(tmp_path, monkeypatch):
    import json
    import runpy
    from tools import webSCRAPE
    from agent_core import _build_url_context
    namespace = runpy.run_path(str(Path(__file__).resolve().parents[1] / 'tools/audit_chronpression.py'))
    cli, audit = namespace['parser'], namespace['audit']
    raw = ' '.join(f'A forest hosts fungi and animals in region {i}.' for i in range(80))
    class Youtube:
        def __init__(self, opts): pass
        def __enter__(self): return self
        def __exit__(self, *_): pass
        def extract_info(self, url, download=False):
            return {'title': 'Forests', 'channel': 'Natural history', 'description': 'A lecture.',
                    'thumbnail': 'https://example.test/image.jpg',
                    'subtitles': {'en': [{'ext': 'vtt', 'url': 'https://example.test/captions'}]}}
    class Response:
        status = 200
        async def __aenter__(self): return self
        async def __aexit__(self, *_): pass
        async def text(self): return 'WEBVTT\n\n00:00:00.000 --> 00:01:00.000\n' + raw
    class Session:
        async def __aenter__(self): return self
        async def __aexit__(self, *_): pass
        def get(self, *args, **kwargs): return Response()
    monkeypatch.setattr(webSCRAPE, 'YoutubeDL', Youtube)
    monkeypatch.setattr(webSCRAPE.aiohttp, 'ClientSession', Session)
    url = 'https://www.youtube.com/watch?v=abcdefghijk'
    baseline = asyncio.run(webSCRAPE.scrape_webpage(url))
    directory = tmp_path / 'baseline'
    args = cli().parse_args([url, '--out', str(directory)])
    assert asyncio.run(audit(args)) == 0
    assert json.loads((directory / 'scraper_result.json').read_text(encoding='utf-8')) == baseline
    assert (directory / 'agent_url_context.txt').read_text(encoding='utf-8') == _build_url_context([baseline], 8000)[0]
    assert (directory / 'raw_transcript.txt').read_text(encoding='utf-8') == raw
    async def no_fetch(*args, **kwargs): raise AssertionError('Replay must not fetch')
    monkeypatch.setattr(webSCRAPE, 'scrape_webpage', no_fetch)
    replay = tmp_path / 'tuned'
    args = cli().parse_args(['--replay', str(directory), '--out', str(replay), '--compression', '0',
                            '--transcript-tokens', '128', '--context-tokens', '96'])
    assert asyncio.run(audit(args)) == 0
    assert (replay / 'compressed_transcript.txt').read_text(encoding='utf-8') == raw
    report = json.loads((replay / 'report.json').read_text(encoding='utf-8'))
    assert report['selected_compression'] == 0 and report['tokens_retained'] == 1
    assert report['capped_transcript']['tokens'] < report['compressed_transcript']['tokens']
    assert report['agent_url_context']['tokens'] < report['raw_transcript']['tokens']
    assert report['chronpression_passes'] == []
    calls = []
    original = audit.__globals__['chronomic_filter']
    def spy(text, **kwargs):
        calls.append(kwargs)
        return original(text, **kwargs)
    monkeypatch.setitem(audit.__globals__, 'chronomic_filter', spy)
    args = cli().parse_args(['--replay', str(directory), '--out', str(tmp_path / 'custom'),
                            '--compression', '.8', '--fuzzy', '.3', '--horizon', '8', '--chunk-chars', '256'])
    assert asyncio.run(audit(args)) == 0
    assert len(calls) > 1
    assert all(call['compression'] == .8 and call['fuzzy_strength'] == .3 and call['horizon'] == 8 for call in calls)
