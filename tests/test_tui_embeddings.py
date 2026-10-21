import asyncio
import json
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import openai

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'agent'))
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import api_client
import bot_config
import embedder.embedding_preparation as embedding_preparation
from tui import embedding_service as embeddings


def test_tui_entrypoint_imports_in_clean_python_process():
    import subprocess
    root = Path(__file__).resolve().parents[1]
    result = subprocess.run([sys.executable, '-I', '-c',
        "import sys; from pathlib import Path; "
        "assert str(Path.cwd() / 'agent') not in sys.path; "
        "sys.path.insert(0, str(Path.cwd())); "
        "import run_tui; import tui.embedding_service; "
        "assert not {'openai', 'anthropic', 'google.genai'}.intersection(sys.modules); "
        "import bot_config; "
        "assert tui.embedding_service.EmbeddingConfig is bot_config.EmbeddingConfig; "
        "print('TUI startup imports OK')"], cwd=root, capture_output=True, text=True, timeout=30)
    assert result.returncode == 0, result.stderr
    assert 'TUI startup imports OK' in result.stdout


def test_embedding_profile_persists_without_changing_chat_or_other_overrides(tmp_path, monkeypatch):
    directory = tmp_path / 'A'
    directory.mkdir()
    (directory / 'config_overrides.json').write_text(json.dumps({'persona': {'default_amygdala_response': 65}}))
    profile = embeddings.preferred_profile()
    embeddings.save_profile(tmp_path, 'A', profile)
    defaults = bot_config.BotConfig()
    defaults.logging.base_log_dir = str(tmp_path)
    monkeypatch.setattr(bot_config, '_default_config', defaults)
    settings = bot_config.config_for_agent('A')
    assert settings.persona.default_amygdala_response == 65
    assert settings.todo.embedding_provider == settings.bookshelf.embedding_provider == 'llama-server'
    assert settings.todo.embedding_api_base == 'http://127.0.0.1:9931'
    assert settings.todo.embedding_revision == settings.bookshelf.embedding_revision
    assert settings.embedding.dimensions is None
    assert embeddings.load_profile(tmp_path, 'A') == profile
    assert not bot_config.config_for_agent('B').embedding.enabled


def test_embedding_endpoint_is_independent_of_chat_and_closes_client(monkeypatch):
    captured = {}
    monkeypatch.setattr(api_client, 'api', api_client.APIState(api_type='llama-server',
        model_name='chat-model', api_base='http://localhost:8080'))
    class Client:
        def __init__(self, **kwargs):
            captured.update(kwargs)
            async def create(**request):
                captured['request'] = request
                return SimpleNamespace(data=[SimpleNamespace(index=0, embedding=[1., 2., 3.])])
            self.embeddings = SimpleNamespace(create=create)
        async def close(self):
            captured['closed'] = True
    monkeypatch.setattr(openai, 'AsyncOpenAI', Client)
    async def prepare(texts, **kwargs):
        return SimpleNamespace(inputs=texts)
    monkeypatch.setattr(embedding_preparation, 'prepare_embedding_inputs', prepare)
    vector = asyncio.run(api_client.get_embeddings('hello', provider='llama-server',
        model='embeddinggemma', api_base='http://127.0.0.1:9931'))
    assert vector == [1., 2., 3.]
    assert captured['base_url'] == 'http://127.0.0.1:9931/v1'
    assert captured['request']['model'] == 'embeddinggemma'
    assert captured['closed']


def test_hippocampus_discovers_dimensions_and_keeps_batch_alignment(monkeypatch):
    from dmn.hippocampus import Hippocampus
    import dmn.hippocampus as hippocampus
    calls = []
    async def embed(texts, **kwargs):
        calls.append((texts, kwargs))
        return [[1., 0., 1., 0., 0.] if 'query' in text else [0., 1., 1., 0., 0.] for text in texts]
    monkeypatch.setattr(hippocampus, 'get_embeddings', embed)
    instance = Hippocampus(bot_config.HippocampusConfig(), embedding_config=embeddings.preferred_profile())
    async def check():
        query = await instance._get_embedding('query')
        batch = await instance._get_embeddings_batch(['query', 'document', 'query'])
        assert batch.shape == (3, 5)
        assert np.allclose(batch[0], query) and np.allclose(batch[2], query)
        assert instance._dimensions == 5
        assert [text for batch, _ in calls[1:] for text in batch] == ['query', 'document']
        assert calls[0][1]['task'] == 'query'
        assert calls[1][1]['task'] == 'document'
        assert calls[-1][1]['api_base'] == 'http://127.0.0.1:9931'
    asyncio.run(check())


def test_check_requires_actual_vectors_and_reports_model_mismatch(monkeypatch):
    profile = embeddings.preferred_profile()
    class Response:
        status = 200
        def __init__(self, data): self.data = data
        async def __aenter__(self): return self
        async def __aexit__(self, *_): pass
        async def json(self): return self.data
    class Session:
        advertised = profile.model
        vectors = [[1., 0., 0.], [0., 1., 0.]]
        posts = 0
        def __init__(self, **_): pass
        async def __aenter__(self): return self
        async def __aexit__(self, *_): pass
        def get(self, url): return Response({'data': [{'id': self.advertised}]})
        def post(self, url, **kwargs):
            assert url == 'http://127.0.0.1:9931/v1/embeddings'
            type(self).posts += 1
            return Response({'data': [{'embedding': vector} for vector in self.vectors]})
    monkeypatch.setattr(embeddings.aiohttp, 'ClientSession', Session)
    assert asyncio.run(embeddings.check_profile(profile))['dimensions'] == 3
    Session.advertised = 'wrong-model'
    assert not asyncio.run(embeddings.check_profile(profile))['available']
    assert Session.posts == 1
    Session.advertised = profile.model
    Session.vectors = [[0., 0.], [0., 0.]]
    with pytest.raises(ValueError, match='invalid embedding values'):
        asyncio.run(embeddings.check_profile(profile))


def test_selected_profile_updates_shared_todo_embeddings_without_reusing_old_vectors(tmp_path):
    from tools.todos.factory import create_todo_service
    seen = []
    async def embed(texts, **kwargs):
        seen.append(kwargs)
        dimensions = 5 if kwargs['provider'] == 'llama-server' else 3
        return [[1.] * dimensions for _ in texts]
    settings = bot_config.BotConfig()
    settings.todo.database_path = str(tmp_path / 'todos.sqlite3')
    original = create_todo_service(settings.todo, embed)
    assert len(asyncio.run(original.embeddings.get_many(['same text']))[0]) == 3
    settings.embedding = embeddings.preferred_profile()
    bot_config.apply_embedding_profile(settings)
    changed = create_todo_service(settings.todo, embed)
    assert len(asyncio.run(changed.embeddings.get_many(['same text']))[0]) == 5
    assert seen[-1]['api_base'] == 'http://127.0.0.1:9931'
    assert changed.embeddings.cache_version != original.embeddings.cache_version
    assert len(asyncio.run(original.embeddings.get_many(['same text']))[0]) == 3


def test_bookshelf_rebuilds_missing_vectors_under_new_profile(tmp_path, monkeypatch):
    import runpy
    helper = runpy.run_path(str(Path(__file__).with_name('test_bookshelf.py')))['make_service']
    service = helper(tmp_path / 'library', monkeypatch)
    source = tmp_path / 'book.epub'
    source.write_bytes(b'epub')
    async def check():
        await service.initialize()
        await service.add_path(source)
        book = (await service.ingest_pending())[0]
        old = service.embedding_profile
        chunks = service.repository.chunks_for_books([book.id])
        service.config.embedding_model = 'new-model'
        result = await service.search_chunks('forests', chunks, 2)
        assert result
        assert service.repository.get_passage_embeddings([chunk.id for chunk in chunks], *old)
        assert service.repository.get_passage_embeddings([chunk.id for chunk in chunks], *service.embedding_profile)
    asyncio.run(check())


def test_llama_launch_uses_fixed_arguments_and_owns_only_its_process(tmp_path, monkeypatch):
    profile = embeddings.preferred_profile()
    monkeypatch.setattr(embeddings.shutil, 'which', lambda _: 'llama.exe')
    command = embeddings.serve_command(profile)
    assert command[:3] == ['llama.exe', 'serve', '-hf']
    assert '--embedding' in command
    assert command[command.index('--port') + 1] == '9931'
    assert command[-1] == profile.model
    with pytest.raises(ValueError, match='local HTTP'):
        embeddings.serve_command(profile.model_copy(update={'api_base': 'http://example.com:9931'}))
    captured = {}
    class Process:
        returncode = None
        def terminate(self): self.returncode = 0
        async def wait(self): return self.returncode
    async def occupied(*_): return None, SimpleNamespace(close=lambda: None, wait_closed=lambda: asyncio.sleep(0))
    async def vacant(*_): raise OSError('closed')
    async def launch(*args, **kwargs):
        captured.update(command=args, kwargs=kwargs)
        return Process()
    monkeypatch.setattr(embeddings.asyncio, 'create_subprocess_exec', launch)
    async def check():
        server = embeddings.EmbeddingServer()
        monkeypatch.setattr(embeddings.asyncio, 'open_connection', occupied)
        with pytest.raises(RuntimeError, match='already in use'):
            await server.start(profile, tmp_path / 'server.log')
        assert not captured
        monkeypatch.setattr(embeddings.asyncio, 'open_connection', vacant)
        await server.start(profile, tmp_path / 'server.log')
        assert captured['command'] == tuple(command)
        assert 'shell' not in captured['kwargs']
        await server.stop()
        assert server.process.returncode == 0
    asyncio.run(check())


def test_launch_embedding_controls_save_check_and_config_preserves_profile(tmp_path, monkeypatch):
    from textual.app import App
    from textual.widgets import Input, Select, Label
    from tui.launch_page import LaunchPage
    from tui.config_page import ConfigPage
    from tui.shared import PATHS, STATE
    monkeypatch.setattr(PATHS, 'root', tmp_path)
    monkeypatch.setattr(STATE, 'selected_bot', 'A')
    for name in ('_populate_bots', '_populate_apis', '_populate_dmn_apis', '_populate_reader_apis', '_scan_existing_pids'):
        monkeypatch.setattr(LaunchPage, name, lambda *_: None)
    async def check(profile):
        return {'available': True, 'models': [profile.model], 'dimensions': 768, 'message': 'Ready'}
    monkeypatch.setattr('tui.launch_page.check_profile', check)
    class TestApp(App):
        CSS_PATH = Path(__file__).resolve().parents[1] / 'tui' / 'run_bot.css'
        def compose(self): yield LaunchPage()
    async def scenario():
        app = TestApp()
        async with app.run_test(size=(130, 48)) as pilot:
            page = app.query_one(LaunchPage)
            page.query_one('#embed-panel').collapsed = False
            await pilot.pause()
            page.query_one('#embed-provider', Select).value = 'ollama'
            await pilot.pause()
            assert page.query_one('#embed-base', Input).value == 'http://localhost:11434'
            assert page.query_one('#embed-tokens', Input).value == '160'
            page.query_one('#embed-provider', Select).value = 'llama-server'
            await pilot.pause()
            assert page.query_one('#embed-base', Input).value == embeddings.preferred_profile().api_base
            assert page.query_one('#embed-model', Input).value == embeddings.preferred_profile().model
            await page.on_embedding_check().wait()
            page.on_embedding_save()
            assert embeddings.load_profile(tmp_path / 'cache', 'A').dimensions == 768
            assert page.query_one('#embed-check').region.height > 0
            editor = ConfigPage()
            editor._overrides = {'embedding': page._embedding_profile.model_dump()}
            assert editor._collect_overrides()['embedding']['provider'] == 'llama-server'
            await page.shutdown_embedding()
    asyncio.run(scenario())


@pytest.mark.parametrize('terminal_size', [(80, 24), (120, 40), (160, 50)])
def test_embedding_layout_matches_theme_and_keeps_launch_controls_visible(monkeypatch, terminal_size):
    from textual.app import App
    from textual.color import Color
    from tui.launch_page import LaunchPage
    for name in ('_populate_bots', '_populate_apis', '_populate_dmn_apis', '_populate_reader_apis', '_scan_existing_pids'):
        monkeypatch.setattr(LaunchPage, name, lambda *_: None)
    class LayoutApp(App):
        CSS_PATH = Path(__file__).resolve().parents[1] / 'tui' / 'run_bot.css'
        def compose(self): yield LaunchPage()
    async def scenario():
        app = LayoutApp()
        async with app.run_test(size=terminal_size) as pilot:
            page = app.query_one(LaunchPage)
            viewport = page.query_one('#config-panel')
            panel = page.query_one('#embed-panel')
            assert viewport.max_scroll_y == 0
            assert panel.styles.background == Color.parse('#ffb6c1')
            assert viewport.styles.border.top[0] in ('none', '')
            for expanded in (False, True):
                panel.collapsed = not expanded
                await pilot.pause()
                launch = page.query_one('#launch-buttons').region
                assert viewport.region.contains_region(launch)
                assert launch.bottom <= panel.region.y
            for selector in ('#embed-buttons', '#embed-server-buttons', '.embedding-field-row'):
                row = page.query_one(selector)
                for child in row.children:
                    assert row.region.contains_region(child.region)
            assert page.query_one('#embed-start').region.width >= 16
            advanced = page.query_one('#embed-advanced')
            assert advanced.collapsed
            advanced.collapsed = False
            await pilot.pause()
            executable = page.query_one('#embed-executable')
            executable.scroll_visible(animate=False)
            await pilot.pause()
            assert viewport.region.contains_region(executable.region)
            await page.shutdown_embedding()
    asyncio.run(scenario())
