import io
import json
import sys
from pathlib import Path
from urllib.error import HTTPError, URLError

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from tui import shared


@pytest.fixture(autouse=True)
def clear_model_cache():
    shared._local_model_cache.clear()
    yield
    shared._local_model_cache.clear()


@pytest.mark.parametrize('suffix', ['', '/', '/v1', '/v1/'])
def test_llama_router_catalogue_includes_unloaded_models_and_preserves_ids(monkeypatch, suffix):
    monkeypatch.setattr(shared.config.providers.llama_server, 'api_base', 'http://server:8888' + suffix)
    monkeypatch.setenv('LLAMA_SERVER_API_KEY', 'test-key')
    calls = []

    def open_url(request, timeout):
        calls.append(request.full_url)
        assert timeout == shared.config.providers.llama_server.model_list_timeout_seconds
        assert request.get_header('Authorization') == 'Bearer test-key'
        if request.full_url.endswith('/v1/models'):
            data = [
                {'id': 'loaded-alias', 'status': {'value': 'loaded'}},
                {'id': 'org/generation-GGUF:Q4_K_M', 'status': {'value': 'unloaded'}},
                {'id': 'sleeping-alias', 'status': {'value': 'sleeping'}},
                {'id': None}, {}, 'invalid',
            ]
        else:
            pytest.fail('Do not repeat a successful catalogue lookup')
        return io.BytesIO(json.dumps({'data': data}).encode())

    monkeypatch.setattr('urllib.request.urlopen', open_url)
    assert shared.get_models_for_api('llama-server') == [
        'loaded-alias', 'org/generation-GGUF:Q4_K_M', 'sleeping-alias',
    ]
    assert calls == ['http://server:8888/v1/models']


@pytest.mark.parametrize('missing', ['/models', '/v1/models'])
def test_llama_discovery_supports_servers_with_only_one_model_endpoint(monkeypatch, missing):
    def open_url(request, timeout):
        from urllib.parse import urlsplit
        if urlsplit(request.full_url).path == missing:
            raise HTTPError(request.full_url, 404, 'Not found', {}, None)
        return io.BytesIO(b'{"data":[{"id":"available"}]}')

    monkeypatch.setattr('urllib.request.urlopen', open_url)
    assert shared.list_llama_server_models() == ['available']


def test_llama_discovery_handles_offline_server(monkeypatch):
    def open_url(request, timeout):
        raise URLError('Connection refused')

    monkeypatch.setattr('urllib.request.urlopen', open_url)
    assert shared.list_llama_server_models() == []


def test_llama_cache_is_shared_expires_and_keeps_endpoint_and_auth_separate(monkeypatch):
    calls = []
    clock = [100.0]
    monkeypatch.setattr('time.monotonic', lambda: clock[0])
    monkeypatch.setattr(shared.config.providers.llama_server, 'model_list_cache_seconds', 60)
    def open_url(request, timeout):
        calls.append(request.full_url)
        return io.BytesIO(b'{"data":[{"id":"model"}]}')
    monkeypatch.setattr('urllib.request.urlopen', open_url)
    models = shared.get_models_for_api('llama-server')
    models.append('caller mutation')
    assert shared.get_models_for_api('llama-server') == ['model']
    assert len(calls) == 1
    clock[0] += 61
    shared.list_llama_server_models()
    assert len(calls) == 2
    monkeypatch.setattr(shared.config.providers.llama_server, 'api_base', 'http://different-server:8080')
    shared.list_llama_server_models()
    assert len(calls) == 3
    monkeypatch.setenv('LLAMA_SERVER_API_KEY', 'changed-key')
    shared.list_llama_server_models()
    assert len(calls) == 4


def test_llama_concurrent_selectors_share_one_discovery(monkeypatch):
    from concurrent.futures import ThreadPoolExecutor
    import time
    calls = []
    def open_url(request, timeout):
        calls.append(request.full_url)
        time.sleep(0.05)
        return io.BytesIO(b'{"data":[{"id":"model"}]}')
    monkeypatch.setattr('urllib.request.urlopen', open_url)
    with ThreadPoolExecutor(max_workers=4) as workers:
        results = list(workers.map(lambda _: shared.list_llama_server_models(), range(4)))
    assert results == [['model']] * 4
    assert len(calls) == 1


def test_llama_failed_discovery_is_not_cached(monkeypatch):
    calls = []
    def open_url(request, timeout):
        calls.append(request.full_url)
        if len(calls) <= 2:
            raise URLError('Server starting')
        return io.BytesIO(b'{"data":[{"id":"ready"}]}')
    monkeypatch.setattr('urllib.request.urlopen', open_url)
    assert shared.list_llama_server_models() == []
    assert shared.list_llama_server_models() == ['ready']
    assert len(calls) == 3


def test_llama_cache_can_be_disabled(monkeypatch):
    monkeypatch.setattr(shared.config.providers.llama_server, 'model_list_cache_seconds', 0)
    calls = []
    def open_url(request, timeout):
        calls.append(request.full_url)
        return io.BytesIO(b'{"data":[{"id":"model"}]}')
    monkeypatch.setattr('urllib.request.urlopen', open_url)
    shared.list_llama_server_models()
    shared.list_llama_server_models()
    assert len(calls) == 2


@pytest.mark.parametrize('suffix', ['', '/', '/v1', '/v1/'])
def test_unsloth_cold_catalogue_uses_configured_timeout_and_preserves_ids(monkeypatch, suffix):
    monkeypatch.setattr(shared.config.providers.unsloth, 'api_base', 'http://localhost:8888' + suffix)
    monkeypatch.setattr(shared.config.providers.unsloth, 'require_auth', False)
    monkeypatch.setattr(shared.config.providers.unsloth, 'model_list_timeout_seconds', 45)
    monkeypatch.delenv('UNSLOTH_API_KEY', raising=False)
    calls = []

    def open_url(request, timeout):
        calls.append(request.full_url)
        # Unsloth's first catalogue scan can take longer than five seconds.
        if timeout < 10:
            raise TimeoutError('Cold catalogue scan')
        assert timeout == 45
        return io.BytesIO(json.dumps({'data': [
            {'id': 'unsloth/Qwen3.8-27B-GGUF', 'loaded': True},
            {'id': 'unsloth/LFM2.5-24B-A2B-GGUF:UD-Q4_K_XL', 'loaded': False},
            {'id': 'unsloth/Qwen3.8-27B-GGUF'},
            {'id': None}, {}, 'invalid', {'id': ''}, {'id': 123},
        ]}).encode())

    monkeypatch.setattr('urllib.request.urlopen', open_url)
    assert shared.get_models_for_api('unsloth') == [
        'unsloth/Qwen3.8-27B-GGUF', 'unsloth/LFM2.5-24B-A2B-GGUF:UD-Q4_K_XL',
    ]
    assert calls == ['http://localhost:8888/v1/models']


def test_unsloth_discovery_falls_back_to_unversioned_models(monkeypatch):
    calls = []

    def open_url(request, timeout):
        calls.append(request.full_url)
        if request.full_url.endswith('/v1/models'):
            raise HTTPError(request.full_url, 404, 'Not found', {}, None)
        return io.BytesIO(b'{"data":[{"id":"available"}]}')

    monkeypatch.setattr('urllib.request.urlopen', open_url)
    assert shared.list_unsloth_models() == ['available']
    assert [url.rsplit(':8888', 1)[-1] for url in calls] == ['/v1/models', '/models']


def test_unsloth_cache_is_shared_but_separates_auth_endpoints_and_providers(monkeypatch):
    from concurrent.futures import ThreadPoolExecutor
    import time

    settings = shared.config.providers.unsloth
    monkeypatch.setattr(settings, 'require_auth', True)
    monkeypatch.setenv('UNSLOTH_API_KEY', 'test-key')
    calls = []
    clock = [100.0]
    monkeypatch.setattr('time.monotonic', lambda: clock[0])
    monkeypatch.setattr(settings, 'model_list_cache_seconds', 60)

    def open_url(request, timeout):
        calls.append((request.full_url, request.get_header('Authorization')))
        time.sleep(0.01)
        return io.BytesIO(b'{"data":[{"id":"available"}]}')

    monkeypatch.setattr('urllib.request.urlopen', open_url)
    with ThreadPoolExecutor(max_workers=4) as workers:
        assert list(workers.map(lambda _: shared.get_models_for_api('unsloth'), range(4))) == [['available']] * 4
    assert len(calls) == 1
    assert calls[0][1] == 'Bearer test-key'
    models = shared.list_unsloth_models()
    models.append('caller mutation')
    assert shared.list_unsloth_models() == ['available']
    assert len(calls) == 1
    clock[0] += 61
    shared.list_unsloth_models()
    assert len(calls) == 2
    monkeypatch.setenv('UNSLOTH_API_KEY', 'changed-key')
    shared.list_unsloth_models()
    assert len(calls) == 3
    assert calls[-1][1] == 'Bearer changed-key'
    monkeypatch.setattr(settings, 'api_base', 'http://different-server:8888')
    shared.list_unsloth_models()
    assert len(calls) == 4
    monkeypatch.setattr(shared.config.providers.llama_server, 'api_base', settings.api_base)
    monkeypatch.setenv('LLAMA_SERVER_API_KEY', 'changed-key')
    shared.list_llama_server_models()
    assert len(calls) == 5
    monkeypatch.setattr(settings, 'model_list_cache_seconds', 0)
    shared.list_unsloth_models()
    shared.list_unsloth_models()
    assert len(calls) == 7


def test_unsloth_failed_discovery_is_not_cached(monkeypatch):
    calls = []

    def open_url(request, timeout):
        calls.append(request.full_url)
        if len(calls) <= 2:
            raise URLError('Server starting')
        return io.BytesIO(b'{"data":[{"id":"ready"}]}')

    monkeypatch.setattr('urllib.request.urlopen', open_url)
    assert shared.list_unsloth_models() == []
    assert shared.list_unsloth_models() == ['ready']
    assert len(calls) == 3


@pytest.mark.parametrize(('base', 'require_auth', 'key', 'available'), [
    ('http://localhost:8888', False, None, True),
    ('http://127.0.0.1:8888/v1', False, None, True),
    ('http://[::1]:8888', False, None, True),
    ('http://localhost:8888', True, None, False),
    ('http://localhost:8888', True, 'test-key', True),
    ('https://inference.example/v1', False, None, False),
    ('https://inference.example/v1', False, 'test-key', True),
])
def test_unsloth_availability_matches_inference_auth(monkeypatch, base, require_auth, key, available):
    monkeypatch.setattr(shared.config.providers.unsloth, 'api_base', base)
    monkeypatch.setattr(shared.config.providers.unsloth, 'require_auth', require_auth)
    if key:
        monkeypatch.setenv('UNSLOTH_API_KEY', key)
    else:
        monkeypatch.delenv('UNSLOTH_API_KEY', raising=False)
    assert shared.check_api_available('unsloth') is available


@pytest.mark.parametrize('online', [True, False])
def test_unsloth_models_and_discovery_failures_reach_all_tui_selectors(tmp_path, monkeypatch, online):
    import asyncio
    from textual.app import App
    from textual.widgets import ListView
    from tui.launch_page import LaunchPage
    from tui.chat_page import ChatPage

    monkeypatch.setattr(shared.PATHS, 'root', tmp_path)
    monkeypatch.setattr(shared.STATE, 'selected_bot', None)
    monkeypatch.setattr(shared.config.providers.unsloth, 'api_base', 'http://localhost:8888')
    monkeypatch.setattr(shared.config.providers.unsloth, 'require_auth', False)
    monkeypatch.delenv('UNSLOTH_API_KEY', raising=False)
    for name in ('_populate_bots', '_scan_existing_pids'):
        monkeypatch.setattr(LaunchPage, name, lambda *_: None)
    monkeypatch.setattr(ChatPage, '_populate_bots', lambda *_: None)
    models = ['unsloth/Qwen3.8-27B-GGUF', 'unsloth/LFM2.5-24B-A2B-GGUF:UD-Q4_K_XL']
    calls, notices = [], []

    def open_url(request, timeout):
        calls.append(request.full_url)
        if not online:
            raise URLError('Server offline')
        return io.BytesIO(json.dumps({'data': [{'id': model} for model in models]}).encode())

    monkeypatch.setattr('urllib.request.urlopen', open_url)

    class DiscoveryApp(App):
        def compose(self):
            yield LaunchPage()
            yield ChatPage()

        def update_global_status(self):
            pass

        def notify(self, message, **kwargs):
            notices.append(str(message))

    async def check():
        app = DiscoveryApp()
        async with app.run_test(size=(160, 60)) as pilot:
            launch = app.query_one(LaunchPage)
            chat = app.query_one(ChatPage)
            for selector in ('#api-list', '#dmn-api-list', '#reader-api-list', '#chat-api-list'):
                api = next(item for item in app.query_one(selector, ListView).children if item.value == 'unsloth')
                assert api.available
            for page, selector in (
                (launch, '#model-list'), (launch, '#dmn-model-list'),
                (launch, '#reader-model-list'), (chat, '#chat-model-list'),
            ):
                if page is launch:
                    await page._populate_models('unsloth', selector)
                else:
                    await page._populate_models('unsloth')
                await pilot.pause()
                items = [item for item in page.query_one(selector, ListView).children
                         if item.value and item.value != 'chronpression']
                assert [item.value for item in items] == (models if online else [shared.get_default_model('unsloth')])
                if not online:
                    assert 'discovery unavailable' in items[0].subtitle
            if online:
                assert len(calls) == 1
                assert not notices
            else:
                assert len(notices) == 4
                assert all('Could not discover unsloth models' in message for message in notices)
            await launch.shutdown_embedding()
    asyncio.run(check())
