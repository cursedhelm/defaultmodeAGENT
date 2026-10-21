import json
import sys
from contextlib import closing
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'agent'))
from logger.log_database import connect
from logger.log_store import SQLLogStore, query_records, database_path
from logger.log_export import export_sql_logs


def test_snapshots_nested_data_deduplicates_payloads_and_keeps_source(tmp_path):
    store = SQLLogStore(tmp_path / 'b.db', 'b')
    data = {'event':'chat_interaction','user_message':'full original', 'ai_response':'reply', 'reply_to':None,
            'scores':{'nested':[1]}}
    first = store.submit(data)
    data['scores']['nested'].append(2)
    second = store.submit({'event':'chat_interaction','user_message':'full original'})
    store.shutdown()
    first.result(); second.result()
    records = query_records(store.path, 'b', after_id=0, include_payloads=True)
    assert records[0]['scores'] == {'nested':[1]}
    assert records[0]['user_message'] == records[1]['user_message']
    with closing(connect(store.path)) as c:
        assert c.execute("SELECT count(*) FROM log_payloads WHERE content='full original'").fetchone()[0] == 1
        assert c.execute('SELECT count(*) FROM log_interactions').fetchone()[0] == 2
        assert c.execute('PRAGMA foreign_key_check').fetchall() == []
    assert not list(tmp_path.glob('*.jsonl'))


def test_api_usage_media_and_model_inputs(tmp_path):
    store = SQLLogStore(tmp_path / 'b.db', 'b')
    link = 'https://cdn.example/image.png?signature=abc'
    future = store.submit({'api_type':'openai','model':'test','user_content':'fuzzy pidgin',
        'input_tokens':42,'output_tokens':5,'ai_output':'answer',
        'media':[{'kind':'image','source_uri':link,'capture_status':'metadata_only'}],
        'provider_response':{'usage':{'input_tokens':39,'output_tokens':4},'reasoning':['trace']}}, 'api')
    store.shutdown(); future.result()
    with closing(connect(store.path)) as c:
        row = c.execute('SELECT * FROM log_api_calls').fetchone()
        assert row['estimated_input_tokens'] == 42 and row['provider_input_tokens'] == 39
        assert row['provider_cached_tokens'] is None
        assert c.execute('SELECT source_uri FROM log_media').fetchone()[0] == link
        assert c.execute('SELECT representation FROM log_api_messages').fetchone()[0] == 'model_input'
    assert len(query_records(store.path, 'b', source='api')) == 1
    assert query_records(store.path, 'b', source='bot') == []


def test_api_filter_includes_live_inference_status_without_fake_completed_calls(tmp_path):
    store = SQLLogStore(tmp_path / 'b.db', 'b')
    store.submit({'event': 'inference_started', 'component': 'inference', 'request_id': 'r1', 'flow': 'dmn'}).result()
    store.submit({'api_type': 'unsloth', 'model': 'test', 'request_id': 'r1', 'ai_output': 'thought'}, 'api').result()
    store.shutdown()
    records = query_records(store.path, 'b', source='api')
    assert {r['event'] for r in records} == {'inference_started', 'api_call'}
    assert {r['request_id'] for r in records} == {'r1'}
    assert query_records(store.path, 'b', source='bot') == []
    with closing(connect(store.path)) as c:
        assert c.execute('SELECT count(*) FROM log_api_calls').fetchone()[0] == 1


def test_cursor_pages_and_sql_export_byte_cap(tmp_path):
    store = SQLLogStore(tmp_path / 'b.db', 'b')
    futures = [store.submit({'event':'test','index':i,'user_message':'x'*10000}) for i in range(8)]
    store.shutdown()
    assert all(f.result() for f in futures)
    latest = query_records(store.path, 'b', limit=3)
    older = query_records(store.path, 'b', before_id=latest[-1]['id'], limit=3)
    assert [r['index'] for r in latest] == [7,6,5]
    assert [r['index'] for r in older] == [4,3,2]
    assert len(query_records(store.path, 'b', after_id=older[0]['id'])) == 3
    export = export_sql_logs(store.path, 'b', 1024)
    assert len(export.payload) <= 1024 and export.truncated
    assert all(json.loads(line) for line in export.payload.splitlines())
    assert query_records(store.path, 'other') == []


def test_database_is_per_agent_and_shutdown_drains(tmp_path):
    from types import SimpleNamespace
    settings = SimpleNamespace(base_log_dir=str(tmp_path), db_pattern='bot_log_{bot_id}.db')
    assert database_path('a', settings) == tmp_path/'a'/'logs'/'bot_log_a.db'
    assert database_path('b', settings) != database_path('a', settings)
    store = SQLLogStore(database_path('a', settings), 'a')
    future = store.submit({'event':'last'})
    store.shutdown()
    assert future.result()
    with pytest.raises(RuntimeError): store.submit({'event':'late'})


def test_failed_write_rolls_back_and_is_observable(tmp_path):
    store = SQLLogStore(tmp_path/'b.db', 'b')
    future = store.submit({'api_type':'x','model':'y','input_tokens':-1}, 'api')
    with pytest.raises(Exception): future.result(timeout=5)
    good = store.submit({'event':'after_failure'})
    store.shutdown()
    good.result()
    assert [r['event'] for r in query_records(store.path,'b')] == ['after_failure']


def test_search_treats_wildcards_as_literal(tmp_path):
    store = SQLLogStore(tmp_path/'b.db','b')
    store.submit({'event':'test','message':'100% complete'}).result()
    store.submit({'event':'test','message':'nothing'}).result()
    store.shutdown()
    assert len(query_records(store.path,'b',search='%')) == 1


def test_case_aliases_retain_imported_agent_identity(tmp_path):
    path = tmp_path/'b.db'
    store = SQLLogStore(path, 'LOOP')
    store.submit({'event':'old'}).result()
    store.shutdown()
    resumed = SQLLogStore(path, 'loop')
    resumed.submit({'event':'new'}).result()
    resumed.shutdown()
    assert len(query_records(path,'loop')) == len(query_records(path,'LOOP')) == 2
    assert query_records(path,'other') == []


def test_attachment_normalization_keeps_signed_source_link():
    from types import SimpleNamespace
    from adapters.discord_adapter import DiscordAdapter
    url = 'https://cdn.example/file.png?expires=123&signature=abc'
    attachment = SimpleNamespace(url=url, filename='file.png', content_type='image/png', size=42,
                                 read=lambda: None)
    normalized = DiscordAdapter._wrap_attachment(None, attachment)
    assert normalized.source_url == url
    assert normalized.filename == 'file.png' and normalized.size == 42


def test_streaming_import_is_resumable_and_preserves_rejections(tmp_path):
    from logger.log_import import import_jsonl
    source = tmp_path / 'bot_log_b.jsonl'
    source.write_bytes(b'{"event":"old","user_message":"full"}\ninvalid\n')
    database = tmp_path / 'b.db'
    assert import_jsonl(source, database, 'b')['imported'] == 1
    assert import_jsonl(source, database, 'b')['rejected'] == 1
    assert len(query_records(database,'b')) == 1
    with source.open('ab') as stream:
        stream.write(b'{"event":"new"}\n')
    assert import_jsonl(source, database,'b')['imported'] == 2
    assert len(query_records(database,'b')) == 2
    with closing(connect(database)) as c:
        assert c.execute('SELECT count(*) FROM log_import_sources').fetchone()[0] == 1
        assert c.execute('SELECT count(*) FROM log_import_records').fetchone()[0] == 3


def test_tui_sql_initial_load_live_cursor_and_event_detail(tmp_path, monkeypatch):
    import asyncio
    from types import SimpleNamespace
    from textual.app import App, ComposeResult
    from textual.widgets import Input, TextArea
    import tui.logs_page as module
    store = SQLLogStore(tmp_path/'b'/'logs'/'b.db','b')
    store.submit({'event':'initial','user_message':'full source body'}).result()
    monkeypatch.setattr(module, 'PATHS', SimpleNamespace(cache_dir=tmp_path, bot_log=lambda name: store.path))

    class TestApp(App):
        def compose(self) -> ComposeResult:
            yield module.LogsPage()

    async def exercise():
        app = TestApp()
        async with app.run_test(size=(120,40)) as pilot:
            await pilot.pause()
            await app.workers.wait_for_complete()
            page = app.query_one(module.LogsPage)
            assert [r['event'] for r in page.all_entries] == ['initial'], str(page.query_one('#log-status').render())
            store.submit({'event':'later'}).result()
            page._load_logs('b', full=False)
            await app.workers.wait_for_complete()
            assert [r['event'] for r in page.all_entries] == ['initial','later']
            page.query_one('#log-event-number',Input).value = '1'
            await page.on_details()
            assert 'full source body' in page.query_one('#log-details',TextArea).text
    try:
        asyncio.run(exercise())
    finally:
        store.shutdown()
