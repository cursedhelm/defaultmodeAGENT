import asyncio
import sys
from pathlib import Path
from types import SimpleNamespace

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "agent"))
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from tui.launch_page import _stream_process_log
from logger.log_store import SQLLogStore, query_records


def test_console_prints_complete_prompt(capsys):
    from api_client import _console_preview
    text = "BEGIN " + "x" * 12000 + " END"
    _console_preview("User content", text, "")
    assert text in capsys.readouterr().out


def test_process_stream_keeps_long_lines_literal_markup_and_utf8_tail():
    class Log:
        def __init__(self):
            self.texts = []
        def write(self, value):
            self.texts.append(value.plain)
    async def check():
        log = Log()
        stream = asyncio.StreamReader()
        text = "[bold]literal[/bold] " + "x" * 10000 + " ngā 🌱 END"
        data = (text + "\nsecond line\nunterminated 🌱").encode("utf-8")
        task = asyncio.create_task(_stream_process_log(stream, log))
        # Cut within the final Unicode codepoint to exercise decoder buffering.
        stream.feed_data(data[:-2])
        await asyncio.sleep(0)
        stream.feed_data(data[-2:])
        stream.feed_eof()
        await task
        assert log.texts == [text, "second line", "unterminated 🌱"]
    asyncio.run(check())


def test_log_viewer_full_api_filter_paging_tail_and_details(tmp_path, monkeypatch):
    from textual.app import App
    from textual.widgets import Input, Select, TextArea
    import tui.logs_page as module
    store = SQLLogStore(tmp_path / "b" / "logs" / "b.db", "b")
    user = "INPUT-BEGIN\n" + "original input\n" * 5500 + "INPUT-END"
    response = "OUTPUT-BEGIN\n" + "reply " * 800 + "OUTPUT-END"
    for number in range(29):
        store.submit({"user_content": f"request {number}", "ai_output": f"reply {number}"}, source="api").result()
    store.submit({"system_prompt": "system " * 800, "user_content": user,
                  "ai_output": response, "provider_response": {"text": response}}, source="api").result()
    full_id = query_records(store.path, "b", limit=1)[0]["id"]
    store.submit({"event": "chat_interaction", "user_message": "runtime-only", "ai_response": response}).result()
    monkeypatch.setattr(module, "PATHS", SimpleNamespace(cache_dir=tmp_path, bot_log=lambda name: store.path))
    class LogApp(App):
        def compose(self):
            yield module.LogsPage()
    async def check():
        app = LogApp()
        async with app.run_test(size=(140, 45)) as pilot:
            await pilot.pause()
            await app.workers.wait_for_complete()
            page = app.query_one(module.LogsPage)
            assert page.query_one('#log-refresh-interval', Select).value == 5
            assert page.auto_refresh_timer is not None
            viewer = page.query_one("#log-viewer", TextArea)
            assert user in viewer.text and response in viewer.text
            page.query_one("#log-source", Select).value = "api"
            await pilot.pause()
            await app.workers.wait_for_complete()
            assert len(page.all_entries) == page.PAGE_SIZE
            assert all(row["source"] == "api" for row in page.all_entries)
            assert "runtime-only" not in viewer.text
            assert user in viewer.text and response in viewer.text
            page.query_one("#log-event-number", Input).value = str(full_id)
            await page.on_details()
            details = page.query_one("#log-details", TextArea).text
            assert len(details) > 64000 and "INPUT-END" in details and "OUTPUT-END" in details
            await page.on_older()
            assert len(page.all_entries) == 5
            assert not page.follow_tail
            page._load_logs("b", full=True)
            await app.workers.wait_for_complete()
            store.submit({"user_content": "new API input", "ai_output": response}, source="api").result()
            store.submit({"event": "runtime-only-new"}).result()
            page._load_logs("b", full=False)
            await app.workers.wait_for_complete()
            assert "new API input" in viewer.text
            assert "runtime-only-new" not in viewer.text
    try:
        asyncio.run(check())
    finally:
        store.shutdown()
