import asyncio
from collections import defaultdict
import pickle

import numpy as np
from textual.app import App, ComposeResult

import tui.viz_page as viz_module
import tui.viz_graph as graph_module
from tui.shared import STATE, build_tfidf_vectors, find_connections
from tui.viz_graph import build_graph, resolve_graph
from dmn.viz_live import VizLiveServer, fetch_live_snapshot, make_live_payload
from tui.viz_page import VizPage


def test_tfidf_uses_surviving_shared_postings():
    cache = {
        "memories": ["shared repeated", "shared repeated", "singleton common"],
        "user_memories": {"u": [0, 1, 2]},
        "inverted_index": {
            "shared": [0, 1],
            "repeated": [0, 0, 1],
            "singleton": [2],
            "common": [0, 1, 2],
        },
    }

    matrix, terms, magnitudes = build_tfidf_vectors(cache, [0, 1, 2])

    assert terms == ["repeated", "shared"]
    assert matrix.shape == (3, 2)
    assert matrix.nnz == 4
    assert magnitudes[0] > magnitudes[1] > magnitudes[2]


def test_connections_ignore_terms_pruned_from_source_memory():
    cache = {
        "memories": ["alpha bravo", "alpha bravo"],
        "inverted_index": {
            "alpha": [1],       # alpha has been pruned from memory 0
            "bravo": [0, 1],
        },
    }

    connections = find_connections(cache, 0, top_k=5)

    # Jaccard is 1 shared live term / 2 live terms in the union. Crucially,
    # alpha is not reported as shared after it was pruned from memory 0.
    assert connections == [(1, 0.5, ["bravo"])]


def test_graph_cache_is_secondary_and_memory_pickle_is_unchanged(tmp_path, monkeypatch):
    monkeypatch.setattr(graph_module.PATHS, "root", tmp_path)
    bot = "cache-test"
    memory_path = tmp_path / "cache" / bot / "memory_index" / "memory_cache.pkl"
    memory_path.parent.mkdir(parents=True)
    source = {
        "memories": ["alpha shared", "beta shared"],
        "user_memories": {"u1": [0], "u2": [1]},
        "inverted_index": {"shared": [0, 1], "alpha": [0], "beta": [1]},
    }
    memory_path.write_bytes(pickle.dumps(source, protocol=5))
    original = memory_path.read_bytes()

    first = resolve_graph(bot)
    assert first.source_label == "offline checkpoint"
    assert memory_path.read_bytes() == original
    assert [p.name for p in (tmp_path / 'cache' / bot / 'viz').iterdir()] == ['graph.pkl']

    monkeypatch.setattr(
        graph_module, "load_memory_cache",
        lambda _bot: (_ for _ in ()).throw(AssertionError("pickle reread")),
    )
    second = resolve_graph(bot)
    assert second.source_label == "derived cache"
    assert second.derived_cached
    assert memory_path.read_bytes() == original

    source["memories"].append("new unsnapshotted memory")
    source["user_memories"]["u1"].append(2)
    source["inverted_index"]["memory"] = [2]
    memory_path.write_bytes(pickle.dumps(source, protocol=5))
    stale = resolve_graph(bot)
    assert stale.source_label == "derived cache (stale)"
    assert stale.stale


def test_live_graph_uses_registered_memory_snapshot(monkeypatch):
    class MemoryIndex:
        def _snapshot(self):
            return {
                "memories": ["alpha shared", "beta shared"],
                "user_memories": {"u": [0, 1]},
                "inverted_index": {"shared": [0, 1]},
            }

    bot = "live-test"
    memory_index = MemoryIndex()
    STATE.register_live_context(bot, memory_index, user_id="u")
    monkeypatch.setattr(
        graph_module, "load_memory_cache",
        lambda _bot: (_ for _ in ()).throw(AssertionError("disk fallback")),
    )
    try:
        graph = resolve_graph(bot)
    finally:
        STATE.unregister_live_context(bot, memory_index)

    assert graph.source_label == "live Chat RAM"
    assert graph.users == ["u"]
    assert graph.source_key.startswith("live:")


def test_all_users_and_user_context_share_one_projection(monkeypatch):
    monkeypatch.setattr(viz_module, "get_bot_caches", lambda: [])

    class VizTestApp(App):
        CSS_PATH = "../tui/run_bot.css"

        def compose(self) -> ComposeResult:
            yield VizPage()

    async def exercise():
        app = VizTestApp()
        async with app.run_test(size=(120, 42)) as pilot:
            page = app.query_one(VizPage)
            memories = [
                "alpha shared memory",
                "beta shared memory",
                "gamma shared memory",
                "delta shared memory",
            ]
            users = defaultdict(list, {"u1": [0, 1], "u2": [2, 3]})
            graph_cache = {
                "memories": memories,
                "user_memories": users,
                "inverted_index": defaultdict(list, {"shared": [0, 1, 2, 3]}),
            }
            page.graph = build_graph(
                "test", graph_cache, source_label="test", source_key="test:1"
            )
            page.loaded_bot = "test"
            page._refresh_user_list()

            user_select = app.query_one("#viz-user-select")
            assert user_select.value == ""

            coords = np.array([[0.0, 0.0], [0.0, 0.0], [1.0, 1.0], [1.0, 1.0]])
            page._finish_viz(
                "pca", page.graph, coords, np.ones(4), False
            )
            await pilot.pause()
            global_coords = page._node_xs.copy(), page._node_ys.copy()
            assert len(page._scope_node_indices) == 4

            user_select.value = "u1"
            await pilot.pause()
            assert len(page._scope_node_indices) == 2
            assert len(page._render_node_indices) == 2
            np.testing.assert_array_equal(page._node_xs, global_coords[0])
            np.testing.assert_array_equal(page._node_ys, global_coords[1])

            app.query_one("#viz-context").value = True
            await pilot.pause()
            assert len(page._scope_node_indices) == 2
            assert len(page._render_node_indices) == 4

            rendered = app.query_one("#viz-content").render().plain
            assert "◉" in rendered
            assert "overlap:" in rendered

            await pilot.press("right_square_bracket")
            assert page.selected_idx == 1

    asyncio.run(exercise())


def test_viz_auto_loads_registered_live_graph(monkeypatch):
    # Keep the test independent of real agents advertised in the user's cache.
    monkeypatch.setattr(viz_module, 'live_bot_names', lambda: [])
    class MemoryIndex:
        def _snapshot(self):
            return {
                "memories": ["alpha shared", "beta shared", "gamma shared"],
                "user_memories": {"u1": [0, 1], "u2": [2]},
                "inverted_index": {
                    "shared": [0, 1, 2],
                    "alpha": [0, 1],
                    "gamma": [1, 2],
                },
            }

    bot = "live-auto-test"
    memory_index = MemoryIndex()
    STATE.register_live_context(bot, memory_index, user_id="u1")
    monkeypatch.setattr(viz_module, "get_bot_caches", lambda: [])
    monkeypatch.setattr(viz_module, "load_viz_cache", lambda *a, **k: None)
    monkeypatch.setattr(viz_module, "save_viz_cache", lambda *a, **k: True)

    class VizTestApp(App):
        CSS_PATH = "../tui/run_bot.css"

        def compose(self) -> ComposeResult:
            yield VizPage()

    async def exercise():
        app = VizTestApp()
        async with app.run_test(size=(120, 42)) as pilot:
            page = app.query_one(VizPage)
            for _ in range(50):
                if page.nodes:
                    break
                await pilot.pause(0.1)
            assert page.graph is not None
            assert page.graph.source_label == "live Chat RAM"
            assert len(page.nodes) == 3
            assert "live Chat RAM" in app.query_one("#viz-status").render().plain

    try:
        asyncio.run(exercise())
    finally:
        STATE.unregister_live_context(bot, memory_index)


def test_discord_live_hook_resolves_through_same_graph_schema(tmp_path, monkeypatch):
    monkeypatch.setattr(graph_module.PATHS, "root", tmp_path)
    bot = "discord-live-test"
    cache_root = tmp_path / "cache"
    memory = {
        "memories": ["alpha shared", "beta shared"],
        "user_memories": {"u": [0, 1]},
        "inverted_index": {"shared": [0, 1]},
    }
    server = VizLiveServer(
        bot,
        cache_root,
        lambda: make_live_payload(
            memory,
            runtime={"transport": "discord", "amygdala_response": 62},
            themes={"global_themes": ["alpha shared"]},
        ),
    )
    server.start()
    try:
        raw = fetch_live_snapshot(cache_root, bot)
        assert raw["memory"]["memories"] == memory["memories"]

        graph = resolve_graph(bot)
        assert graph.source_label == "live Discord RAM"
        assert graph.runtime_state["transport"] == "discord"
        assert graph.runtime_state["amygdala_response"] == 62
        assert graph.themes.global_themes == ("alpha shared",)
    finally:
        server.stop()

    assert not (cache_root / bot / 'viz' / 'live.json').exists()


def test_projection_is_one_atomic_archive_with_bounded_retention(tmp_path, monkeypatch):
    import json
    import os
    import tui.shared as shared
    from bot_config import BotConfig
    settings = BotConfig()
    settings.viz.projection_cache_entries = 2
    monkeypatch.setattr(shared.PATHS, 'root', tmp_path)
    monkeypatch.setattr('bot_config.config_for_agent', lambda _: settings)
    coords, mags = np.ones((2, 2)), np.ones(2)
    for index in range(3):
        assert shared.save_viz_cache('test', 'pca', [0, 1], coords * index, mags, f'live:{index}')
        path = shared._viz_cache_dir('test') / (shared._viz_fingerprint('test', 'pca', [0, 1], f'live:{index}') + '.npz')
        os.utime(path, (100 + index, 100 + index))
    folder = shared._viz_cache_dir('test')
    assert len(list(folder.glob('*.npz'))) == 2
    assert not list(folder.glob('*.json')) and not list(folder.glob('*.tmp'))
    assert shared.load_viz_cache('test', 'pca', [0, 1], 'live:0') is None
    loaded = shared.load_viz_cache('test', 'pca', [0, 1], 'live:2')
    np.testing.assert_array_equal(loaded[0], coords * 2)
    with np.load(next(folder.glob('*.npz')), allow_pickle=False) as archive:
        assert json.loads(archive['metadata'].item())['method'] == 'pca'


def test_legacy_projection_is_read_and_migrated_without_changing_source(tmp_path, monkeypatch):
    import tui.shared as shared
    monkeypatch.setattr(shared.PATHS, 'root', tmp_path)
    legacy = tmp_path / 'cache' / 'test' / 'viz_cache'
    legacy.mkdir(parents=True)
    fp = shared._viz_fingerprint('test', 'pca', [0], 'live:test')
    path = legacy / f'{fp}.npz'
    np.savez_compressed(path, coords=np.ones((1, 2)), mags=np.ones(1), memory_ids=np.array([0]))
    original = path.read_bytes()
    assert shared.load_viz_cache('test', 'pca', [0], 'live:test') is not None
    assert path.read_bytes() == original
    assert (shared._viz_cache_dir('test') / f'{fp}.npz').exists()


def test_legacy_graph_pair_migrates_to_one_file(tmp_path, monkeypatch):
    from scipy.sparse import save_npz
    monkeypatch.setattr(graph_module.PATHS, 'root', tmp_path)
    root = tmp_path / 'cache' / 'test'
    source = root / 'memory_index' / 'memory_cache.pkl'
    source.parent.mkdir(parents=True)
    source.write_bytes(b'authoritative-source')
    source_key = graph_module._disk_source_key('test')
    graph = build_graph('test', {'memories': ['alpha beta'], 'user_memories': {'u': [0]},
        'inverted_index': {'alpha': [0], 'beta': [0]}}, source_key=source_key, source_label='offline checkpoint')
    legacy_meta, legacy_matrix = graph_module._graph_paths('test', source_key)
    legacy_meta.parent.mkdir(parents=True)
    legacy_meta.write_bytes(pickle.dumps({'version': graph_module.GRAPH_CACHE_VERSION,
        'bot_name': 'test', 'source_key': source_key, 'memory_ids': graph.memory_ids,
        'texts': graph.texts, 'owners': graph.owners, 'terms': graph.terms, 'raw_magnitudes': graph.raw_magnitudes}))
    save_npz(str(legacy_matrix), graph.sparse)
    loaded = graph_module.load_cached_graph('test')
    assert loaded.texts == graph.texts
    np.testing.assert_array_equal(loaded.sparse.toarray(), graph.sparse.toarray())
    assert (root / 'viz' / 'graph.pkl').exists()
    assert source.read_bytes() == b'authoritative-source'


def test_live_hook_falls_back_to_legacy_descriptor_when_new_descriptor_is_stale(tmp_path):
    import json
    memory = {'memories': [], 'user_memories': {}, 'inverted_index': {}}
    server = VizLiveServer('test', tmp_path, lambda: make_live_payload(memory))
    server.start()
    try:
        canonical = server.advertisement
        descriptor = json.loads(canonical.read_text())
        legacy = tmp_path / 'test' / 'dmn.viz_live.json'
        legacy.write_text(canonical.read_text())
        descriptor['port'] = 1
        canonical.write_text(json.dumps(descriptor))
        assert fetch_live_snapshot(tmp_path, 'test', connect_timeout=0.1)['memory'] == memory
    finally:
        server.stop()


def test_projection_cache_enforces_size_budget(tmp_path, monkeypatch):
    import tui.shared as shared
    from bot_config import BotConfig
    settings = BotConfig()
    settings.viz.projection_cache_max_mb = 1
    monkeypatch.setattr(shared.PATHS, 'root', tmp_path)
    monkeypatch.setattr('bot_config.config_for_agent', lambda _: settings)
    coords = np.random.default_rng(0).random((180000, 2), dtype=np.float32)
    assert shared.save_viz_cache('large', 'pca', list(range(len(coords))), coords, np.ones(len(coords)), 'live:large')
    assert not list(shared._viz_cache_dir('large').glob('*.npz'))


def test_new_live_server_archives_old_advertisement_and_discovery_ignores_archive(tmp_path):
    from dmn.viz_live import discover_live_bot_names
    root = tmp_path / 'test'
    root.mkdir()
    old = root / 'dmn.viz_live.json'
    old.write_text('{}')
    server = VizLiveServer('test', tmp_path, lambda: make_live_payload({
        'memories': [], 'user_memories': {}, 'inverted_index': {}}))
    server.start()
    try:
        assert not old.exists()
        assert (root / 'viz' / 'legacy' / old.name).exists()
        assert discover_live_bot_names(tmp_path) == ['test']
    finally:
        server.stop()
    assert discover_live_bot_names(tmp_path) == []


def test_cache_folder_migration_preserves_files_and_never_overwrites_existing_archive(tmp_path):
    import runpy
    from pathlib import Path
    migrate = runpy.run_path(str(Path(__file__).resolve().parents[1] / 'tools/migrate_viz_cache.py'))['migrate']
    root = tmp_path / 'agent'
    source = root / 'viz_cache'
    source.mkdir(parents=True)
    (source / 'old.npz').write_bytes(b'old-cache')
    assert migrate(tmp_path) == ['agent']
    assert (root / 'viz' / 'legacy' / 'old.npz').read_bytes() == b'old-cache'
    source.mkdir()
    (source / 'another.npz').write_bytes(b'new-cache')
    assert migrate(tmp_path) == []
    assert (source / 'another.npz').read_bytes() == b'new-cache'


def test_live_endpoint_accepts_profile_directory_case_differences(tmp_path):
    memory = {'memories': [], 'user_memories': {}, 'inverted_index': {}}
    server = VizLiveServer('loop', tmp_path, lambda: make_live_payload(memory))
    server.start()
    try:
        alternate = tmp_path / 'LOOP' / 'viz' / 'live.json'
        contents = server.advertisement.read_text()
        alternate.parent.mkdir(parents=True, exist_ok=True)
        alternate.write_text(contents)
        assert fetch_live_snapshot(tmp_path, 'LOOP')['memory'] == memory
    finally:
        server.stop()
