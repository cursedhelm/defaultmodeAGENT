import logging
import pickle
import sys
import threading
from collections import defaultdict
from pathlib import Path
from types import SimpleNamespace
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "agent"))
from bot_config import config
import dmn.attention as attention
import themer.theme_cache as theme_cache
from themer.theme_extraction import extract_scopes, tokens
from dmn.memory import UserMemoryIndex


def corpus(texts, uid="person"):
    postings = defaultdict(list)
    for mid, text in enumerate(texts):
        for term in tokens(text):
            postings[term].append(mid)
    return {"memories": texts, "user_memories": {uid: list(range(len(texts)))}, "inverted_index": postings}


def rows(snapshot):
    return {r["theme"]: r for r in extract_scopes(snapshot, config.attention.stop_words)[None]}


def index(tmp_path, texts):
    # Exercise real mutation/reload methods without saver or janitor threads.
    mi = UserMemoryIndex.__new__(UserMemoryIndex)
    mi.cache_dir = str(tmp_path / "memory_index")
    Path(mi.cache_dir).mkdir(parents=True, exist_ok=True)
    mi._mut = threading.RLock()
    mi._theme_revision = 0
    mi._cache_mtime = 0.0
    mi.logger = logging.getLogger("test.themes")
    mi.stopwords = set(config.attention.stop_words)
    mi._global_stops = set()
    mi._user_stops = {}
    mi._inserts_since_relearn = 0
    mi._saver = SimpleNamespace(request=mi._mark_theme_change, save_now=lambda: None)
    for key, value in corpus(texts).items():
        setattr(mi, key, value)
    mi.user_memories = defaultdict(list, mi.user_memories)
    return mi


def test_repetition_and_duplicate_memories_do_not_establish_a_trend():
    assert rows(corpus(["spectral musical tension " * 30])) == {}
    assert rows(corpus(["spectral musical tension"] * 30)) == {}


def test_surviving_associations_lower_strength_and_remove_unsupported_topics():
    data = corpus(["spectral musical tension spectral musical tension grows",
                   "spectral musical tension lingers"])
    before = rows(data)["spectral musical tension"]
    assert before["support"] == 2 and before["strength"] == 2
    data["inverted_index"]["spectral"].remove(0)
    assert rows(data)["spectral musical tension"]["strength"] == 1.5
    data["inverted_index"]["spectral"].remove(0)
    assert "spectral musical tension" not in rows(data)


def test_related_topics_and_unicode_survive_but_metadata_does_not():
    data = corpus([
        "@Header Person in DM (12:00 [01/01/26]): musical tension resolution grows. musical texture contrast expands. ngā whetū kanapa shine",
        "@Header Person in DM (13:00 [01/01/26]): musical tension resolution changes. musical texture contrast shifts. ngā whetū kanapa glow",
    ])
    labels = rows(data)
    assert "musical tension resolution" in labels
    assert "musical texture contrast" in labels
    assert "ngā whetū kanapa" in labels
    assert not any("header" in label for label in labels)


def test_stopword_bridges_preserve_original_order_without_topic_jumps():
    data = corpus(["spectral and musical tension grows", "spectral and musical tension lingers"])
    assert "spectral musical tension" in rows(data)
    data = corpus(["spectral unrelated musical tension grows", "spectral unrelated musical tension lingers"])
    assert "spectral musical tension" not in rows(data)


def test_scope_isolation_empty_cache_and_one_pass_reuse(tmp_path, monkeypatch):
    a = index(tmp_path / "a", ["spectral musical tension grows", "spectral musical tension lingers"])
    b = index(tmp_path / "b", ["stellar plasma currents grow", "stellar plasma currents shift"])
    calls = []
    original = theme_cache.extract_scopes
    monkeypatch.setattr(theme_cache, "extract_scopes", lambda *args: (calls.append(1), original(*args))[1])
    assert attention.get_current_themes(a)[0] == "spectral musical tension"
    assert attention.get_user_themes(b, "person")[0] == "stellar plasma currents"
    assert attention.get_user_themes(a, "person")[0] == "spectral musical tension"
    assert len(calls) == 2
    empty = index(tmp_path / "empty", [])
    assert attention.get_current_themes(empty) == []
    assert attention.get_current_themes(empty) == []
    assert len(calls) == 3
    assert attention.snapshot_theme_cache(a)["global_themes"] != attention.snapshot_theme_cache(b)["global_themes"]


def test_prompt_changes_on_posting_mutation_and_keeps_full_text(tmp_path):
    from agent_core import _themes_memoized
    mi = index(tmp_path, ["spectral musical tension grows", "spectral musical tension lingers"])
    original_text = list(mi.memories)
    assert "spectral musical tension" in _themes_memoized(mi, "person")
    signature = attention.snapshot_theme_cache(mi)["source_signature"]
    mi.inverted_index["spectral"] = []
    mi._saver.request()
    assert "spectral musical tension" not in _themes_memoized(mi, "person")
    assert attention.snapshot_theme_cache(mi)["source_signature"] != signature
    assert mi.memories == original_text


def test_addition_external_reload_compaction_and_snapshot_no_io(tmp_path, monkeypatch):
    mi = index(tmp_path, ["spectral musical tension grows"])
    assert attention.get_current_themes(mi) == []
    mi.add_memory("person", "spectral musical tension lingers")
    assert "spectral musical tension" in attention.get_current_themes(mi)
    replacement = corpus(["stellar plasma currents grow", "stellar plasma currents shift"])
    Path(mi.cache_dir, "memory_cache.pkl").write_bytes(pickle.dumps(replacement))
    assert attention.get_current_themes(mi)[0] == "stellar plasma currents"
    revision = mi._theme_revision
    mi._compact()
    assert mi._theme_revision > revision
    assert attention.get_current_themes(mi)[0] == "stellar plasma currents"
    monkeypatch.setattr(theme_cache, "current", lambda *a, **k: (_ for _ in ()).throw(AssertionError("snapshot refreshed")))
    assert attention.snapshot_theme_cache(mi)["global_themes"]


def test_legacy_cache_replaced_and_configuration_change_refreshes(tmp_path, monkeypatch):
    mi = index(tmp_path, ["spectral musical tension grows", "spectral musical tension lingers"])
    root = tmp_path / "themes"
    root.mkdir()
    (root / "themes.pkl").write_bytes(pickle.dumps(["stale legacy topic"]))
    (root / "themes.meta.json").write_text('{"updated_at_epoch":9999999999}')
    assert attention.get_current_themes(mi)[0] == "spectral musical tension"
    monkeypatch.setattr(config.attention, "stop_words", config.attention.stop_words | {"spectral", "musical"})
    assert attention.get_current_themes(mi) == []


def test_incremental_evidence_matches_full_rebuild_after_pruning_and_compaction():
    data = corpus(["spectral musical tension grows", "spectral musical tension lingers",
                   "stellar plasma currents grow", "stellar plasma currents shift"])
    cache, aggregates = {}, {}
    def check():
        incremental = extract_scopes(data, config.attention.stop_words,
                                     document_cache=cache, aggregates=aggregates)
        assert incremental == extract_scopes(data, config.attention.stop_words)
    check()
    data["inverted_index"]["spectral"].remove(0)
    check()
    data["memories"] = data["memories"][1:]
    data["user_memories"] = {"person": [0, 1, 2]}
    data["inverted_index"] = {w: [mid - 1 for mid in mids if mid > 0]
                              for w, mids in data["inverted_index"].items()}
    check()


def test_support_deltas_and_agent_cooldowns_are_independent(tmp_path):
    a = index(tmp_path / "a", ["spectral musical tension grows", "spectral musical tension lingers"])
    b = index(tmp_path / "b", ["spectral musical tension grows", "spectral musical tension lingers"])
    assert attention.check_attention_triggers_fuzzy("spectral musical tension grows", [], memory_index=a, user_id="person")
    assert attention.check_attention_triggers_fuzzy("spectral musical tension grows", [], memory_index=b, user_id="person")
    assert not attention.check_attention_triggers_fuzzy("spectral musical tension grows", [], memory_index=a, user_id="person")
    a.add_memory("person", "spectral musical tension changes")
    attention.get_current_themes(a)
    row = next(r for r in attention.snapshot_theme_cache(a)["trends"]["global"] if r["theme"] == "spectral musical tension")
    assert row["support"] == 3 and row["delta"] == 1


def restart(mi):
    restored = index(Path(mi.cache_dir).parent, [])
    for key, value in mi._snapshot().items():
        setattr(restored, key, value)
    restored.user_memories = defaultdict(list, restored.user_memories)
    restored.inverted_index = defaultdict(list, restored.inverted_index)
    return restored


def assert_matches_clean_extraction(mi):
    state = theme_cache.current(mi)
    without_deltas = {scope: [{key: value for key, value in row.items() if key != 'delta'}
                             for row in values] for scope, values in state.rows.items()}
    assert without_deltas == extract_scopes(mi._snapshot(), config.attention.stop_words,
        config.attention.default_top_n, config.attention.default_min_occ)


def test_unchanged_restart_restores_all_scopes_without_extraction_hydration_or_writes(tmp_path, monkeypatch):
    mi = index(tmp_path, ['spectral musical tension grows', 'spectral musical tension lingers',
                          'stellar plasma currents grow', 'stellar plasma currents shift'])
    mi.user_memories = defaultdict(list, {'person': [0, 1], 'other': [2, 3], 'empty': []})
    theme_cache.current(mi)
    before = theme_cache.snapshot(mi)
    restored = restart(mi)
    def unexpected(*args, **kwargs):
        raise AssertionError('unchanged checkpoint should supply all themes directly')
    monkeypatch.setattr(theme_cache, 'extract_scopes', unexpected)
    monkeypatch.setattr(theme_cache, 'restore_records', unexpected)
    monkeypatch.setattr(theme_cache, '_save', unexpected)
    monkeypatch.setattr(theme_cache, '_save_checkpoint', unexpected)
    assert attention.get_current_themes(restored) == before['global_themes']
    assert attention.get_user_themes(restored, 'other') == before['user_themes']['other']
    assert theme_cache.snapshot(restored) == before
    assert theme_cache.state_for(restored).pending_records is not None


@pytest.mark.parametrize('read_before_change', [False, True])
def test_restart_updates_new_memory_from_persisted_evidence_and_preserves_deltas(tmp_path, monkeypatch, read_before_change):
    import themer.theme_extraction as extraction
    mi = index(tmp_path, ['spectral musical tension grows', 'spectral musical tension lingers'])
    theme_cache.current(mi)
    restored = restart(mi)
    if read_before_change:
        theme_cache.current(restored)
    restored.add_memory('person', 'spectral musical tension changes')
    calls = []
    original = extraction.candidates
    monkeypatch.setattr(extraction, 'candidates', lambda *args, **kwargs: (calls.append(args[0]), original(*args, **kwargs))[1])
    state = theme_cache.current(restored)
    assert calls == ['spectral musical tension changes']
    for scope in (None, 'person'):
        row = next(row for row in state.rows[scope] if row['theme'] == 'spectral musical tension')
        assert row['support'] == 3 and row['delta'] == 1
    assert_matches_clean_extraction(restored)


@pytest.mark.parametrize('mutation', ['posting_decay', 'deletion', 'compaction', 'ownership', 'external_reload'])
def test_restored_evidence_matches_rebuild_after_source_mutations(tmp_path, mutation):
    mi = index(tmp_path, ['spectral musical tension spectral musical tension grows',
                          'spectral musical tension lingers',
                          'stellar plasma currents grow', 'stellar plasma currents shift'])
    mi.user_memories['other'] = [0, 1]
    theme_cache.current(mi)
    restored = restart(mi)
    if mutation == 'posting_decay':
        restored.inverted_index['spectral'].remove(0)
    elif mutation in {'deletion', 'compaction'}:
        restored.memories[0] = None
        restored.user_memories['person'].remove(0)
        restored.user_memories['other'].remove(0)
        for word, mids in restored.inverted_index.items():
            restored.inverted_index[word] = [mid for mid in mids if mid != 0]
        if mutation == 'compaction':
            restored._compact()
    elif mutation == 'ownership':
        restored.user_memories = defaultdict(list, {'new-owner': [0, 1, 2, 3]})
    else:
        replacement = corpus(['ngā whetū kanapa glow', 'ngā whetū kanapa shine'], 'new-owner')
        Path(restored.cache_dir, 'memory_cache.pkl').write_bytes(pickle.dumps(replacement))
    restored._mark_theme_change()
    assert_matches_clean_extraction(restored)
    assert_matches_clean_extraction(restart(restored))


@pytest.mark.parametrize('setting', ['stop_words', 'default_top_n', 'default_min_occ'])
def test_restart_does_not_reuse_rows_under_changed_attention_settings(tmp_path, monkeypatch, setting):
    mi = index(tmp_path, ['spectral musical tension grows', 'spectral musical tension lingers'])
    theme_cache.current(mi)
    value = config.attention.stop_words | {'spectral'} if setting == 'stop_words' else 1 if setting == 'default_top_n' else 3
    monkeypatch.setattr(config.attention, setting, value)
    restored = restart(mi)
    assert_matches_clean_extraction(restored)
    assert theme_cache.state_for(restored).pending_records is None


@pytest.mark.parametrize('damage', ['truncated', 'schema', 'extractor', 'rows', 'records', 'contribution'])
def test_invalid_evidence_checkpoint_falls_back_to_extraction(tmp_path, damage):
    mi = index(tmp_path, ['spectral musical tension grows', 'spectral musical tension lingers'])
    theme_cache.current(mi)
    path = theme_cache.checkpoint_path(mi)
    data = pickle.loads(path.read_bytes())
    if damage == 'truncated':
        path.write_bytes(b'\x80\x05incomplete')
    else:
        if damage == 'schema':
            data['checkpoint_version'] += 1
        elif damage == 'extractor':
            data['extractor_version'] += 1
        elif damage == 'rows':
            data['rows'] = {None: ['invalid row']}
        elif damage == 'records':
            data['records'] = {0: ('invalid record',)}
        else:
            data['records'][0][2][('spectral', 'musical')] = 'invalid weight'
        path.write_bytes(pickle.dumps(data, protocol=5))
    restored = restart(mi)
    assert_matches_clean_extraction(restored)
    assert len(theme_cache.state_for(restored).aggregates['records']) == 2


def test_failed_checkpoint_replacement_keeps_previous_generation_and_valid_results(tmp_path, monkeypatch):
    mi = index(tmp_path, ['spectral musical tension grows', 'spectral musical tension lingers'])
    theme_cache.current(mi)
    path = theme_cache.checkpoint_path(mi)
    previous = path.read_bytes()
    original_replace = theme_cache.os.replace
    def replace(source, target):
        if Path(target) == path:
            raise OSError('Checkpoint write interrupted')
        return original_replace(source, target)
    monkeypatch.setattr(theme_cache.os, 'replace', replace)
    mi.add_memory('person', 'spectral musical tension changes')
    assert_matches_clean_extraction(mi)
    assert path.read_bytes() == previous
    assert not list(path.parent.glob('evidence.pkl.*.tmp'))
    assert_matches_clean_extraction(restart(mi))


@pytest.mark.parametrize('operation', ['force', 'purge_global', 'purge_user'])
def test_explicit_refresh_and_purge_bypass_persisted_rows(tmp_path, monkeypatch, operation):
    import themer.theme_extraction as extraction
    mi = index(tmp_path, ['spectral musical tension grows', 'spectral musical tension lingers'])
    theme_cache.current(mi)
    restored = restart(mi)
    if operation.startswith('purge'):
        attention.purge_theme_cache(restored, 'person' if operation == 'purge_user' else None)
        assert not theme_cache.checkpoint_path(restored).exists()
    calls = []
    original = extraction.candidates
    monkeypatch.setattr(extraction, 'candidates', lambda *args: (calls.append(args[0]), original(*args))[1])
    theme_cache.current(restored, force=operation == 'force')
    assert len(calls) == 2


def test_empty_evidence_checkpoint_is_reused(tmp_path, monkeypatch):
    mi = index(tmp_path, [])
    theme_cache.current(mi)
    monkeypatch.setattr(theme_cache, 'extract_scopes', lambda *args: pytest.fail('empty checkpoint rebuilt'))
    assert attention.get_current_themes(restart(mi)) == []


def test_attention_change_after_lazy_restore_recomputes_compatible_results(tmp_path, monkeypatch):
    mi = index(tmp_path, ['spectral musical tension grows', 'spectral musical tension lingers'])
    theme_cache.current(mi)
    restored = restart(mi)
    theme_cache.current(restored)
    assert theme_cache.state_for(restored).pending_records is not None
    monkeypatch.setattr(config.attention, 'stop_words', config.attention.stop_words | {'spectral'})
    assert_matches_clean_extraction(restored)
    assert 'spectral musical tension' not in attention.get_current_themes(restored)
