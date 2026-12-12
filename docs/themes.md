# Themes from the surviving memory index

Themes are computed locally from the corpus and its current term associations.
There are no model, embedding, or network calls in extraction. Memory text is
unchanged; this is a derived view used by attention, prompts, reading, and SPIKE.

## What gives a theme strength

Readable two- and three-word labels come from original memory bodies. Generated
interaction/reflection headers are stripped. Phrases can bridge grammatical
stopwords within a short window, but cannot jump intervening topic words or
sentence boundaries. Unicode words are retained.

Every phrase term must still have a posting connecting it to the supporting
memory. A memory's contribution is the smallest surviving/original term-frequency
ratio among those terms, capped at one. Partial decay therefore lowers support
strength; losing a required term removes that memory's contribution.

Each distinct body supplies at most one vote. Repetition within a memory and
exact duplicate bodies do not inflate support. Related topics may share words;
nested labels are collapsed, with a ranking preference for specific three-word
labels. Strength describes associative support, not semantic understanding or
truth. Near-duplicate generated reflections can still reinforce a topic.

`attention.default_min_occ` now sets the distinct-body support target (default
8). Small scopes use `min(target, max(2, ceil(sqrt(distinct connected bodies))))`.
Startup and subsequent extraction use the same rule. `default_top_n` caps the
number of selected labels (default 32). Global themes consider the full index;
user themes use the same evidence restricted to that owner's memories.

## Freshness and isolation

Each memory-index instance owns its derived cache. Additions, save requests used
by DMN decay/thinning, compaction, explicit saves, and disk reloads advance its
source revision. Background refreshes observe external file changes before
accepting a cached revision. Attention settings are also part of the cache key.

An unchanged revision lets background maintenance skip scanning the corpus. On a
change, extraction snapshots text, owners, and postings together under the index
lock. Unchanged memory contributions are reused; changed contributions update
the evidence aggregates. A source fingerprint prevents needless work when a
revision advanced without changing content. Background extraction runs off the
event loop; chat, reading and SPIKE consumers use published rows.

Connected CLI, web/TUI and Discord runtimes read the last completed snapshot.
Reads never refresh, hydrate evidence, fingerprint memory, or wait for the
evidence-construction lock. Global and user prompt themes come from one published
snapshot. A runtime-owned background task refreshes at most once every
`attention.theme_refresh_seconds` (default 300 seconds), coalescing intervening
changes. It runs even when periodic DMN generation is disabled.

The task uses existing background admission and pauses at batch boundaries while
foreground turns, inference, other background episodes, or processing pauses take
priority. `theme_work_batch_size` (128) controls evidence work between checks;
`theme_poll_seconds` (0.1) controls priority polling. Snapshot copying, individual
memory processing and OS file operations are bounded by their own operation size;
the worker is cooperative, rather than forcibly preempted. It publishes complete
results under a short lock, retaining the previous snapshot on refresh failure.
Startup reads only compact global/user metadata; a missing snapshot supplies no
themes until the first background build completes. Shutdown joins owned work.

The existing `refresh_interval_hours` setting remains only for expiry metadata.
Explicit refresh hooks and standalone indexes without a runtime retain synchronous
refresh behavior. Purging clears published rows and supersedes any in-flight
refresh before removing its evidence, so it cannot republish the purged snapshot.

Each agent also keeps a versioned `themes/evidence.pkl` checkpoint with its
theme rows and per-memory contribution records. It uses the existing atomic
pickle pattern: stream to a temporary file, flush and sync it, then replace the
previous checkpoint. Runtime refreshes save the small result files after each
publication, but write evidence at most once per `theme_checkpoint_seconds`
(default 1800 seconds). An existing evidence checkpoint starts that interval when
loaded. Explicit refreshes and standalone indexes checkpoint immediately. Shutdown
does not force another large checkpoint; compact results remain usable even when
evidence is older. Missing, corrupt or incompatible evidence falls back to ordinary
extraction in the background. Attention settings and extractor/checkpoint versions
must match before loading a checkpoint.

On runtime restart, compact metadata restores global and matching owner rows
without opening the large evidence checkpoint. Background maintenance compares
the source fingerprint, loading saved contributions only when a change requires
them. The larger in-memory evidence indexes are rebuilt lazily from contributions.
If memory changed before restart, the saved evidence provides a baseline for the
incremental extractor while interactions continue using compact saved results.
Explicit force refresh bypasses persisted rows, and purging either global or
owner themes removes the combined evidence checkpoint too.

The familiar per-agent `themes.pkl` files still contain lists of labels for
existing readers. Their metadata includes extractor version, source signature,
distinct support, strength, and strength change from the previous extraction.
The previous global and owner rows are retained in the evidence checkpoint for
strength comparisons across restarts. Legacy metadata supplies only the global
baseline until the first evidence checkpoint is created. No inference trigger is
wired to these values yet.

Live theme snapshots require the particular memory index and do not refresh,
read files, or write anything. They expose background refresh activity and the
last refresh error. Prompt rendering and attention use the same published state.
Attention cooldowns are isolated by index and user as well.

## Cost and limits

On the existing LOOP corpus (41,374 memories, approximately 120 MB of text), a
local extraction benchmark took about 75 seconds cold and 6.2 seconds after a
posting change using retained evidence. These measurements exclude persistence
and source-fingerprint overhead and depend on machine load. Unchanged runtime
lookups use the revision cache. These earlier measurements predate evidence
checkpoint persistence.

An isolated 4,096-memory sample of the LOOP corpus took 8.62 seconds for the
first build including checkpoint persistence, and 0.93 seconds for an unchanged
restart with no extraction. A changed restart with one added memory took 5.33
seconds, including restoring the evidence indexes and saving the updated
checkpoint; only the new memory's phrases were recomputed. The checkpoint was
42.3 MB. These timings are sample measurements, not full-corpus guarantees. The
full-corpus benchmark was not run because the active system had only about
2 GB of free commit headroom. A first run without a valid checkpoint still pays
the cold extraction cost.

Full text and posting snapshots still need memory; changed-revision processing
still scans postings and ranks accumulated evidence. This is phrase-based
association tracking, with no synonym inference. It preserves multiple related
interests but does not yet distinguish externally acquired evidence from every
kind of generated reflection or implement project pursuit.
