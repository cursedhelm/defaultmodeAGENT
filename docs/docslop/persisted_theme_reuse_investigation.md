# Persisted theme reuse investigation

Scope: theme persistence and restart reuse only. Runtime code and live caches
were not changed. Experiments used temporary directories and read-only corpus
samples.

## What is persisted today

`agent/themer/theme_cache.py` writes a label list to `themes.pkl` and a JSON
metadata file containing extractor version, source fingerprint, timestamp,
support, strength and delta. It writes one pair for global themes and one pair
per owner. These files contain **derived results**, not the evidence needed to
update those results incrementally.

`ThemeState.document_cache` and `ThemeState.aggregates` exist only in memory.
They retain per-memory phrase contributions, scope membership, distinct-body
counts and accumulated evidence. A fresh `ThemeState` initializes both as empty.

`current()` loads only the global metadata and uses its rows as the previous
strengths for delta calculations. It does not use a matching persisted source
fingerprint to restore results, nor load owner rows as a complete runtime cache.
It always calls `extract_scopes()` on the first use. This agrees with
`docs/themes.md`; the Discord startup comment describing an existing pickle as
a no-op is inaccurate.

## Check of the current LOOP files

A read-only check loaded a stable memory snapshot containing **41,649 memories**
and compared its fingerprint with the global and 28 owner metadata files:

- All 29 files use extractor version 2 and the same saved generation timestamp.
- All 29 fingerprints differ from the current source fingerprint.
- Memory loading took 0.588 seconds, fingerprinting 0.620 seconds and reading the
  metadata 0.119 seconds in this sample.
- The memory snapshot was saved at 00:43:03 on 22 October 2026; the theme metadata
  was last saved at 00:33:07. The result describes that observation, not an
  invariant about future cache contents.

The saved results are therefore stale. A correct result-only restore would
reject them on this restart, even after adding a persisted-cache fast path.

## Isolated reproduction

The reproduction uses four distinct memories and two owners. It counts phrase
candidate computation, rather than relying on small timing differences.

| Scenario | Documents whose phrases are recomputed |
| --- | ---: |
| Initial extraction | 4 |
| Unchanged restart, current implementation | 4 |
| Prototype restoring validated result rows, unchanged source | 0 |
| First new memory after restoring rows only | 5 |
| Next new memory, once evidence is warm | 1 |
| Prototype restoring evidence, then adding a new memory | 1 |

Restored-evidence results matched a clean extraction. Loading labels alone
avoids work only while the source remains unchanged; it moves the cold
evidence build to the first mutation. A saved evidence baseline can be updated
against a changed source using the extractor's existing per-record comparisons.

Reproduction: `scratch/diagnostics/investigate_theme_reuse.py`. Its output is
`scratch/diagnostics/theme_reuse_reproduction.json`.

## Checkpoint cost experiment

A second experiment selected 256 evenly distributed active memories from the
real corpus, preserving their surviving postings and owner associations. All
checkpoint writes used a temporary directory. This is a sample benchmark, not
a full-corpus startup measurement or a basis for a linear size projection.

| Approach | Checkpoint size | Save | Load | Reconstruct evidence | Update one new memory |
| --- | ---: | ---: | ---: | ---: | ---: |
| All in-memory evidence structures | 6.59 MB | 0.235 s | 0.276 s | Included in load | 0.031 s |
| Per-memory evidence records only | 2.67 MB | 0.019 s | 0.035 s | 0.184 s | 0.033 s |

The sampled source snapshot was 1.03 MB. Cold extraction took 0.421 seconds;
an independent clean rebuild took 0.432 seconds. Both persisted approaches
produced the same updated rows as the clean rebuild.

Dumping every internal map adds substantial duplicate indexing to the checkpoint.
The compact prototype saves the existing `records` table once and reconstructs
the document cache, scope counts and evidence indexes from those contributions.
It avoids regenerating phrases. It still incurs reconstruction and ranking work;
it does not make changed-source reads constant-time.

Benchmark: `scratch/diagnostics/benchmark_theme_checkpoint.py`. Its output is
`scratch/diagnostics/theme_checkpoint_benchmark.json`.

## Recommended theme-only implementation

Persist an atomic, versioned checkpoint containing result rows and per-memory
evidence records. Treat the existing label files as compatibility outputs.

On restart, validate the checkpoint schema and extractor version. A matching
source/settings fingerprint permits immediate restoration of global and owner
rows. For changed source data, restore a compatible evidence baseline and run
the existing incremental comparisons before exposing fresh results. Legacy,
corrupt or incompatible checkpoints fall back to the normal rebuild. Keep owner
scope isolation, explicit refresh and source-reload behavior intact.

Before adopting it, measure checkpoint cost on the full corpus and verify
restart updates after additions, posting decay, deletion, compaction and attention
setting changes. The sample establishes feasibility and correctness for the
tested update, not full-scale performance. The ten existing theme tests passed;
the experiments did not modify production behavior.

## Implementation follow-up

The theme runtime now writes `themes/evidence.pkl` using streaming pickle
protocol 5, flush/fsync and atomic replacement. It validates checkpoint and
extractor versions, attention settings and stored data structure. Matching source
fingerprints restore all theme rows immediately; contribution indexes are
rehydrated only when an update needs them. Changed sources use the persisted
records as an incremental baseline. Legacy or invalid evidence falls back to
extraction, and explicit purge removes the checkpoint.

Verification covered restart reuse, empty caches, owner scopes and deltas,
additions, posting decay, deletion, compaction, external reload, attention changes,
corruption/version mismatches, explicit refresh/purge and interrupted writes.
The theme, adjacent memory and Viz checks produced 53 passes. One Viz auto-load
test was excluded after its failure was reproduced against the original theme
modules; its source selection is independent of this checkpoint change.

The production-code benchmark on 4,096 real memories measured 8.62 seconds for
cold build/persistence and 0.93 seconds for an unchanged restart, with zero
extractions or evidence hydrations on the latter. A changed restart with one new
memory took 5.33 seconds and recomputed phrases for just that memory. The
checkpoint was 42.3 MB. The attempted full-corpus benchmark did not pass its
memory preflight: approximately 2 GB of free system commit was available, below
the 12 GB headroom reserved for another full cold extraction. Full-corpus timing
remains unverified. No live agent was restarted or its cache files modified by
these checks.
