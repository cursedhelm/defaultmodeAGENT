# Visualization cache

All new Viz-owned files live under `cache/<agent>/viz/`:

```text
viz/
  live.json                 # Running Discord endpoint; removed on clean shutdown
  graph.pkl                 # One disposable offline graph, including its sparse matrix
  projections/
    <fingerprint>.npz       # Coordinates, magnitudes, IDs and metadata in one archive
  legacy/                   # Optional archive of the old cache layout
```

The live memory snapshot is sent over a local socket, not written to `live.json`.
TUI-hosted agents expose their snapshots in process memory. Only offline-derived
graphs are persisted; graph replacement is atomic. Projection writes are atomic
and retain the newest entries within both `BotConfig.viz.projection_cache_entries`
(default 8) and `projection_cache_max_mb` (default 64). These settings also appear
in the TUI Visualization configuration section. A cache miss rebuilds from the
source; these files are not authoritative memory.

Old graph pairs and coordinate archives remain readable and are converted on
use. Run `python tools/migrate_viz_cache.py` to move old `viz_cache/` directories
into `viz/legacy/`. This is a reversible move, not a deletion. Re-running it does
not overwrite an existing archive. Old endpoint filenames remain readable while
older bot processes are running. On startup, the new live server creates
`viz/live.json` and moves old endpoint records into the legacy directory. Archived
endpoint records alone do not advertise an agent as running.

Restart the TUI and agent processes after upgrading so all writers use this
layout. Theme extraction files stay under `themes/`; the canonical memory stays
under `memory_index/`. Viz only reads those sources.
