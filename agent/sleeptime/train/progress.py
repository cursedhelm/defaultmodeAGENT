"""progress.json and metrics.jsonl: the contract the CLI, TUI and web Sleep views read."""
from __future__ import annotations

import json
import os
import time
from pathlib import Path


def write_progress(out: Path, **values) -> None:
    """Atomic; retried briefly if a reader holds the file open (Windows)."""
    values['updated'] = time.time()
    temporary = out / 'progress.json.tmp'
    temporary.write_text(json.dumps(values), encoding='utf-8')
    for _ in range(20):
        try:
            os.replace(temporary, out / 'progress.json')
            return
        except PermissionError:
            time.sleep(0.05)


def append_metrics(out: Path, entry: dict) -> None:
    with (out / 'metrics.jsonl').open('a', encoding='utf-8') as f:
        f.write(json.dumps(entry) + '\n')
