from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class RecentLogExport:
    """A bounded, complete-line view over the tail of a JSONL log."""

    payload: bytes
    entry_count: int
    source_bytes: int
    truncated: bool


def read_recent_jsonl(path: str | Path, max_bytes: int) -> RecentLogExport:
    """Read at most ``max_bytes`` from a JSONL tail without scanning the file.

    When the window starts inside an older record, that partial record is
    discarded so every returned line remains valid JSONL. The source may be
    concurrently appended; a final non-newline-terminated record is retained
    because both project loggers write each record in one append operation.
    """

    if max_bytes < 1:
        raise ValueError("max_bytes must be positive")

    source = Path(path)
    source_bytes = source.stat().st_size
    if source_bytes == 0:
        return RecentLogExport(b"", 0, 0, False)

    start = max(0, source_bytes - max_bytes)
    with source.open("rb") as handle:
        handle.seek(start)
        payload = handle.read(max_bytes)

    if start:
        boundary = payload.find(b"\n")
        complete_tail = payload[boundary + 1:] if boundary >= 0 else b""
        if not complete_tail.strip():
            notice = json.dumps({
                "event": "oversized_log_entry",
                "source_bytes": source_bytes,
            }, ensure_ascii=False).encode("utf-8") + b"\n"
            if len(notice) > max_bytes:
                notice = b""
            return RecentLogExport(notice, int(bool(notice)), source_bytes, True)
        payload = complete_tail

    entry_count = sum(1 for line in payload.splitlines() if line.strip())
    return RecentLogExport(
        payload=payload,
        entry_count=entry_count,
        source_bytes=source_bytes,
        truncated=start > 0,
    )


def export_sql_logs(path, bot_id, max_bytes, source='all'):
    """Generate an attachment from a bounded SQL query, never a persistent file."""
    from logger.log_store import query_records
    if max_bytes < 1:
        raise ValueError('max_bytes must be positive')
    chunks, size, count, before = [], 0, 0, None
    truncated = False
    # Descending cursor pages cap work even if entries have enormous payloads.
    rows_seen = 0
    while rows_seen < 1000:
        rows = query_records(path, bot_id, before_id=before, source=source, limit=50, include_payloads=True)
        if not rows:
            break
        for row in rows:
            before = row['id']
            rows_seen += 1
            encoded = json.dumps(row, ensure_ascii=False).encode('utf-8') + b'\n'
            if len(encoded) > max_bytes:
                encoded = json.dumps({'id': row['id'], 'event': row['event'],
                                      'notice': 'Payload exceeds attachment limit; retrieve event detail from SQL.'}).encode() + b'\n'
                truncated = True
            if size + len(encoded) > max_bytes:
                truncated = True
                break
            chunks.append(encoded)
            size += len(encoded)
            count += 1
        else:
            if len(rows) < 50:
                break
            continue
        break
    if rows_seen >= 1000:
        truncated = True
    return RecentLogExport(b''.join(reversed(chunks)), count, size, truncated)
