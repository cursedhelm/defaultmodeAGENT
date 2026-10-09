"""Summarize migration provenance without reading private payload contents."""
import sqlite3
from collections import Counter
from pathlib import Path


root = Path(__file__).resolve().parents[1]
rows = []
errors = Counter()
for path in sorted((root / 'cache').glob('*/logs/*.db')):
    with sqlite3.connect(path) as connection:
        try:
            sources = connection.execute('SELECT imported_records,rejected_records,source_bytes,status FROM log_import_sources').fetchall()
        except sqlite3.OperationalError:
            continue
        if not sources:
            continue
        counts = [sum(r[index] for r in sources) for index in range(3)]
        rows.append((path.parent.parent.name, *counts, all(r[3]=='complete' for r in sources)))
        for reason, count in connection.execute('SELECT error_message,count(*) FROM log_import_records WHERE error_message IS NOT NULL GROUP BY error_message'):
            errors[reason.split(':')[0][:120]] += count
lines = ['# SQL log migration report', '',
         'Primary per-agent JSONL archives were streamed into per-agent SQL. Backup copies were excluded; original files remain untouched. Valid records rejected during normalization were retried. Rejected original bytes remain as base64 payloads linked from log_import_records.', '',
         '| Agent | Imported records | Rejected originals preserved | Source MiB | Complete |',
         '| --- | ---: | ---: | ---: | --- |']
for bot, imported, rejected, size, complete in rows:
    lines.append(f'| {bot} | {imported:,} | {rejected:,} | {size/1048576:.1f} | {complete} |')
lines += ['', f'Total imported: {sum(r[1] for r in rows):,}; rejected originals preserved: {sum(r[2] for r in rows):,}.', '',
          '## Rejection categories', '']
lines += [f'- {reason}: {count:,}' for reason,count in errors.most_common()]
(root/'docs/log_migration_report.md').write_text('\n'.join(lines)+'\n', encoding='utf-8')
print('Agents:',len(rows),'Imported:',sum(r[1] for r in rows),'Rejected:',sum(r[2] for r in rows))
print(errors)
