"""Resumable streaming import of legacy log JSONL; leaves originals untouched."""
import argparse
import base64
import hashlib
import json
from contextlib import closing
from pathlib import Path

from logger.log_database import connect, initialize_database
from logger.log_store import _payload, write_record, database_path


def import_jsonl(source, database, bot_id):
    source, database = Path(source).resolve(), Path(database)
    source_bytes = source.stat().st_size
    def prefix_hash(size):
        digest = hashlib.sha256()
        with source.open('rb') as stream:
            while size:
                chunk = stream.read(min(8 * 1024 * 1024, size))
                if not chunk:
                    raise ValueError('Source shrank during import')
                digest.update(chunk)
                size -= len(chunk)
        return digest.hexdigest()
    checksum = prefix_hash(source_bytes)
    initialize_database(database)
    with closing(connect(database)) as connection:
        previous = connection.execute('SELECT * FROM log_import_sources WHERE source_path=? ORDER BY import_id DESC LIMIT 1', (str(source),)).fetchone()
        if previous and previous['source_bytes'] <= source_bytes and prefix_hash(previous['source_bytes']) == previous['source_sha256']:
            # Verify an append-only extension, then retain its source identity
            # and cursor instead of re-importing all historical records.
            connection.execute('UPDATE log_import_sources SET source_sha256=?,source_bytes=? WHERE import_id=?',
                               (checksum,source_bytes,previous['import_id']))
        connection.execute('INSERT OR IGNORE INTO log_import_sources(bot_id,source_path,source_kind,source_sha256,source_bytes,status) VALUES(?,?,?,?,?,?)',
                           (bot_id,str(source),'jsonl',checksum,source_bytes,'started'))
        record = connection.execute('SELECT * FROM log_import_sources WHERE source_path=? AND source_sha256=?', (str(source), checksum)).fetchone()
        position, count, rejected = record['last_position'], record['imported_records'], record['rejected_records']
        source_kind = 'api' if source.name.lower().startswith('api_calls') else 'runtime'
        with source.open('rb') as stream:
            stream.seek(position)
            while True:
                connection.execute('BEGIN IMMEDIATE')
                consumed = 0
                try:
                    for _ in range(64):
                        start = stream.tell()
                        raw = stream.readline(max(0,source_bytes-stream.tell())) if stream.tell() < source_bytes else b''
                        if not raw:
                            break
                        consumed += 1
                        try:
                            data = json.loads(raw)
                            if not isinstance(data, dict):
                                raise ValueError('Expected JSON object')
                            connection.execute('SAVEPOINT imported_record')
                            event_id = write_record(connection, bot_id, data, source_kind)
                            connection.execute('RELEASE imported_record')
                            connection.execute('INSERT INTO log_import_records(import_id,source_position,event_id) VALUES(?,?,?)',
                                               (record['import_id'], start, event_id))
                            count += 1
                        except Exception as error:
                            # Failed normalization must not lose the original bytes.
                            try:
                                connection.execute('ROLLBACK TO imported_record')
                                connection.execute('RELEASE imported_record')
                            except Exception:
                                pass
                            payload = _payload(connection, {'raw_base64':base64.b64encode(raw).decode('ascii')})
                            connection.execute('INSERT INTO log_import_records(import_id,source_position,error_message,raw_payload_id) VALUES(?,?,?,?)',
                                               (record['import_id'], start, str(error), payload))
                            rejected += 1
                    connection.execute('UPDATE log_import_sources SET last_position=?,imported_records=?,rejected_records=?,status=? WHERE import_id=?',
                                       (stream.tell(),count,rejected,'complete' if not consumed else 'started',record['import_id']))
                    connection.execute('COMMIT')
                except BaseException:
                    connection.execute('ROLLBACK')
                    raise
                if not consumed:
                    break
    return dict(source=str(source), imported=count, rejected=rejected)


def retry_rejections(database, bot_id):
    """Retry preserved valid JSON after a normalization fix; retain bad bytes."""
    repaired = 0
    with closing(connect(database)) as connection:
        records = connection.execute('SELECT r.*,s.source_path FROM log_import_records r JOIN log_import_sources s USING(import_id) WHERE r.error_message IS NOT NULL').fetchall()
        for record in records:
            connection.execute('BEGIN IMMEDIATE')
            try:
                payload = connection.execute('SELECT content FROM log_payloads WHERE payload_id=?', (record['raw_payload_id'],)).fetchone()[0]
                data = json.loads(base64.b64decode(json.loads(payload)['raw_base64']))
                if not isinstance(data, dict):
                    raise ValueError('Expected object')
                source = 'api' if Path(record['source_path']).name.lower().startswith('api_calls') else 'runtime'
                event_id = write_record(connection, bot_id, data, source)
                connection.execute('UPDATE log_import_records SET event_id=?,error_message=NULL WHERE import_id=? AND source_position=?',
                                   (event_id,record['import_id'],record['source_position']))
                connection.execute('UPDATE log_import_sources SET imported_records=imported_records+1,rejected_records=rejected_records-1 WHERE import_id=?', (record['import_id'],))
                connection.execute('COMMIT')
                repaired += 1
            except Exception:
                connection.execute('ROLLBACK')
    return repaired


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--cache', type=Path, default=Path('cache'))
    parser.add_argument('--bot')
    parser.add_argument('--retry-rejections', action='store_true')
    args = parser.parse_args()
    retried = set()
    for source in sorted(args.cache.glob('*/logs/*.jsonl')):
        if '_backup' in source.stem or (args.bot and source.parent.parent.name != args.bot):
            continue
        bot_id = source.parent.parent.name
        path = database_path(bot_id)
        if args.retry_rejections:
            if path.is_file() and bot_id not in retried:
                retried.add(bot_id)
                initialize_database(path)
                repaired = retry_rejections(path,bot_id)
                with closing(connect(path)) as connection:
                    counts = connection.execute('SELECT sum(imported_records),sum(rejected_records) FROM log_import_sources').fetchone()
                    connection.execute('BEGIN IMMEDIATE')
                    write_record(connection,bot_id,dict(event='log_import_summary',
                        level='WARNING' if counts[1] else 'INFO',
                        message=f'Imported {counts[0]} historical records; {counts[1]} rejected originals preserved.',
                        imported_records=counts[0],rejected_records=counts[1]),'runtime')
                    connection.execute('COMMIT')
                print(dict(bot=bot_id,repaired=repaired,imported=counts[0],rejected=counts[1]), flush=True)
        else:
            print(import_jsonl(source, path, bot_id), flush=True)
