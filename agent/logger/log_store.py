"""Per-agent SQL logging, bounded batched writes and bounded read queries."""
import atexit
import hashlib
import json
import queue
import sys
import threading
import uuid
from concurrent.futures import Future
from contextlib import closing
from datetime import datetime, timezone
from pathlib import Path

from logger.log_database import connect, initialize_database


def utc_now():
    return datetime.now(timezone.utc).isoformat()


def canonical_bot_id(connection, bot_id):
    # Windows folders are case-insensitive; keep imported/configured aliases
    # attached to one logical agent without weakening isolation across agents.
    first = connection.execute('SELECT bot_id FROM log_events ORDER BY id LIMIT 1').fetchone()
    return first[0] if first and first[0].casefold() == bot_id.casefold() else bot_id


def database_path(bot_id, settings=None):
    if settings is None:
        from bot_config import config
        settings = config.logging
    return Path(settings.base_log_dir or 'cache') / bot_id / 'logs' / settings.db_pattern.format(bot_id=bot_id)


def _json(value):
    return json.dumps(value, ensure_ascii=False, default=str)


def _insert(connection, table, values):
    columns = ','.join(values)
    return connection.execute(f"INSERT INTO {table} ({columns}) VALUES ({','.join('?' for _ in values)})", list(values.values()))


def _payload(connection, value):
    if value is None:
        return None
    content = value if isinstance(value, str) else _json(value)
    kind = 'text/plain' if isinstance(value, str) else 'application/json'
    encoded = content.encode('utf-8')
    digest = hashlib.sha256(encoded).hexdigest()
    connection.execute('INSERT OR IGNORE INTO log_payloads(sha256,media_type,byte_count,content) VALUES(?,?,?,?)',
                       (digest, kind, len(encoded), content))
    return connection.execute('SELECT payload_id FROM log_payloads WHERE sha256=? AND media_type=? AND encoding=?',
                              (digest, kind, 'utf-8')).fetchone()[0]


CONTENT_FIELDS = {'system_prompt', 'supplemental_system_context', 'user_content', 'user_message',
                  'ai_response', 'ai_output', 'response', 'raw_response', 'reply_to', 'memory_text',
                  'seed_memory', 'generated_thought', 'thought_response', 'reflection', 'orphaned_memory',
                  'formatted_orphan', 'memory_context', 'conversation_context', 'themes', 'provider_response',
                  'files_processed', 'disconnected_memories', 'thinned', 'scores', 'owners', 'executions'}


def write_record(connection, bot_id, data, source):
    event_id = str(uuid.uuid4())
    event = data.get('event') or ('api_call' if source == 'api' else 'diagnostic')
    original = data.get('timestamp')
    try:
        timestamp = datetime.fromisoformat(original) if original else datetime.now(timezone.utc)
        timestamp = timestamp.astimezone(timezone.utc).isoformat()
    except (ValueError, TypeError):
        timestamp = utc_now()
    payloads = {key: _payload(connection, value) for key, value in data.items()
                if value is not None and (key in CONTENT_FIELDS or isinstance(value, (dict, list)) or (isinstance(value, str) and len(value) > 2048))}
    common = {'event', 'timestamp', 'user_id', 'user_name', 'channel', 'channel_id', 'level', 'message', 'error',
              'error_type', 'request_id', 'component', 'bot_id'}
    attributes = {key: value for key, value in data.items() if key not in common and key not in payloads}
    if data.get('bot_id') is not None and str(data['bot_id']) != bot_id:
        attributes['platform_bot_id'] = data['bot_id']
    _insert(connection, 'log_events', dict(event_id=event_id, bot_id=bot_id,
        occurred_at_utc=timestamp, recorded_at_utc=utc_now(), source_timestamp=original,
        source=source, component=data.get('component') or ('api' if source == 'api' else event.split('_')[0]),
        event_type=event, level=data.get('level', 'ERROR' if data.get('error') else 'INFO'),
        user_id=str(data['user_id']) if data.get('user_id') is not None else None, user_name=data.get('user_name'),
        channel_id=str(data['channel_id']) if data.get('channel_id') is not None else None,
        channel_name=data.get('channel'), request_id=data.get('request_id'),
        message=data.get('message') if 'message' not in payloads else None,
        error_type=data.get('error_type'), error_message=str(data['error']) if data.get('error') else None,
        attributes_json=_json(attributes)))
    for key, payload_id in payloads.items():
        representation = ('model_input' if key in {'system_prompt','supplemental_system_context','user_content'}
                          else 'full_source' if key in {'user_message','memory_text','seed_memory','reply_to'}
                          else 'output' if key in {'ai_output','ai_response','response','generated_thought','thought_response','reflection'}
                          else 'structured' if isinstance(data[key], (dict, list)) else 'context')
        _insert(connection, 'log_event_payloads', dict(event_id=event_id, field_name=key,
                                                     representation=representation, payload_id=payload_id))
    request_id = None
    if source == 'api':
        request_id = data.get('request_id') or str(uuid.uuid4())
        provider = data.get('provider_response') or {}
        if not isinstance(provider, dict):
            provider = {}
        usage = provider.get('usage') or {}
        sampling = data.get('sampling') or {}
        effective = (provider.get('provider_metadata') or {}).get('effective_parameters')
        applied_sampling = effective if isinstance(effective, dict) else sampling
        _insert(connection, 'log_api_calls', dict(request_id=request_id, event_id=event_id, bot_id=bot_id,
            conversation_id=str(data['conversation_id']) if data.get('conversation_id') is not None else None,
            provider=data.get('api_type', 'unknown'), model=data.get('model') or 'unknown',
            status=data.get('status', 'succeeded'), started_at_utc=data.get('started_at'), ended_at_utc=timestamp,
            duration_ms=data.get('duration_ms'), temperature=applied_sampling.get('temperature'), top_p=applied_sampling.get('top_p'),
            sampling_json=_json(sampling), estimated_input_tokens=data.get('input_tokens'),
            estimated_output_tokens=data.get('output_tokens'), provider_input_tokens=usage.get('input_tokens'),
            provider_output_tokens=usage.get('output_tokens'), provider_total_tokens=usage.get('total_tokens'),
            provider_reasoning_tokens=usage.get('reasoning_tokens'), provider_cached_tokens=usage.get('cached_tokens'),
            finish_reason=provider.get('finish_reason'), error_type=data.get('error_type'), error_message=data.get('error'),
            output_payload_id=payloads.get('ai_output'), reasoning_payload_id=_payload(connection, provider.get('reasoning')),
            provider_metadata_json=_json(provider.get('provider_metadata') or {})))
        connection.execute('UPDATE log_events SET request_id=? WHERE event_id=?', (request_id, event_id))
        for sequence, key in enumerate(('system_prompt', 'supplemental_system_context', 'user_content')):
            if payloads.get(key) is not None:
                _insert(connection, 'log_api_messages', dict(request_id=request_id, sequence=sequence,
                    role='user' if key == 'user_content' else 'system', field_name=key,
                    representation='model_input', payload_id=payloads[key]))
        for call in provider.get('tool_calls') or []:
            _insert(connection, 'log_tool_calls', dict(tool_execution_id=str(uuid.uuid4()), request_id=request_id,
                event_id=event_id, provider_call_id=call.get('provider_call_id'), tool_call_id=call.get('id'),
                tool_name=call.get('name', 'unknown'), status='reported', arguments_payload_id=_payload(connection, call.get('arguments'))))
    if event in {'chat_interaction', 'file_analysis', 'spike_fired'}:
        _insert(connection, 'log_interactions', dict(event_id=event_id,
            user_message_payload_id=payloads.get('user_message'), delivered_response_payload_id=payloads.get('ai_response', payloads.get('response')),
            reply_payload_id=payloads.get('reply_to'), files_payload_id=payloads.get('files_processed'), delivery_status='delivered'))
    if event.startswith(('dmn_', 'spike_')) or event == 'thought_generation':
        mapping = {'amygdala_response':'amygdala_response', 'temperature':'temperature','tension':'tension',
                   'location':'location','target_score':'target_score','score':'target_score','threshold':'threshold',
                   'surfaces_evaluated':'surfaces_evaluated','viable_count':'viable_count','memory_count':'memory_count',
                   'conversation_msgs':'conversation_messages','related_memories_count':'related_memories_count',
                   'similar_memories_count':'similar_memories_count','combination_threshold':'combination_threshold',
                   'action':'action','status':'action_status','prior_attempts':'prior_attempts','grounded':'grounded',
                   'release_recommended':'release_recommended'}
        detail = {column: data[key] for key, column in mapping.items()
                  if key in data and not isinstance(data[key], (dict,list))}
        _insert(connection, 'log_cognition', dict(event_id=event_id, kind=event, action_event_id=data.get('event_id'),
            seed_payload_id=payloads.get('seed_memory', payloads.get('orphaned_memory')),
            thought_payload_id=payloads.get('generated_thought', payloads.get('thought_response', payloads.get('reflection'))), **detail))
    if event in {'add_memory','clear_user_memories','dmn_memory_cleanup','dmn_neighbour_thinning'}:
        _insert(connection, 'log_memory_operations', dict(event_id=event_id, operation=event,
            user_id=str(data['user_id']) if data.get('user_id') is not None else None, affected_count=data.get('removed'),
            memory_payload_id=payloads.get('memory_text'), changes_payload_id=payloads.get('thinned', payloads.get('disconnected_memories'))))
    for media in data.get('media') or []:
        _insert(connection, 'log_media', dict(event_id=event_id, request_id=request_id,
            kind=media.get('kind', 'unknown'), filename=media.get('filename'), mime_type=media.get('mime_type'),
            source_uri=media.get('source_uri'), byte_count=media.get('byte_count'), sha256=media.get('sha256'),
            capture_status=media.get('capture_status', 'metadata_only'), metadata_json=_json(media.get('metadata', {}))))
    return event_id


class SQLLogStore:
    def __init__(self, path, bot_id):
        self.path, self.bot_id = Path(path), bot_id
        initialize_database(self.path)
        with closing(connect(self.path)) as connection:
            self.bot_id = canonical_bot_id(connection, bot_id)
        self.queue = queue.Queue(maxsize=2048)
        self.closed = False
        self.lock = threading.Lock()
        self.thread = threading.Thread(target=self._run, daemon=True, name=f'logs.sql.{bot_id}')
        self.thread.start()

    def submit(self, data, source='runtime'):
        snapshot = json.loads(_json(data))
        future = Future()
        with self.lock:
            if self.closed:
                raise RuntimeError('SQL log writer is closed')
            self.queue.put((snapshot, source, future), timeout=5)
        return future

    def _run(self):
        with closing(connect(self.path)) as connection:
            while True:
                first = self.queue.get()
                if first is None:
                    self.queue.task_done()
                    break
                batch = [first]
                while len(batch) < 64:
                    try:
                        item = self.queue.get_nowait()
                    except queue.Empty:
                        break
                    if item is None:
                        self.queue.task_done()
                        self.queue.put(None)
                        break
                    batch.append(item)
                for _, _, future in batch:
                    future.set_running_or_notify_cancel()
                try:
                    connection.execute('BEGIN IMMEDIATE')
                    results = [write_record(connection, self.bot_id, data, source) for data, source, _ in batch]
                    connection.execute('COMMIT')
                except BaseException as error:
                    if connection.in_transaction:
                        connection.execute('ROLLBACK')
                    print(f'SQL logging failed ({self.path}): {error}', file=sys.stderr)
                    for _, _, future in batch:
                        if not future.cancelled():
                            future.set_exception(error)
                else:
                    for (_, _, future), result in zip(batch, results):
                        if not future.cancelled():
                            future.set_result(result)
                finally:
                    for _ in batch:
                        self.queue.task_done()

    def flush(self):
        self.queue.join()

    def shutdown(self):
        with self.lock:
            if self.closed:
                return
            self.closed = True
            self.queue.put(None)
        self.thread.join()


_stores = {}
_stores_lock = threading.Lock()


def get_store(bot_id='default', path=None):
    path = Path(path or database_path(bot_id)).resolve()
    with _stores_lock:
        if path not in _stores:
            _stores[path] = SQLLogStore(path, bot_id)
        elif _stores[path].bot_id.casefold() != bot_id.casefold():
            raise ValueError('A per-agent log database cannot be shared by different bot IDs')
        return _stores[path]


def shutdown_stores():
    for store in list(_stores.values()):
        store.shutdown()


atexit.register(shutdown_stores)


def query_records(path, bot_id, *, after_id=None, before_id=None, source='all',
                  search='', limit=300, include_payloads=False, event_type=None,
                  user_id=None, start_time=None, end_time=None, event_number=None):
    if not Path(path).is_file():
        return []
    if source not in {'all','bot','api'}:
        raise ValueError('Unknown log source')
    clauses, parameters = ['bot_id=?'], [bot_id]
    for field, operator, value in [('id','>',after_id),('id','<',before_id),('event_type','=',event_type),
                                  ('user_id','=',user_id),('occurred_at_utc','>=',start_time),('occurred_at_utc','<=',end_time),
                                  ('id','=',event_number)]:
        if value is not None:
            clauses.append(f'{field}{operator}?')
            parameters.append(value)
    if source != 'all':
        clauses.append("(source='api' OR component='inference')" if source == 'api'
                       else "(source<>'api' AND component<>'inference')")
    if search:
        clauses.append("(message LIKE ? ESCAPE '\\' OR event_type LIKE ? ESCAPE '\\' OR attributes_json LIKE ? ESCAPE '\\')")
        term = '%' + search.replace('\\','\\\\').replace('%','\\%').replace('_','\\_') + '%'
        parameters += [term] * 3
    direction = 'ASC' if after_id is not None else 'DESC'
    parameters.append(max(1, min(1000, limit)))
    with closing(connect(path)) as connection:
        connection.execute('PRAGMA query_only=ON')
        parameters[0] = canonical_bot_id(connection, bot_id)
        rows = [dict(row) for row in connection.execute(
            f"SELECT * FROM log_events WHERE {' AND '.join(clauses)} ORDER BY id {direction} LIMIT ?", parameters)]
        for row in rows:
            data = json.loads(row.pop('attributes_json'))
            data.update({k:v for k,v in row.items() if v is not None})
            data['event'] = row['event_type']
            data['timestamp'] = row['occurred_at_utc']
            if include_payloads:
                for payload in connection.execute('SELECT r.field_name,p.content,p.media_type FROM log_event_payloads r JOIN log_payloads p USING(payload_id) WHERE event_id=?', (row['event_id'],)):
                    data[payload['field_name']] = json.loads(payload['content']) if payload['media_type']=='application/json' else payload['content']
            row.clear()
            row.update(data)
        return rows
