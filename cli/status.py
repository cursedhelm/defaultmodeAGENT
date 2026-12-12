"""One transient status line, correlated to real foreground requests and scoped work."""
from __future__ import annotations

from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass, field
import time
import uuid

from rich.cells import cell_len


LABELS = {
    'loading': 'Loading', 'preparing': 'Preparing', 'reading': 'Reading',
    'remembering': 'Remembering', 'compressing': 'Compressing', 'thinking': 'Thinking',
    'searching': 'Searching', 'updating': 'Updating', 'saving': 'Saving',
    'waiting': 'Waiting', 'retrying': 'Retrying', 'working': 'Working',
}
TOOLS = {
    'todo_list': ('searching', 'todos'), 'todo_set_goal': ('updating', 'goals'),
    'todo_add': ('updating', 'todos'), 'todo_remove': ('updating', 'todos'),
    'todo_clear': ('updating', 'todos'), 'todo_share': ('updating', 'todo sharing'),
    'bookshelf_status': ('reading', 'library'), 'bookshelf_list': ('searching', 'library'),
    'bookshelf_begin': ('updating', 'reading queue'), 'bookshelf_add': ('updating', 'library'),
}
COMMANDS = {
    'provider': ('loading', 'model'), 'model': ('loading', 'model'), 'use': ('loading', 'model'),
    'reconnect': ('loading', 'agent'), 'models': ('searching', 'models'),
    'user': ('loading', 'user'), 'users': ('loading', 'users'),
    'new': ('loading', 'session'), 'resume-session': ('loading', 'session'),
    'attach': ('reading', 'file'), 'save': ('saving', 'file'), 'open': ('preparing', 'file'),
    'config': ('saving', 'settings'), 'set': ('updating', 'settings'),
    'search_memories': ('remembering', ''), 'ask_repo': ('searching', 'repository'),
    'repo_file_chat': ('reading', 'repository'), 'index_repo': ('updating', 'repository'),
    'get_logs': ('reading', 'logs'), 'logs': ('reading', 'logs'),
}
QUIET_COMMANDS = {'stop', 'status', 'queue', 'help', 'doctor', 'recall', 'thinking', 'progress',
                  'verbosity', 'background', 'settings', 'history', 'pwd', 'sessions', 'attachments', 'artifacts'}


@dataclass
class Job:
    id: str
    kind: str
    submitted: float
    sequence: int
    phase: str = 'waiting'
    subject: str = ''
    active: bool = False
    message_id: str | None = None
    submitted_to_room: bool = False
    activities: dict = field(default_factory=dict)


def clean(text):
    return ' '.join(str(text).replace('\x1b', '').split())


def fit(text, width):
    text = clean(text)
    if cell_len(text) <= width:
        return text
    while text and cell_len(text) > max(0, width - 1):
        text = text[:-1]
    return text + ('…' if width else '')


class StatusBar:
    def __init__(self, host, clock=time.monotonic):
        self.host, self.clock = host, clock
        self.jobs = {}
        self.messages = {}
        self.background = {}
        self._sequence = 0
        self._operation = ContextVar(f'cli_status_{id(self)}', default=None)
        self.fault = None
        self.notice = None
        self.stopping = False
        self.stopping_ids = set()
        self._visible = None
        self._visible_since = 0
        self._candidate = None
        self._candidate_since = 0
        self._latest_submission = 0

    @property
    def operation_id(self):
        return self._operation.get()

    def begin(self, kind='command'):
        self._sequence += 1
        job = Job(uuid.uuid4().hex, kind, self.clock(), self._sequence)
        self._latest_submission = job.sequence
        self.jobs[job.id] = job
        self.fault = self.notice = None
        return job

    @contextmanager
    def operation(self, kind='command'):
        job = self.begin(kind)
        token = self._operation.set(job.id)
        try:
            yield job
        except BaseException as error:
            if type(error).__name__ == 'CancelledError':
                self.finish(job, 'cancelled')
            else:
                label = 'Needs input' if isinstance(error, (ValueError, PermissionError)) else 'Action failed'
                if self.host.session is None:
                    label = 'Choose a model'
                elif not self.host.session.runtime.processing_enabled:
                    label = 'Paused · /resume'
                self.finish(job, 'failed', label)
            raise
        finally:
            self._operation.reset(token)
            if job.id in self.jobs and not job.submitted_to_room:
                self.finish(job)
            elif job.id in self.jobs and not self.host.repository.query(
                    'SELECT 1 FROM deliveries WHERE message_id=?', (job.message_id,)):
                self.finish(job, 'failed', 'Reply not queued')

    @contextmanager
    def phase(self, phase, subject=''):
        job = self.jobs.get(self.operation_id)
        if job is None:
            yield lambda: None
            return
        identifier = uuid.uuid4().hex
        self._sequence += 1
        job.activities[identifier] = (self._sequence, phase, clean(subject), None, None)
        job.active = True
        try:
            yield lambda: job.activities.pop(identifier, None)
        finally:
            job.activities.pop(identifier, None)

    def finish(self, job, outcome='succeeded', label=None):
        if job.id not in self.jobs:
            return
        self.jobs.pop(job.id, None)
        if job.message_id:
            self.messages.pop(job.message_id, None)
        if outcome == 'failed' and job.sequence >= self._latest_submission:
            self.fault = label or ('Reply failed' if job.kind == 'message' else 'Action failed')
        elif outcome == 'cancelled' and (self.stopping or job.sequence >= self._latest_submission) and not any(
                item.sequence > job.sequence and item.id not in self.stopping_ids for item in self.jobs.values()):
            self.notice = ('Stopped', self.clock() + self.host.settings.cli.status_completion_seconds)

    def request_stop(self):
        self.stopping_ids = set(self.jobs)
        self.stopping = bool(self.stopping_ids)

    def message(self, event):
        job = self.jobs.get(self.operation_id) or self.begin('message')
        job.kind, job.message_id = 'message', event['id']
        job.submitted_to_room, job.active = True, False
        job.phase, job.subject = 'waiting', ''
        self.messages[event['id']] = job.id

    def sync_deliveries(self):
        if not self.host.environment or not self.messages:
            return
        identifiers = tuple(self.messages)
        rows = self.host.repository.query('SELECT d.message_id,d.status,m.root_id FROM deliveries d '
            'JOIN messages m ON m.id=d.message_id WHERE d.message_id IN (' +
            ','.join('?' for _ in identifiers) + ')', identifiers)
        tasks = getattr(self.host.environment, 'tasks', None)
        live_roots = {task.chat_root for task in tasks if not task.done()} if tasks is not None else None
        for row in rows:
            job = self.jobs.get(self.messages.get(row['message_id']))
            if job is None:
                continue
            state = row['status']
            # A task cancelled before its first instruction cannot run the host's finally
            # block. Observe its actual lifetime instead of displaying a stale queue row.
            if state in {'queued', 'running'} and live_roots is not None and row['root_id'] not in live_roots:
                self.finish(job, 'cancelled' if self.stopping else 'failed', 'Reply interrupted')
                continue
            if state == 'running':
                job.active = True
                job.phase = 'preparing'
            elif state not in {'queued'}:
                self.finish(job, 'failed' if state in {'failed', 'interrupted'} else
                    'cancelled' if state == 'cancelled' else 'succeeded', 'Paused' if state == 'paused' else None)

    def observe(self, event):
        data = event.model_dump() if hasattr(event, 'model_dump') else dict(event)
        context = data.get('context') or {}
        identifier = data['id']
        if context.get('flow', 'foreground') != 'foreground':
            if data['event'] == 'start':
                self.background[identifier] = context.get('flow', '')
            else:
                self.background.pop(identifier, None)
            return
        job_id = self.messages.get(context.get('source_message_id')) or context.get('operation_id')
        job = self.jobs.get(job_id)
        if job is None:
            return
        if data['event'] == 'start':
            self._sequence += 1
            phase, subject = data['phase'], data.get('subject', '')
            if phase == 'tool':
                phase, subject = TOOLS.get(subject, ('working', ''))
            job.activities[identifier] = (self._sequence, phase, clean(subject), data.get('current', data.get('completed')), data.get('total'))
            job.active = True
        else:
            job.activities.pop(identifier, None)

    def inference(self, record):
        event, identifier = record.get('event'), 'inference:' + record.get('request_id', '')
        if not record.get('request_id'):
            return
        if event in {'inference_queued', 'inference_started'}:
            self.observe({'event': 'start', 'id': identifier, 'phase': 'waiting' if event == 'inference_queued' else 'thinking',
                'subject': 'for model' if event == 'inference_queued' else '', 'context': record})
        elif event == 'inference_finished':
            self.observe({'event': 'end', 'id': identifier, 'phase': 'thinking', 'context': record})

    def desired(self):
        self.sync_deliveries()
        jobs = sorted(self.jobs.values(), key=lambda job: (not job.active, job.kind != 'message', job.sequence))
        if self.stopping:
            self.stopping_ids.intersection_update(self.jobs)
            if self.stopping_ids:
                return ('terminal', 'Stopping…', None)
            self.stopping = False
            if not jobs:
                self.notice = ('Stopped', self.clock() + self.host.settings.cli.status_completion_seconds)
        if jobs:
            job = jobs[0]
            phase, subject, completed, total = job.phase, job.subject, None, None
            if job.activities:
                _, phase, subject, completed, total = max(job.activities.values())
            label = LABELS.get(phase, 'Working') + ((' ' + subject) if subject else '') + '…'
            if total and completed is not None:
                label += f' · {completed}/{total}'
            return (job.id, label, job)
        if self.fault:
            return ('terminal', self.fault, None)
        if self.notice and self.notice[1] > self.clock():
            return ('terminal', self.notice[0], None)
        if self.host.session is None:
            return ('base', 'Choose a model · /use', None)
        runtime = self.host.session.runtime
        if not runtime.processing_enabled:
            return ('base', 'Paused · /resume', None)
        label = 'Ready'
        if self.host.settings.cli.show_background_activity and self.background:
            flows = tuple(self.background.values())
            label += ' · reading' if any('Reading' in flow or 'reader' in flow for flow in flows) else ' · reflecting'
        return ('base', label, None)

    def render(self, width=80):
        if not self.host.settings.cli.show_progress:
            return ''
        desired = self.desired()
        key, now = desired[:2], self.clock()
        terminal = desired[2] is None
        if key != self._candidate:
            self._candidate, self._candidate_since = key, now
        cfg = self.host.settings.cli
        visible_finished = self._visible and self._visible[2] and self._visible[2].id not in self.jobs
        if (self._visible is None or terminal or visible_finished or
                (now - self._candidate_since >= cfg.status_delay_seconds and now - self._visible_since >= cfg.status_minimum_seconds)):
            if self._visible is None or self._visible[:2] != key:
                self._visible, self._visible_since = desired, now
        _, label, job = self._visible
        identity = clean(self.host.agent) + ' · @' + clean(self.host.name).lstrip('@')
        queued = sum(item.kind == 'message' and item.id != (job.id if job else None)
            and (not self.stopping or item.id not in self.stopping_ids) for item in self.jobs.values())
        elapsed = int(max(0, now - job.submitted)) if job else None
        suffix = f'{elapsed}s elapsed' if job else ''
        if queued:
            suffix += (' · ' if suffix else '') + f'{queued} message' + ('s' if queued != 1 else '') + ' queued'
        if width < 45:
            compact = f'{elapsed}s' if job else ''
            if queued and width >= 30:
                compact += (' · ' if compact else '') + f'+{queued} queued'
            if compact and width - cell_len(compact) >= 11:
                return fit(label, width - cell_len(compact) - 3) + ' · ' + compact
            return fit(label, width)
        identity = fit(identity, min(28, max(10, width // 3)))
        available = max(8, width - cell_len(identity) - cell_len(suffix) - (6 if suffix else 3))
        return fit(identity + ' │ ' + fit(label, available) + ((' │ ' + suffix) if suffix else ''), width)

    def snapshot(self):
        return {'activity': self.desired()[1], 'pending_messages': len(self.messages), 'background_calls': len(self.background)}
