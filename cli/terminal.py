"""Small terminal renderer; framework diagnostics use stderr, results use stdout."""
from __future__ import annotations

import json
import sys
from contextlib import contextmanager

from rich.console import Console
from rich.markdown import Markdown
from rich.text import Text


class Terminal:
    def __init__(self, output, *, plain=False, theme='pink', json_output=False, interactive=False):
        self.output = output
        self.json_output = json_output
        self.interactive = interactive
        self.theme = theme
        self.progress_text = ''
        self.prompt_app = None
        self.loading_display = None
        self.plain = plain or theme == 'mono' or not output.isatty()
        self.console = Console(file=output, no_color=self.plain, highlight=False)
        self.diagnostics = Console(file=sys.stderr, no_color=self.plain, highlight=False)

    def note(self, text):
        self.diagnostics.print(Text(str(text), style=None if self.plain else 'dim'))

    def error(self, text):
        self.diagnostics.print(Text(f'dmn: {text}', style=None if self.plain else 'red'))

    def progress(self, text):
        self.progress_text = text
        if self.prompt_app:
            self.prompt_app.invalidate()
        elif self.loading_display:
            self.loading_display.update(Text(text), refresh=True)

    @contextmanager
    def loading_status(self, enabled):
        if not enabled or not self.diagnostics.is_terminal:
            yield
            return
        from rich.live import Live
        with Live(Text(''), console=self.diagnostics, transient=True, auto_refresh=False,
                redirect_stdout=True, redirect_stderr=True) as display:
            self.loading_display = display
            try:
                yield
            finally:
                self.loading_display = None

    def recalled(self, memories, context):
        rows = [{'text': text, 'score': score} for text, score in memories]
        content = 'Recalled Memories:\n' + ('\n\n'.join(row['text'] for row in rows) if rows else '(none)')
        self.result(content, kind='recall', memories=rows, context=context)

    def thinking(self, traces, context):
        self.result('Thinking:\n' + '\n\n'.join(traces), kind='thinking', traces=traces, context=context)

    def result(self, text, *, kind='command', **metadata):
        if self.json_output:
            self.output.write(json.dumps({'kind': kind, 'text': str(text), **metadata}, ensure_ascii=False) + '\n')
            self.output.flush()
        elif self.plain:
            prefix = metadata.get('author', '') + ' > ' if self.interactive and metadata.get('author') else ''
            self.output.write(prefix + str(text) + '\n')
            self.output.flush()
        else:
            if metadata.get('author'):
                self.console.print(Text(metadata['author'] + ' >', style='bright_magenta' if self.theme == 'pink' else 'magenta'))
            self.console.print(Markdown(str(text)) if kind in {'utterance', 'artifact'} else Text(str(text)))

    def event(self, event, repository, actor):
        if event.get('kind') not in {'utterance', 'status', 'error', 'command', 'artifact', 'command_result'}:
            return
        if event.get('author_id') == actor:
            return
        text = event.get('content', '')
        attachments = repository.attachments(event['id']) if event.get('id') else []
        meta = {k: event[k] for k in ('id', 'room_id', 'author_name') if k in event}
        self.result(text, kind=event['kind'], author=event.get('author_name', ''),
            attachments=[{k: a[k] for k in ('id', 'filename', 'content_type', 'size')} for a in attachments], **meta)
        if not self.json_output:
            for attachment in attachments:
                self.note(f"file {attachment['id']} · {attachment['filename']} · {attachment['size']} bytes; /save ID PATH")


def prompt_session(history_path, commands, providers, workspace, *, toolbar=None):
    from prompt_toolkit import PromptSession
    from prompt_toolkit.completion import Completer, Completion, PathCompleter
    from prompt_toolkit.history import FileHistory
    from prompt_toolkit.key_binding import KeyBindings

    class Complete(Completer):
        def get_completions(self, document, complete_event):
            text = document.text_before_cursor
            if not text.startswith('/'):
                return
            if ' ' not in text:
                for command in sorted(commands):
                    value = '/' + command
                    if value.startswith(text):
                        yield Completion(value, start_position=-len(text))
            elif text.split()[0] in {'/provider', '/models', '/use'} and len(text.split(' ')) == 2:
                word = text.rsplit(' ', 1)[-1]
                for provider in providers:
                    if provider.startswith(word):
                        yield Completion(provider, start_position=-len(word))
            elif text.split()[0] in {'/attach', '/cd'}:
                from prompt_toolkit.document import Document
                tail = text.split(' ', 1)[1]
                quote = tail[:1] if tail[:1] in {'"', "'"} else ''
                path = tail[1:] if quote else tail
                completer = PathCompleter(get_paths=lambda: [str(workspace())], expanduser=True)
                for completion in completer.get_completions(Document(path), complete_event):
                    yield completion

    bindings = KeyBindings()
    @bindings.add('enter')
    def accept(event):
        event.current_buffer.validate_and_handle()

    @bindings.add('escape', 'enter')
    def newline(event):
        event.current_buffer.insert_text('\n')

    return PromptSession(history=FileHistory(str(history_path)), completer=Complete(),
        key_bindings=bindings, multiline=True, complete_while_typing=False, bottom_toolbar=toolbar)
