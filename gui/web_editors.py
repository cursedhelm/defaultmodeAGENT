"""Revision-checked editor operations around the existing TUI algorithms."""
from __future__ import annotations

import copy
import hashlib
import json
import os
import pickle
import re
import tempfile
import threading
from collections import defaultdict
from contextlib import closing
from pathlib import Path

import yaml

from bot_config import BotConfig, PromptSchema, _merge_config, apply_embedding_profile, config_for_agent
from runtime_lease import RuntimeLease
from tui import shared

SECRETS = {'api_key', 'discord_token', 'github_token', 'notion_api_key', 'authorization'}


class Conflict(ValueError):
    pass


def public(value):
    if isinstance(value, dict):
        return {k: public(v) for k, v in value.items() if k.casefold() not in SECRETS}
    if isinstance(value, (list, tuple, set)):
        return [public(v) for v in value]
    return value


def reject_secrets(value):
    if isinstance(value, dict):
        if any(k.casefold() in SECRETS for k in value):
            raise ValueError('Credentials belong in .env')
        for child in value.values():
            reject_secrets(child)
    elif isinstance(value, list):
        for child in value:
            reject_secrets(child)


def revision(*paths):
    digest = hashlib.sha256()
    for path in paths:
        digest.update(path.read_bytes() if path.exists() else b'')
        digest.update(b'\0')
    return digest.hexdigest()


def atomic_write(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, temporary = tempfile.mkstemp(prefix='.web-', suffix='.tmp', dir=path.parent)
    try:
        with os.fdopen(fd, 'wb') as stream:
            stream.write(data)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary, path)
    finally:
        Path(temporary).unlink(missing_ok=True)


def public_schema():
    schema = BotConfig.model_json_schema(mode='serialization')
    for node in [schema, *schema.get('$defs', {}).values()]:
        for key in list(node.get('properties', {})):
            if key.casefold() in SECRETS:
                del node['properties'][key]
                if key in node.get('required', []):
                    node['required'].remove(key)
    schema['properties']['web']['readOnly'] = True
    return schema


def validate_keys(value, schema, root):
    if '$ref' in schema:
        schema = root['$defs'][schema['$ref'].split('/')[-1]]
    for choice in schema.get('anyOf', []):
        if choice.get('type') == 'object' or '$ref' in choice:
            schema = choice
            if '$ref' in schema:
                schema = root['$defs'][schema['$ref'].split('/')[-1]]
            break
    if isinstance(value, dict):
        properties = schema.get('properties')
        if properties is not None:
            unknown = set(value) - set(properties)
            if unknown:
                raise ValueError('Unknown configuration fields: ' + ', '.join(sorted(unknown)))
            for key, child in value.items():
                validate_keys(child, properties[key], root)
        elif isinstance(schema.get('additionalProperties'), dict):
            for child in value.values():
                validate_keys(child, schema['additionalProperties'], root)
    elif isinstance(value, list):
        for child in value:
            validate_keys(child, schema.get('items', {}), root)


class Editors:
    def __init__(self, paths=None):
        self.paths = paths or shared.PATHS
        self._locks = defaultdict(threading.RLock)
        self._checkpoint = None

    def agent(self, name, *, existing=True):
        if not re.fullmatch(r'[A-Za-z0-9_-]{1,80}', name):
            raise ValueError('Invalid agent profile name')
        if existing and not self.paths.bot_prompts(name).is_dir() and not (self.paths.cache_dir / name).is_dir():
            raise FileNotFoundError('Unknown agent profile')
        return name

    def config_path(self, name):
        self.agent(name)
        return self.paths.cache_dir / name / 'config_overrides.json'

    def settings(self, name):
        self.agent(name)
        # Production uses the same isolated snapshot hook as the TUI runtime.
        if self.paths.root == shared.PATHS.root:
            return config_for_agent(name)
        values = BotConfig().model_dump()
        _merge_config(values, self.overrides(name))
        settings = BotConfig.model_validate(values)
        apply_embedding_profile(settings)
        return settings

    def overrides(self, name):
        path = self.config_path(name)
        return json.loads(path.read_text(encoding='utf-8')) if path.exists() else {}

    def config(self, name):
        with self._locks[name.casefold()]:
            return {'revision': revision(self.config_path(name)),
                    'defaults': public(BotConfig().model_dump(mode='json')),
                    'overrides': public(self.overrides(name)),
                    'effective': public(self.settings(name).model_dump(mode='json'))}

    def update_config(self, name, request):
        with self._locks[name.casefold()]:
            path = self.config_path(name)
            if revision(path) != request.revision:
                raise Conflict('Configuration changed; reload before saving')
            reject_secrets(request.patch)
            if 'web' in request.patch or any(field.split('.')[0] == 'web' for field in request.reset):
                raise ValueError('Application defaults are configured in bot_config.py, outside per-agent overrides')
            schema = public_schema()
            validate_keys(request.patch, schema, schema)
            values = self.overrides(name)
            for field in request.reset:
                parts = field.split('.')
                if any(part.casefold() in SECRETS for part in parts):
                    raise ValueError('Credentials are not editable here')
                target = values
                for part in parts[:-1]:
                    target = target.get(part, {})
                target.pop(parts[-1], None)
            def merge(target, patch):
                for key, value in patch.items():
                    if isinstance(value, dict) and isinstance(target.get(key), dict):
                        merge(target[key], value)
                    else:
                        target[key] = copy.deepcopy(value)
            merge(values, request.patch)
            effective = BotConfig().model_dump()
            _merge_config(effective, values)
            BotConfig.model_validate(effective)
            atomic_write(path, (json.dumps(values, indent=2, ensure_ascii=False) + '\n').encode())
            return self.config(name)

    def prompt_paths(self, name):
        self.agent(name)
        return self.paths.bot_system_prompts(name), self.paths.bot_prompt_formats(name)

    def prompts(self, name):
        with self._locks[name.casefold()]:
            system, formats = self.prompt_paths(name)
            return {'system': system.read_text(encoding='utf-8') if system.exists() else '',
                    'formats': formats.read_text(encoding='utf-8') if formats.exists() else '',
                    'revision': revision(system, formats)}

    @staticmethod
    def validate_prompts(system, formats):
        maps = [yaml.safe_load(system) or {}, yaml.safe_load(formats) or {}]
        if any(not isinstance(value, dict) for value in maps):
            raise ValueError('Each prompt document must be a YAML mapping')
        result = shared.validate_prompts(*maps)
        # The TUI validator examines present keys; include missing whole keys too.
        for category, required, values in zip(('system', 'formats'),
                (PromptSchema.required_system, PromptSchema.required_formats), maps):
            for key, tokens in required.items():
                if key not in values and tokens:
                    result[category][key] = {'found': [], 'required': sorted(tokens), 'missing': sorted(tokens)}
                    result['valid'] = False
        return result

    def save_prompts(self, name, request):
        with self._locks[name.casefold()]:
            system, formats = self.prompt_paths(name)
            if revision(system, formats) != request.revision:
                raise Conflict('Prompts changed; reload before saving')
            result = self.validate_prompts(request.system, request.formats)
            current = self.prompts(name)
            previous = self.validate_prompts(current['system'], current['formats'])
            def errors(validation):
                return {(category, key, token) for category in ('system', 'formats')
                        for key, item in validation[category].items() for token in item['missing']}
            # Existing profiles contain legacy schema gaps. Preserve the TUI's
            # ability to edit them, while preventing newly introduced omissions.
            if errors(result) - errors(previous):
                return {'saved': False, 'validation': result}
            old_system = system.read_bytes() if system.exists() else None
            atomic_write(system, request.system.encode())
            try:
                atomic_write(formats, request.formats.encode())
            except BaseException:
                if old_system is not None:
                    atomic_write(system, old_system)
                else:
                    system.unlink(missing_ok=True)
                raise
            return {'saved': True, **self.prompts(name), 'validation': result}

    def create_profile(self, name):
        self.agent(name, existing=False)
        with self._locks[name.casefold()]:
            target = self.paths.bot_prompts(name)
            if target.exists():
                raise Conflict('Profile already exists')
            source = self.prompts('default')
            documents = {}
            for category, requirements in (('system', PromptSchema.required_system), ('formats', PromptSchema.required_formats)):
                document = yaml.safe_load(source[category]) or {}
                for key, tokens in requirements.items():
                    value = document.get(key, '')
                    missing = tokens - shared.extract_tokens(value if isinstance(value, str) else str(value))
                    if missing:
                        document[key] = str(value).rstrip() + '\n' + '\n'.join('{' + token + '}' for token in sorted(missing)) + '\n'
                documents[category] = yaml.safe_dump(document, sort_keys=False, allow_unicode=True)
            target.mkdir(parents=True)
            try:
                atomic_write(target / 'system_prompts.yaml', documents['system'].encode())
                atomic_write(target / 'prompt_formats.yaml', documents['formats'].encode())
            except BaseException:
                for path in target.glob('*.yaml'):
                    path.unlink()
                target.rmdir()
                raise
            return {'name': name}

    def memory_snapshot(self, name):
        self.agent(name)
        context = shared.STATE.get_live_context(name)
        if context:
            return context.snapshot_payload()['memory'], 'live local RAM', ''
        from dmn.viz_live import fetch_live_snapshot
        payload = fetch_live_snapshot(self.paths.cache_dir, name)
        if payload:
            return payload['memory'], 'live Discord RAM', ''
        path = self.paths.bot_memory(name)
        if not path.exists():
            return {'memories': [], 'user_memories': {}, 'inverted_index': {}}, 'no checkpoint', revision(path)
        with self._locks[name.casefold()]:
            stat = path.stat()
            key = (str(path), stat.st_mtime_ns, stat.st_size)
            cached = self._checkpoint
            if cached is not None and cached[0] == key:
                return cached[1], 'offline checkpoint', cached[2]
            raw = path.read_bytes()
            value = pickle.loads(raw)
            version = hashlib.sha256(raw + b'\0').hexdigest()
            self._checkpoint = (key, value, version)
            return value, 'offline checkpoint', version

    def memories(self, name, query='', owner=None, page=1, limit=30):
        cache, source, version = self.memory_snapshot(name)
        # Keep the shared search algorithm, using constant-time membership for
        # its owner lookups. This is a disposable view, never the saved index.
        cache = {**cache, 'user_memories': {str(key): set(value) for key, value in cache['user_memories'].items()}}
        result = shared.search_memories(cache, query, owner, page, limit)
        return {**result, 'source': source, 'revision': version,
                'owners': sorted(cache['user_memories']),
                'stats': {'memories': sum(m is not None for m in cache['memories']),
                          'terms': len(cache['inverted_index'])}}

    def commit_memory(self, name, request):
        self.agent(name)
        with self._locks[name.casefold()], closing(RuntimeLease(self.paths.cache_dir / name / 'runtime.lock')):
            path = self.paths.bot_memory(name)
            if revision(path) != request.revision:
                raise Conflict('Memory checkpoint changed; reload before saving')
            cache = pickle.loads(path.read_bytes())
            cache['inverted_index'] = defaultdict(list, cache['inverted_index'])
            results = self.apply_memory_edits(cache, request.edits)
            atomic_write(path, pickle.dumps(cache, protocol=5))
            return {'saved': True, 'results': results, 'revision': revision(path)}

    @staticmethod
    def apply_memory_edits(cache, edits):
        results = []
        for edit in edits:
            if edit.kind in {'update', 'delete'}:
                if edit.memory_id is None:
                    raise ValueError('Select a memory ID')
                action = shared.update_memory if edit.kind == 'update' else shared.delete_memory
                changed = action(cache, edit.memory_id, edit.text) if edit.kind == 'update' else action(cache, edit.memory_id)
                if not changed:
                    raise Conflict(f'Memory #{edit.memory_id} is unavailable')
                results.append({'kind': edit.kind, 'id': edit.memory_id})
            elif edit.kind == 'replace':
                if not edit.find:
                    raise ValueError('Find text is required')
                results.append(shared.find_replace_memories(cache, edit.find, edit.replace,
                    edit.case_sensitive, edit.whole_words, edit.owner))
            else:
                if not edit.owner:
                    raise ValueError('Select an owner')
                results.append(shared.delete_user_cascade(cache, edit.owner))
        return results

    def preview_memory(self, name, request):
        cache, source, version = self.memory_snapshot(name)
        if source != 'offline checkpoint' or version != request.revision:
            raise Conflict('Memory source changed; reload before editing')
        draft = copy.deepcopy(cache)
        draft['inverted_index'] = defaultdict(list, draft['inverted_index'])
        return {'results': self.apply_memory_edits(draft, request.edits)}

    def selves(self, name):
        self.agent(name)
        from dataclasses import asdict
        from tools.selves.repository import SelfRepository
        from tools.selves.queue import SelfQueue
        root = self.paths.cache_dir / name / 'selves'
        repository = SelfRepository(root)
        documents = []
        for path in sorted(root.glob('*_self.md')):
            raw = path.read_text(encoding='utf-8-sig')
            header = raw.partition('\n-->\n')[0].removeprefix('<!-- relational-self\n')
            owner = json.loads(header)['owner_key']
            documents.append(asdict(repository.load(owner)))
        pending = SelfQueue(root / 'consolidation.sqlite3').pending()
        return {'documents': documents, 'pending': [{'id': job.id, 'owner_key': job.owner_key} for job in pending]}
