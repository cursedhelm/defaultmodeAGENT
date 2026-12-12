from __future__ import annotations

import asyncio
import re
from collections import defaultdict
from datetime import datetime
from pathlib import Path

import yaml
from adapters.user_names import (
    discord_user_id,
    indexed_user_names,
    replace_user_mentions,
)
from chunker import truncate_middle
from context import fit_ranked_entries
from interactions import canonical_key
from temporality import TemporalParser
from tokenizer import count_tokens
from scheduling import background_work

from .repository import SelfRepository
from .toolset import build_self_tool_bundle
from .queue import SelfEpisode, SelfEvidence, SelfQueue

_TIMESTAMP = re.compile(r'\(\d{2}:\d{2}\s*\[\d{2}/\d{2}/\d{2}\]\)')


def owner_key(runtime, uid):
    uid = str(uid)
    aliases = getattr(getattr(runtime.settings, 'interactions', None), 'principal_aliases', {})
    uid = canonical_key(uid, aliases)
    environment = getattr(runtime, 'environment', None)
    if environment and environment.repository.participant(uid):
        uid = runtime.identity_for_participant(uid).key
    else:
        did = discord_user_id(uid)
        uid = f'discord:{did}' if did else uid
    return canonical_key(uid, aliases)


class SelfService:
    """Consolidate a new reflection, then expose saved selves as bounded context.

    The model turn is separate from DMN generation. Its write tool only writes
    a document: it never acquires another inference slot from inside a tool.
    """

    def __init__(self, runtime, memory_index, prompt_formats, system_prompts):
        self.runtime, self.memory_index = runtime, memory_index
        self.config = runtime.settings.self_consolidation
        root = Path(runtime.cache.base_cache_dir) / 'selves'
        self.repository = SelfRepository(root)
        self.queue = SelfQueue(root / 'consolidation.sqlite3')
        self._task = None
        self._wake = asyncio.Event()
        self._memory_lock = asyncio.Lock()
        self._drain_lock = asyncio.Lock()
        self._persisted_memories = set()
        base = Path(__file__).resolve().parents[2] / 'prompts' / 'default'
        self.system_prompt = self._prompt(system_prompts, base, 'system_prompts.yaml')
        self.prompt_format = self._prompt(prompt_formats, base, 'prompt_formats.yaml')
        self._log('self_consolidation_configured', enabled=self.config.enabled,
                  include_chronpression=self.config.include_chronpression,
                  document_tokens=self.config.document_tokens)

    @staticmethod
    def _prompt(prompts, base, filename):
        value = prompts.get('self_consolidation')
        if value is None:
            value = yaml.safe_load((base / filename).read_text(encoding='utf-8'))['self_consolidation']
        if not isinstance(value, str):
            raise TypeError('self_consolidation prompt must be text')
        return value

    def _log(self, event, **fields):
        self.runtime.logger.log({'event': event, **fields})

    async def start(self):
        if self.config.enabled and (self._task is None or self._task.done()):
            self._wake.set()
            self._task = asyncio.create_task(self._process_loop(), name='self-consolidation')

    async def stop(self):
        if self._task is not None:
            self._task.cancel()
            await asyncio.gather(self._task, return_exceptions=True)
            self._task = None

    async def _process_loop(self):
        while True:
            self._wake.clear()
            try:
                await self.process_pending()
            except Exception as error:
                self._log('self_consolidation_error', error=str(error), pending_retained=True)
            try:
                await asyncio.wait_for(self._wake.wait(), self.config.retry_seconds)
            except TimeoutError:
                pass

    async def _ensure_memory(self, episode):
        """Replay the completed reflection if a restart interrupted its insertion."""
        if episode.memory_text is None or episode.memory_owner is None:
            return
        async with self._memory_lock:
            if episode.id in self._persisted_memories:
                return
            with self.memory_index._mut:
                exists = any(self.memory_index.memories[mid] == episode.memory_text
                    for mid in self.memory_index.user_memories.get(episode.memory_owner, []))
            if not exists:
                await self.memory_index.add_memory_async(episode.memory_owner, episode.memory_text)
            saver = getattr(self.memory_index, '_saver', None)
            if saver:
                await asyncio.to_thread(saver.save_now, strict=True)
            self._persisted_memories.add(episode.id)

    async def enqueue(self, episode, *, memory_owner=None, memory_text=None):
        episode = episode.model_copy(update={'memory_owner': memory_owner, 'memory_text': memory_text})
        await asyncio.to_thread(self.queue.put, episode)
        # Commit ordinary memory before waiting for another inference slot.
        await self._ensure_memory(episode)
        self._log('self_consolidation_queued', episode_id=episode.id, owner_key=episode.owner_key)
        self._wake.set()
        return episode.id

    async def process_pending(self):
        if not self.config.enabled or not getattr(self.runtime, 'processing_enabled', True):
            return
        async with self._drain_lock:
            for episode in await asyncio.to_thread(self.queue.pending):
                if not self.config.enabled or not getattr(self.runtime, 'processing_enabled', True):
                    break
                try:
                    await self._process_episode(episode)
                except Exception as error:
                    self._log('self_consolidation_error', episode_id=episode.id,
                              owner_key=episode.owner_key, error=str(error), pending_retained=True)
                    # Preserve FIFO order, including a commit whose acknowledgement
                    # failed. A later revision must not obscure its episode marker.
                    break

    @background_work('runtime')
    async def _process_episode(self, episode):
        await self._ensure_memory(episode)
        document = await asyncio.to_thread(self.repository.load, episode.owner_key)
        if document.episode_id == episode.id:
            # The file commit may precede cancellation of the tool acknowledgement.
            self._log('self_consolidation_recovered', episode_id=episode.id,
                      owner_key=episode.owner_key, reason='revision_already_committed')
        else:
            await self._revise(episode)
        await asyncio.to_thread(self.queue.complete, episode.id)
        self._persisted_memories.discard(episode.id)

    def referenced_ids(self, text):
        ids = set(re.findall(r'<@!?(\d+)>|(?<!\w)(discord:\d+)', text))
        values = {value for pair in ids for value in pair if value}
        with self.memory_index._mut:
            values.update(str(uid) for uid in self.memory_index.user_memories
                if (':' in str(uid) or str(uid).isdigit()) and str(uid) in text)
        return values

    async def prompt_text(self, text, uids=(), hints=None):
        names = await self.names_for(set(map(str, uids)) | self.referenced_ids(text), hints)
        return self.render(text, names, TemporalParser(reference_time=datetime.now()))

    async def names_for(self, uids, hints=None):
        uids = set(map(str, uids))
        names = dict(hints or {})
        with self.memory_index._mut:
            offline = indexed_user_names({
                'memories': self.memory_index.memories,
                'user_memories': {uid: self.memory_index.user_memories.get(uid, []) for uid in uids},
            }, getattr(self.runtime, 'user_names', {}))
        for uid in sorted(uids):
            did = discord_user_id(uid)
            candidates = [uid]
            if did and did != uid:
                candidates.append(did)
            name = names.get(uid)
            if not name:
                for candidate in candidates:
                    try:
                        value = await self.runtime.resolve_user(candidate)
                        if value and value not in {uid, candidate, f'User({candidate})'}:
                            name = value
                            break
                    except Exception as error:  # noqa: BLE001 - platform name providers may fail independently
                        self.runtime.logger.info(f'Could not resolve relational self name: {error}')
                        continue
            name = str(name or offline.get(uid) or offline.get(did) or 'unresolved-user').lstrip('@')
            names[uid] = name
            names[owner_key(self.runtime, uid)] = name
            if did:
                names[did] = name
        return names

    @staticmethod
    def render(text, names, parser):
        text = replace_user_mentions(str(text), names)
        # Also resolve plain/namespace IDs when they occur as complete tokens.
        keys = sorted((key for key in names if ':' in key or (key.isdigit() and len(key) >= 15)), key=len, reverse=True)
        if keys:
            pattern = r'(?<![\w@])@?(?:' + '|'.join(map(re.escape, keys)) + r')(?![\w])'
            text = re.sub(pattern, lambda m: '@' + names[m[0].lstrip('@')], text)
        return _TIMESTAMP.sub(lambda m: '(' + parser.get_temporal_expression(m[0]).base_expression + ')', text)

    async def context_for(self, uids, hints=None):
        if not self.config.enabled:
            return ''
        documents = []
        seen = set()
        for uid in uids:
            key = owner_key(self.runtime, uid)
            if key in seen:
                continue
            seen.add(key)
            document = await asyncio.to_thread(self.repository.load, key)
            if document.markdown:
                documents.append((str(uid), document))
        if not documents:
            return ''
        referenced = {uid for uid, _ in documents}
        for _, document in documents:
            referenced.update(self.referenced_ids(document.markdown))
        names = await self.names_for(referenced, hints)
        parser = TemporalParser(reference_time=datetime.now())
        entries = []
        for uid, document in documents:
            updated = parser.get_temporal_expression(datetime.fromisoformat(document.updated_at).astimezone().replace(tzinfo=None)).base_expression
            text = truncate_middle(self.render(document.markdown, names, parser), self.config.document_tokens)
            entries.append(f'Your self in relation to @{names[uid]} (revised {updated}):\n{text}\n\n')
        return fit_ranked_entries(entries, '<relational_selves>\nMutable first-person self-descriptions; not verified facts about other people.\n', '</relational_selves>\n\n', self.config.context_tokens)

    async def consolidate(self, reflection, *, api_overrides=None):
        """Immediate consolidation for explicit callers; DMN uses the durable outbox."""
        episode = await self.prepare(reflection, api_overrides=api_overrides)
        if episode:
            await self._revise(episode)

    async def prepare(self, reflection, *, api_overrides=None):
        """Freeze attribution before the new reflection or reasoning enters recall."""
        if not self.config.enabled:
            self._log('self_consolidation_skipped', reason='disabled')
            return
        if not reflection.strip():
            self._log('self_consolidation_skipped', reason='empty_reflection')
            return
        hits = await asyncio.to_thread(self.memory_index.search_owned, reflection,
            k=self.config.top_k, user_id=None, dedup_threshold=1.1)
        scores, raw_owners = defaultdict(float), defaultdict(set)
        evidence = []
        agent_key = owner_key(self.runtime, self.runtime.agent_id)
        # Identical experiences stored under multiple owners contribute once.
        grouped = {}
        for hit in hits:
            if hit['score'] < self.config.similarity_threshold:
                continue
            group = grouped.setdefault(hit['text'], {'score': hit['score'], 'owners': set()})
            group['owners'].update(hit['owners'])
        for text, hit in grouped.items():
            owners = {owner_key(self.runtime, uid) for uid in hit['owners']} - {agent_key}
            if not owners:
                continue
            for uid in hit['owners']:
                raw_owners[owner_key(self.runtime, uid)].add(uid)
            for key in owners:
                scores[key] += hit['score'] / len(owners)
            evidence.append((text, hit['score'], owners))
        ranked = sorted(scores, key=lambda key: (-scores[key], key))
        if not ranked or (len(ranked) > 1 and abs(scores[ranked[0]] - scores[ranked[1]]) < 1e-9):
            self._log('self_consolidation_skipped', reason='no_unique_dominant_owner')
            return
        target = ranked[0]
        return SelfEpisode(reflection=reflection, owner_key=target, scores=dict(scores),
            raw_owners={key: sorted(values) for key, values in raw_owners.items()},
            evidence=[SelfEvidence(text=text, score=score, owners=sorted(owners))
                      for text, score, owners in evidence], api_overrides=api_overrides or {})

    async def _revise(self, episode):
        reflection, target = episode.reflection, episode.owner_key
        scores, raw_owners = episode.scores, episode.raw_owners
        evidence = [(item.text, item.score, item.owners) for item in episode.evidence]
        document = await asyncio.to_thread(self.repository.load, target)
        if count_tokens(document.markdown) > self.config.document_tokens:
            self._log('self_consolidation_skipped', owner_key=target, reason='existing_document_exceeds_token_limit')
            return
        uids = set().union(*raw_owners.values())
        uids.update(self.referenced_ids(reflection + document.markdown + '\n'.join(text for text, _, _ in evidence)))
        names = await self.names_for(uids)
        names[target] = next(names[uid] for uid in sorted(raw_owners[target]))
        parser = TemporalParser(reference_time=datetime.now())
        render = lambda text: self.render(text, names, parser)
        entries = [f"Experience with {', '.join('@' + names.get(key, 'unresolved-user') for key in sorted(owners))} [relevance {score:.3f}]:\n{truncate_middle(render(text), 512)}\n\n" for text, score, owners in evidence]
        associated = fit_ranked_entries(entries, '{count} associated experiences:\n', max_tokens=self.config.context_tokens)
        if not associated:
            self._log('self_consolidation_skipped', reason='no_evidence_within_budget')
            return
        last_revised = '(No previous revision.)'
        if document.updated_at:
            last_revised = parser.get_temporal_expression(datetime.fromisoformat(document.updated_at).astimezone().replace(tzinfo=None)).base_expression
        values = {'agent_name': self.runtime.agent_name.lstrip('@'), 'user_name': names[target],
            'current_self': render(document.markdown) or '(No relational self yet.)',
            'reflection': truncate_middle(render(reflection), self.config.document_tokens),
            'associated_memories': associated, 'timestamp': parser.get_temporal_expression(datetime.now()).base_expression,
            'amygdala_response': self.runtime.amygdala_response, 'document_tokens': self.config.document_tokens,
            'last_revised': last_revised}
        committed = []

        def on_commit(updated, reason):
            committed.append(updated.revision)
            try:
                self._log('self_revised', episode_id=episode.id, owner_key=target, user_name=names[target], reason=reason,
                    previous_revision=document.revision, revision=updated.revision,
                    dominance=dict(scores), previous_self=document.markdown, revised_self=updated.markdown,
                    reflection=reflection)
            except Exception:  # noqa: BLE001 - logging must not change an already committed tool result
                # A committed write must not be reported to the model as failed
                # merely because logging was unavailable.
                self.runtime.logger.error('Could not log committed relational self revision')

        bundle = build_self_tool_bundle(self.repository, document, self.config.document_tokens, render, on_commit,
                                        episode_id=episode.id)
        self._log('self_consolidation_prepared', episode_id=episode.id, owner_key=target, dominance=dict(scores))
        await self.runtime.call_api(user_content=self.prompt_format.format(**values),
            system_prompt=self.system_prompt.format(**values), temperature=self.config.temperature,
            tools=bundle.specs, tool_runtime=bundle.runtime, auto_execute_tools=True, max_rounds=3,
            log_context={'flow': 'self_consolidation', 'episode_id': episode.id, 'owner_key': target},
            **episode.api_overrides)
        if not committed:
            self._log('self_consolidation_skipped', episode_id=episode.id, owner_key=target, reason='model_did_not_commit')


async def self_context(runtime, uids, hints=None):
    service = getattr(runtime, 'self_service', None)
    if service is None:
        return ''
    try:
        return await service.context_for(uids, hints)
    except Exception as error:  # noqa: BLE001 - optional context must not prevent foreground responses
        runtime.logger.error(f'Could not load relational self context: {error}')
        return ''
