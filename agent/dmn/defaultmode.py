import asyncio
from scheduling import background_work, scheduler_for
import random
from collections import defaultdict
import logging
from datetime import datetime
import re
from pydantic import BaseModel, Field
from chunker import truncate_middle, clean_response
from context import fit_ranked_entries
from temporality import TemporalParser
from dmn.thinking_trace import separate_thinking_traces, store_thinking_traces
from tools.selves.service import self_context
from fuzzywuzzy import fuzz
try:
    from tools.chronpression import chronomic_filter as _chronomic_filter
except ImportError:
    _chronomic_filter = None


class DMNPrompts(BaseModel):
    """Hardcoded prompt scaffolding for DMN thought generation.

    The thought_memory template is load-bearing: its prefix ("Reflections/
    Distillation on priors with @...") is how DMN thoughts identify themselves
    when they resurface in prompts, and spike.extract_memory_content splits on
    ':\\n' to strip it. The instruction prompts live in the bot's YAML
    (generate_dmn_thought / dmn_thought_generation).
    """
    connected_memories_header: str = Field(default="{count} Connected memories:\n\n")
    memory_entry: str = Field(default="{memory} [Weight: {score:.2f}]\n\n")
    empty_recall: str = Field(default="Hmmm... nothing comes to mind.\n")
    llm_label: str = Field(default="Reflections")
    chronpression_label: str = Field(default="Distillation")
    users_suffix: str = Field(default=" and {users}")
    thought_memory: str = Field(default="{label} on priors with @{name}{users} {timestamp}:\n{thought}")


PROMPTS = DMNPrompts()


class DMNProcessor:
    """
    Default Mode Network (DMN) processor that implements background thought generation
    through random memory walks and associative combination.
    """
    def __init__(self, memory_index, prompt_formats, system_prompts, runtime, dmn_config=None, mode="conservative", dmn_api_type=None, dmn_model=None):
        # Core components
        self.memory_index = memory_index
        self.prompt_formats = prompt_formats
        self.system_prompts = system_prompts
        self.runtime = runtime
        # Keep bot as an alias for backwards-compatibility with any external callers
        self.bot = runtime
        # Use runtime's logger
        self.logger = runtime.logger if hasattr(runtime, 'logger') else logging.getLogger('bot.default')
        # Load DMN configuration
        if dmn_config is None:
            from bot_config import config
            settings = getattr(runtime, 'settings', None) or config
            dmn_config = settings.dmn
        # Operational settings
        self.tick_rate = dmn_config.tick_rate
        self.enabled = False
        self.task = None
        # Thought generation parameters
        self.temperature = dmn_config.temperature
        self.amygdala_response = 50  # Default intensity
        self.combination_threshold = dmn_config.combination_threshold
        # Memory decay settings
        self.decay_rate = dmn_config.decay_rate
        self._decay_remainder = 0.0
        self.top_k = dmn_config.top_k
        # Retrived Memory Density Temperature Multiplier settings
        self.density_multiplier = dmn_config.density_multiplier
        # Fuzzy matching settings
        self.fuzzy_overlap_threshold = dmn_config.fuzzy_overlap_threshold
        self.fuzzy_search_threshold = dmn_config.fuzzy_search_threshold
        # Memory context compression settings
        self.max_memory_length = dmn_config.max_memory_length
        self.temporal_parser = TemporalParser()  # Add temporal parser instance
        # Chronomic distillation settings
        self.use_chronpression = dmn_config.use_chronpression
        self.chron_compression_max = dmn_config.chron_compression_max
        # Search similarity settings
        self.similarity_threshold = dmn_config.similarity_threshold
        # Legacy configuration retained for compatibility; decay_rate controls thinning.
        self.thin_p_min = dmn_config.thin_p_min
        self.thin_p_max = dmn_config.thin_p_max
        # Store modes from config
        self.modes = dmn_config.modes
        # Set initial mode
        self.set_mode(mode)
        # DMN-specific API settings
        self.dmn_api_type = dmn_api_type
        self.dmn_model = dmn_model
        # Seeds queued for priority processing (e.g. post-spike orphans)
        self.pending_seeds: list = []

        self.logger.info(f"DMN Processor initialized with API: {dmn_api_type or 'default'}, Model: {dmn_model or 'default'}")

    async def start(self):
        """Start the DMN processing loop."""
        if not self.enabled:
            self.enabled = True
            self.task = asyncio.create_task(self._process_loop())
            self.logger.info(f"DMN processing loop started: heartbeat={self.tick_rate}s")

    async def stop(self):
        """Stop the DMN processing loop."""
        if self.enabled:
            self.enabled = False
            if self.task:
                self.task.cancel()
                try:
                    await self.task
                except asyncio.CancelledError:
                    pass
                self.task = None
            self.logger.info("DMN processing loop stopped")

    def set_amygdala_response(self, intensity: int):
        """Update amygdala arousal and temperature scaling."""
        self.amygdala_response = intensity
        self.temperature = intensity / 100.0
        self.logger.info(f"Updated amygdala arousal to {intensity} (temperature: {self.temperature})")

    async def _process_loop(self):
        """Run one episode per shared heartbeat, skipping missed beats."""
        async for _ in scheduler_for(self.runtime).periodic_ticks(self.tick_rate):
            if not self.enabled:
                break
            try:
                if self.runtime.processing_enabled:
                    await self._generate_thought()
            except Exception as e:
                self.logger.error(f"Error in DMN thought generation: {str(e)}")

    def _select_random_memory(self):
        """Select a random memory based on contextual weights."""
        user_ids = list(self.memory_index.user_memories.keys())
        if not user_ids:
            return None
        # Use memory count directly as weights (not ranks)
        user_weights = []
        user_memory_counts = []
        for user_id in user_ids:
            memory_count = len(self.memory_index.user_memories[user_id])
            user_weights.append(memory_count)
            user_memory_counts.append((user_id, memory_count))
        # Sort by memory count for logging (highest first)
        user_memory_counts.sort(key=lambda x: x[1], reverse=True)
        # Ranking diagnostics use stable owner IDs. Resolve the selected owner
        # through the runtime's async user port when generating its thought.
        top_users = user_memory_counts[:5]  # Show top 5
        top_users_with_names = []
        for user_id, count in top_users:
            user_name = f"User({user_id})"
            top_users_with_names.append((user_name, count))
        
        self.logger.info(f"User memory ranking - Top users: {top_users_with_names}")
        # Weighted random selection
        total_weight = sum(user_weights)
        if total_weight <= 0:
            selected_user_id = random.choice(user_ids)
        else:
            selection_point = random.uniform(0, total_weight)
            current_weight = 0
            selected_user_id = user_ids[0]  # fallback
            
            for user_id, weight in zip(user_ids, user_weights):
                current_weight += weight
                if current_weight >= selection_point:
                    selected_user_id = user_id
                    break
        user_memories = self.memory_index.user_memories[selected_user_id]
        if not user_memories:
            return None
        # Derive weights from TF totals in the inverted index (sum of posting list appearances per mid)
        tf_totals = defaultdict(int)
        for pl in self.memory_index.inverted_index.values():
            for mid in pl:
                tf_totals[mid] += 1
        # Build (mid, text, weight) triples for user's memories
        weighted_memories = [
            (memory_id, self.memory_index.memories[memory_id],
             max(1, tf_totals.get(memory_id, 1)))
            for memory_id in user_memories
            if self.memory_index.memories[memory_id] is not None
        ]
        if not weighted_memories:
            return None
        total_weight = sum(w for _, _, w in weighted_memories)
        if total_weight <= 0:
            return None
        # Random selection based on weights
        selection_point = random.uniform(0, total_weight)
        current_weight = 0
        for memory_id, memory, weight in weighted_memories:
            current_weight += weight
            if current_weight >= selection_point:
                return selected_user_id, memory_id, memory

        return None

    @background_work('runtime')
    async def _generate_thought(self):
        """Generate new thought through memory combination and insight generation."""
        self.temporal_parser = TemporalParser(reference_time=datetime.now())
        max_retries = 8
        from_pending = False
        for attempt in range(max_retries):
            if self.pending_seeds and attempt == 0:
                user_id, seed_mid, seed_memory = self.pending_seeds.pop(0)
                from_pending = True
                self.logger.info(f"dmn.pending_seed consumed user={user_id} mid={seed_mid} memory={seed_memory[:80]}")
            else:
                from_pending = False
                selection_result = self._select_random_memory()
                if not selection_result:
                    return
                user_id, seed_mid, seed_memory = selection_result
            
            try:
                user_name = await self.runtime.resolve_user(user_id)
            except Exception:
                user_name = "Unknown User"
            # Run memory search in executor to prevent blocking
            try:
                loop = asyncio.get_event_loop()
                related_memories = await loop.run_in_executor(
                    None,
                    lambda: self.memory_index.search(seed_memory, user_id=user_id, k=int(self.top_k))
                )
            except Exception:
                continue
            # Filter out the seed memory from results and apply weight threshold
            related_memories = [
                (memory, score) for memory, score in related_memories 
                if memory != seed_memory and score >= self.similarity_threshold
            ]
            # Log similarity threshold filtering results
            self.logger.info(f"After similarity threshold ({self.similarity_threshold}): {len(related_memories)} memories selected")
            # If we found any related memories, we can proceed
            if related_memories:
                break
            # No related memories - this is an orphan, delegate to spike immediately
            # If this seed came from pending_seeds it already had its spike chance — bail cleanly
            if from_pending:
                self.logger.info("dmn.pending_seed still orphaned after SEEKING—dissolving successor")
                self._disconnect_memory(seed_mid, seed_memory)
                self._cleanup_disconnected_memories()
                return
            self.logger.info(f"dmn.orphan detected—delegating to spike")
            if self.runtime.spike_processor:
                from dmn.spike import handle_orphaned_memory
                outcome = await handle_orphaned_memory(
                    self.runtime.spike_processor,
                    seed_memory,
                    source_user_id=user_id,
                    source_memory_id=seed_mid,
                )
                if outcome and (outcome.grounded or outcome.release_recommended):
                    # SEEKING is the source trace's final energy budget. A grounded
                    # action produces a reconsolidated successor; an ungrounded
                    # terminal action permits the old trace to dissolve.
                    self._disconnect_memory(seed_mid, seed_memory)
                    self._cleanup_disconnected_memories()
                if outcome and outcome.grounded and outcome.reflection_memory:
                    bot_uid = self.runtime.agent_id
                    successor_mid = None
                    with self.memory_index._mut:
                        for candidate_mid in reversed(self.memory_index.user_memories.get(bot_uid, [])):
                            if (candidate_mid < len(self.memory_index.memories)
                                    and self.memory_index.memories[candidate_mid] == outcome.reflection_memory):
                                successor_mid = candidate_mid
                                break
                    if successor_mid is not None:
                        entry = (bot_uid, successor_mid, outcome.reflection_memory)
                        if entry not in self.pending_seeds:
                            self.pending_seeds.append(entry)
                        self.logger.info(
                            f"dmn.spike.grounded—queued successor under bot_uid={bot_uid} "
                            f"mid={successor_mid}"
                        )
                    return
                if outcome and outcome.release_recommended:
                    self.logger.info(
                        f"dmn.spike.ungrounded action={outcome.action}—source dissolved"
                    )
                    return
                if outcome:
                    self.logger.info("dmn.spike.incomplete—retaining unresolved seed for a later cycle")
                    # Infrastructure/tool failure does not spend the source's
                    # remaining energy, but it does end this bounded DMN tick.
                    return
            # If spike didn't fire, continue retry loop for a new seed
            self.logger.info(f"Attempt {attempt + 1}: No related memories found, trying another seed memory")
            if attempt == max_retries - 1:
                self.logger.info("Max retries reached without finding related memories or spike target")
                self._cleanup_disconnected_memories()
                return

        # Log DMN process start
        self.logger.log({
            'event': 'dmn_process_start',
            'timestamp': datetime.now().isoformat(),
            'user_id': user_id,
            'user_name': user_name,
            'seed_memory': seed_memory,
            'related_memories_count': len(related_memories)
        })

        # Render the ranked memories first, then apply the prompt budget. Search
        # itself deliberately works by candidate count so long source memories
        # cannot prevent shorter relevant candidates from being considered.
        memory_entries = []
        timestamp_pattern = r'\((\d{2}):(\d{2})\s*\[(\d{2}/\d{2}/\d{2})\]\)'
        for memory, score in sorted(related_memories, key=lambda x: x[1], reverse=True):
            parsed_memory = re.sub(timestamp_pattern,
                lambda m: f"({self.temporal_parser.get_temporal_expression(datetime.strptime(f'{m.group(1)}:{m.group(2)} {m.group(3)}', '%H:%M %d/%m/%y')).base_expression})",
                memory)
            truncated_memory = truncate_middle(parsed_memory, self.max_memory_length)
            memory_entries.append(PROMPTS.memory_entry.format(memory=truncated_memory, score=score))
        memory_context = fit_ranked_entries(
            memory_entries,
            PROMPTS.connected_memories_header,
            max_tokens=self.memory_index.max_tokens,
        )
        if not memory_context:
            memory_context = PROMPTS.empty_recall

        # Get high-similarity memories for term processing
        similar_memories = []
        for memory, score in related_memories:
            # Apply fuzzy matching to memory content
            content_ratio = fuzz.token_sort_ratio(seed_memory, memory)
            if content_ratio >= self.fuzzy_overlap_threshold or score >= self.combination_threshold:
                similar_memories.append((memory, max(score, content_ratio/100.0)))
                self.logger.info(f"Memory matched with fuzzy ratio: {content_ratio}%, semantic score: {score:.2f}")

        # Process overlapping terms if we have high-similarity memories
        if similar_memories:
            # Sort by combined score
            similar_memories.sort(key=lambda x: x[1], reverse=True)
            # Log memory processing
            self.logger.log({
                'event': 'dmn_memory_processing',
                'timestamp': datetime.now().isoformat(),
                'user_id': user_id,
                'similar_memories_count': len(similar_memories),
                'combination_threshold': self.combination_threshold,
                'memory_context': memory_context
            })
            # Resolve mids once, before any await, under the lock to guard against reload races.
            # Use the carried seed_mid (fix 6) — only fall back to index() for neighbours.
            seed_memory_id = seed_mid
            score_by_mid = {}
            top_memories = [(seed_memory, seed_memory_id)]
            with self.memory_index._mut:
                for memory, s in similar_memories:
                    try:
                        mid = self.memory_index.memories.index(memory)
                    except ValueError:
                        continue
                    top_memories.append((memory, mid))
                    score_by_mid[mid] = float(s)
            # Find overlapping terms between seed and each result
            memory_terms_map = {}
            for memory, memory_id in top_memories:
                memory_terms = set(
                    term for term, ids in self.memory_index.inverted_index.items()
                    if memory_id in ids
                )
                memory_terms_map[memory_id] = memory_terms
            # Find terms that overlap between seed and each result
            seed_terms = memory_terms_map[seed_memory_id]
            overlapping_terms = set()
            fuzzy_matches = defaultdict(set)
            # First pass - exact matches
            for memory_id in memory_terms_map:
                if memory_id != seed_memory_id:
                    overlapping_terms.update(seed_terms & memory_terms_map[memory_id])
            # Second pass - fuzzy matches
            for seed_term in seed_terms:
                for memory_id in memory_terms_map:
                    if memory_id != seed_memory_id:
                        for term in memory_terms_map[memory_id]:
                            # Skip if terms are identical (prevent self-matches)
                            if seed_term.lower() == term.lower():
                                continue
                            ratio = fuzz.ratio(seed_term.lower(), term.lower())
                            if ratio >= self.fuzzy_search_threshold:  # Threshold for fuzzy matches
                                fuzzy_matches[seed_term].add(term)
                                overlapping_terms.add(term)

            if overlapping_terms or fuzzy_matches:
                self.logger.info(f"Found {len(overlapping_terms)} exact overlapping terms")
                self.logger.info(f"Found {len(fuzzy_matches)} fuzzy term matches")
                for seed_term, matches in fuzzy_matches.items():
                    self.logger.info(f"Fuzzy matches for '{seed_term}': {', '.join(matches)}")
                
                # Store the state for post-processing
                memory_update_state = {
                    'user_id': user_id,
                    'top_memories': top_memories,
                    'memory_terms_map': memory_terms_map,
                    'overlapping_terms': overlapping_terms,
                    'score_by_mid': score_by_mid,
                }

        # Replace timestamp generation with temporal expression
        current_time = datetime.now()
        temporal_expr = self.temporal_parser.get_temporal_expression(current_time)
        timestamp = temporal_expr.base_expression
        if temporal_expr.time_context:
            timestamp = f"{timestamp} in the {temporal_expr.time_context}"

        temporally_parsed_seed_memory = re.sub(r'\((\d{2}):(\d{2})\s*\[(\d{2}/\d{2}/\d{2})\]\)', 
            lambda m: f"({self.temporal_parser.get_temporal_expression(datetime.strptime(f'{m.group(1)}:{m.group(2)} {m.group(3)}', '%H:%M %d/%m/%y')).base_expression})", 
            seed_memory)

        memory_context += await self_context(self.runtime, [user_id], {user_id: user_name})
        selves = getattr(self.runtime, 'self_service', None)
        if selves and selves.config.enabled:
            memory_context = await selves.prompt_text(memory_context, [user_id], {user_id: user_name})
            temporally_parsed_seed_memory = await selves.prompt_text(temporally_parsed_seed_memory, [user_id], {user_id: user_name})
        rendered_user_content = self.prompt_formats['generate_dmn_thought'].format(
            memory_text=memory_context,
            seed_memory=temporally_parsed_seed_memory,
            timestamp=timestamp,  # Using natural language timestamp
            user_name=user_name,
            amygdala_response=self.amygdala_response
        )
        
        # personality temperature scaling based on memory density relative to top_k
        num_results = len(related_memories)

        if int(self.top_k) > 0:
            # Calculate inverse density: fewer memories = higher multiplier
            # Cap density at 1.0 to prevent going below 0.0
            density = min(1.0, num_results / max(1, int(self.top_k)))
            intensity_multiplier = 1.0 - density
        else:
            # Default to max intensity if top_k is 0 (edge case)
            # Corresponds to density = 0 in the formula
            density = 0.0
            intensity_multiplier = 1.0 
            
        # Calculate final intensity using the exact original clamping/scaling
        new_intensity = min(100, max(0, int(100 * intensity_multiplier)))
        # intensity already computed above as new_intensity and density already computed
        self.amygdala_response=new_intensity
        intensity_norm=new_intensity/100.0
        self.temperature=0.3+0.7*intensity_norm  # range [0.3, 1.0] — matches provider ceiling
        self.runtime.amygdala_response=new_intensity
        # Convert intensity to temperature before passing to API client
        self.runtime.update_api_temperature(self.temperature)

        top_p_value=0.98 if density<.33 else 0.95 if density<.66 else 0.92
        self.runtime.update_api_top_p(top_p_value)

        self.logger.info(f"Updated bot amygdala arousal to {new_intensity} based on memory density")
        self.logger.info(f"Updated bot top_p to {top_p_value:.2f} (banded density mapping)")

        system_prompt = self.system_prompts['dmn_thought_generation'].replace(
            '{amygdala_response}',
            str(self.amygdala_response)
        )
        try:
            thinking_traces = []
            if self.use_chronpression and _chronomic_filter is not None:
                chron_compression = 0.5 + intensity_norm * (self.chron_compression_max - 0.5)
                raw_texts = seed_memory + "\n\n" + "\n\n".join(m for m, _ in related_memories)
                new_thought = _chronomic_filter(raw_texts, compression=chron_compression).strip()
                self.logger.info(f"dmn.chronpression amygdala={new_intensity} compression={chron_compression:.3f} [{len(raw_texts)}→{len(new_thought)}ch] >> {new_thought}")
            else:
                # Use call_api with override parameters without changing global state
                api_kwargs = {
                    'user_content': rendered_user_content,
                    'system_prompt': system_prompt,
                    'temperature': self.temperature,
                    'log_context': {'flow': 'dmn'},
                }

                # Only add overrides if they're actually set
                if self.dmn_api_type:
                    api_kwargs['api_type_override'] = self.dmn_api_type
                if self.dmn_model:
                    api_kwargs['model_override'] = self.dmn_model

                new_thought = await self.runtime.call_api(**api_kwargs)
                new_thought, thinking_traces = separate_thinking_traces(new_thought)
                new_thought = clean_response(new_thought)

            self.logger.log({'event': 'dmn_generation_completed', 'user_id': user_id,
                             'generated_thought': new_thought,
                             'generation_method': 'chronpression' if self.use_chronpression else 'api'})
            # Freeze owner/evidence before insertion, then persist the reflection
            # and outbox. A second model call must not hold ordinary memory hostage.
            selves = getattr(self.runtime, 'self_service', None)
            self_episode = None
            if selves and (not self.use_chronpression or selves.config.include_chronpression):
                try:
                    overrides = {}
                    if self.dmn_api_type:
                        overrides['api_type_override'] = self.dmn_api_type
                    if self.dmn_model:
                        overrides['model_override'] = self.dmn_model
                    self_episode = await selves.prepare(new_thought, api_overrides=overrides)
                except Exception as error:
                    self.logger.error(f'DMN self consolidation failed: {error}')
                    self.logger.log({'event': 'self_consolidation_error', 'error': str(error)})
            elif selves:
                self.logger.log({'event': 'self_consolidation_skipped', 'reason': 'chronpression_not_enabled'})
            await store_thinking_traces(self.memory_index, user_id, user_name, thinking_traces)
            
            # Gather unique users from related memories
            memory_users = set()
            for memory, _ in related_memories:
                memory_id = self.memory_index.memories.index(memory)
                memory_user_id = next((uid for uid, mems in self.memory_index.user_memories.items() if memory_id in mems), None)
                if memory_user_id:
                    try:
                        resolved = await self.runtime.resolve_user(memory_user_id)
                        if resolved != user_name:
                            memory_users.add(resolved)
                    except Exception:
                        continue
            
            # Save generated thought as new memory
            timestamp = datetime.now().strftime('(%H:%M [%d/%m/%y])')
            users_str = PROMPTS.users_suffix.format(users=', '.join(memory_users)) if memory_users else ""
            # Clean username - remove all possible leading Discord role markers
            clean_name = re.sub(r'^[.!~*$]', '', user_name).strip()
            label = PROMPTS.chronpression_label if self.use_chronpression else PROMPTS.llm_label
            thought_memory = PROMPTS.thought_memory.format(
                label=label, name=clean_name, users=users_str,
                timestamp=timestamp, thought=new_thought,
            )
            # Store memory without metadata
            stored = False
            if self_episode:
                try:
                    await selves.enqueue(self_episode, memory_owner=str(user_id), memory_text=thought_memory)
                    stored = True
                except Exception as error:
                    self.logger.log({'event': 'self_consolidation_error', 'error': str(error),
                                     'episode_id': self_episode.id})
            if not stored:
                await self.memory_index.add_memory_async(user_id, thought_memory)

            # Spend decay_rate of the encountered overlap weight, without seed wear
            # or per-term random draws. Unique neighbour associations remain intact.
            if 'memory_update_state' in locals():
                thinned = self._thin_overlapping_associations(memory_update_state)
                if thinned:
                    self.memory_index._saver.request()
                    self.logger.info(f"dmn.thin neighbours={len(thinned)}")
                    self.logger.log({'event': 'dmn_neighbour_thinning', 'timestamp': datetime.now().isoformat(), 'thinned': {str(k): v for k, v in thinned.items()}})

            # Evict only after the generated thought and overlap thinning.
            self._cleanup_disconnected_memories()
            # Log successful thought generation
            self.logger.log({
                'event': 'dmn_thought_generated',
                'timestamp': datetime.now().isoformat(),
                'user_id': user_id,
                'user_name': user_name,
                'seed_memory': seed_memory,
                'system_prompt': system_prompt,
                'user_content': rendered_user_content,
                'generated_thought': new_thought,
                'amygdala_response': self.amygdala_response,
                'temperature': self.temperature
            })
            
        except Exception as e:
            error_msg = f"Failed to generate DMN thought: {str(e)}"
            self.logger.error(error_msg)
            # Log error in thought generation
            self.logger.log({
                'event': 'dmn_thought_error',
                'timestamp': datetime.now().isoformat(),
                'user_id': user_id,
                'user_name': user_name,
                'error': str(e)
            })

    def _thin_overlapping_associations(self, state):
        """Remove a deterministic fraction of surviving neighbour overlap postings."""
        rate = max(0.0, min(1.0, self.decay_rate))
        if rate == 0.0:
            return {}
        thinned = {}
        with self.memory_index._mut:
            associations = []
            for memory, mid in state['top_memories'][1:]:
                # IDs may shift while thought generation awaits the API.
                if (mid >= len(self.memory_index.memories) or
                        self.memory_index.memories[mid] != memory):
                    continue
                score = state['score_by_mid'].get(mid, 0.0)
                shared = state['memory_terms_map'][mid] & state['overlapping_terms']
                for term in shared:
                    weight = self.memory_index.inverted_index.get(term, []).count(mid)
                    if weight:
                        associations.append((weight, score, term, mid))
            if not associations:
                return {}
            total_weight = sum(weight for weight, _, _, _ in associations)
            energy = rate * total_weight + self._decay_remainder
            budget = min(total_weight, int(energy + 1e-12))
            self._decay_remainder = max(0.0, energy - budget)
            # Densest term-memory associations first; overlap score breaks ties.
            associations.sort(key=lambda item: (-item[0], -item[1], item[2], item[3]))
            for weight, score, term, mid in associations:
                if budget == 0:
                    break
                count = min(weight, budget)
                postings = list(self.memory_index.inverted_index[term])
                for _ in range(count):
                    postings.remove(mid)
                if postings:
                    self.memory_index.inverted_index[term] = postings
                else:
                    del self.memory_index.inverted_index[term]
                budget -= count
                entry = thinned.setdefault(mid, {
                    'score': round(score, 3), 'decay_rate': rate,
                    'postings_removed': 0, 'terms': [],
                })
                entry['postings_removed'] += count
                entry['terms'].append(term)
        return thinned

    def _cleanup_disconnected_memories(self):
        with self.memory_index._mut:
            connected=set()
            for v in self.memory_index.inverted_index.values():connected.update(v)
            disc=[i for i,m in enumerate(self.memory_index.memories) if m is not None and i not in connected]
            if not disc:return
            texts=[self.memory_index.memories[i] for i in disc]
            owners={}
            owner_ids={mid:[] for mid in disc}
            for uid,mems in self.memory_index.user_memories.items():
                for mid in mems:
                    if mid not in owner_ids:continue
                    owners.setdefault(mid,uid)
                    owner_ids[mid].append(uid)
            try:
                self.memory_index.archive_shadow_memories([
                    (self.memory_index.memories[mid], owner_ids[mid]) for mid in disc
                ])
            except Exception as e:
                self.logger.error(f"dmn.cleanup shadow archive failed; retaining {len(disc)} memories: {e!r}")
                return
            for i in disc:self.memory_index.memories[i]=None
            self.memory_index._compact()
        self.memory_index._saver.request()
        self.logger.info(f"dmn.cleanup removed={len(disc)}")
        self.logger.log({'event':'dmn_memory_cleanup','timestamp':datetime.now().isoformat(),'removed':len(disc),'owners':{str(k):v for k,v in owners.items()},'disconnected_memories':texts})

    def _disconnect_memory(self, memory_id: int | None, memory_text: str) -> bool:
        """Spend an unresolved trace's remaining index energy before cleanup."""
        if memory_id is None:
            return False
        with self.memory_index._mut:
            if (memory_id >= len(self.memory_index.memories)
                    or self.memory_index.memories[memory_id] != memory_text):
                self.logger.info(
                    f"dmn.disconnect skipped: mid={memory_id} stale or missing"
                )
                return False
            removed = 0
            for term in list(self.memory_index.inverted_index):
                postings = self.memory_index.inverted_index[term]
                if memory_id not in postings:
                    continue
                filtered = [mid for mid in postings if mid != memory_id]
                removed += len(postings) - len(filtered)
                if filtered:
                    self.memory_index.inverted_index[term] = filtered
                else:
                    del self.memory_index.inverted_index[term]
        self.memory_index._saver.request()
        self.logger.info(f"dmn.disconnect mid={memory_id} postings_removed={removed}")
        return True


    def set_mode(self, mode):
        """Update DMN parameters based on mode."""
        m = {k.lower(): k for k in self.modes}
        key = str(mode).strip().lower()
        if key not in m:
            raise ValueError(f"unknown mode: {mode}")
        p = self.modes[m[key]]
        self.combination_threshold = float(p["combination_threshold"])
        self.similarity_threshold = float(p["similarity_threshold"])
        self.decay_rate = float(p["decay_rate"])
        self.top_k = int(p["top_k"])
        self.fuzzy_overlap_threshold = int(p["fuzzy_overlap_threshold"])
        self.fuzzy_search_threshold = int(p["fuzzy_search_threshold"])
        self.thin_p_min = float(p.get("thin_p_min", self.thin_p_min))
        self.thin_p_max = float(p.get("thin_p_max", self.thin_p_max))
