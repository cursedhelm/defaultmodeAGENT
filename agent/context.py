"""
Shared context-building pipeline used by both discord_bot.py and spike.py.

Extracted from discord_bot.py to avoid circular imports (discord_bot imports spike,
so spike can't import discord_bot). Both pipelines now get identical context formatting.
"""

import asyncio
import re
from datetime import datetime
from pydantic import BaseModel, Field
from chunker import truncate_middle
from history import normalized_history_message
from dmn.hippocampus import Hippocampus, HippocampusConfig
from bot_config import config
from tokenizer import count_tokens
from history_compression import compress_history_body


class ContextPrompts(BaseModel):
    """Hardcoded prompt scaffolding — the fixed frame every persona prompt sees.

    These strings are the interface contract between the code and the YAML
    persona prompts: the tags and headers here are what a system prompt can
    reliably refer to ("the conversation", "your memories").
    """
    simple_message_line: str = Field(default="@{name}: {content}")
    message_line: str = Field(default="@{name} ({temporal}): {content}")
    reaction_entry: str = Field(default="@{user}: {emoji}")
    reactions_suffix: str = Field(default="\n(Reactions: {reactions})")
    memory_block_header: str = Field(default="{count} Potentially Relevant Memories:\n<memories>\n")
    memory_entry: str = Field(default="[Relevance: {score:.2f}] {memory}\n")
    memory_block_footer: str = Field(default="</memories>\n\n")
    conversation_block_header: str = Field(default="**Ongoing Channel Conversation:**\n\n<conversation>\n")
    conversation_block_footer: str = Field(default="</conversation>\n")


PROMPTS = ContextPrompts()




def process_history_dual(msgs, reactions_map, temporal_parser, truncation_len, harsh_truncation_len=None):
    """Newest-first history → full reflection text and disposable prompt text."""
    simple_lines = []
    formatted_list = []
    trunc_len = harsh_truncation_len or truncation_len

    for age, msg in enumerate(msgs):
        original_id = msg.id
        msg = normalized_history_message(msg)
        name, sanitized, mentions = msg.author_name, msg.content, msg.mentions
        simple_lines.append(PROMPTS.simple_message_line.format(name=name, content=sanitized))
        truncated = compress_history_body(
            sanitized, trunc_len, age, config.conversation, mentions=mentions
        )
        local_ts = msg.created_at.astimezone().replace(tzinfo=None)
        ts_str = local_ts.strftime("%H:%M [%d/%m/%y]")
        temporal = temporal_parser.get_temporal_expression(ts_str)
        formatted = PROMPTS.message_line.format(name=name, temporal=temporal.base_expression, content=truncated)

        # look up reactions from separate map
        msg_reactions = reactions_map.get(original_id, reactions_map.get(msg.id, {}))
        if msg.reactions:
            msg_reactions = {reaction.emoji: [user.name for user in reaction.users] for reaction in msg.reactions}
        if msg_reactions:
            rxn_parts = [PROMPTS.reaction_entry.format(user=u, emoji=emoji) for emoji, users in msg_reactions.items() for u in users]
            if rxn_parts:
                formatted += PROMPTS.reactions_suffix.format(reactions=' '.join(rxn_parts))

        formatted_list.append(formatted)

    simple_lines.reverse()
    formatted_list.reverse()
    return '\n'.join(simple_lines), formatted_list


def fit_ranked_entries(entries, header_template, footer="", max_tokens=None):
    """Fit ranked, already-rendered entries into a final prompt budget.

    Entries that do not fit are skipped so one large item cannot hide shorter,
    lower-ranked items.  Counting the complete prospective block also includes
    framing overhead and avoids relying on token-count additivity.
    """
    if not entries:
        return ""

    selected = []
    for entry in entries:
        prospective = header_template.format(count=len(selected) + 1)
        prospective += "".join((*selected, entry))
        prospective += footer
        if max_tokens is None or count_tokens(prospective) <= max_tokens:
            selected.append(entry)

    if not selected:
        return ""
    return header_template.format(count=len(selected)) + "".join(selected) + footer


def build_memory_context(
    relevant_memories,
    temporal_parser,
    truncation_len,
    max_tokens=None,
):
    """Format ranked memories, then enforce the final prompt-token budget."""
    if not relevant_memories:
        return ""
    timestamp_pattern = r'\((\d{2}):(\d{2})\s*\[(\d{2}/\d{2}/\d{2})\]\)'
    entries = []
    for memory, score in relevant_memories:
        parsed = re.sub(
            timestamp_pattern,
            lambda m: f"({temporal_parser.get_temporal_expression(datetime.strptime(f'{m.group(1)}:{m.group(2)} {m.group(3)}', '%H:%M %d/%m/%y')).base_expression})",
            memory
        )
        truncated = truncate_middle(parsed, max_tokens=truncation_len)
        entries.append(PROMPTS.memory_entry.format(score=score, memory=truncated))
    return fit_ranked_entries(
        entries,
        PROMPTS.memory_block_header,
        PROMPTS.memory_block_footer,
        max_tokens=max_tokens,
    )


def build_conversation_context(formatted_msgs):
    """wrap formatted messages in conversation tags"""
    ctx = PROMPTS.conversation_block_header
    for msg in formatted_msgs:
        ctx += f"{msg}\n"
    ctx += PROMPTS.conversation_block_footer
    return ctx


async def get_or_create_hippocampus(bot):
    """lazy init hippocampus per bot instance"""
    if not hasattr(bot, '_hippocampus') or bot._hippocampus is None:
        profile = config.embedding.model_copy(deep=True)
        bot._hippocampus = Hippocampus(HippocampusConfig(
            embedding_provider=profile.provider, embedding_model=profile.model,
            blend_factor=config.persona.reranking_blend_factor),
            logger=getattr(bot, 'logger', None), embedding_config=profile)
    return bot._hippocampus


def _observe_recalled_memories(bot, memories):
    """Optional synchronous presentation hook; preserve the selected values and policy."""
    try:
        observer = getattr(bot, 'on_memories_recalled', None)
        if observer is not None:
            observer(tuple(memories))
    except Exception:
        # A disconnected display must not change recall or turn a reply into an error.
        pass
    return memories


async def rerank_if_enabled(bot, candidate_memories, search_query, logger=None, memory_index=None):
    """Shared reranking logic — wraps hippocampus reranking with threshold math.

    memory_index supplies each candidate's live term bag; without it the
    hippocampus derives bags from the memory text.
    Returns the (possibly reranked) memory list.
    """
    if not candidate_memories:
        return _observe_recalled_memories(bot, [])

    if config.persona.use_hippocampus_reranking:
        hippocampus = await get_or_create_hippocampus(bot)
        amygdala_scale = bot.amygdala_response / 100.0
        bandwidth = config.persona.hippocampus_bandwidth
        mood_coeff = config.persona.mood_coefficient
        threshold = max(
            config.persona.minimum_reranking_threshold,
            bandwidth - (mood_coeff * amygdala_scale)
        )
        if logger:
            logger.info(
                f"Memory reranking threshold: {threshold:.3f} "
                f"(bandwidth: {bandwidth}, amygdala: {bot.amygdala_response}%, "
                f"influence: {mood_coeff * amygdala_scale:.3f})"
            )
        term_bags = None
        if memory_index is not None and hasattr(memory_index, 'term_bags'):
            try:
                term_bags = await asyncio.to_thread(
                    memory_index.term_bags, [str(m[0]) for m in candidate_memories])
            except Exception as exc:
                if logger:
                    logger.warning(f"Term bag lookup failed; using text-derived bags: {exc}")
        relevant = await hippocampus.rerank_memories(
            query=search_query,
            memories=candidate_memories,
            threshold=threshold,
            blend_factor=config.persona.reranking_blend_factor,
            term_bags=term_bags,
        )
        if logger:
            logger.info(f"Found {len(relevant)} memories above threshold {threshold:.3f}")
        return _observe_recalled_memories(bot, relevant)
    else:
        if logger and candidate_memories:
            logger.info(f"Using memories without reranking: {len(candidate_memories)} memories")
        return _observe_recalled_memories(bot, candidate_memories)
