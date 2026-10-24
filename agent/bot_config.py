import os
from dotenv import load_dotenv
from pydantic import BaseModel, Field, field_validator
from typing import ClassVar, Set, Dict, Literal
from logger.logger import BotLogger
from datetime import datetime, timedelta
from api_schema import PersistableModel, SamplingConfig, ProviderOptions, RequestTimeoutConfig

# Force reload of .env file
if os.path.exists('.env'):
    load_dotenv(override=True)

class LogConfig(BaseModel):
    """Logging configuration and paths"""
    base_log_dir: str = Field(default="cache")
    jsonl_pattern: str = Field(default="bot_log_{bot_id}.jsonl")
    db_pattern: str = Field(default="bot_log_{bot_id}.db")
    log_level: str = Field(default='INFO')
    log_format: str = Field(default='%(asctime)s - %(levelname)s - %(message)s')

    enable_console: bool = Field(default=True, description="Enable console logging")
    enable_jsonl: bool = Field(default=False, description="Deprecated; JSONL is generated only for exports")
    enable_sql: bool = Field(default=True, description="Enable authoritative per-agent SQLite logging")


class APIConfig(BaseModel):
    """Credential references and default GitHub repository selection."""
    discord_token: str | None = Field(default_factory=lambda: os.getenv('DISCORD_TOKEN'))
    github_token: str | None = Field(default_factory=lambda: os.getenv('GITHUB_TOKEN'))
    github_repo: str | None = Field(default='EveryOneIsGross/scratchTHOUGHTS')
    notion_api_key: str | None = Field(default_factory=lambda: os.getenv('NOTION_API_KEY'))


class ProviderSettings(PersistableModel):
    """Non-secret provider defaults; API keys are resolved only at the boundary."""
    model_name: str
    api_base: str | None = None
    require_auth: bool = False
    timeouts: RequestTimeoutConfig = Field(default_factory=RequestTimeoutConfig)
    model_list_timeout_seconds: float = Field(default=30, gt=0, le=300, description="Timeout for model discovery, including cold server catalogue scans")
    model_list_cache_seconds: float = Field(default=60, ge=0, le=3600, description="Reuse discovered llama-server and Unsloth models across TUI selectors; zero disables caching")
    embedding_model: str | None = None
    embedding_api_base: str | None = None
    sampling: SamplingConfig = Field(default_factory=SamplingConfig)
    options: ProviderOptions = Field(default_factory=ProviderOptions)


class ProvidersConfig(PersistableModel):
    openai: ProviderSettings = Field(default_factory=lambda: ProviderSettings(model_name='gpt-4.1-mini', embedding_model='text-embedding-3-small'))
    anthropic: ProviderSettings = Field(default_factory=lambda: ProviderSettings(model_name='claude-haiku-4-5'))
    gemini: ProviderSettings = Field(default_factory=lambda: ProviderSettings(model_name='gemini-3-flash-preview', embedding_model='gemini-embedding-001'))
    openrouter: ProviderSettings = Field(default_factory=lambda: ProviderSettings(model_name='moonshotai/kimi-k2:free', api_base='https://openrouter.ai/api/v1', embedding_model='openai/text-embedding-3-small'))
    ollama: ProviderSettings = Field(default_factory=lambda: ProviderSettings(model_name='gemma4:12b', api_base='http://localhost:11434', embedding_model='all-minilm:latest'))
    llama_server: ProviderSettings = Field(default_factory=lambda: ProviderSettings(model_name='unsloth/gemma-4-E2B-it-GGUF:Q4_K_XL', api_base='http://127.0.0.1:8888'))
    vllm: ProviderSettings = Field(default_factory=lambda: ProviderSettings(model_name='google/gemma-3-4b-it', api_base='http://localhost:4000'))
    unsloth: ProviderSettings = Field(default_factory=lambda: ProviderSettings(model_name='gemma-4-26B-A4B-it-GGUF', api_base='http://localhost:8888', options=ProviderOptions(reasoning={'enabled': True})))

    def for_provider(self, name: str) -> ProviderSettings:
        field = name.replace('-', '_')
        if field not in type(self).model_fields:
            raise ValueError(f'Unsupported API type: {name}')
        return getattr(self, field)


class FileConfig(BaseModel):
    allowed_extensions: Set[str] = Field(default={'.py','.js','.html','.css','.json','.md','.txt'})
    allowed_image_extensions: Set[str] = Field(default={'.jpg','.jpeg','.png','.gif','.bmp'})
    allowed_audio_extensions: Set[str] = Field(default={'.mp3','.wav','.m4a','.ogg','.flac'})
    allowed_video_extensions: Set[str] = Field(default={'.mp4','.mov','.webm','.mkv'})
    allowed_document_extensions: Set[str] = Field(default={
        '.doc','.docx','.docm',
        '.ppt','.pptx','.pptm',
        '.xls','.xlsx','.xlsm','.xlsb',
        '.odt','.ods','.odp',
        '.rtf','.epub','.csv','.pdf',
    })

    # single source of truth
    use_chronpression: bool = Field(default=True, description="Compress attachment text over budget; when disabled, replace the middle with ...")
    chronpress_target_chars: int = Field(default=8000, ge=3)
    audio_max_seconds: int = Field(default=30)
    video_max_seconds: int = Field(default=60)
    video_frame_rate: int = Field(default=1)


class SearchConfig(BaseModel):
    """Search and indexing configuration"""
    max_tokens: int = Field(default=8000)
    context_chunks: int = Field(default=4)
    chunk_percentage: int = Field(default=10)

class ConversationConfig(BaseModel):
    """Conversation handling configuration"""
    max_history: int = Field(default=32)
    minimal_history: int = Field(default=12)
    truncation_length: int = Field(default=768)
    harsh_truncation_length: int = Field(default=256)
    web_content_truncation_length: int = Field(default=8000)
    context_compression_enabled: bool = Field(default=False, description="Compress prompt history in budget and age passes; otherwise use existing truncation")
    compression_recent_messages: int = Field(default=4, ge=1, description="Newest history messages exempt from age compression (still subject to the message budget)")
    compression_half_life: float = Field(default=8.0, gt=0, description="Message distance over which remaining compressible detail halves")
    compression_max: float = Field(default=0.8, ge=0, le=0.8, description="Maximum age compression strength")

class PersonaConfig(BaseModel):
    """Persona and response configuration"""
    default_amygdala_response: int = Field(default=70)
    temperature: float = Field(default_factory=lambda: 70/100.0)
    hippocampus_bandwidth: float = Field(default=0.70) 
    memory_capacity: int = Field(default=32)
    use_hippocampus_reranking: bool = Field(default=True)
    reranking_blend_factor: float = Field(default=0.5, description="Weight for blending initial search scores with reranking similarity (0-1)") 
    minimum_reranking_threshold: float = Field(default=0.64, description="Minimum threshold for reranked memories") 
    mood_coefficient: float = Field(default=0.15, description="Coefficient (0-1) that controls how strongly amygdala state lowers or raises the memory-selection threshold")

class SystemConfig(BaseModel):
    """System-wide configuration"""
    poll_interval: int = Field(default=120)
    tick_rate: int = Field(default=800, ge=1)

class AttentionConfig(BaseModel):
    """Attention mechanism configuration"""
    threshold: int = Field(default=60, description="Fuzzy match threshold for attention triggers (0-100)")
    default_top_n: int = Field(default=32, ge=1, description="Maximum readable topics supported by surviving memory associations")
    default_min_occ: int = Field(default=8, ge=2, description="Distinct-memory support target; small corpora use a floor of at least two")
    refresh_interval_hours: int = Field(default=24, description="Theme snapshot expiry metadata; index changes refresh themes immediately on demand")
    cooldown_minutes: float = Field(default=0.30, description="Minutes between attention trigger activations")

    stop_words: Set[str] = Field(default_factory=lambda: {
        'the', 'and', 'or', 'but', 'in', 'on', 'at', 'to', 'for', 'of', 'with',
        'by', 'from', 'up', 'about', 'into', 'through', 'during', 'before',
        'after', 'above', 'below', 'between', 'among', 'is', 'are', 'was',
        'were', 'be', 'been', 'being', 'have', 'has', 'had', 'do', 'does',
        'did', 'will', 'would', 'could', 'should', 'may', 'might', 'must',
        'can', 'shall', 'this', 'that', 'these', 'those', 'i', 'you', 'he',
        'she', 'it', 'we', 'they', 'me', 'him', 'her', 'us', 'them', 'my',
        'your', 'his', 'its', 'our', 'their', 'mine', 'yours', 'ours',
        'theirs', 'a', 'an', 'some', 'any', 'all', 'each', 'every', 'no',
        'none', 'one', 'two', 'three', 'first', 'second', 'last', 'next',
        'other', 'another', 'more', 'most', 'much', 'many', 'few', 'little',
        'less', 'least', 'only', 'just', 'even', 'also', 'too', 'very',
        'quite', 'rather', 'so', 'such', 'how', 'what', 'when', 'where',
        'why', 'who', 'which', 'whose', 'whom', 'if', 'unless', 'until',
        'while', 'since', 'because', 'as', 'than', 'then', 'now', 'here',
        'there', 'yes', 'no', 'not', 'dont', 'doesnt', 'didnt', 'wont',
        'wouldnt', 'couldnt', 'shouldnt', 'cant', 'isnt', 'arent', 'wasnt',
        'werent', 'hasnt', 'havent', 'hadnt'
    })

    @property
    def refresh_interval(self) -> timedelta:
        """Get refresh interval as timedelta"""
        return timedelta(hours=self.refresh_interval_hours)

    @property
    def cooldown(self) -> timedelta:
        """Get cooldown as timedelta"""
        return timedelta(minutes=self.cooldown_minutes)

class DMNConfig(BaseModel):
    """DMN configuration"""
    tick_rate: int = Field(default=240, ge=1, description="DMN heartbeat period in seconds; missed beats are skipped while a cycle is queued or running")
    temperature: float = Field(default=0.7, description="Base creative temperature")
    temperature_max: float = Field(default=1.8)
    combination_threshold: float = Field(default=0.2, description="Minimum relevance score for memory combinations")
    decay_rate: float = Field(default=0.1, description="Rate at which used memory weights decrease")
    top_k: int = Field(default=24, description="Top k memories to consider for combination")
    density_multiplier: float = Field(default=2.1, description="Multiplier for density-based temperature scaling")
    fuzzy_overlap_threshold: int = Field(default=80, description="Minimum fuzzy overlap threshold for memory combination")
    fuzzy_search_threshold: int = Field(default=90, description="Minimum fuzzy search threshold for term matching")
    max_memory_length: int = Field(default=64, description="Maximum length of a memory based on truncate_middle function")
    similarity_threshold: float = Field(default=0.5, description="Minimum similarity score for memory relevance")

    # DMN-specific API settings
    dmn_api_type: str | None = Field(default=None, description="API type for DMN processor (ollama, openai, anthropic, etc.)")
    dmn_model: str | None = Field(default=None, description="Model name for DMN processor")

    # Chronomic distillation mode (replaces LLM call with chronomic_filter)
    use_chronpression: bool = Field(default=False, description="Use chronomic compression instead of LLM for DMN thought distillation")
    chron_compression_max: float = Field(default=0.99, description="Maximum compression ratio for chronomic distillation at full amygdala arousal (0.0-1.0)")

    # Neighbour thinning probability bounds (similarity-graded)
    thin_p_min: float = Field(default=0.05, description="Min per-term removal probability for distant neighbours")
    thin_p_max: float = Field(default=0.6, description="Max per-term removal probability for close neighbours (s≈1)")

    # Memory presets
    modes: Dict[str, Dict[str, float]] = Field(default_factory=lambda: {
        "forgetful": {
            "combination_threshold": 0.02,
            "similarity_threshold": 0.2,
            "decay_rate": 0.5,
            "top_k": 24,
            "fuzzy_overlap_threshold": 70,
            "fuzzy_search_threshold": 80,
            "thin_p_min": 0.1,
            "thin_p_max": 0.8,
        },
        "homeostatic": {
            "combination_threshold": 0.3,
            "similarity_threshold": 0.3,
            "decay_rate": 0.25,
            "top_k": 16,
            "fuzzy_overlap_threshold": 80,
            "fuzzy_search_threshold": 90,
            "thin_p_min": 0.05,
            "thin_p_max": 0.6,
        },
        "conservative": {
            "combination_threshold": 0.8,
            "similarity_threshold": 0.4,
            "decay_rate": 0.15,
            "top_k": 8,
            "fuzzy_overlap_threshold": 90,
            "fuzzy_search_threshold": 95,
            "thin_p_min": 0.02,
            "thin_p_max": 0.4,
        }
    })

class SelfConsolidationConfig(BaseModel):
    """Optional relational identity derived from DMN reflections."""
    enabled: bool = Field(default=False)
    top_k: int = Field(default=16, ge=1, le=100)
    similarity_threshold: float = Field(default=0.2, ge=0, le=1)
    context_tokens: int = Field(default=4096, ge=256)
    document_tokens: int = Field(default=1024, ge=64)
    temperature: float = Field(default=0.3, ge=0, le=2)
    include_chronpression: bool = Field(default=False, description="Allow a model consolidation turn after local DMN distillation")
    retry_seconds: float = Field(default=240, ge=1, description="Retry pending self consolidation after an error or processing pause")


class SpikeConfig(BaseModel):
    """Spike processor configuration - handles orphaned memory outreach"""
    enabled: bool = Field(default=True)
    database_filename: str = Field(default='dmn.spike.sqlite3', min_length=1)
    context_n: int = Field(default=50, ge=1, description='Initial message count to compress per surface')
    max_expansion: int = Field(default=150, ge=1, description='Maximum message count for tie-breaking expansion')
    expansion_step: int = Field(default=25, ge=1, description='Step size when expanding context for ties')
    match_threshold: float = Field(default=0.35, ge=0, le=1, description='Minimum score for surface to be viable')
    compression_ratio: float = Field(default=0.6, ge=0, le=1, description='Chronpression ratio for surface context')
    cooldown_seconds: int = Field(default=120, ge=0, description='Minimum seconds between outward messages')
    max_surfaces: int = Field(default=8, ge=1, description='Maximum recent surfaces to consider')
    recency_window_hours: int = Field(default=512, ge=1, description='Hours to look back for engaged surfaces')
    memory_k: int = Field(default=12, ge=1, description='Number of memories to retrieve for context')
    memory_truncation: int = Field(default=512, ge=32, description='Max tokens per memory in context')
    theme_weight: float = Field(default=0.3, ge=0, le=1, description='Weight for theme resonance in scoring (0-1)')
    max_tool_actions: int = Field(default=3, ge=1, le=8, description='Maximum local tool calls in one SEEKING episode')
    max_attempts_per_memory: int = Field(default=1, ge=1, le=10, description='Maximum completed SEEKING episodes for one source memory')
    decision_temperature: float = Field(default=0.5, ge=0, le=2)
    allow_channel_outreach: bool = Field(default=True)
    allow_direct_messages: bool = Field(default=True)
    allow_agent_tools: bool = Field(default=True)
    allow_memory_search: bool = Field(default=True)
    release_on_silence: bool = Field(default=True)

class EmbeddingConfig(BaseModel):
    """Pydantic model for embedding configuration."""
    provider: str = Field( default='ollama', description="Provider for embedding service" )
    model: str = Field( default='all-minilm', description="Specific model for embeddings" )
    api_base: str = Field( default='http://localhost:11434', description="Base URL for Ollama API" )
    max_embed_tokens: int = Field(default=160, ge=8, description="Maximum tokens per embedding request")
    passage_tokens: int = Field(default=384, ge=32, description="Small bookshelf embedding passages within larger reading chunks")
    dimensions: int | None = Field(default=384, ge=1, description="Expected vector dimensions; null discovers them automatically")
    enabled: bool = Field(default=False, description="Use this profile for recall, bookshelf, and shared todo embeddings")
    hf_repo: str = Field(default='unsloth/embeddinggemma-2-GGUF:UD-Q4_K_XL', description="Hugging Face model for llama serve")
    executable: str = Field(default='llama', description="llama.cpp launcher executable")
    batch_items: int = Field(default=16, ge=1, le=512)
    batch_tokens: int = Field(default=2048, ge=8)
    max_work_passages: int = Field(default=256, ge=1)
    cache_vectors: int = Field(default=5000, ge=1)
    queue_limit: int = Field(default=32, ge=1)
    queue_timeout: float = Field(default=30, gt=0)

class HippocampusConfig(BaseModel):
    """Pydantic model for Hippocampus configuration - provides vector embeddings for downstream search."""
    embedding_provider: str = Field(default='ollama', description="Provider for embedding service")
    embedding_model: str = Field(default='all-minilm:latest', description="Model to use for embeddings")
    blend_factor: float = Field(default=0.7, description="Weight for blending initial search scores with embedding similarity (0-1)")

class TodoConfig(BaseModel):
    """Shared todo service, ranking, and migration configuration."""
    enabled: bool = Field(default=True)
    database_path: str = Field(default='cache/shared/todos.sqlite3', min_length=1)
    max_items: int = Field(default=5, ge=1, le=100)
    embedding_provider: Literal['openai', 'openrouter', 'ollama', 'llama-server', 'vllm', 'unsloth', 'gemini'] = Field(default='ollama')
    embedding_model: str = Field(default='all-minilm:latest', min_length=1)
    embedding_api_base: str | None = None
    embedding_revision: str | None = None
    embedding_profile_explicit: bool = False
    max_embed_tokens: int = Field(default=256, ge=8)
    semantic_remove_threshold: float = Field(default=0.55, ge=-1.0, le=1.0)
    semantic_ambiguity_margin: float = Field(default=0.05, ge=0.0, le=2.0)
    import_directory: str | None = Field(default=None)


class BookshelfConfig(BaseModel):
    """Per-agent document store and hybrid chunk index configuration."""
    enabled: bool = Field(default=True)
    database_filename: str = Field(default='bookshelf.sqlite3', min_length=1)
    max_file_bytes: int = Field(default=104857600, ge=1024)
    chunk_target_tokens: int = Field(default=1200, ge=1024)
    embedding_passage_tokens: int = Field(default=384, ge=32, description='Small embedding passages within full reading chunks')
    embedding_provider: Literal['openai', 'openrouter', 'ollama', 'llama-server', 'vllm', 'unsloth', 'gemini'] = Field(default='ollama')
    embedding_model: str = Field(default='all-minilm:latest', min_length=1)
    embedding_api_base: str | None = None
    embedding_revision: str | None = None
    max_embed_tokens: int = Field(default=1200, ge=8)
    embedding_batch_size: int = Field(default=16, ge=1, le=512)
    ingestion_stale_seconds: int = Field(default=3600, ge=60)
    hybrid_blend: float = Field(default=0.45, ge=0.0, le=1.0)
    candidate_pool: int = Field(default=64, ge=1)
    semantic_scan_limit: int = Field(default=5000, ge=1)
    embedding_search_max_chunks: int = Field(default=8, ge=1, description="Maximum missing parent chunks warmed by a foreground search")
    max_media_per_chunk: int = Field(default=4, ge=0, le=32)


class ReadingConfig(BaseModel):
    """Background READER loop, independently routable from chat and DMN."""
    enabled: bool = Field(default=True)
    tick_rate: int | None = Field(default=None, ge=1, description='Optional READER-specific override; otherwise use system.tick_rate.')
    offbeat: bool = Field(default=True, description='Schedule READER halfway between DMN beats; round the reading interval up to whole DMN periods and skip missed ticks')
    reader_api_type: str | None = Field(default=None)
    reader_model: str | None = Field(default=None)
    temperature: float = Field(default=0.7, ge=0.0, le=2.0)
    memory_candidates: int = Field(default=32, ge=1)
    memory_limit: int = Field(default=12, ge=1)
    prior_limit: int = Field(default=8, ge=0)
    memory_truncation: int = Field(default=256, ge=16)
    prompt_context_tokens: int = Field(default=6000, ge=256)
    selection_limit: int = Field(default=5, ge=1, le=25)
    prior_scope: Literal['global', 'agent'] = Field(default='global')

class CommandConfig(BaseModel):
    """Platform-neutral command and self-action authority policy."""
    system_commands: Set[str] = Field(default={ 'kill', 'resume', 'get_logs', 'dmn', 'reader', 'mentions', 'persona', 'search_memories', 'spike' })
    management_commands: Set[str] = Field(default={ 'add_memory', 'index_repo', 'reranking', 'clear_memories', 'attention', 'spike' })
    general_commands: Set[str] = Field(default={ 'summarize', 'ask_repo', 'repo_file_chat', 'analyze_file' })
    bot_action_commands: Set[str] = Field(default={ 'help', 'dmn', 'reader', 'persona', 'add_memory', 'ask_repo', 'search_memories', 'kill', 'attention', 'todo', 'goal', 'todont' })


class DiscordConfig(BaseModel):
    """Discord-specific configuration"""
    channel_id: str | None = Field(default=None)
    bot_manager_role: str = Field(default='Ally')
    sync_slash_commands: bool = Field(default=True)
    slash_guild_id: str | None = Field(default=None)
    global_slash_commands: bool = Field(default=False)
    




    def has_command_permission(self, command_name: str, ctx) -> bool:
        from interactions import CommandRequest, SurfaceRef
        from turns import identity_for
        from agent_commands import command_allowed
        adapter = ctx.bot._adapter
        request = CommandRequest(command_name, '', adapter.identity(ctx.author), identity_for(ctx.bot),
            SurfaceRef(str(ctx.channel.id), getattr(ctx.channel, 'name', 'DM'), 'discord', ctx.guild is None))
        return command_allowed(request, config.commands)

    def has_interaction_permission(self, command_name: str, interaction) -> bool:
        from interactions import CommandRequest, SurfaceRef
        from turns import identity_for
        from agent_commands import command_allowed
        bot = interaction.client
        request = CommandRequest(command_name, '', bot._adapter.identity(interaction.user), identity_for(bot),
            SurfaceRef(str(interaction.channel_id), getattr(interaction.channel, 'name', 'DM'), 'discord', interaction.guild is None))
        return command_allowed(request, config.commands)
    
class PromptSchema(BaseModel):
    """Single source of truth for required prompt template variables.

    Use PromptSchema.required_system and PromptSchema.required_formats
    in both the TUI validator and discord_bot.py format-string checks.
    """

    required_system: ClassVar[Dict[str, Set[str]]] = {
        "default_chat": {"amygdala_response"},
        "default_web_chat": {"amygdala_response"},
        "repo_file_chat": {"amygdala_response"},
        "channel_summarization": {"amygdala_response"},
        "ask_repo": {"amygdala_response"},
        "thought_generation": {"amygdala_response"},
        "file_analysis": {"amygdala_response"},
        "image_analysis": {"amygdala_response"},
        "combined_analysis": {"amygdala_response"},
        "spike_engagement": {"amygdala_response", "themes"},
        "spike_action_selection": {"agent_name", "amygdala_response", "themes"},
        "spike_action_reflection": {"agent_name", "amygdala_response", "themes"},
        "bookshelf_selection": {"amygdala_response", "themes"},
        "reading_reflection": {"amygdala_response", "themes"},
        "self_consolidation": {"agent_name", "user_name", "amygdala_response"},
        "attention_triggers": set(),
    }
    required_formats: ClassVar[Dict[str, Set[str]]] = {
        "chat_with_memory": {"assembled_context", "user_name", "user_message"},
        "introduction": {"assembled_context", "user_name", "user_message"},
        "introduction_web": {"assembled_context", "user_name", "user_message"},
        "analyze_code": {"assembled_context", "code_content", "user_name", "user_message"},
        "summarize_channel": {"assembled_context", "content"},
        "ask_repo": {"assembled_context", "question"},
        "repo_file_chat": {"file_path", "code_type", "repo_code", "user_task_description", "assembled_context"},
        "generate_thought": {"user_name", "memory_text"},
        "analyze_image": {"assembled_context", "filename", "user_message", "user_name"},
        "analyze_file": {"assembled_context", "filename", "file_content", "user_message", "user_name"},
        "analyze_combined": {"assembled_context", "image_files", "text_files", "user_message", "user_name"},
        "spike_engagement": {"tension_desc", "memory", "memory_context", "conversation_context", "location", "timestamp"},
        "spike_action_selection": {"source_user", "memory", "surface_context", "related_users", "timestamp"},
        "spike_action_reflection": {"memory", "action_context", "result_context", "grounding_context", "timestamp"},
        "bookshelf_choose_book": {"curiosity_seed", "candidate_books", "timestamp"},
        "reading_reflection": {"book_metadata", "position", "section_text", "memory_context", "prior_reading_context", "timestamp"},
        "self_consolidation": {"agent_name", "user_name", "current_self", "reflection", "associated_memories", "timestamp"},
    }


class BridgeRouteConfig(BaseModel):
    source_platform: str
    source_surface: str
    target_platform: str
    target_surface: str
    include_private: bool = False
    include_agents: bool = False


class InteractionConfig(BaseModel):
    """Cross-host coordination and explicitly configured identity/bridge policy."""
    completed_turns: int = Field(default=2048, ge=1)
    max_pending_turns: int = Field(default=64, ge=1)
    pause_background_during_foreground: bool = Field(default=True, description="Defer background cognition while foreground turns are queued or active; finish any inference already running")
    inference_log_interval_seconds: float = Field(default=30, ge=0, description="Elapsed-time log interval for queued/running inference; 0 disables periodic updates")
    turn_timeout_seconds: float | None = Field(default=None, gt=0, description="Whole-turn deadline in seconds; null lets inference finish")
    principal_aliases: Dict[str, str] = Field(default_factory=dict)
    bridge_routes: list[BridgeRouteConfig] = Field(default_factory=list)

    @field_validator('principal_aliases')
    @classmethod
    def valid_aliases(cls, aliases):
        from interactions import canonical_key
        for source, target in aliases.items():
            if ':' not in source or ':' not in target or any(c in source + target for c in '\\ /\0'):
                raise ValueError('Identity aliases must use namespaced principal keys')
            canonical_key(source, aliases)
        return aliases


class TUIConfig(BaseModel):
    """Local room dispatch and managed media limits."""
    log_refresh_seconds: Literal[0, 5, 10, 30] = Field(default=5, description="Logs page refresh interval; 0 starts with automatic refresh off")
    max_chain_turns: int = Field(default=12, ge=1, le=100)
    max_chain_depth: int = Field(default=8, ge=1, le=100)
    max_pending_turns: int = Field(default=64, ge=1)
    turn_timeout_seconds: float | None = Field(default=None, gt=0, description="Local turn deadline in seconds; null lets inference finish")
    max_attachment_bytes: int = Field(default=100 * 1024 * 1024, ge=1)


class VizConfig(BaseModel):
    """Limits for disposable visualization files."""
    projection_cache_entries: int = Field(default=8, ge=1, le=100)
    projection_cache_max_mb: int = Field(default=64, ge=1, le=4096)


class WebConfig(BaseModel):
    """Local operator interface; agent execution remains governed by existing settings."""
    host: Literal['127.0.0.1', 'localhost', '::1'] = '127.0.0.1'
    port: int = Field(default=8765, ge=1024, le=65535)
    default_theme: Literal['pink', 'dark', 'mono'] = 'pink'
    page_size: int = Field(default=30, ge=1, le=200)
    max_page_size: int = Field(default=200, ge=1, le=1000)
    event_buffer: int = Field(default=256, ge=16, le=4096)
    event_keepalive_seconds: float = Field(default=15, ge=1, le=60)
    operation_history: int = Field(default=256, ge=16, le=4096)
    process_log_lines: int = Field(default=500, ge=10, le=10000)
    viz_max_points: int = Field(default=15000, ge=100, le=100000)


class CLIConfig(BaseModel):
    """Terminal presentation and connection defaults; cognition retains its own controls."""
    provider: str | None = Field(default=None, description="Saved CLI generation provider; null opens a disconnected prompt")
    model: str | None = None
    actor_id: str = Field(default='tui:user:local', min_length=1, max_length=140)
    actor_name: str = Field(default='operator', min_length=1, max_length=128)
    session_directory: str = Field(default='cli_environment', description="Session directory relative to the existing cache root")
    resume_last: bool = True
    theme: Literal['pink', 'dark', 'mono'] = 'pink'
    history_lines: int = Field(default=100, ge=1, le=2000)
    progress_interval_seconds: float = Field(default=5, ge=1, le=60)
    console_log_level: Literal['DEBUG', 'INFO', 'WARNING', 'ERROR', 'CRITICAL'] = 'WARNING'
    show_progress: bool = True
    show_recalled_memories: bool = False
    show_thinking_traces: bool = False

    @field_validator('provider')
    @classmethod
    def supported_provider(cls, value):
        from api_schema import PROVIDERS
        if value is not None and value not in PROVIDERS:
            raise ValueError('Unsupported CLI provider')
        return value

    @field_validator('actor_id', 'session_directory')
    @classmethod
    def safe_component(cls, value):
        if not value or value in {'.', '..'} or any(char in value for char in '\\/\0'):
            raise ValueError('Use a nonempty identity/directory component without path separators')
        return value

    @field_validator('session_directory')
    @classmethod
    def directory_component(cls, value):
        if any(char in value for char in ':*?"<>|') or value.endswith(('.', ' ')):
            raise ValueError('Use a plain directory name for CLI sessions')
        return value


class BotConfig(BaseModel):
    """Main configuration container"""
    commands: CommandConfig = Field(default_factory=CommandConfig)
    interactions: InteractionConfig = Field(default_factory=InteractionConfig)
    api: APIConfig = Field(default_factory=APIConfig)
    providers: ProvidersConfig = Field(default_factory=ProvidersConfig)
    discord: DiscordConfig = Field(default_factory=DiscordConfig)
    files: FileConfig = Field(default_factory=FileConfig)
    search: SearchConfig = Field(default_factory=SearchConfig)
    conversation: ConversationConfig = Field(default_factory=ConversationConfig)
    persona: PersonaConfig = Field(default_factory=PersonaConfig)
    system: SystemConfig = Field(default_factory=SystemConfig)
    logging: LogConfig = Field(default_factory=LogConfig)
    attention: AttentionConfig = Field(default_factory=AttentionConfig)
    dmn: DMNConfig = Field(default_factory=DMNConfig)
    self_consolidation: SelfConsolidationConfig = Field(default_factory=SelfConsolidationConfig)
    spike: SpikeConfig = Field(default_factory=SpikeConfig)
    todo: TodoConfig = Field(default_factory=TodoConfig)
    bookshelf: BookshelfConfig = Field(default_factory=BookshelfConfig)
    reading: ReadingConfig = Field(default_factory=ReadingConfig)
    tui: TUIConfig = Field(default_factory=TUIConfig)
    viz: VizConfig = Field(default_factory=VizConfig)
    web: WebConfig = Field(default_factory=WebConfig)
    cli: CLIConfig = Field(default_factory=CLIConfig)
    embedding: EmbeddingConfig = Field(default_factory=EmbeddingConfig)

# Existing Discord processes use the default; local agent tasks use snapshots.
from contextvars import ContextVar
from contextlib import contextmanager

_default_config = BotConfig()
_task_config = ContextVar("agent_config", default=None)


class _ConfigView:
    def __getattr__(self, name):
        return getattr(_task_config.get() or _default_config, name)

    def __setattr__(self, name, value):
        setattr(_task_config.get() or _default_config, name, value)


config = _ConfigView()


@contextmanager
def config_scope(settings):
    token = _task_config.set(settings)
    try:
        yield
    finally:
        _task_config.reset(token)


def _merge_config(values, overrides):
    """Merge nested settings without dropping sibling provider defaults."""
    # Migrate historical transport-scoped command policy without changing saved
    # files. Explicit generic policy takes precedence over the old location.
    if 'commands' in values and isinstance(overrides.get('discord'), dict):
        legacy = {key: value for key, value in overrides['discord'].items() if key in CommandConfig.model_fields}
        generic = overrides.get('commands', {})
        if isinstance(generic, dict):
            overrides = {**overrides, 'commands': {**legacy, **generic}}
    for key, value in overrides.items():
        if key not in values:
            continue
        if isinstance(values[key], dict) and isinstance(value, dict):
            _merge_config(values[key], value)
        else:
            values[key] = value


def config_for_agent(bot_name):
    """Validate overrides into an isolated snapshot without mutating defaults."""
    import json
    from pathlib import Path
    values = _default_config.model_dump()
    path = Path(_default_config.logging.base_log_dir) / bot_name / "config_overrides.json"
    if path.exists():
        _merge_config(values, json.loads(path.read_text(encoding="utf-8")))
    settings = BotConfig.model_validate(values)
    apply_embedding_profile(settings)
    return settings


def apply_embedding_profile(settings) -> None:
    """An explicitly selected profile unifies embedding consumers, separate from chat."""
    if not settings.embedding.enabled:
        return
    import hashlib, json
    revision = hashlib.sha256(json.dumps(settings.embedding.model_dump(), sort_keys=True).encode()).hexdigest()[:16]
    for section in (settings.todo, settings.bookshelf):
        section.embedding_provider = settings.embedding.provider
        section.embedding_model = settings.embedding.model
        section.embedding_api_base = settings.embedding.api_base
        section.embedding_revision = revision
        section.max_embed_tokens = settings.embedding.max_embed_tokens
    settings.todo.embedding_profile_explicit = True
    settings.bookshelf.embedding_passage_tokens = settings.embedding.passage_tokens

def apply_overrides(bot_name: str) -> None:
    """Merge cache/{bot_name}/config_overrides.json into the global config object."""
    import json
    from pathlib import Path
    p = Path(config.logging.base_log_dir) / bot_name / "config_overrides.json"
    if not p.exists():
        return
    try:
        overrides = json.loads(p.read_text(encoding="utf-8"))
    except Exception:
        return
    values = {name: getattr(config, name).model_dump() for name in BotConfig.model_fields}
    _merge_config(values, overrides)
    validated = BotConfig.model_validate(values)
    for section in BotConfig.model_fields:
        setattr(config, section, getattr(validated, section))
    apply_embedding_profile(config)

def init_logging():
    """Initialize global logging after config is fully loaded."""
    BotLogger.setup_global_logging()
