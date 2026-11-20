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
    refresh_interval_hours: int = Field(default=24, description="Theme snapshot expiry metadata; interactions continue using the last completed snapshot")
    theme_refresh_seconds: float = Field(default=300, gt=0, description="Minimum interval between background theme refreshes; memory changes accumulate between refreshes")
    theme_checkpoint_seconds: float = Field(default=1800, gt=0, description="Minimum interval between large evidence checkpoints; small theme results are saved after each refresh")
    theme_work_batch_size: int = Field(default=128, ge=1, description="Evidence work between cooperative foreground-priority checks")
    theme_poll_seconds: float = Field(default=0.1, ge=0.01, le=5, description="Foreground-priority and shutdown polling interval for theme maintenance")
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
    decay_rate: float = Field(default=0.1, description="Fraction of the encountered seed/neighbour overlap posting weight removed from neighbours each DMN cycle (the seed itself is not worn)")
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

    # Memory presets
    modes: Dict[str, Dict[str, float]] = Field(default_factory=lambda: {
        "forgetful": {
            "combination_threshold": 0.02,
            "similarity_threshold": 0.2,
            "decay_rate": 0.5,
            "top_k": 24,
            "fuzzy_overlap_threshold": 70,
            "fuzzy_search_threshold": 80,
        },
        "homeostatic": {
            "combination_threshold": 0.3,
            "similarity_threshold": 0.3,
            "decay_rate": 0.25,
            "top_k": 16,
            "fuzzy_overlap_threshold": 80,
            "fuzzy_search_threshold": 90,
        },
        "conservative": {
            "combination_threshold": 0.8,
            "similarity_threshold": 0.4,
            "decay_rate": 0.15,
            "top_k": 8,
            "fuzzy_overlap_threshold": 90,
            "fuzzy_search_threshold": 95,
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


class ComputeConfig(BaseModel):
    """Memory budget and GPU arbitration for local generation and embedding servers."""
    embedding_on_cpu: bool = Field(default=False, description="Run local embeddings on the CPU so they never contend with generation for VRAM")
    vram_total_gb: float = Field(default=24.0, gt=0, description="Card capacity (RTX 4090 = 24)")
    vram_reserve_gb: float = Field(default=2.5, ge=0, description="Held back for the desktop, CUDA context and KV-cache growth")
    embedding_vram_gb: float = Field(default=1.5, ge=0, description="VRAM given to the embedding model when it runs on GPU")
    ram_total_gb: float | None = Field(default=None, gt=0, description="System RAM; null autodetects with psutil")
    ram_reserve_gb: float = Field(default=8.0, ge=0, description="System RAM kept free for the OS and the bot")
    embedding_ram_gb: float = Field(default=2.0, ge=0, description="RAM the embedding model needs when it runs on CPU")
    serialize_gpu: bool = Field(default=True, description="Gate local GPU requests behind an asyncio semaphore")
    gpu_concurrency: int = Field(default=1, ge=1, le=8, description="Concurrent local GPU requests across generation and embedding")
    slot_timeout_seconds: float | None = Field(default=300, gt=0, description="Max wait for a GPU slot; null waits forever")
    keep_alive: str = Field(default='-1', description="Ollama keep_alive for warm-up; -1 keeps models resident")
    num_ctx: int | None = Field(default=None, ge=256, description="Ollama context for warm-up; must equal OLLAMA_CONTEXT_LENGTH or the model reloads")
    warm_on_start: bool = Field(default=True, description="Load generation and embedding models when the bot starts")
    check_vram_on_start: bool = Field(default=True, description="Log nvidia-smi free VRAM against this budget at startup")

    @property
    def generation_vram_gb(self) -> float:
        """Whatever the card has left after the reserve and, if on GPU, the embedder."""
        embed = 0.0 if self.embedding_on_cpu else self.embedding_vram_gb
        return max(self.vram_total_gb - self.vram_reserve_gb - embed, 0.0)

    @property
    def generation_vram_fraction(self) -> float:
        """vLLM --gpu-memory-utilization value for the generation server."""
        return round(self.generation_vram_gb / self.vram_total_gb, 3)

    @property
    def embedding_vram_fraction(self) -> float:
        """vLLM --gpu-memory-utilization value for a GPU embedding server."""
        return round(self.embedding_vram_gb / self.vram_total_gb, 3)


class SleepConfig(BaseModel):
    """Sleep-time training of a DMN model from the agent's own reflections and forgetting.

    A run trains a LoRA on full Hugging Face weights with Unsloth, merges it, and
    writes a quantized GGUF to `models_dir`. It only starts when no agent is running.
    """
    base_model: str | None = Field(default=None, description="Hugging Face repository with full (safetensors) weights to train from")
    base_revision: str | None = Field(default=None, description="Optional pinned commit or branch of base_model")
    method: Literal['sft', 'dpo'] = Field(default='dpo', description="dpo prefers surviving reflections over frayed ones; sft imitates survivors only")
    thinned_only: bool = Field(default=False, description="Pair only reflections thinned to zero; by default spike-dissolved ones also count as frayed")
    training_mode: Literal['novelty', 'bake'] = Field(default='novelty', description="novelty: shallow DPO on surviving vs frayed reflections plus vocabulary noise, retrained from the base each run. bake: also bake every live memory (DPO + reconstruction), continuing one adapter across nights via a ledger of baked memories")
    exclude_owners: list[str] = Field(default_factory=list, description="Bake mode: memory owners never baked into the weights")
    bake_max_chars: int = Field(default=6000, ge=500, description="Bake mode: memories up to this length train whole; longer ones are split")
    bake_chunk_chars: int = Field(default=3000, ge=200, description="Bake mode: target size of the parts of a split memory")
    bake_sft_weight: float = Field(default=1.0, ge=0, description="Bake mode: weight of the reconstruction (NLL) term on baked memories")
    bake_shadow_min_overlap: float = Field(default=0.3, ge=0, le=1, description="Bake mode: share of a memory's top terms a shadow memory must share to be used as a negative")
    bake_min_distinct2: float = Field(default=0.3, ge=0, le=1, description="Bake mode: memories with lower word-bigram variety are treated as repetitive model errors")
    bake_max_compression: float = Field(default=0.12, ge=0, le=1, description="Bake mode: memories compressing below this zlib ratio are treated as loops")
    batch_tokens: int = Field(default=0, ge=0, description="Native DPO: pack rows into batches up to this many padded tokens per side (0 = one row per micro-batch)")
    bake_batch_tokens: int = Field(default=0, ge=0, description="Bake mode: batch_tokens for bake runs; 0 = one row at a time. Padded batching measured slower on Gemma 4 here (findings §38)")
    bake_learning_rate: float = Field(default=1e-4, gt=0, description="Bake mode: learning rate for bake runs (DPO + reconstruction). The novelty DPO rate (1e-5) moved style but stored no facts (findings §40)")
    bake_max_rows: int = Field(default=0, ge=0, description="Bake mode: cap rows per run (0 = all new memories); the ledger carries the rest to later nights")
    noise_ratio: float = Field(default=1.0, ge=0, le=4, description="Native trainer: vocabulary-noise pairs per real pair, for surviving reflections whose seed never frayed; 0 is off. Beat real-only and a dilution control on held-out real pairs across 3 seeds (findings §34)")
    noise_vocabulary: Literal['live_minus_shadow', 'live'] = Field(default='live', description="Noise words from the live index weighted by postings; 'live' had the lower held-out loss in every seed, 'live_minus_shadow' the larger margins")
    rerender_prompts: bool = Field(default=True, description="Refill logged seeds and memories into the agent's current DMN YAML templates, so training matches the prompts the model will be served")
    max_prompt_chars: int = Field(default=12000, ge=1000, description="Training and eval prompts longer than this are left out (about 3,400 tokens)")
    max_reflection_chars: int = Field(default=6000, ge=200, description="Pairs where either reflection is longer than this are left out (about 1,700 tokens)")
    max_seq_length: int = Field(default=6144, ge=512, description="Tokens per training example; a third is reserved for the reflection, the rest for the prompt")
    lora_r: int = Field(default=16, ge=1, le=256)
    lora_alpha: int = Field(default=32, ge=1, le=512)
    epochs: int = Field(default=3, ge=1, le=50)
    sft_learning_rate: float = Field(default=2e-4, gt=0)
    dpo_learning_rate: float = Field(default=1e-5, gt=0, description="LoRA DPO; 5e-5 memorised LOOP's pairs within ~8 steps (held-out loss rose to 2.8), 1e-5 kept held-out loss below the untrained 0.693")
    dpo_beta: float = Field(default=0.1, gt=0)
    batch_size: int = Field(default=1, ge=1)
    gradient_accumulation_steps: int = Field(default=4, ge=1)
    max_steps: int = Field(default=0, ge=0, description="Stop after this many optimizer steps; 0 trains every epoch")
    quantization: Literal['q4_k_m', 'q5_k_m', 'q8_0', 'f16'] = Field(default='q4_k_m', description="GGUF quantization of the merged model")
    models_dir: str | None = Field(default=None, description="llama.cpp model folder for nightly GGUFs; empty uses cache/AGENT/sleeptime/models")
    serve_provider: str = Field(default='llama-server', description="Provider the DMN route uses for a promoted model")
    auto_promote: bool = Field(default=True, description="Point the DMN route at a model that passes eval")
    keep_last: int = Field(default=5, ge=1, description="Nightly models kept besides the current and previous ones")
    eval_prompts: int = Field(default=64, ge=4, le=500, description="Recent DMN prompts, unseen in training, scored by the index; 32 left a 0.016 redundancy change inside the noise")
    eval_max_tokens: int = Field(default=512, ge=32)
    eval_temperature: float = Field(default=0.7, ge=0, le=2)
    promote_margin: float = Field(default=0.02, ge=0, le=1, description="Required drop in redundancy (share of reflection terms already in seed and neighbours)")
    min_free_vram_gb: float = Field(default=12.0, ge=0, description="Free VRAM a run needs before it starts")
    max_vram_fraction: float = Field(default=0.9, gt=0.1, le=1.0, description="Training may use this share of the card; beyond it the run fails instead of paging into system RAM")
    backend: Literal['unsloth', 'native'] = Field(default='native', description="Training worker: the in-repo trainer in .venv-train (parity with Unsloth shown 18 Nov 2026), or Unsloth Studio's stack; download and export stay on Unsloth until the native export lands")
    trainer_python: str | None = Field(default=None, description="Interpreter for the native trainer; empty autodetects .venv-train")
    llama_cpp_dir: str | None = Field(default=None, description="llama.cpp checkout with convert_hf_to_gguf.py and a built llama-quantize; empty uses ~/.unsloth/llama.cpp")
    eval_every_steps: int = Field(default=4, ge=0, description="Native trainer: score held-out pairs every N steps (0 = only at the end)")
    torch_compile: bool = Field(default=False, description="Let Unsloth torch.compile the training step; Unsloth 2026.11.5's compiled backward fails with a CUDA misaligned-address error on Gemma 4 here")
    schedule: str | None = Field(default=None, description="Optional nightly start time HH:MM; empty means manual runs only")
    window_minutes: int = Field(default=240, ge=0, description="How long a scheduled run keeps waiting for agents to stop")
    recheck_minutes: int = Field(default=10, ge=1)
    studio_python: str | None = Field(default=None, description="Unsloth Studio's Python; empty autodetects ~/.unsloth/studio")
    llama_server: str | None = Field(default=None, description="llama-server used for eval; empty autodetects Unsloth's llama.cpp build")

    @field_validator('schedule')
    @classmethod
    def clock_time(cls, value):
        if value in (None, ''):
            return None
        import re
        if not re.fullmatch(r'([01]\d|2[0-3]):[0-5]\d', value):
            raise ValueError('Use a 24-hour HH:MM time')
        return value

    @field_validator('base_model')
    @classmethod
    def repository_id(cls, value):
        if value in (None, ''):
            return None
        import re
        if not re.fullmatch(r'[A-Za-z0-9][\w.-]*/[\w.-]+', value):
            raise ValueError('Use a Hugging Face repository id such as owner/model')
        return value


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
    progress_interval_seconds: float = Field(default=0.25, ge=0.05, le=60, description="Status-bar refresh cadence; does not limit inference")
    status_delay_seconds: float = Field(default=0.2, ge=0, le=5)
    status_minimum_seconds: float = Field(default=0.6, ge=0, le=5)
    status_completion_seconds: float = Field(default=2, ge=0, le=10)
    show_background_activity: bool = False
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
    compute: ComputeConfig = Field(default_factory=ComputeConfig)
    sleep: SleepConfig = Field(default_factory=SleepConfig)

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
