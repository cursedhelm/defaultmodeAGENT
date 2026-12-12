"""Token counting, per model where the model's tokenizer can be known.

``count_tokens`` counts with the active agent's chat-model tokenizer (bound by
``bind_chat_model``) and falls back to cl100k. Hard limits, such as embedding
windows, ask ``counter_for(provider, model, api_base)`` for the serving
model's own tokenizer:

- llama-server / unsloth / vLLM: the server's ``/tokenize`` (exact)
- Ollama: the GGUF vocabulary from ``/api/show``, rebuilt locally (exact)
- OpenAI models: tiktoken's encoding for the model (exact)
- anything else: cl100k (an estimate)

Chat budgets are counted in tight loops, so chat counters never make an HTTP
call per count: native servers are calibrated once against ``/tokenize`` and
Ollama vocabularies are built in the background (cl100k until ready).
"""
from __future__ import annotations

import heapq
import logging
import math
import threading
import time
from collections import OrderedDict

import tiktoken

logger = logging.getLogger('bot.default')

_tokenizer = None
CHAT_SAMPLE = (
    "The agent remembers a conversation from last Tuesday about slime mold simulations, "
    "recursive builds and ritual debugging. @cursed.helm wrote: 'it's alive?! 42 trails, "
    "3.14 seconds per tick' -- then pasted code: def grow(x): return [n*2 for n in x if n > 0]. "
    "Mixed text: naïve café, 東京, emoji 🍄, URLs https://example.com/path?q=1 and #channels.\n\n"
)


def get_tokenizer():
    """The cl100k fallback encoding (special tokens other than endoftext allowed)."""
    global _tokenizer
    if _tokenizer is None:
        _tokenizer = tiktoken.get_encoding("cl100k_base")
        _tokenizer._special_tokens_set = _tokenizer.special_tokens_set - {'<|endoftext|>'}
    return _tokenizer


def encode_text(text: str, **kwargs):
    """cl100k token IDs. Use ``truncate_tokens`` to cut text to a model budget."""
    tokenizer = get_tokenizer()
    try:
        return tokenizer.encode(text, **kwargs)
    except Exception:
        return tokenizer.encode(text, disallowed_special=())


def decode_tokens(tokens, **kwargs):
    """Decode cl100k token IDs."""
    return get_tokenizer().decode(tokens, **kwargs)


def calculate_image_tokens(width: int, height: int):
    """OpenAI's vision tile formula: 85 base tokens plus 170 per 512px tile."""
    tiles_width = -(-width // 512)
    tiles_height = -(-height // 512)
    return 85 + 170 * (tiles_width * tiles_height)


# ---------------------------------------------------------------- counters --

class TokenCounter:
    """Callable token counter. ``exact`` is False for estimates."""
    name = 'counter'
    exact = False

    def __init__(self, cache_size: int = 4096):
        self._cache: OrderedDict[str, int] = OrderedDict()
        self._cache_size = cache_size
        self._lock = threading.Lock()

    def _count(self, text: str) -> int:
        raise NotImplementedError

    def __call__(self, text: str) -> int:
        with self._lock:
            cached = self._cache.get(text)
            if cached is not None:
                self._cache.move_to_end(text)
                return cached
        value = self._count(text)
        with self._lock:
            self._cache[text] = value
            while len(self._cache) > self._cache_size:
                self._cache.popitem(last=False)
        return value

    def truncate(self, text: str, budget: int) -> str:
        """Longest prefix of text within budget tokens."""
        if budget <= 0:
            return ''
        if self(text) <= budget:
            return text
        low, high = 0, len(text)
        while low < high:
            middle = (low + high + 1) // 2
            if self(text[:middle]) <= budget:
                low = middle
            else:
                high = middle - 1
        return text[:low]

    def truncate_end(self, text: str, budget: int) -> str:
        """Longest suffix of text within budget tokens."""
        if budget <= 0:
            return ''
        if self(text) <= budget:
            return text
        low, high = 0, len(text)
        while low < high:
            middle = (low + high + 1) // 2
            if self(text[len(text) - middle:]) <= budget:
                low = middle
            else:
                high = middle - 1
        return text[len(text) - low:]

    def __repr__(self):
        return f'<{type(self).__name__} {self.name} exact={self.exact}>'


class TiktokenCounter(TokenCounter):
    def __init__(self, encoding, *, exact: bool):
        super().__init__()
        self.encoding = encoding
        self.name = encoding.name
        self.exact = exact

    def _count(self, text):
        return len(self.encoding.encode(text, disallowed_special=()))

    def truncate(self, text, budget):
        if budget <= 0:
            return ''
        tokens = self.encoding.encode(text, disallowed_special=())
        return text if len(tokens) <= budget else self.encoding.decode(tokens[:budget])

    def truncate_end(self, text, budget):
        if budget <= 0:
            return ''
        tokens = self.encoding.encode(text, disallowed_special=())
        return text if len(tokens) <= budget else self.encoding.decode(tokens[-budget:])


class ScaledCounter(TokenCounter):
    """cl100k scaled by a measured ratio: close, never exact."""
    exact = False

    def __init__(self, ratio: float, name: str):
        super().__init__()
        self.ratio = ratio
        self.name = name

    def _count(self, text):
        return math.ceil(len(encode_text(text)) * self.ratio)


class HFCounter(TokenCounter):
    """A ``tokenizers`` Tokenizer rebuilt from GGUF metadata (special tokens counted)."""
    exact = True

    def __init__(self, tokenizer, name: str):
        super().__init__()
        self.tokenizer = tokenizer
        self.name = name
        self.specials = len(tokenizer.encode('', add_special_tokens=True).ids)

    def _count(self, text):
        return len(self.tokenizer.encode(text, add_special_tokens=True).ids)

    def truncate(self, text, budget):
        room = budget - self.specials
        if room <= 0:
            return ''
        encoding = self.tokenizer.encode(text, add_special_tokens=False)
        if len(encoding.ids) <= room:
            return text
        return text[:encoding.offsets[room - 1][1]]

    def truncate_end(self, text, budget):
        room = budget - self.specials
        if room <= 0:
            return ''
        encoding = self.tokenizer.encode(text, add_special_tokens=False)
        if len(encoding.ids) <= room:
            return text
        return text[encoding.offsets[len(encoding.ids) - room][0]:]


class SentencePieceCounter(TokenCounter):
    """llama.cpp's SPM tokenizer: score-ordered bigram merges with byte fallback."""
    exact = True

    def __init__(self, tokens, scores, types, *, add_bos, add_eos, add_space_prefix, name):
        super().__init__()
        self.name = name
        self.scores = {}
        for token, score, kind in zip(tokens, scores, types):
            if kind in (1, 4, 6) or kind is None:  # normal, user-defined, byte
                self.scores.setdefault(token, score)
        # User-defined tokens are matched whole before SPM, longest first.
        self.user_defined = sorted((t for t, k in zip(tokens, types) if k == 4 and t), key=len, reverse=True)
        self.specials = int(bool(add_bos)) + int(bool(add_eos))
        self.add_space_prefix = add_space_prefix

    def _pieces(self, text):
        if not self.user_defined:
            return [(text, False)]
        out, start, position = [], 0, 0
        first = {t[0] for t in self.user_defined}
        while position < len(text):
            if text[position] in first:
                match = next((t for t in self.user_defined if text.startswith(t, position)), None)
                if match:
                    if start < position:
                        out.append((text[start:position], False))
                    out.append((match, True))
                    position += len(match)
                    start = position
                    continue
            position += 1
        if start < len(text):
            out.append((text[start:], False))
        return out

    def _spm(self, text):
        if not text:
            return 0
        symbols = list(text)
        nxt = list(range(1, len(symbols) + 1))
        prv = list(range(-1, len(symbols) - 1))
        alive = [True] * len(symbols)
        heap = []

        def push(left, right):
            if left < 0 or right >= len(symbols):
                return
            score = self.scores.get(symbols[left] + symbols[right])
            if score is not None:
                heapq.heappush(heap, (-score, left, len(symbols[left]) + len(symbols[right]), right))

        for index in range(len(symbols) - 1):
            push(index, index + 1)
        while heap:
            _, left, size, right = heapq.heappop(heap)
            if not (alive[left] and alive[right]) or nxt[left] != right or len(symbols[left]) + len(symbols[right]) != size:
                continue
            symbols[left] += symbols[right]
            alive[right] = False
            nxt[left] = nxt[right]
            if nxt[left] < len(symbols):
                prv[nxt[left]] = left
            push(prv[left], left)
            push(left, nxt[left])
        return sum(1 if symbols[i] in self.scores else len(symbols[i].encode('utf-8'))
                   for i in range(len(symbols)) if alive[i])

    def _count(self, text):
        total = self.specials
        for index, (piece, special) in enumerate(self._pieces(text)):
            if special:
                total += 1
                continue
            piece = piece.replace(' ', '▁')
            if self.add_space_prefix and index == 0:
                piece = '▁' + piece
            total += self._spm(piece)
        return total


class NativeServerCounter(TokenCounter):
    """A llama.cpp-style server's /tokenize (llama-server, unsloth) or vLLM's."""
    exact = True

    def __init__(self, provider, base, model, *, client=None, timeout=15):
        super().__init__()
        self.provider, self.base, self.model = provider, base, model
        self.name = f'{provider}:/tokenize'
        self.client = client
        self.timeout = timeout

    def _post(self, client, text):
        import httpx
        if self.provider == 'vllm':
            response = client.post(self.base + '/tokenize', json={'model': self.model, 'prompt': text})
            response.raise_for_status()
            values = response.json()
            if isinstance(values.get('count'), int):
                return values['count']
            tokens = values.get('tokens')
        else:
            response = client.post(self.base + '/tokenize', json={
                'content': text, 'add_special': True, 'parse_special': True, 'model': self.model})
            response.raise_for_status()
            tokens = response.json().get('tokens')
        if not isinstance(tokens, list):
            raise ValueError(f'{self.provider} tokenizer returned no token list')
        return len(tokens)

    def _count(self, text):
        if self.client is None:
            import httpx
            self.client = httpx.Client(timeout=self.timeout, trust_env=False)  # thread-safe, reused
        return self._post(self.client, text)


# ------------------------------------------------------------ GGUF builders --

QWEN2_PATTERN = (r"(?:'[sS]|'[tT]|'[rR][eE]|'[vV][eE]|'[mM]|'[lL][lL]|'[dD])|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}"
                 r"| ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+")
BPE_PATTERNS = {
    'qwen2': QWEN2_PATTERN,
    'llama-bpe': QWEN2_PATTERN.replace(r'|\p{N}|', r'|\p{N}{1,3}|'),
    'llama3': QWEN2_PATTERN.replace(r'|\p{N}|', r'|\p{N}{1,3}|'),
    'default': r"'s|'t|'re|'ve|'m|'ll|'d| ?\p{L}+| ?\p{N}+| ?[^\s\p{L}\p{N}]+|\s+(?!\S)|\s+",
    'gpt-2': r"'s|'t|'re|'ve|'m|'ll|'d| ?\p{L}+| ?\p{N}+| ?[^\s\p{L}\p{N}]+|\s+(?!\S)|\s+",
}


def counter_from_gguf(info: dict, name: str) -> TokenCounter:
    """Rebuild a model's tokenizer from GGUF ``tokenizer.ggml.*`` metadata."""
    kind = info.get('tokenizer.ggml.model')
    tokens = info.get('tokenizer.ggml.tokens') or []
    types = info.get('tokenizer.ggml.token_type') or [None] * len(tokens)
    if not tokens:
        raise ValueError('GGUF metadata carries no vocabulary')
    if kind == 'llama':
        return SentencePieceCounter(
            tokens, info.get('tokenizer.ggml.scores') or [0.0] * len(tokens), types,
            add_bos=info.get('tokenizer.ggml.add_bos_token', True),
            add_eos=info.get('tokenizer.ggml.add_eos_token', False),
            add_space_prefix=info.get('tokenizer.ggml.add_space_prefix', True), name=name)
    from tokenizers import Regex, Tokenizer, decoders, models, normalizers, pre_tokenizers, processors
    if kind == 'bert':
        # llama.cpp marks word starts with U+2581 instead of WordPiece's "##" continuations.
        vocab = {}
        for index, (token, kind_) in enumerate(zip(tokens, types)):
            if kind_ == 3 or (token.startswith('[') and token.endswith(']')):
                piece = token
            elif token.startswith('▁'):
                piece = token[1:]
            else:
                piece = '##' + token
            vocab.setdefault(piece, index)
        unk = tokens[info.get('tokenizer.ggml.unknown_token_id', 100)]
        tokenizer = Tokenizer(models.WordPiece(vocab, unk_token=unk, max_input_chars_per_word=100))
        tokenizer.normalizer = normalizers.BertNormalizer(clean_text=True, handle_chinese_chars=True,
                                                          strip_accents=None, lowercase=True)
        tokenizer.pre_tokenizer = pre_tokenizers.BertPreTokenizer()
        cls = info.get('tokenizer.ggml.cls_token_id', info.get('tokenizer.ggml.bos_token_id'))
        sep = info.get('tokenizer.ggml.seperator_token_id', info.get('tokenizer.ggml.eos_token_id'))
        tokenizer.post_processor = processors.TemplateProcessing(
            single=f'{tokens[cls]} $A {tokens[sep]}', special_tokens=[(tokens[cls], cls), (tokens[sep], sep)])
        return HFCounter(tokenizer, name)
    if kind == 'gpt2':
        pre = info.get('tokenizer.ggml.pre') or 'default'
        if pre not in BPE_PATTERNS:
            raise ValueError(f'Unknown BPE pre-tokenizer {pre!r}')
        merges = [tuple(m.split(' ', 1)) for m in info.get('tokenizer.ggml.merges') or []]
        tokenizer = Tokenizer(models.BPE({t: i for i, t in enumerate(tokens)}, merges, fuse_unk=False))
        tokenizer.pre_tokenizer = pre_tokenizers.Sequence([
            pre_tokenizers.Split(Regex(BPE_PATTERNS[pre]), behavior='isolated'),
            pre_tokenizers.ByteLevel(add_prefix_space=False, use_regex=False)])
        tokenizer.decoder = decoders.ByteLevel()
        # Control and user-defined tokens are matched whole, as llama.cpp does.
        tokenizer.add_special_tokens([t for t, k in zip(tokens, types) if k in (3, 4)])
        bos = info.get('tokenizer.ggml.bos_token_id') if info.get('tokenizer.ggml.add_bos_token') else None
        eos = info.get('tokenizer.ggml.eos_token_id') if info.get('tokenizer.ggml.add_eos_token') else None
        single = ' '.join(([tokens[bos]] if bos is not None else []) + ['$A'] + ([tokens[eos]] if eos is not None else []))
        specials = [(tokens[i], i) for i in dict.fromkeys(x for x in (bos, eos) if x is not None)]
        tokenizer.post_processor = processors.TemplateProcessing(single=single, special_tokens=specials)
        return HFCounter(tokenizer, name)
    if kind == 't5':
        # Unigram SentencePiece (T5, XLM-R): llama.cpp's UGM normalizes with the
        # precompiled charsmap, trims and collapses spaces, then marks them U+2581.
        import base64
        scores = info.get('tokenizer.ggml.scores') or [0.0] * len(tokens)
        tokenizer = Tokenizer(models.Unigram(list(zip(tokens, scores)),
                                             unk_id=info.get('tokenizer.ggml.unknown_token_id', 3), byte_fallback=False))
        steps = []
        charsmap = info.get('tokenizer.ggml.precompiled_charsmap')
        if charsmap:
            steps.append(normalizers.Precompiled(base64.b64decode(charsmap)))
        steps += [normalizers.Strip(), normalizers.Replace(Regex(' {2,}'), ' ')]
        tokenizer.normalizer = normalizers.Sequence(steps)
        tokenizer.pre_tokenizer = pre_tokenizers.Metaspace(
            replacement='▁', prepend_scheme='always' if info.get('tokenizer.ggml.add_space_prefix', True) else 'never')
        tokenizer.add_special_tokens([t for t, k in zip(tokens, types) if k == 3])
        bos = info.get('tokenizer.ggml.bos_token_id') if info.get('tokenizer.ggml.add_bos_token') else None
        eos = info.get('tokenizer.ggml.eos_token_id') if info.get('tokenizer.ggml.add_eos_token', True) else None
        single = ' '.join(([tokens[bos]] if bos is not None else []) + ['$A'] + ([tokens[eos]] if eos is not None else []))
        specials = [(tokens[i], i) for i in dict.fromkeys(x for x in (bos, eos) if x is not None)]
        tokenizer.post_processor = processors.TemplateProcessing(single=single, special_tokens=specials)
        return HFCounter(tokenizer, name)
    raise ValueError(f'Unsupported GGUF tokenizer model {kind!r}')


def _ollama_counter(base: str, model: str) -> TokenCounter:
    import httpx
    response = httpx.post(base.rstrip('/').removesuffix('/v1') + '/api/show',
                          json={'model': model, 'verbose': True}, timeout=60, trust_env=False)
    response.raise_for_status()
    return counter_from_gguf(response.json().get('model_info') or {}, f'ollama:{model}')


# --------------------------------------------------------------- resolution --

NATIVE_PROVIDERS = ('llama-server', 'unsloth', 'vllm')
OPENAI_O200K = ('gpt-4o', 'gpt-4.1', 'gpt-4.5', 'gpt-5', 'o1', 'o3', 'o4', 'chatgpt-4o')
_counters: dict[tuple, TokenCounter] = {}
_building: dict[tuple, threading.Event] = {}
_failed: dict[tuple, float] = {}
_resolve_lock = threading.Lock()
RETRY_SECONDS = 60


def fallback_counter() -> TokenCounter:
    key = ('cl100k',)
    if key not in _counters:
        _counters[key] = TiktokenCounter(get_tokenizer(), exact=False)
    return _counters[key]


def _native_base(api_base: str) -> str:
    base = (api_base or '').rstrip('/')
    return base[:-3] if base.endswith('/v1') else base


def _openai_counter(provider, model) -> TokenCounter | None:
    name = (model or '').removeprefix('openai/')
    if provider == 'openrouter' and not (model or '').startswith('openai/'):
        return None
    try:
        encoding = tiktoken.encoding_for_model(name)
    except KeyError:
        if not name.startswith(OPENAI_O200K):
            return None
        encoding = tiktoken.get_encoding('o200k_base')
    if encoding.name == 'cl100k_base':
        return TiktokenCounter(get_tokenizer(), exact=True)
    return TiktokenCounter(encoding, exact=True)


def _calibrated(native: TokenCounter) -> TokenCounter:
    measured = native(CHAT_SAMPLE * 4)
    ratio = measured / max(1, len(encode_text(CHAT_SAMPLE * 4)))
    return ScaledCounter(ratio * 1.02, f'{native.name}~{ratio:.3f}')


def _ollama_base() -> str:
    try:
        from bot_config import config
        return config.providers.ollama.api_base or 'http://localhost:11434'
    except Exception:
        return 'http://localhost:11434'


def _build(provider, model, base, purpose) -> TokenCounter:
    if provider in ('openai', 'openrouter'):
        return _openai_counter(provider, model) or fallback_counter()
    if model.startswith('ollama/') and provider != 'ollama':
        # Proxied Ollama models (e.g. unsloth's "ollama/all-minilm") tokenize as that model.
        return _ollama_counter(_ollama_base(), model.split('/', 1)[1])
    if provider == 'ollama' and base:
        return _ollama_counter(base, model)
    if provider in NATIVE_PROVIDERS and base:
        native = NativeServerCounter(provider, _native_base(base), model)
        native('probe')  # unreachable or unsupported: fall back now and retry later
        if purpose != 'embedding':
            return _calibrated(native)
        # Unsloth's /tokenize belongs to its loaded chat model, not its embedder.
        return native if provider != 'unsloth' else fallback_counter()
    return fallback_counter()


def estimate_tokens(text: str) -> int:
    """cl100k count, independent of any agent: for chunking and cost estimates."""
    return fallback_counter()(text)


def counter_for(provider: str | None, model: str | None, api_base: str | None = None, *,
                purpose: str = 'embedding', wait: bool = True) -> TokenCounter:
    """The serving model's counter, or cl100k when it cannot be known (yet).

    ``wait=False`` never blocks: an unbuilt counter is built on a background
    thread and cl100k is returned meanwhile. Failures fall back to cl100k and
    are retried after a minute.
    """
    if not provider or not model:
        return fallback_counter()
    key = (provider, model, api_base or '', purpose)
    counter = _counters.get(key)
    if counter is not None:
        return counter
    with _resolve_lock:
        if key in _counters:
            return _counters[key]
        event = _building.get(key)
        owner = event is None
        if owner:
            if time.monotonic() - _failed.get(key, -math.inf) < RETRY_SECONDS:
                return fallback_counter()
            event = _building[key] = threading.Event()

    def build():
        try:
            counter = _build(provider, model, api_base, purpose)
            _counters[key] = counter
            _failed.pop(key, None)
            logger.info(f'Token counter for {provider}/{model} ({purpose}): {counter!r}')
        except Exception as exc:
            _failed[key] = time.monotonic()
            logger.warning(f'Token counter for {provider}/{model} unavailable, using cl100k: {exc}')
        finally:
            with _resolve_lock:
                _building.pop(key, None)
            event.set()

    if owner:
        if not wait:
            threading.Thread(target=build, name='token-counter', daemon=True).start()
            return fallback_counter()
        build()
    elif wait:
        event.wait(120)
    return _counters.get(key) or fallback_counter()


# --------------------------------------------------------- chat-model scope --

_chat_models: dict[int, tuple[object, tuple[str, str, str | None]]] = {}


def _current_settings():
    try:
        import bot_config
    except Exception:
        return None
    return bot_config._task_config.get() or bot_config._default_config


def bind_chat_model(provider: str, model: str, api_base: str | None = None) -> None:
    """Count this agent's chat budgets with its chat model's tokenizer.

    Binds to the settings in scope (one per local agent, the default in a
    Discord process) and starts building the counter in the background.
    """
    settings = _current_settings()
    if settings is None:
        return
    _chat_models[id(settings)] = (settings, (provider, model, api_base))
    counter_for(provider, model, api_base, purpose='chat', wait=False)


def chat_counter() -> TokenCounter:
    settings = _current_settings()
    bound = _chat_models.get(id(settings)) if settings is not None else None
    if bound is None or bound[0] is not settings:
        return fallback_counter()
    provider, model, base = bound[1]
    return counter_for(provider, model, base, purpose='chat', wait=False)


def count_tokens(text: str) -> int:
    """Tokens in text for the active agent's chat model (cl100k when unknown)."""
    return chat_counter()(text)


def truncate_tokens(text: str, budget: int) -> str:
    """Longest prefix of text within budget, counted like ``count_tokens``."""
    return chat_counter().truncate(text, budget)


def truncate_tokens_end(text: str, budget: int) -> str:
    """Longest suffix of text within budget, counted like ``count_tokens``."""
    return chat_counter().truncate_end(text, budget)
