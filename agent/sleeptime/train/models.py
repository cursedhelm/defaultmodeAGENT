"""Model adapters: everything model-specific lives here, so the training loop never
branches on model names. An adapter is chosen from the checkpoint's config
(`model_type`, text sub-config, architectures). A new model family needs a new
adapter and a smoke run (`python -m sleeptime.train.smoke REPO`), not loop changes.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field

import torch

# Modules that must stay in full precision and never receive LoRA.
NON_LANGUAGE = ('visual', 'vision_tower', 'vision_model', 'audio_tower', 'audio_model', 'multi_modal_projector',
                'embed_vision', 'embed_audio', 'mm_projector')
ATTENTION_MLP = ('q_proj', 'k_proj', 'v_proj', 'o_proj', 'gate_proj', 'up_proj', 'down_proj')


@dataclass
class ModelAdapter:
    name: str
    model_types: tuple[str, ...] = ()
    multimodal: bool = False                 # loads with AutoModelForImageTextToText
    language_prefix: str = 'model'           # where the decoder layers live
    projections: tuple[str, ...] = ATTENTION_MLP
    chat_kwargs: dict = field(default_factory=dict)
    supports_padding: bool = True            # padded batches are safe (False: train one row at a time)

    def matches(self, config) -> bool:
        text = getattr(config, 'text_config', None)
        kinds = {getattr(config, 'model_type', None), getattr(text, 'model_type', None)}
        return any(kind in self.model_types for kind in kinds if kind)

    # -- loading -----------------------------------------------------------
    def load(self, repo: str, revision: str | None = None, load_in_4bit: bool = True, device: int = 0):
        from transformers import (AutoModelForCausalLM, AutoModelForImageTextToText, AutoTokenizer,
                                  BitsAndBytesConfig)
        quantization = BitsAndBytesConfig(
            load_in_4bit=True, bnb_4bit_quant_type='nf4', bnb_4bit_compute_dtype=torch.bfloat16,
            bnb_4bit_use_double_quant=True, llm_int8_skip_modules=[*NON_LANGUAGE, 'lm_head'],
        ) if load_in_4bit else None
        loader = AutoModelForImageTextToText if self.multimodal else AutoModelForCausalLM
        model = loader.from_pretrained(repo, revision=revision, quantization_config=quantization,
                                       dtype=torch.bfloat16, device_map={'': device})
        # The tokenizer alone carries the chat template; the processor would pull in
        # image dependencies (pillow, torchvision) that text-only training never uses.
        tokenizer = AutoTokenizer.from_pretrained(repo, revision=revision)
        if tokenizer.pad_token is None:
            tokenizer.pad_token = tokenizer.eos_token
        return model, tokenizer

    # -- LoRA --------------------------------------------------------------
    def lora_target_regex(self) -> str:
        """peft full-match regex: projections inside the language decoder layers only."""
        prefix = re.escape(self.language_prefix)
        return rf'^{prefix}\.layers\.\d+\..*\b({"|".join(map(re.escape, self.projections))})$'

    def lora_targets(self, model) -> list[str]:
        pattern = re.compile(self.lora_target_regex())
        return [name for name, module in model.named_modules()
                if pattern.match(name) and _is_linear(module)]

    # -- chat rendering ----------------------------------------------------
    def render(self, tokenizer, messages: list[dict], completion: str) -> dict:
        """Token ids for prompt + completion, with a mask over the completion only.

        The end-of-turn marker is taken from the template itself (whatever follows
        the assistant text), so this works for any chat template.
        """
        template = dict(tokenize=False, **self.chat_kwargs)
        prompt = tokenizer.apply_chat_template(messages, add_generation_prompt=True, **template)
        probe = '\x00SLEEPTIME\x00'
        full = tokenizer.apply_chat_template([*messages, {'role': 'assistant', 'content': probe}], **template)
        end = full[full.index(probe) + len(probe):] if probe in full else (tokenizer.eos_token or '')
        prompt_ids = tokenizer(prompt, add_special_tokens=False)['input_ids']
        completion_ids = tokenizer(completion + end.rstrip('\n'), add_special_tokens=False)['input_ids']
        return {'input_ids': prompt_ids + completion_ids,
                'completion_mask': [0] * len(prompt_ids) + [1] * len(completion_ids),
                'prompt_tokens': len(prompt_ids), 'completion_tokens': len(completion_ids)}


def _is_linear(module) -> bool:
    if isinstance(module, torch.nn.Linear):
        return True
    try:
        import bitsandbytes as bnb
        return isinstance(module, (bnb.nn.Linear4bit, bnb.nn.Linear8bitLt))
    except ImportError:
        return False


ADAPTERS: list[ModelAdapter] = [
    # Qwen 3.5 is a hybrid: full attention plus linear-attention (gated delta) layers.
    # Qwen 3.8 (Qwen/Qwen3.8-27B) reports the same model_type (qwen3_5) and layer mix.
    ModelAdapter(name='qwen3.5', model_types=('qwen3_5', 'qwen3_5_text'), multimodal=True,
                 language_prefix='model.language_model',
                 projections=(*ATTENTION_MLP, 'in_proj_qkv', 'in_proj_z', 'out_proj'),
                 chat_kwargs={'enable_thinking': False},
                 # Linear-attention (gated delta) layers carry state across positions; left
                 # padding is not verified safe there, so Qwen trains one row at a time.
                 supports_padding=False),
    ModelAdapter(name='gemma4', model_types=('gemma4', 'gemma4_text'), multimodal=True,
                 language_prefix='model.language_model'),
]
GENERIC = ModelAdapter(name='generic-causal-lm')


def adapter_for(repo: str, revision: str | None = None) -> ModelAdapter:
    """The adapter for a checkpoint, falling back to a plain causal LM."""
    from transformers import AutoConfig
    config = AutoConfig.from_pretrained(repo, revision=revision)
    for adapter in ADAPTERS:
        if adapter.matches(config):
            return adapter
    if getattr(config, 'text_config', None) is not None:
        raise NotImplementedError(f'{repo} ({config.model_type}) is multimodal; add a ModelAdapter for it')
    return GENERIC
