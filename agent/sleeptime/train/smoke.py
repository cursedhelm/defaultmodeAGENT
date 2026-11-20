"""GPU acceptance check for a model adapter (run in .venv-train, from agent/):

  ..\\.venv-train\\Scripts\\python.exe -m sleeptime.train.smoke unsloth/Qwen3.5-0.8B

Loads in 4-bit, attaches LoRA to language layers only (fails if a vision/audio
module is targeted), renders a DMN-style example with the chat template, then takes
two optimizer steps on completion tokens and checks that only LoRA weights get
gradients and that the completion loss falls.
"""
from __future__ import annotations

import json
import sys
import time

import torch

from sleeptime.train.models import NON_LANGUAGE, adapter_for

MESSAGES = [{'role': 'system', 'content': 'you are loop, between. intensity at 40%.'},
            {'role': 'user', 'content': 'Current thought: the porch ritual of @r_lang.\n\n'
                                        '1 Connected memories:\n\nmornings, coffee, a view [Weight: 0.61]\n\n'
                                        'yr reflection should be a concise novel synergy of concepts (1-2 sentences).'}]
COMPLETION = '<thought>the porch ritual becomes a compass for @r_lang\'s slower mornings.</thought>'


def completion_nll(model, batch) -> torch.Tensor:
    ids = torch.tensor([batch['input_ids']], device=model.device)
    mask = torch.tensor([batch['completion_mask']], device=model.device)
    logits = model(input_ids=ids).logits[:, :-1].float()
    targets, keep = ids[:, 1:], mask[:, 1:].bool()
    logp = torch.log_softmax(logits, dim=-1).gather(-1, targets.unsqueeze(-1)).squeeze(-1)
    return -(logp[keep]).mean()


def main(repo: str) -> dict:
    from peft import LoraConfig, get_peft_model
    report = {'repo': repo}
    adapter = adapter_for(repo)
    report['adapter'] = adapter.name
    started = time.time()
    model, tokenizer = adapter.load(repo)
    report['load_seconds'] = round(time.time() - started, 1)
    report['vram_after_load_gb'] = round(torch.cuda.memory_allocated() / 1e9, 2)

    targets = adapter.lora_targets(model)
    leaked = [t for t in targets if any(part in t for part in NON_LANGUAGE)]
    report['lora_targets'] = len(targets)
    report['target_leaves'] = sorted({t.rsplit('.', 1)[-1] for t in targets})
    assert targets, 'no LoRA targets found: check language_prefix/projections'
    assert not leaked, f'LoRA would touch non-language modules: {leaked[:3]}'

    # Not peft's prepare_model_for_kbit_training: it upcasts every unquantized
    # parameter to fp32, which on Gemma 4 includes the large per-layer embedding
    # tables and the vision/audio towers. Checkpointing + input grads is all LoRA needs.
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={'use_reentrant': False})
    model.enable_input_require_grads()
    model = get_peft_model(model, LoraConfig(r=8, lora_alpha=16, lora_dropout=0.0, bias='none',
                                             target_modules=adapter.lora_target_regex()))
    trainable = [(n, p) for n, p in model.named_parameters() if p.requires_grad]
    report['trainable_params'] = sum(p.numel() for _, p in trainable)
    assert all('lora_' in n for n, _ in trainable), 'non-LoRA parameters are trainable'

    batch = adapter.render(tokenizer, MESSAGES, COMPLETION)
    report['prompt_tokens'], report['completion_tokens'] = batch['prompt_tokens'], batch['completion_tokens']
    report['completion_text'] = tokenizer.decode(
        [t for t, m in zip(batch['input_ids'], batch['completion_mask']) if m])

    optimizer = torch.optim.AdamW([p for _, p in trainable], lr=5e-4)
    losses = []
    for _ in range(3):
        optimizer.zero_grad()
        loss = completion_nll(model, batch)
        loss.backward()
        losses.append(round(loss.item(), 4))
        optimizer.step()
    report['completion_loss'] = losses
    report['peak_vram_gb'] = round(torch.cuda.max_memory_allocated() / 1e9, 2)
    assert losses[-1] < losses[0], 'completion loss did not fall'
    report['ok'] = True
    return report


if __name__ == '__main__':
    print(json.dumps(main(sys.argv[1]), indent=1, ensure_ascii=False), flush=True)
    import os
    os._exit(0)  # skip CUDA teardown at exit (see findings, Windows lessons)
