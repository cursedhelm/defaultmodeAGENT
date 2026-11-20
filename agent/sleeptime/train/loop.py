"""The training loop shared by DPO and SFT.

Batch size 1 with gradient accumulation; chosen and rejected run as separate
forwards to bound memory. Every optimizer step logs averaged metrics (overall and
per pair source) to metrics.jsonl; every `eval_every_steps` and at the end the
held-out set is scored, logged as eval_* entries. Metric names match the TRL ones
the surfaces and ablation already read.
"""
from __future__ import annotations

import math
import random
import time
from collections import defaultdict
from pathlib import Path

import torch

from sleeptime.train import data
from sleeptime.train.dpo import dpo_terms, completion_logps, reference_logps, sft_loss
from sleeptime.train.models import adapter_for
from sleeptime.train.progress import append_metrics, write_progress


def _optimizer(params, lr):
    try:
        import bitsandbytes as bnb
        return bnb.optim.PagedAdamW8bit(params, lr=lr, weight_decay=0.0)
    except Exception:
        return torch.optim.AdamW(params, lr=lr, weight_decay=0.0)


def _schedule(optimizer, total_steps: int, warmup: float = 0.1):
    warm = max(1, math.ceil(total_steps * warmup))
    def factor(step):  # LambdaLR: step counts completed optimizer steps
        if step < warm:
            return step / warm
        return max(0.0, (total_steps - step) / max(1, total_steps - warm))
    return torch.optim.lr_scheduler.LambdaLR(optimizer, factor)


def _mean(values):
    return sum(values) / len(values) if values else None


class Trainer:
    def __init__(self, method: str, base: str, out: Path, settings: dict):
        self.method, self.base, self.out, self.settings = method, base, Path(out), settings
        self.beta = settings.get('dpo_beta', 0.1)
        self.max_tokens = settings['max_seq_length']
        self.started = None

    def progress(self, phase: str, **values):
        write_progress(self.out, phase=phase, method=self.method, started=self.started, **values)

    # -- setup -------------------------------------------------------------
    def load(self):
        from peft import LoraConfig, get_peft_model
        if torch.cuda.is_available():
            torch.cuda.set_per_process_memory_fraction(self.settings.get('max_vram_fraction', 0.9))
        self.adapter = adapter_for(self.base, self.settings.get('revision'))
        model, self.tokenizer = self.adapter.load(self.base, self.settings.get('revision'),
                                                  load_in_4bit=self.settings.get('load_in_4bit', True))
        # Not peft's prepare_model_for_kbit_training: its fp32 upcast doubled Gemma 4's memory.
        model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={'use_reentrant': False})
        model.enable_input_require_grads()
        targets = len(self.adapter.lora_targets(model))  # before peft prefixes the module names
        if not targets:
            raise RuntimeError(f'{self.adapter.name} adapter found no LoRA targets in {self.base}')
        init = self.settings.get('init_adapter')
        if init and Path(init).exists():
            # Bake mode: continue the adapter from the previous bake instead of starting fresh.
            from peft import PeftModel
            self.model = PeftModel.from_pretrained(model, init, is_trainable=True)
            print(f'continuing from adapter {init}', flush=True)
        else:
            self.model = get_peft_model(model, LoraConfig(
                r=self.settings['lora_r'], lora_alpha=self.settings['lora_alpha'], lora_dropout=0.0, bias='none',
                target_modules=self.adapter.lora_target_regex()))
        trainable = sum(p.numel() for p in self.model.parameters() if p.requires_grad)
        print(f'adapter {self.adapter.name}: {targets} LoRA targets, {trainable:,} trainable parameters, '
              f'VRAM after load {torch.cuda.memory_allocated() / 1e9:.2f} GB', flush=True)

    def encode(self, path: Path):
        rows = data.load_rows(path)
        encode = data.encode_dpo if self.method == 'dpo' else data.encode_sft
        items, dropped = encode(self.adapter, self.tokenizer, rows, self.max_tokens)
        if dropped:
            print(f'dropped {dropped} of {len(rows)} examples over {self.max_tokens} tokens', flush=True)
        if self.method == 'dpo':
            if self.batching:
                self.batched_reference(items)
            else:
                for item, (chosen, rejected) in zip(items, reference_logps(self.model, items)):
                    item['ref'] = (chosen, rejected)
        return items

    # -- token-budget batching (DPO) ---------------------------------------
    @property
    def batching(self) -> bool:
        return (self.method == 'dpo' and (self.settings.get('batch_tokens') or 0) > 0
                and self.adapter.supports_padding)

    def batches(self, items, rng) -> list[list[int]]:
        """Pack rows of similar length until padded tokens per side reach batch_tokens."""
        budget = self.settings['batch_tokens']
        # Logits are kept only for completions, but over a ~262k vocabulary: bound rows x completion too.
        logit_budget = self.settings.get('batch_logit_tokens') or 4096
        size = lambda i: max(len(items[i]['chosen']['input_ids']), len(items[i]['rejected']['input_ids']))
        completion = lambda i: max(items[i]['chosen']['completion_tokens'], items[i]['rejected']['completion_tokens'])
        order = list(range(len(items)))
        rng.shuffle(order)
        packed = []
        for start in range(0, len(order), 256):
            current, width, cwidth = [], 0, 0
            for i in sorted(order[start:start + 256], key=size):
                rows = len(current) + 1
                if current and (max(width, size(i)) * rows > budget
                                or max(cwidth, completion(i)) * rows > logit_budget):
                    packed.append(current)
                    current, width, cwidth = [], 0, 0
                current.append(i)
                width, cwidth = max(width, size(i)), max(cwidth, completion(i))
            if current:
                packed.append(current)
        rng.shuffle(packed)
        return packed

    @torch.no_grad()
    def batched_reference(self, items) -> None:
        from sleeptime.train.dpo import batch_completion_logps
        pad = self.tokenizer.pad_token_id or 0
        self.model.eval()
        with self.model.disable_adapter():
            for group in self.batches(items, random.Random(0)):
                chosen = batch_completion_logps(self.model, [items[i]['chosen'] for i in group], pad)
                rejected = batch_completion_logps(self.model, [items[i]['rejected'] for i in group], pad)
                for row, i in enumerate(group):
                    items[i]['ref'] = (chosen[row].item(), rejected[row].item())
        self.model.train()

    def batch_example(self, group: list[dict]):
        """DPO (+ optional reconstruction) for a packed batch; returns (mean loss, per-row metrics)."""
        from sleeptime.train.dpo import batch_completion_logps
        pad = self.tokenizer.pad_token_id or 0
        chosen = batch_completion_logps(self.model, [it['chosen'] for it in group], pad)
        rejected = batch_completion_logps(self.model, [it['rejected'] for it in group], pad)
        device = chosen.device
        ref = torch.tensor([it['ref'] for it in group], device=device)
        chosen_reward = self.beta * (chosen - ref[:, 0])
        rejected_reward = self.beta * (rejected - ref[:, 1])
        weight = torch.tensor([it['weight'] for it in group], device=device)
        losses = -torch.nn.functional.logsigmoid(chosen_reward - rejected_reward) * weight
        sft = torch.tensor([it.get('sft_weight', 0.0) for it in group], device=device)
        tokens = torch.tensor([it['chosen']['completion_tokens'] for it in group], device=device).clamp(min=1)
        losses = losses + sft * (-chosen / tokens)
        rows = [{'loss': losses[i].item(), 'rewards/chosen': chosen_reward[i].item(),
                 'rewards/rejected': rejected_reward[i].item(),
                 'rewards/margins': (chosen_reward[i] - rejected_reward[i]).item(),
                 'rewards/accuracies': float(chosen_reward[i] > rejected_reward[i]),
                 'source': it['source']} for i, it in enumerate(group)]
        return losses.mean(), rows

    # -- one example -------------------------------------------------------
    def example(self, item, train: bool) -> dict:
        if self.method == 'sft':
            loss = sft_loss(self.model, item['example']) * item['weight']
            return {'loss': loss}
        chosen, chosen_tokens = completion_logps(self.model, item['chosen'])
        rejected, _ = completion_logps(self.model, item['rejected'])
        loss, chosen_reward, rejected_reward = dpo_terms(chosen, rejected, *item['ref'], self.beta)
        loss = loss * item['weight']
        if item.get('sft_weight'):
            # Bake mode: also reconstruct the chosen memory (L = DPO + a * NLL per token).
            loss = loss + item['sft_weight'] * (-chosen / max(1, chosen_tokens))
        return {'loss': loss, 'rewards/chosen': chosen_reward.item(),
                'rewards/rejected': rejected_reward.item(),
                'rewards/margins': (chosen_reward - rejected_reward).item(),
                'rewards/accuracies': float(chosen_reward > rejected_reward)}

    @torch.no_grad()
    def evaluate(self, items) -> dict:
        self.model.eval()
        rows = [self.example(item, train=False) for item in items]
        self.model.train()
        result = {'eval_loss': _mean([r['loss'].item() for r in rows])}
        for key in ('rewards/chosen', 'rewards/rejected', 'rewards/margins', 'rewards/accuracies'):
            if key in rows[0]:
                result[f'eval_{key}'] = _mean([r[key] for r in rows])
        return result

    # -- the loop ----------------------------------------------------------
    def train(self, data_path: Path, eval_path: Path | None = None, save: bool = True) -> dict:
        self.out.mkdir(parents=True, exist_ok=True)
        (self.out / 'metrics.jsonl').unlink(missing_ok=True)
        self.progress('loading', step=0, max_steps=0)
        self.load()
        self.progress('preparing', step=0, max_steps=0)
        train_items = self.encode(data_path)
        eval_items = self.encode(eval_path) if eval_path else []
        if not train_items:
            raise RuntimeError('No training examples fit within max_seq_length')
        accumulation = self.settings['gradient_accumulation_steps']
        epochs = self.settings['epochs']
        rng = random.Random(self.settings.get('seed', 3407))
        packed = self.batches(train_items, rng) if self.batching else None
        units = len(packed) if packed else len(train_items)
        if packed:
            print(f'batching: {len(train_items)} rows in {len(packed)} batches '
                  f'(≤{self.settings["batch_tokens"]} padded tokens per side)', flush=True)
        total = self.settings.get('max_steps') or math.ceil(units * epochs / accumulation)
        trainable = [p for p in self.model.parameters() if p.requires_grad]
        optimizer = _optimizer(trainable, self.settings['dpo_learning_rate' if self.method == 'dpo'
                                                        else 'sft_learning_rate'])
        scheduler = _schedule(optimizer, total)
        order, cursor, history = [], 0, []
        every = self.settings.get('eval_every_steps') or 0
        self.started = time.time()
        self.model.train()
        for step in range(1, total + 1):
            rows = []
            for _ in range(accumulation):
                if cursor >= len(order):
                    order, cursor = list(range(units)), 0
                    rng.shuffle(order)
                if packed:
                    loss, batch_rows = self.batch_example([train_items[i] for i in packed[order[cursor]]])
                    cursor += 1
                    (loss / accumulation).backward()
                    rows.extend(batch_rows)
                    continue
                item = train_items[order[cursor]]
                cursor += 1
                result = self.example(item, train=True)
                (result['loss'] / accumulation).backward()
                rows.append({**{k: (v.item() if torch.is_tensor(v) else v) for k, v in result.items()},
                             'source': item['source']})
            grad_norm = torch.nn.utils.clip_grad_norm_(trainable, 1.0).item()
            lr = scheduler.get_last_lr()[0]
            optimizer.step()
            scheduler.step()
            optimizer.zero_grad(set_to_none=True)
            entry = {'step': step, 'epoch': round(step * accumulation / units, 4), 'rows': len(rows),
                     'learning_rate': lr, 'grad_norm': grad_norm, 'time': time.time()}
            for key in rows[0]:
                if key != 'source':
                    entry[key] = _mean([r[key] for r in rows])
            by_source = defaultdict(list)
            for r in rows:
                by_source[r['source']].append(r)
            if len(by_source) > 1 or 'real' not in by_source:
                for source, group in by_source.items():
                    for key in ('loss', 'rewards/accuracies', 'rewards/margins'):
                        if key in group[0]:
                            entry[f'source/{source}/{key}'] = _mean([g[key] for g in group])
            if torch.cuda.is_available():
                entry['peak_vram_gb'] = round(torch.cuda.max_memory_allocated() / 1e9, 2)
            append_metrics(self.out, entry)
            history.append(entry)
            print(f"step {step}: loss {entry['loss']:.4f}"
                  + (f" acc {entry['rewards/accuracies']:.2f} margin {entry['rewards/margins']:+.3f}"
                     if 'rewards/margins' in entry else '')
                  + f" peak VRAM {entry.get('peak_vram_gb')} GB", flush=True)
            if eval_items and every and step % every == 0 and step != total:
                scores = {'step': step, **self.evaluate(eval_items)}
                append_metrics(self.out, scores)
                history.append(scores)
            self.progress('training', step=step, max_steps=total,
                          epoch=entry['epoch'], epochs=epochs)
        held_out = {}
        if eval_items:
            held_out['after'] = {'step': total, **self.evaluate(eval_items)}
            append_metrics(self.out, held_out['after'])
            history.append(held_out['after'])
            print(f"held-out after training: {held_out['after']}", flush=True)
        self.progress('saving', step=total, max_steps=total, epoch=history[-1].get('epoch', 0), epochs=epochs)
        adapter_dir = self.out / 'adapter'
        if save:
            self.model.save_pretrained(str(adapter_dir))
            self.tokenizer.save_pretrained(str(adapter_dir))
        import json
        (self.out / 'metrics.json').write_text(json.dumps(history, indent=2), encoding='utf-8')
        steps = [h for h in history if 'loss' in h]
        summary = {k: steps[-1][k] for k in ('loss', 'rewards/accuracies', 'rewards/margins', 'rewards/chosen',
                                              'rewards/rejected', 'peak_vram_gb') if k in steps[-1]}
        summary.update(first_loss=steps[0]['loss'], steps=len(steps),
                       train_runtime=round(time.time() - self.started, 1),
                       dropped=None, backend='native', adapter=self.adapter.name)
        return {'adapter': str(adapter_dir) if save else None, 'metrics': summary, 'held_out': held_out}
