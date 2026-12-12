"""Sleep-time GPU worker, run under Unsloth Studio's Python in isolated mode.

  python -I trainer.py download --repo OWNER/MODEL [--revision REV]
  python -I trainer.py train --method sft|dpo --base OWNER/MODEL --data FILE --out DIR --settings JSON
  python -I trainer.py export --base OWNER/MODEL [--adapter DIR] --out DIR --quant q4_k_m --max-seq-length N

Standalone on purpose: it imports nothing from the repo, so it runs with Studio's
torch/transformers/unsloth stack. The runner starts it in a shared `worker/`
folder, which is where Unsloth puts its compiled cache. The last
stdout line of every command is `@@RESULT <json>`.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

RESULT_PREFIX = '@@RESULT '
# Weights, configs, tokenizers and chat templates. Never remote code or other formats.
DOWNLOAD_PATTERNS = ['*.json', '*.safetensors', '*.model', '*.tiktoken', '*.txt', '*.jinja']
DOWNLOAD_IGNORE = ['*.gguf', '*.onnx', '*.bin', '*.pt', '*.pth', 'original/*', '*.py']
LANGUAGE_MODULES = ['q_proj', 'k_proj', 'v_proj', 'o_proj', 'gate_proj', 'up_proj', 'down_proj']


def emit(result: dict) -> None:
    print(RESULT_PREFIX + json.dumps(result), flush=True)


def download(repo: str, revision: str | None) -> dict:
    from huggingface_hub import snapshot_download
    path = snapshot_download(repo, revision=revision, allow_patterns=DOWNLOAD_PATTERNS,
                             ignore_patterns=DOWNLOAD_IGNORE)
    return {'path': path}


def text_tokenizer(processor):
    """Vision-language models load a processor; text-only training needs its tokenizer.

    The chat template can live on the processor rather than the tokenizer.
    """
    tokenizer = getattr(processor, 'tokenizer', processor)
    if not getattr(tokenizer, 'chat_template', None) and getattr(processor, 'chat_template', None):
        tokenizer.chat_template = processor.chat_template
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    return tokenizer


def load_for_training(base: str, settings: dict):
    from unsloth import FastModel
    model, processor = FastModel.from_pretrained(
        model_name=base, revision=settings.get('revision'), max_seq_length=settings['max_seq_length'],
        load_in_4bit=True, full_finetuning=False)
    lora = dict(r=settings['lora_r'], lora_alpha=settings['lora_alpha'], lora_dropout=0.0, bias='none',
                random_state=settings.get('seed', 3407), use_gradient_checkpointing='unsloth')
    try:
        # Multimodal bases: train the language layers only; the DMN never sees images.
        model = FastModel.get_peft_model(model, finetune_vision_layers=False, finetune_language_layers=True,
                                         finetune_attention_modules=True, finetune_mlp_modules=True, **lora)
    except TypeError:
        model = FastModel.get_peft_model(model, target_modules=LANGUAGE_MODULES, **lora)
    return model, processor


def summarise(history: list[dict]) -> dict:
    steps = [entry for entry in history if 'loss' in entry]
    final = steps[-1] if steps else {}
    keys = ('loss', 'rewards/accuracies', 'rewards/margins', 'rewards/chosen', 'rewards/rejected', 'peak_vram_gb')
    summary = {key: final[key] for key in keys if key in final}
    if steps:
        summary['first_loss'] = steps[0]['loss']
    summary['steps'] = len(steps)
    runtime = next((entry for entry in reversed(history) if 'train_runtime' in entry), {})
    summary['train_runtime'] = runtime.get('train_runtime')
    return summary


def cap_vram(fraction: float) -> None:
    """Fail with an out-of-memory error instead of spilling into system RAM.

    On Windows the driver silently pages an over-full GPU into system memory,
    which turns a training step from seconds into tens of minutes. A PyTorch cap
    below the card's size makes the overflow an immediate, reportable error.
    """
    import torch
    if torch.cuda.is_available():
        torch.cuda.set_per_process_memory_fraction(fraction)


def write_progress(out: Path, **values) -> None:
    """progress.json, read by the surfaces while training runs (atomic; retried if a reader holds it)."""
    import time
    values['updated'] = time.time()
    temporary = out / 'progress.json.tmp'
    temporary.write_text(json.dumps(values), encoding='utf-8')
    for _ in range(20):
        try:
            os.replace(temporary, out / 'progress.json')
            return
        except PermissionError:
            time.sleep(0.05)


def progress_callback(out: Path, method: str):
    """Stream every logged step to metrics.jsonl and progress.json as training runs."""
    import time
    import torch
    from transformers import TrainerCallback

    class Progress(TrainerCallback):
        started = None

        def report(self, state, phase):
            write_progress(out, phase=phase, method=method, step=state.global_step, max_steps=state.max_steps,
                           epoch=state.epoch or 0, epochs=state.num_train_epochs, started=self.started)

        def on_train_begin(self, args, state, control, **kwargs):
            self.started = time.time()
            self.report(state, 'training')

        def on_log(self, args, state, control, logs=None, **kwargs):
            # Trainer appends to log_history before callbacks run, so annotate that entry.
            if not state.log_history:
                return
            entry = state.log_history[-1]
            if torch.cuda.is_available():
                entry['peak_vram_gb'] = round(torch.cuda.max_memory_allocated() / 1e9, 2)
                print(f"step {state.global_step}: peak VRAM {entry['peak_vram_gb']} GB", flush=True)
            entry.setdefault('step', state.global_step)
            entry['time'] = time.time()
            with (out / 'metrics.jsonl').open('a', encoding='utf-8') as f:
                f.write(json.dumps(entry) + '\n')
            self.report(state, 'training')

        def on_train_end(self, args, state, control, **kwargs):
            self.report(state, 'saving')

    return Progress()


def train(method: str, base: str, data: Path, out: Path, settings: dict, eval_data: Path | None = None,
          save_adapter: bool = True) -> dict:
    """Train an adapter. With `eval_data`, score that held-out set after training."""
    if not settings.get('torch_compile', False):
        # Must be set before torch is imported. Unsloth 2026.11.5's compiled backward
        # crashed with "CUDA error: misaligned address" on Gemma 4; eager mode trains fine.
        os.environ['TORCH_COMPILE_DISABLE'] = '1'
    import unsloth  # noqa: F401  (patches transformers and TRL before they are imported)
    cap_vram(settings.get('max_vram_fraction', 0.9))
    (out / 'metrics.jsonl').unlink(missing_ok=True)
    write_progress(out, phase='loading', method=method, step=0, max_steps=0)
    if method == 'dpo':
        from unsloth import PatchDPOTrainer
        PatchDPOTrainer()
    from datasets import load_dataset
    model, processor = load_for_training(base, settings)
    tokenizer = text_tokenizer(processor)
    # Unsloth routes vision-language models through processor-based row handling
    # (text-only rows pass images=None), so those need the processor itself.
    processing = processor if hasattr(processor, 'tokenizer') else tokenizer
    dataset = load_dataset('json', data_files=str(data), split='train')
    held_out = load_dataset('json', data_files=str(eval_data), split='train') if eval_data else None
    every = settings.get('eval_every_steps') or 0
    curve = dict(eval_strategy='steps', eval_steps=every) if held_out is not None and every else {}
    common = dict(
        **curve,
        output_dir=str(out / 'checkpoints'), num_train_epochs=settings['epochs'],
        max_steps=settings['max_steps'] or -1,
        per_device_train_batch_size=settings['batch_size'], per_device_eval_batch_size=1,
        gradient_accumulation_steps=settings['gradient_accumulation_steps'],
        warmup_ratio=0.1, logging_steps=1, optim='adamw_8bit', seed=settings.get('seed', 3407),
        report_to='none', save_strategy='no')
    if method == 'sft':
        from trl import SFTConfig, SFTTrainer
        trainer = SFTTrainer(model=model, processing_class=tokenizer, train_dataset=dataset, eval_dataset=held_out,
                             args=SFTConfig(
            learning_rate=settings['sft_learning_rate'], max_length=settings['max_seq_length'],
            completion_only_loss=True, packing=False, **common))
    else:
        from trl import DPOConfig, DPOTrainer
        trainer = DPOTrainer(model=model, ref_model=None, processing_class=processing, train_dataset=dataset,
            eval_dataset=held_out, args=DPOConfig(learning_rate=settings['dpo_learning_rate'], beta=settings['dpo_beta'],
                           max_length=settings['max_seq_length'],
                           # TRL's default of 512 keeps only the end of a prompt and would
                           # cut the seed and connected memories out of most DMN prompts.
                           # pairs.py drops over-long examples, so these are safety bounds.
                           max_prompt_length=settings['max_seq_length'] - settings['max_seq_length'] // 3,
                           max_completion_length=settings['max_seq_length'] // 3,
                           # DMN prompts are long and vocabularies large (~250k): full-sequence
                           # logits overflow VRAM. Score only reflection tokens, and run the
                           # reference pass once up front instead of every step.
                           use_logits_to_keep=True, precompute_ref_log_probs=True, **common))
    import torch
    if torch.cuda.is_available():
        print(f'peak VRAM after loading: {torch.cuda.max_memory_allocated() / 1e9:.2f} GB', flush=True)
    # DPO scores every pair with the frozen reference before the first step.
    write_progress(out, phase='preparing', method=method, step=0, max_steps=0, rows=len(dataset))
    # No held-out pass before training: the untrained policy equals the frozen reference
    # (LoRA B starts at zero), so DPO loss is ln 2 and the margin 0 by construction, and
    # evaluating then training made Unsloth's compiled kernels fail (misaligned address).
    scores = {}
    trainer.add_callback(progress_callback(out, method))
    trainer.train()
    if held_out is not None:
        scores['after'] = trainer.evaluate()
        print(f"held-out after training: {json.dumps(scores['after'])}", flush=True)
    adapter = out / 'adapter'
    if save_adapter:
        model.save_pretrained(str(adapter))
        processor.save_pretrained(str(adapter))
    history = trainer.state.log_history
    (out / 'metrics.json').write_text(json.dumps(history, indent=2), encoding='utf-8')
    return {'adapter': str(adapter) if save_adapter else None, 'metrics': summarise(history), 'held_out': scores}


def export(base: str, adapter: Path | None, out: Path, quant: str, max_seq_length: int,
           revision: str | None) -> dict:
    """Merge into 16-bit weights, then quantize. A base-only export is the eval baseline."""
    from unsloth import FastModel
    model, processor = FastModel.from_pretrained(
        model_name=str(adapter) if adapter else base, revision=None if adapter else revision,
        max_seq_length=max_seq_length, load_in_4bit=False)
    result = model.save_pretrained_gguf(str(out), processor, quantization_method=quant) or {}
    files = [str(Path(f)) for f in result.get('gguf_files') or sorted(map(str, out.rglob('*.gguf')))]
    text = [f for f in files if 'mmproj' not in Path(f).name.lower()]
    if not text:
        raise RuntimeError(f'Export produced no text GGUF in {out}')
    return {'gguf': text[0], 'files': files, 'is_vlm': bool(result.get('is_vlm'))}


def main(argv=None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    commands = parser.add_subparsers(dest='command', required=True)
    get = commands.add_parser('download')
    get.add_argument('--repo', required=True)
    get.add_argument('--revision')
    fit = commands.add_parser('train')
    fit.add_argument('--method', choices=['sft', 'dpo'], required=True)
    fit.add_argument('--base', required=True)
    fit.add_argument('--data', type=Path, required=True)
    fit.add_argument('--out', type=Path, required=True)
    fit.add_argument('--settings', required=True, help='JSON object of SleepConfig training fields')
    fit.add_argument('--eval-data', type=Path, help='Held-out pairs scored before and after training')
    fit.add_argument('--no-save', action='store_true', help='Do not save the adapter (ablations)')
    put = commands.add_parser('export')
    put.add_argument('--base', required=True)
    put.add_argument('--adapter', type=Path)
    put.add_argument('--out', type=Path, required=True)
    put.add_argument('--quant', default='q4_k_m')
    put.add_argument('--max-seq-length', type=int, default=8192)
    put.add_argument('--revision')
    args = parser.parse_args(argv)
    os.environ.setdefault('PYTHONIOENCODING', 'utf-8')
    if args.command == 'download':
        emit(download(args.repo, args.revision))
    elif args.command == 'train':
        args.out.mkdir(parents=True, exist_ok=True)
        emit(train(args.method, args.base, args.data, args.out, json.loads(args.settings),
                   eval_data=args.eval_data, save_adapter=not args.no_save))
    else:
        args.out.mkdir(parents=True, exist_ok=True)
        emit(export(args.base, args.adapter, args.out, args.quant, args.max_seq_length, args.revision))


if __name__ == '__main__':
    try:
        main()
    except Exception as error:
        print(f'{type(error).__name__}: {error}', file=sys.stderr, flush=True)
        raise
    # Everything is saved and the result emitted. On Windows, CUDA teardown at
    # interpreter exit can crash with an access violation; skip it.
    sys.stdout.flush()
    sys.stderr.flush()
    os._exit(0)
