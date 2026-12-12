"""Native export: merge the LoRA into bf16 weights (peft), convert with llama.cpp, quantize.

Only the text model is converted (no vision projector); the DMN is text-only.
"""
from __future__ import annotations

import os
import shutil
import subprocess
import sys
from pathlib import Path

import torch

QUANT_TYPES = {'q4_k_m': 'Q4_K_M', 'q5_k_m': 'Q5_K_M', 'q8_0': 'Q8_0', 'f16': None}
# Non-weight files the converter may need (tokenizer, chat template, processor configs).
SUPPORT_FILES = ('*.json', '*.jinja', '*.model', '*.txt', '*.tiktoken')


def llama_tools(llama_cpp_dir: Path) -> tuple[Path, Path]:
    converter = llama_cpp_dir / 'convert_hf_to_gguf.py'
    exe = 'llama-quantize.exe' if os.name == 'nt' else 'llama-quantize'
    candidates = [llama_cpp_dir / 'build' / 'bin' / 'Release' / exe, llama_cpp_dir / 'build' / 'bin' / exe,
                  llama_cpp_dir / exe]
    quantize = next((c for c in candidates if c.exists()), None)
    if not converter.exists() or quantize is None:
        raise FileNotFoundError(f'llama.cpp converter or llama-quantize not found under {llama_cpp_dir}')
    return converter, quantize


def merge(base: str, adapter: Path | None, out: Path, revision: str | None = None) -> Path:
    """Write a standard Hugging Face folder with the adapter merged into bf16 weights."""
    from huggingface_hub import snapshot_download
    from sleeptime.train.models import adapter_for
    model_adapter = adapter_for(base, revision)
    model, tokenizer = model_adapter.load(base, revision, load_in_4bit=False,
                                          device=0 if torch.cuda.is_available() else 'cpu')
    if adapter:
        from peft import PeftModel
        model = PeftModel.from_pretrained(model, str(adapter)).merge_and_unload()
    merged = out / 'merged'
    model.save_pretrained(str(merged), safe_serialization=True)
    tokenizer.save_pretrained(str(merged))
    snapshot = Path(snapshot_download(base, revision=revision, local_files_only=True))
    for pattern in SUPPORT_FILES:
        for source in snapshot.glob(pattern):
            target = merged / source.name
            if not target.exists() and 'safetensors' not in source.name:
                shutil.copy(source, target)
    del model
    torch.cuda.empty_cache()
    return merged


def export(base: str, adapter: Path | None, out: Path, quant: str, llama_cpp_dir: Path,
           revision: str | None = None) -> dict:
    out.mkdir(parents=True, exist_ok=True)
    converter, quantize = llama_tools(llama_cpp_dir)
    merged = merge(base, adapter, out, revision)
    full = out / 'model-bf16.gguf'
    env = {**os.environ, 'PYTHONIOENCODING': 'utf-8'}
    subprocess.run([sys.executable, str(converter), str(merged), '--outtype', 'bf16', '--outfile', str(full)],
                   check=True, env=env)
    shutil.rmtree(merged, ignore_errors=True)
    target_type = QUANT_TYPES[quant]
    if target_type is None:
        return {'gguf': str(full), 'files': [str(full)], 'is_vlm': False}
    quantized = out / f'model-{quant}.gguf'
    subprocess.run([str(quantize), str(full), str(quantized), target_type], check=True, env=env)
    full.unlink(missing_ok=True)
    return {'gguf': str(quantized), 'files': [str(quantized)], 'is_vlm': False}
