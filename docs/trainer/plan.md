# Plan: an in-repo sleep-time trainer

Replace the Unsloth-based GPU worker with a trainer owned by this repo, built on
PyTorch, transformers and peft, running in its own `.venv-train`. It must train
Gemma 4 and Qwen 3.8 DMN models now, and take new model families later by adding
a small adapter. Background and measurements are in [findings.md](findings.md).

## Why

- **Most debugging time went to Unsloth's layers, not the problem:** the
  vision-model processor path, full-sequence logits, CUDA teardown crashes, and a
  silent Studio self-update (2026.11.3 → 11.5) that broke compiled training.
- **The experiments need features TRL's DPO trainer lacks:** per-pair weights,
  metrics split by pair source (real / noise / noise level), and held-out curves
  during training.
- **We use a narrow slice of Unsloth:** 4-bit load + LoRA, a DPO or SFT loss, merge,
  GGUF export. The first three are a few hundred lines; the last is llama.cpp,
  which we depend on anyway for eval and serving.
- **Pinned versions:** nothing changes unless this repo changes it.
- **No copied code:** Unsloth Studio's backend is AGPL-3.0. Write our own.

## Non-goals

- Matching Unsloth's speed. Runs train for minutes; eager PyTorch with gradient
  checkpointing is enough.
- Training vision or audio. The DMN is text-only; only language layers get LoRA.
- Full fine-tuning or multi-GPU.

## Phase 0: environment

**Decision (18 Nov 2026): two environments, separate concerns.**

- **`.venv`** (bot, CLI, TUI, web, runner, pairs, eval) is left as it is. It has its
  own site-packages, but its interpreter, standard library and binary modules
  (`_ssl`, `sqlite3`, …) come from the conda env `discordBOT`, so that conda env
  must stay until `.venv` is rebuilt on a standalone Python at some later point.
- **`.venv-train`** (GPU worker only) is created from the standalone
  `C:\Python312\python.exe` (3.12.6), so it has no conda dependency. The bot never
  imports torch; the trainer's large, pinned stack can change without touching the
  bot. `sleep.trainer_python` defaults to `.venv-train\Scripts\python.exe`.

Steps:

1. `C:\Python312\python.exe -m venv .venv-train` (done; ignored by git).
2. **`requirements-train.txt`**, installed into `.venv-train` and fully pinned from
   the working install:
   - `torch` built for CUDA 13 (`--index-url https://download.pytorch.org/whl/cu130`;
     driver 621.24 supports it).
   - `transformers` (a version that ships Gemma 4 and Qwen 3.8 support; Studio runs
     5.5.4), `peft`, `accelerate`, `safetensors`, `bitsandbytes` (Windows wheels),
     `huggingface_hub`, `gguf` (for llama.cpp's converter), `pydantic`.
   - The run manifest records the installed versions.
3. `setup.py` gains an optional `--train` step that creates `.venv-train` and installs
   `requirements-train.txt`.
4. **Acceptance:** in `.venv-train`, `torch.cuda.is_available()`, a bitsandbytes 4-bit
   matmul on the GPU, and `transformers` loading `unsloth/Qwen3.5-0.8B` (already
   cached) all succeed.

## Architecture

The trainer stays a **separate process** started by the runner: the GPU is
released on exit, a crash cannot take down a surface, and the `@@RESULT`,
`metrics.jsonl` and `progress.json` contract stays the same, so the CLI, TUI and
web views work unchanged. What changes is the interpreter (`.venv-train`) and the
code behind it. The worker imports only the standard library, pydantic and the
training stack, never the bot's modules, so the two environments stay independent.

```text
agent/sleeptime/train/
  __main__.py      worker entry: download | train | export (same CLI as trainer.py today)
  models.py        ModelAdapter registry: load, LoRA targets, chat template, thinking off
  data.py          tokenise pairs; prompt/completion masks; drop over-length; batching
  dpo.py           reference pass, DPO loss with per-pair weights, per-source metrics
  sft.py           completion-only cross-entropy
  loop.py          shared training loop: optimiser, schedule, accumulation, eval cadence
  export.py        merge (peft) -> HF folder -> llama.cpp convert -> llama-quantize
  progress.py      metrics.jsonl / progress.json writers (moved from trainer.py)
```

New `SleepConfig` fields:

| Field | Purpose |
|---|---|
| `backend` | `native` (new) or `unsloth` (current), until parity is shown |
| `trainer_python` | Interpreter for the worker; default `.venv-train\Scripts\python.exe` (replaces `studio_python`) |
| `llama_cpp_dir` | llama.cpp checkout/build with `convert_hf_to_gguf.py` and `llama-quantize` (default today: `~/.unsloth/llama.cpp`) |
| `load_in_4bit` | QLoRA (default) or bf16 LoRA for small models |
| `eval_every_steps` | Held-out curve cadence |
| `pair_weights` | `uniform` or per-source weights (e.g. noise pairs down-weighted) |

## Model adapters (Gemma 4, Qwen 3.8, later models)

A `ModelAdapter` encapsulates everything model-specific; the loop never branches on
model names. Adapters are chosen from the checkpoint's `config.json`
(`model_type`, `architectures`), so a new model needs an adapter and a test, not
loop changes.

```python
class ModelAdapter:
    model_types: tuple[str, ...]           # config.model_type values handled
    def load(repo, revision, quantization, dtype) -> (model, tokenizer)
    def lora_targets(model) -> list[str]   # language-model linear layers only
    def render(tokenizer, messages, completion=None) -> token ids + completion mask
    def chat_template_kwargs() -> dict     # e.g. {"enable_thinking": False}
    def gguf_supported() -> bool           # does our llama.cpp converter know the architecture?
```

- **Gemma 4 (`unsloth/gemma-4-E2B-it`, `-E4B-it`).** Loads as a vision-language
  model (`image-text-to-text`). Load the conditional-generation class with 4-bit
  quantization for the language model only; keep vision/audio towers frozen and
  unquantized or skip them if the class allows. LoRA targets
  `q,k,v,o,gate,up,down` projections under the language model path only (regex on
  module names, verified against the loaded model). Tokenizer and chat template
  come from the processor. Gemma 4's per-layer embedding tables make E2B about 5B
  parameters on disk.
- **Qwen 3.8 (`Qwen/Qwen3.8-27B`).** Only 27B is published (findings §4.17).
  4-bit weights alone are ~15–16 GB, so on 24 GB it needs short sequences
  (≤ 2,048 tokens), paged 8-bit optimiser states, aggressive checkpointing, and
  possibly CPU offload. **Treat it as a feasibility study** and develop the Qwen
  adapter on `unsloth/Qwen3.5-0.8B` / `-4B` (cached or small), checking first
  whether Qwen 3.8 shares Qwen 3.5's `model_type` and layer names. Thinking must be
  off in the chat template (`enable_thinking=False`), matching how the DMN serves it.
- **Generic fallback** for plain causal LMs (`AutoModelForCausalLM`): LoRA on all
  linear layers except the head.
- **Adding a model later:** write an adapter, add a loading test that checks the
  LoRA target list and a 2-step training smoke test, and confirm llama.cpp can
  convert it. Record the supported transformers version range in the adapter.

## Training loop

- **Tokenisation (`data.py`):** apply the chat template to the prompt with the
  generation prompt, append the completion, and keep a mask over completion tokens
  only. Over-length examples are dropped, never truncated (pairs.py already caps
  characters; this is the token-level guard). Chosen and rejected are padded per
  pair; batch size 1 with gradient accumulation by default.
- **Reference pass:** with LoRA disabled (`with model.disable_adapter():`), under
  `torch.no_grad()`, compute summed completion log-probs for chosen and rejected
  once, and cache them to `ref_logps.pt` so reruns and ablation arms with the same
  pairs can reuse them.
- **Memory:** run the transformer body once per sequence, then apply `lm_head`
  only to completion positions before `log_softmax` (the equivalent of
  `use_logits_to_keep`). Gradient checkpointing on the language model.
  `set_per_process_memory_fraction(max_vram_fraction)` as now. Log peak VRAM per
  step.
- **DPO loss:** `-logsigmoid(beta * ((πc - rc) - (πr - rr))) * weight`, mean over the
  batch. Logged per step and per source: loss, rewards (chosen, rejected), margin,
  accuracy. Optional later: IPO / label smoothing.
- **SFT loss:** mean cross-entropy over completion tokens.
- **Optimiser and schedule:** AdamW (bitsandbytes paged 8-bit), linear warmup
  (10 %) then linear decay; gradient clipping at 1.0; seeded data order.
- **Held-out evaluation:** every `eval_every_steps`, score held-out pairs (no grad)
  and log `eval_*` entries to `metrics.jsonl`, so the Sleep views can draw held-out
  curves next to training curves. No evaluation before step 1 (it is ln 2 by
  construction).
- **Outputs:** `adapter/` (peft), `metrics.json`, `metrics.jsonl`, `progress.json`,
  `ref_logps.pt`, and the `@@RESULT` summary. Exit with `os._exit(0)` after
  flushing, as now.

## Export

1. Reload the base in bf16 on the GPU (CPU if VRAM is short), attach the adapter,
   `merge_and_unload()`, save a standard Hugging Face folder (text model plus
   tokenizer/processor files).
2. `python convert_hf_to_gguf.py MERGED --outtype bf16 --outfile model-bf16.gguf`
   from `llama_cpp_dir`, with its `gguf-py` on the path.
3. `llama-quantize model-bf16.gguf model-q4_k_m.gguf Q4_K_M`.
4. Keep only the text GGUF (drop any `mmproj`), delete the merged folder and the
   bf16 GGUF. The baseline export is the same path without an adapter.
5. **Acceptance:** the GGUF loads in llama-server and the eval stage scores it.

## Integration

- `runner.py`: choose the worker by `sleep.backend`; everything else (gate, build,
  eval, promote, ledger) is unchanged. The run manifest records the backend,
  package versions and adapter name.
- Surfaces: show the backend in run details and expose the new fields in Run
  settings. Per-source and held-out series become extra curves.
- `ablation.py`: k-fold by seed, held-out curves, noise ratios, per-pair weights;
  results shown in the Sleep view (currently CLI only).

## Phases and acceptance

| Phase | Work | Done when |
|---|---|---|
| 0 | `.venv-train` on `C:\Python312`; pinned `requirements-train.txt` | CUDA, 4-bit matmul and model loading work in `.venv-train` |
| 1 | `models.py` adapters: Qwen 3.5 (dev), Gemma 4, generic | Load tests list only language-model LoRA targets; 2-step smoke trains |
| 2 | `data.py`, `dpo.py`, `loop.py`, progress writers | DPO trains Gemma 4 E2B on LOOP's 32 pairs under the VRAM cap |
| 3 | **Parity** with the Unsloth backend | Real-only arm, same data, seed, LR and steps: training curves track; held-out accuracy and margin within noise |
| 4 | `sft.py` | SFT run completes; completion-only loss verified on a toy example |
| 5 | `export.py` | Our GGUF passes the existing eval stage |
| 6 | Runner/surfaces switch; default `backend = native` | Full sleep run end to end on Gemma 4 E2B |
| 7 | Ablation v2 on the native trainer | 4-fold seed CV, held-out curves, 3 arms × 2 noise ratios, LR 1e-5 |
| 8 | Qwen 3.8 27B feasibility | Either a short-sequence QLoRA run fits in 24 GB, or a documented limit and a recommended smaller Qwen |

## Phase 9: memory baking (decided 19 Nov 2026, not built)

**Goal (user's decision):** bake all live memories into the DMN model, with
live-vocabulary noise as the DPO signal and frayed shadow content as a second
negative. This deliberately extends the earlier "content stays in the index"
stance: content now goes into the weights as well.

**Decisions:**
- **Scope:** all active memories, except owners listed in a new
  `sleep.exclude_owners` setting (per-user opt-out). Accepted trade-off: weights
  have no per-user scoping, so baked content (including DM memories) can surface in
  any DMN thought and in SPIKE outreach.
- **Incremental, cumulative:** keep a ledger of every memory already trained on
  (`cache/AGENT/sleeptime/trained.json`, text hash → run id). Each night trains
  only memories not in the ledger (new or edited). If nothing is new, skip
  training. Continue from the last run's adapter instead of retraining from the
  base. Consequence to handle: a deleted memory stays in the weights until a
  deliberate rebuild from the base (provide `dmn AGENT --sleep rebake`).

**Training examples per memory** (built in the repo env; new module
`agent/sleeptime/bake.py`, prompt strings in a `PROMPTS` model):
- Prompt: a recall cue made from the index: the owner (`@name`), the memory's
  time expression, and its most distinctive terms (highest TF-IDF from its
  postings), under a short recall system prompt.
- Chosen: the live memory text. Rejected 1: a length-matched live-vocabulary noise
  string. Rejected 2: the shadow memory with the highest term overlap with the cue,
  only above a similarity threshold (`sleep.bake_shadow_min_overlap`).
- The 32 real DMN reflection pairs and the reflection noise pairs stay in.
- Rows carry `source` (`bake_noise`, `bake_shadow`, `real`, `noise`) and
  `sft_weight`.

**Long memories and degenerate output (decided 19 Nov 2026):**
- **Extend the cap for baking** (separate from the DMN-pair caps):
  `sleep.bake_max_chars` (e.g. 12,000). Memories under it train whole.
- **Split longer memories** into chunks on paragraph, then sentence boundaries
  (target ~4,000 chars, small overlap). Each chunk is its own example whose cue adds
  "part i of n"; the ledger records the parent memory's hash, so a split memory
  counts as trained once all its parts are.
- **Exclude repetitive model errors** before training, with reasons logged and
  counted in the manifest:
  - low word-bigram variety (`distinct2`, the eval's own measure) below a threshold;
  - high compressibility (zlib compressed/raw ratio) indicating loops;
  - a single line or sentence repeated many times;
  - known failure strings (empty recall "Hmmm... nothing comes to mind", provider
    error text, stray special tokens such as `<|endoftext|>`).
  Thresholds are settings, tuned on LOOP by inspecting what each rule would drop
  before the first bake.

**Loss:** DPO plus a reconstruction term on the chosen side,
`L = L_DPO + α · NLL(chosen)` per row with `sft_weight` (`sleep.bake_sft_weight`,
α default 1.0). The loop already has the chosen log-probs; add the term in
`loop.example`. Continuing from an adapter: load it with
`PeftModel.from_pretrained(model, path, is_trainable=True)`; the reference stays
the base (adapter disabled).

**Compute (corrected 19 Nov 2026):** time scales with tokens through the model,
not with the number of trained parameters (LoRA covers all 205 language-layer
projections here; every example still runs a full forward pass and a backward pass
through every adapted layer). Measured throughput: ~3,100 training tokens/s
(96 DMN pairs in 191 s at ~6,200 tokens per pair). LOOP's 42,355 memories: mean
2,910 chars (median 2,098, p90 5,475; 2,924 over 6,000), ~34M tokens in total. A
bake pair is ~1,700 tokens (60-token cue + memory on each side), so a first full
bake is about **3–4 h reconstruction-only, 8–9 h with a noise negative (incl. the
reference pass), 10–12 h with shadow negatives** (chosen scored once and shared).
An earlier estimate of 40+ h wrongly used the per-pair time of long DMN prompts.
Nightly increments afterwards take minutes. Levers, to measure in order:
1. Batch size > 1 with padding (currently 1), and cache the reference log-probs to
   disk so they are computed once per memory ever.
2. A first bake as SFT/NLL only (about 3–4 hours), then DPO with negatives on new
   memories nightly.
4. LoRA on the top N layers only: the backward pass stops early (perhaps 30–40 %
   faster) at some cost in capacity. Also decide the cap for long memories
   (raise `max_reflection_chars` for baking, or split long memories).
3. Spread the first bake over several nights through the same ledger (cap rows
   per night; `sleep.bake_max_rows`), which the incremental design already allows.
Nightly increments after the first bake are small (tens to hundreds of memories).

**Eval:** keep the index judge (redundancy will rise as content is baked) and add a
recall test: held-out recall cues → term recall against the memory. The promotion
rule must weigh both; decide thresholds after the first bake.

## Risks and open questions

- **Gemma 4 loading:** quantizing only the language model while vision/audio
  towers exist; confirm the class and module paths in transformers 5.5.x.
- **Qwen 3.8 size:** only 27B exists; 24 GB may not fit useful sequence lengths.
- **llama.cpp architecture support** for new models can lag transformers; the
  adapter's `gguf_supported` check should fail early, before training.
- **bitsandbytes on Windows:** confirm the paged 8-bit optimiser works; fall back to
  torch AdamW if not.
- **Hyperparameters:** current default `dpo_learning_rate` 5e-5 over-fits (findings
  §3); use 1e-5 for the native trainer and the next ablation.
- **Shadow data and user deletion:** purge or filter a cleared user's shadow entries
  before training on shadow data at scale (findings §2).
