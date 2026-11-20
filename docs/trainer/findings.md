# Sleep-time training: findings so far

A record of what was built, measured and learnt while developing sleep-time
training (November 2026), so later work does not have to rediscover it. The
operational guide is [../sleeptime.md](../sleeptime.md); the reasoning is
[../sleeptime_learning.md](../sleeptime_learning.md); the next step is the
[in-repo trainer plan](plan.md).

All numbers are for the agent **LOOP** unless stated otherwise.

---

## 1. The hypothesis

- The DMN's term pruning wears only the terms a neighbour shares with the seed,
  densest first; the seed and the new reflection keep their weight. A memory that
  loses all postings moves to the **shadow index** (`shadow_memory_cache.pkl`).
  A second route ends there too: an orphan with no neighbours goes to SPIKE /
  SEEKING and is dissolved, grounded or not.
- **Frayed means already represented elsewhere, not wrong.** Forgetting is the
  preference signal: the agent's own memory dynamics select what persists.
- Sleep-time training moves that selection into the model that writes DMN
  reflections. Content stays in the index; the model learns which kind of
  reflection keeps its place. This is deliberately not consolidation by replay.
- DPO pairs: same seed, `chosen` = a reflection still in the active index,
  `rejected` = a reflection that frayed into the shadow index. "Rejected" is only
  the column name.
- **The user's noise hypothesis (under test).** Real frayed pairs are scarce, so
  fill the gap with synthetic pairs: a surviving reflection whose seed never
  frayed, against a noise string sampled from the **live index vocabulary minus
  every shadow-index term**, weighted by posting count. Expected to push the model
  toward novelty, like diffusion's denoising. No paper tests exactly this.

## 2. The data (LOOP)

| Fact | Value |
|---|---|
| Logged DMN generations with prompt and reflection (`dmn_thought_generated`) | 22,112 (Feb 2025 – Nov 2026) |
| Of those, reflection still in the active index | ~20,700 |
| Matched to the shadow index (frayed) | 157 (111 via spike, 46 thinned) |
| In neither index | ~1,245 (cause not established) |
| Active index | 42,318 memories, 178,704 terms |
| Shadow index | 629 memories, 15,825 terms; 13,661 terms shared with the live index |
| Same-seed pairs before length caps | 97 |
| Pairs after caps (prompt ≤ 12,000 chars, reflection ≤ 6,000) and re-rendering | 32, on 24 seeds |
| Seeds with surviving reflections but no frayed one (noise gap-fill candidates) | 5,477 reflections |

- **The shadow archive began on 15 Oct 2026.** On 11 Nov 2026, 375 earlier
  evictions were backfilled into LOOP's shadow index from `dmn_memory_cleanup` log
  payloads (backup: `cache/LOOP/memory_index/shadow_memory_cache.backup-2026-11-11.pkl`).
  92 logged evictions were skipped because identical text is live again; 72
  backfilled entries have no recoverable owner. Every DMN eviction since
  15 Oct 2026 is in the shadow index.
- **`clear_user_memories` and the memory editors do not touch the shadow index**,
  so a cleared user's frayed memories persist there. Before shadow data feeds
  training at scale, user deletion should also purge or filter shadow entries.

### Prompt shape and template drift

- An example: system prompt ~520 tokens (`dmn_thought_generation`), user turn
  ~1,500 tokens median (`generate_dmn_thought`: seed, connected memories,
  instructions), reflection ~550 tokens. Re-rendered user turns: median 7,175 chars.
- Logged prompts span template generations: 21,670 use the old user template
  ("Review these memories you experienced…"), 442 the current one ("Encounter
  these memories as having-been…", since 22 Sep 2026). The first LOOP run trained
  on old-template prompts and was evaluated on current ones.
- **Re-rendering** (`pairs.render`) recovers the seed and the `TEXT [Weight: x]`
  memory entries (headers "N Connected memories:", "Connected N memories:",
  "Considering N thoughts:") and refills today's YAML. Fidelity against
  current-template prompts: median 0.995 line similarity; 0 of 22,112 prompts
  unrenderable after fixes.
- **DMN quirk:** the user turn is filled with the *previous* cycle's intensity;
  the system prompt and the log record the updated one. Re-rendering reads the
  user intensity from the logged text ("N% intensity") to reproduce it.
- **DMN quirk:** `thinking_trace._THINK_RE` matches `<think>` but not
  `<thinking>`, so LOOP's stored reflections keep their `<thinking>` blocks and the
  model is trained on them. Eval applies exactly the DMN's own cleanup for parity.
- The 12,000-char cap skews training toward prompts with few connected memories
  (median 1, max 5).

## 3. Runs and results

### Sleep runs (DPO, `unsloth/gemma-4-E2B-it`, q4_k_m)

| Run | Prompts | Pairs / steps | LR | Training | Eval (redundancy, lower is better) | Promoted |
|---|---|---|---|---|---|---|
| `20261115-154301-14d31d` | logged | 61 / 48 | 5e-6 | stalled (VRAM spill), cancelled | — | — |
| `20261115-161456-dfc89f` | logged | 34 / 27 | 5e-6 | stalled (VRAM spill), cancelled | — | — |
| `20261115-165544-fb9f3e` | logged (old template) | 34 / 27 | 5e-6 | accuracy by epoch 0.64 → 0.61 → 0.72 | 0.512 vs base 0.499 (worse) | no |
| `20261116-225249-12fb54` | re-rendered | 32 / 24 | 5e-6 | accuracy 0.39 → 0.58 → 0.62 | 0.498 vs base 0.514 (−0.016; margin required 0.02); shadow overlap 0.129 vs 0.124 | no |

Eval used 32 held-out recent prompts, scored by the index judge (redundancy,
similarity to frayed, orphaned, word variety, empty). Each eval model took about
10 minutes for 32 prompts. Both trained models are kept in
`cache/loop/sleeptime/models/`.

### Ablation `20261118-172202` (vocabulary noise)

Same base, seed and 24 optimizer steps per arm; LR 5e-5; `torch.compile` off;
scored on 8 held-out real pairs (6 seeds). Untrained: loss 0.693, margin 0.

| Arm | Train pairs | Held-out accuracy | Held-out margin | Held-out loss |
|---|---|---|---|---|
| Real only | 24 | 0.75 (6/8) | +3.78 | 2.15 |
| + noise, live minus shadow | 48 | 0.625 (5/8) | +4.80 | 2.11 |
| + noise, full live | 48 | 0.50 (4/8) | +3.96 | 2.58 |

- **Every arm over-fitted.** Training loss reached ~0 within two-thirds of
  training (training margins +14 real, +53 noise), and held-out loss ended worse
  than untrained. LR 5e-5 for 24 steps on 24 pairs is too strong.
- Accuracy differences are single pairs (noise). Directional hint for the
  hypothesis: live-minus-shadow noise beat full-live noise on all three held-out
  measures and had the lowest held-out loss.
- Noise pairs are trivially separable (training margin ~+53) and pushed the held-out
  surviving reflections' reward down further (chosen −3.79 vs −2.03 real-only), a
  known DPO likelihood-displacement effect to watch.
- **Removing shadow terms changes the noise's character.** The shadow vocabulary
  holds nearly all common terms, so live-minus-shadow noise is the rare long tail
  (165,043 terms; 0.05 % of its words also appear in the paired surviving
  reflection) while full-live noise reads like ordinary vocabulary (13.4 % overlap).
- A bisect run (real arm, 8 steps, compile off) learned normally: training
  accuracy 1.0 and margin +6.9 by step 8; held-out accuracy 0.625, margin +1.41.

**Next ablation design (not yet run):** LR 1e-5; held-out scored every few steps
(curves, not endpoints); 4-fold cross-validation by seed so all 32 real pairs are
held out once; arms real / live-minus-shadow / full-live, noise ratios 0.5 and 1.0;
per-source metrics.

## 4. Engineering lessons

### Windows and GPU
1. **Windows pages an over-full GPU into system RAM silently**, turning seconds per
   step into tens of minutes. `torch.cuda.set_per_process_memory_fraction(0.9)`
   (`sleep.max_vram_fraction`) makes it fail fast instead.
2. **DPO materialises full-sequence logits** over a ~250k vocabulary: compute
   logits only for reflection tokens (`use_logits_to_keep`) and precompute
   reference log-probs once. Peak VRAM was 17.7 GB compiled and ~11 GB eager on
   Gemma 4 E2B at 6,144 tokens.
3. **CUDA teardown at interpreter exit can crash** (0xC0000005) after all work is
   saved. The worker emits its result, flushes and calls `os._exit(0)`; the runner
   accepts a result received before a crash.
4. The NVIDIA "Prefer No Sysmem Fallback" driver setting would make overflows fail
   loudly system-wide (not set by us).

### Unsloth and TRL (current backend)
5. Gemma 4 and Qwen 3.5 load as vision-language models (`FastModel`). Unsloth's DPO
   takes a vision path that needs the full **processor** (text-only rows pass
   `images=None`); SFT needs the processor's tokenizer with the chat template copied
   across. LoRA targets language layers only (`finetune_vision_layers=False`).
6. Unsloth writes `unsloth_compiled_cache/` into the working directory: the worker
   runs in a shared `cache/AGENT/sleeptime/worker/`.
7. `save_pretrained_gguf` writes merged 16-bit weights into the output folder and
   GGUFs (including a vision `mmproj`) into a **sibling** `<out>_gguf/`; both are
   removed after the text GGUF is moved.
8. **Unsloth Studio updates itself.** On 17 Nov 2026 it moved Unsloth
   2026.11.3 → 2026.11.5 and transformers 5.5.0 → 5.5.4 (and added
   `unsloth_studio_i8gemm`). Afterwards Unsloth's compiled backward failed with
   `CUDA error: misaligned address` on Gemma 4 (not caused by our caches, eval set or
   data). Fix: `TORCH_COMPILE_DISABLE=1` (`sleep.torch_compile = false`), which was
   no slower here and used less memory.
9. A held-out evaluation before training is uninformative: the untrained policy
   equals the frozen reference (LoRA B starts at zero), so loss is ln 2 and margin 0.
10. Unsloth Studio has **no DPO trainer**; its CLI offers only SFT/full fine-tuning.
    Its API reports training and inference status unauthenticated on loopback;
    its model-load request has no LoRA field; `multi_model_mode` is off.
11. Studio's backend files carry `AGPL-3.0-only` headers: do not copy them into
    this repo.

### Serving and eval
12. Thinking models (Qwen 3.5) spend the token budget thinking and return empty
    reflections unless served with `--reasoning off` (and
    `chat_template_kwargs.enable_thinking=false`).
13. llama-server's router mode (`--models-dir`, `--models-max`) can serve the main
    and DMN models together from one folder.

### Data handling
14. A lazy `(.*?)` regex for memory entries backtracked quadratically (up to 1.1 s
    per prompt); a linear scan over `[Weight: x]` markers takes ~2 ms.
15. Hugging Face tags Gemma 4 and Qwen 3.5 as `image-text-to-text`, so a
    `text-generation` filter hides them. Quantized repos to exclude include GGUF,
    bnb-4bit, MLX, AWQ, GPTQ, FP8, NVFP4, QAT, LiteRT.
16. The Hugging Face cache deduplicates: snapshot files and even `blobs/` entries
    can be symlinks into `hub/blobs/xx/…`, so directory sizes read as zero.
17. Qwen 3.8 is published at 27B (`Qwen/Qwen3.8-27B`) and 180B only (as of
    18 Nov 2026); no small sizes yet.

### Environment
18. **The repo `.venv` is built on conda.** Its `pyvenv.cfg` points at
    `C:\Users\frase\.conda\envs\discordBOT\python.exe`. Its packages are its own,
    but the interpreter, standard library and binary modules (`_ssl`, `sqlite3`)
    load from that conda env, so removing the env breaks `.venv`. It has none of
    torch, transformers, peft, bitsandbytes, accelerate, safetensors or gguf.
    Decision: leave `.venv` for the bot and train in a separate **`.venv-train`**
    built on the standalone Python 3.12.6 at `C:\Python312` (no conda).
19. GPU: RTX 4090 (24 GB), driver 621.24. Studio's training stack: torch
    2.10.0+cu130, trl 0.23.1, peft 0.18.1, transformers 5.5.4, unsloth 2026.11.5.

### Phase 0 results (`.venv-train`, 18 Nov 2026)

20. `.venv-train` on standalone Python 3.12.6: torch 2.10.0+cu130 (CUDA 13.0, sees
    the RTX 4090, bf16 matmul ok), transformers 5.5.4, peft 0.21.3, bitsandbytes
    0.50.2 (4-bit `Linear4bit` works on the GPU), accelerate 1.16.0, gguf 0.19.0.
    Fully pinned in `requirements-train.txt`.
21. **Model layout facts for the adapters:**
    - Qwen 3.5: `model_type=qwen3_5`, `Qwen3_5ForConditionalGeneration`, text
      config `qwen3_5_text`, vocabulary 248,320. Language layers at
      `model.language_model.layers.N`, vision at `model.visual`. Projection names
      include standard attention (`q_proj`, `k_proj`, `v_proj`, `o_proj`), MLP
      (`gate_proj`, `up_proj`, `down_proj`) and linear-attention layers
      (`in_proj_qkv`, `in_proj_a`, `in_proj_b`, `in_proj_z`, `out_proj`): it is a
      hybrid architecture. Without `flash-linear-attention` and `causal-conv1d`
      installed, transformers falls back to a slower torch implementation of those
      layers.
    - Gemma 4: `model_type=gemma4`, `Gemma4ForConditionalGeneration`, text config
      `gemma4_text`.
    - Loads with `AutoModelForImageTextToText` + `BitsAndBytesConfig(nf4, bf16
      compute)`: Qwen 3.5 0.8B in 4.4 s, 0.86 GB VRAM.
22. **Use `AutoTokenizer`, not `AutoProcessor`.** The processor pulls in the image
    processor, which needs pillow and torchvision; the tokenizer alone carries the
    chat template. `apply_chat_template(..., enable_thinking=False)` on Qwen 3.5
    emits an empty `<think>\n\n</think>` block before the reply.

### Phase 1 results (model adapters, 18 Nov 2026)

23. `agent/sleeptime/train/models.py` (adapter registry) and `smoke.py` (GPU
    acceptance: `..\.venv-train\Scripts\python.exe -m sleeptime.train.smoke REPO`
    from `agent/`). Both adapters pass with plain transformers + peft (no Unsloth):

    | | Qwen 3.5 0.8B | Gemma 4 E2B |
    |---|---|---|
    | LoRA targets (language layers only) | 150 (attention, MLP, `in_proj_qkv`, `in_proj_z`, `out_proj`) | 205 (attention, MLP) |
    | Trainable parameters (r=8) | 5.1M | 12.1M |
    | End-of-turn marker found from the template | `<\|im_end\|>` | `<turn\|>` |
    | Completion loss, 3 steps | 3.73 → 1.85 → 0.47 | 4.65 → 2.65 → 1.04 |
    | VRAM after 4-bit load / peak | 0.83 / 1.98 GB | 6.74 / 8.01 GB |

24. **Do not use peft's `prepare_model_for_kbit_training`.** It upcasts every
    unquantized parameter to fp32; on Gemma 4 (large per-layer embedding tables,
    vision and audio towers left unquantized) peak VRAM was 16.95 GB for a
    100-token example. `gradient_checkpointing_enable(use_reentrant=False)` +
    `enable_input_require_grads()` gives 8.01 GB.
25. Gemma 4 E2B still uses 6.74 GB after a 4-bit load, mostly bf16 per-layer
    embeddings and the vision/audio towers. Loading only the language model would
    reduce it (future optimisation).
26. **Qwen 3.8 (`Qwen/Qwen3.8-27B`) is architecturally Qwen 3.5:** `model_type`
    `qwen3_5`, `Qwen3_5ForConditionalGeneration`, the same linear/full-attention
    layer mix (3 linear : 1 full). The `qwen3.5` adapter applies; the open question
    is only whether 27B fits 24 GB.
27. The chat-template end marker is discovered by rendering a probe assistant
    message and taking the text after it, so `render` works for any template.

### Phase 2–3 results (native trainer, 18 Nov 2026)

28. `agent/sleeptime/train/` now has `data.py`, `dpo.py` (completion log-probs via
    `logits_to_keep`, reference pass with the adapter disabled, sigmoid DPO with
    per-pair weights), `loop.py` (accumulation, warmup + linear decay, 8-bit paged
    AdamW, per-source metrics, held-out every `eval_every_steps`), `progress.py`
    and `__main__.py` (same CLI and `@@RESULT` contract as `trainer.py`).
    `sleep.backend` (`unsloth` default | `native`) routes training only; download
    and export stay on Unsloth until Phase 5. `sleep.trainer_python` autodetects
    `.venv-train`.
29. **Parity run** on the ablation's real-only arm (24 pairs, 8 held out, LR 5e-5,
    24 steps, r16/α32, seed 3407), Gemma 4 E2B: 209 s, peak VRAM 12.35 GB.

    | | Unsloth (eager) | Native |
    |---|---|---|
    | Training at step 8 | loss 0.024, margin +6.94 (bisect run) | loss 0.020, margin +7.76 |
    | Held-out after 24 steps | acc 0.75, margin +3.78, loss 2.15 | acc 0.50, margin +3.82, loss 2.77 |

    Training dynamics and held-out margins match; held-out accuracy differs by two
    of eight pairs, inside what 8 pairs in a heavily over-fitted regime can
    resolve. Re-check parity at a non-over-fitting LR before switching the default.
30. **The held-out curve (native, LR 5e-5):**

    | Step | 4 | 8 | 12 | 16 | 20 | 24 |
    |---|---|---|---|---|---|---|
    | Held-out loss | **0.596** | 1.189 | 2.142 | 2.504 | 2.784 | 2.773 |
    | Held-out accuracy | **0.75** | 0.625 | 0.625 | 0.50 | 0.50 | 0.50 |

    Held-out loss is best, and below the untrained 0.693, at step 4 (16 examples),
    then climbs while training loss goes to zero. Real fraying generalises
    briefly and is then memorised: use far fewer steps or LR ≈ 1e-5, and pick the
    stopping point from this curve.
31. The startup line printed "0 LoRA targets" in this run because it counted after
    peft prefixed module names; LoRA was applied (the model learned). Fixed: the
    count now happens before wrapping and fails the run if it is zero.

32. **Parity at LR 1e-5 (accepted).** Same real-only arm, 24 steps, held-out every
    2 steps; `trainer.py` gained `eval_strategy='steps'` for this.

    | Step | Held-out loss Unsloth / native | Held-out accuracy | Held-out margin |
    |---|---|---|---|
    | 8 | 0.642 / 0.602 | 0.62 / 0.75 | +0.15 / +0.27 |
    | 16 | **0.576 / 0.591** (best for both) | 0.62 / 0.62 | +0.58 / +0.56 |
    | 24 | 0.618 / 0.619 | 0.62 / 0.62 | +0.73 / +0.65 |

    Training curves track step for step (margins +3.09 / +3.02 at step 24). At
    1e-5, held-out loss stays below the untrained 0.693 for all 24 steps and the
    held-out margin grows: a small, real generalisation from LOOP's fraying.
    Defaults changed: `sleep.backend = native`, `dpo_learning_rate = 1e-5`.

### Cross-validated noise ablation (`20261118-193455`, native trainer)

33. 4 folds by seed (every one of the 32 real pairs held out once; folds of 6/7/9/10
    pairs), 24 steps, LR 1e-5, noise ratio 1.0, held-out every 2 steps, pooled
    across folds weighted by fold size. `dmn loop --sleep ablate 24 1.0 4 2`.

    | Step | Real only (loss / acc / margin) | + noise, live − shadow | + noise, full live |
    |---|---|---|---|
    | 8 | 0.615 / 0.62 / +0.23 | 0.575 / 0.72 / +0.31 | 0.644 / 0.53 / +0.15 |
    | 12 | **0.541** / 0.78 / +0.48 (real-only best) | 0.571 / 0.72 / +0.49 | 0.577 / 0.66 / +0.35 |
    | 16 | 0.585 / 0.66 / +0.50 | 0.504 / 0.72 / +0.80 | 0.516 / 0.78 / +0.63 |
    | 24 | 0.611 / 0.75 / +0.64 | 0.496 / 0.72 / +0.92 | **0.479** / 0.69 / +0.85 |

    - **Both noise arms beat real-only** on pooled held-out loss from step 14 on,
      and in 3 of 4 folds each at step 24. Real-only peaks at step 12 and then
      drifts up (memorising); the noise arms keep improving to step 24, with larger
      held-out margins. Their final losses (0.48–0.50) are also below real-only's
      best point (0.541), so the effect is not only "fewer passes over real pairs".
    - **Accuracy barely moves** (~0.7 everywhere): noise mainly increases the
      confidence (margin) of correct preferences rather than flipping wrong ones.
    - **Removing shadow terms is not distinguished** from full-live noise at this
      size: final 0.496 vs 0.479, best 0.477 vs 0.479. The user's core claim (noise
      negatives help real fraying generalise) is supported here; the specific
      shadow-term exclusion is not yet shown to matter.
    - Caveats: 32 held-out pairs, one seed, one noise ratio; differences of ~0.06
      in loss. Noise arms spend half of each step's examples on noise, which also
      acts as regularisation.
    - Next checks: repeat with 2–3 seeds; noise ratios 0.5 / 2.0; a dilution
      control (real pairs mixed with zero-weight dummies) to separate "noise as
      signal" from "noise as regularisation"; read the per-source metrics in each
      arm's `metrics.json`.

34. **Confirmation across seeds, with a dilution control** (ablations
    `20261118-204731` seed 11 and `20261118-220205` seed 22; same design as §33,
    plus a `dilution` arm: the live-minus-shadow noise pairs at weight 0, so real
    pairs are met exactly as often as in the noise arms but noise teaches nothing).
    Final held-out loss on real pairs (step 24, all 32 pairs held out once per seed):

    | Seed | Real only | Dilution | Live − shadow | Full live |
    |---|---|---|---|---|
    | 3407 | 0.611 | – | 0.496 | 0.479 |
    | 11 | 0.591 | 0.526 | 0.523 | 0.489 |
    | 22 | 0.564 | 0.590 | 0.508 | 0.469 |
    | Pooled (loss / margin) | 0.589 / +0.76 | 0.558 / +0.56 | 0.509 / **+0.97** | **0.479** / +0.88 |

    - **Noise helps in every seed, and it is signal, not only regularisation:**
      dilution recovers a little (0.589 → 0.558), both noise arms do clearly better
      and with much larger margins.
    - **Full-live noise had lower held-out loss than live-minus-shadow in every
      seed** (by 0.02–0.04); live-minus-shadow had the largest margins (more
      confident, slightly less calibrated). Excluding shadow terms does not help on
      held-out loss.
    - Held-out accuracy is ~0.73–0.76 in every arm; the gains are in loss and margin.
    - Defaults changed: `noise_ratio = 1.0`, `noise_vocabulary = live`.
    - Still untested: noise ratios other than 1.0, and the effect on the live DMN
      (eviction rate of a promoted model's reflections).

### Phase 4–5 results: native export and SFT vs DPO (19 Nov 2026)

35. **Native export works** (`agent/sleeptime/train/export.py`): load the base in
    bf16, `PeftModel.from_pretrained(...).merge_and_unload()`, save a Hugging Face
    folder (plus tokenizer/processor/template files copied from the cached
    snapshot), `convert_hf_to_gguf.py --outtype bf16` from `sleep.llama_cpp_dir`
    (default `~/.unsloth/llama.cpp`), then `llama-quantize … Q4_K_M`. Text model
    only. Qwen 3.5 0.8B: 28 s, 510 MB. Gemma 4 E2B: about 2 min, 3.18 GB (Unsloth's
    export was 3.19 GB). With `sleep.backend = native`, training and export no
    longer touch Unsloth; only downloading an uncached base still uses Studio's
    Python.
36. **Full native runs on LOOP** (Gemma 4 E2B, 24 steps, eval on 64 held-out recent
    DMN prompts by the index judge; `auto_promote` off; redundancy: lower is better):

    | Run | Method | Training | Base redundancy | Model redundancy | Other measures |
    |---|---|---|---|---|---|
    | `20261118-232603-73bbe4` | DPO, 32 real + 32 noise (live), LR 1e-5 | loss 0.693 → 0.014, 191 s | 0.541 | **0.530 (−0.011)** | similar to frayed 0.134 vs 0.135, orphans equal, word variety 0.949 vs 0.946 |
    | `20261119-001442-751e20` | SFT, 32 surviving reflections, LR 2e-4 | loss 3.69 → 1.58, 97 s | 0.543 | 0.564 (+0.021) | orphans doubled 0.016 → 0.031 |

    - **DPO moves toward less redundancy; SFT moves away from it.** Imitating
      surviving reflections teaches LOOP's vocabulary and style, which overlaps
      more with what is already in memory; contrasting survivors with frayed
      reflections and noise is what pushes toward novelty.
    - Neither passed the 0.02 promotion margin. The base scored 0.541 and 0.543
      in the two runs (sampling at temperature 0.7), so differences around 0.01
      are near the judge's own noise. The DPO model is the one to test live.
    - Models: `cache/loop/sleeptime/models/loop-dmn-gemma-4-E2B-it-20261118-2330-q4_k_m.gguf`
      (DPO) and `…-20261119-0017-q4_k_m.gguf` (SFT).
    - LOOP's overrides now include `sleep.auto_promote = false` and
      `sleep.max_steps = 24` (set for these runs).

### Phase 9 first test: memory baking (19 Nov 2026)

37. `sleep.training_mode = bake` built (`agent/sleeptime/bake.py`; the novelty mode is
    unchanged and remains the default). Test run `20261119-012539-263216` on LOOP,
    capped at 300 bake rows: 189 memories → 301 rows (112 with a shadow negative;
    the error filter dropped none of these), plus the 64 novelty pairs, one pass,
    92 steps, 666 s, peak VRAM 13.3 GB.

    | Model (64 held-out DMN prompts) | Redundancy | Orphaned | Word variety |
    |---|---|---|---|
    | Base (this run) | 0.538 | 0.031 | 0.954 |
    | **Bake test** | **0.527 (−0.011)** | 0.016 | 0.953 |
    | Novelty DPO run, for reference (§36) | 0.530 vs base 0.541 | 0.016 | 0.949 |

    - Baking 189 memories with reconstruction did **not** raise redundancy (SFT
      did, §36); the DPO negatives held the novelty pressure. Small sample.
    - **Throughput is ~1.8 s per bake row**, about 3× the token-based estimate
      (short sequences at batch size 1 are overhead-bound). A full first bake of
      LOOP (~42k memories, ~1.6 rows each) is therefore **~33 h plus the reference
      pass** at the current settings. Batching (several rows per forward) is now
      the first lever; failing that, spread the first bake over nights with
      `bake_max_rows` (the ledger carries the rest).
    - The test ledger was moved to `cache/loop/sleeptime/trained.test-20261119.json`
      so a real first bake starts fresh; LOOP is back on `training_mode = novelty`.
    - Model: `loop-dmn-gemma-4-E2B-it-20261119-0138-q4_k_m.gguf`. A recall test
      (does the model reproduce held-out memories from their cues?) is still to
      build.

38. **Padded batching does not speed up Gemma 4 here** (19 Nov 2026). Token-budget
    batching (left padding, attention mask, recomputed positions, completion-only
    logits, per-row fp32 log-probs; `batch_tokens`, `batch_logit_tokens`) on the
    bake test's 365 rows:
    - 8,192 padded / 4,096 logit tokens per side: out of memory (~262k-vocabulary
      logits and their gradients for both sides of a batch).
    - 4,096 / 2,048: 118 batches, peak 15.7 GB, but ~45 s per step against ~29 s
      unbatched, i.e. slower. Likely cause: an attention mask with padding moves
      attention off PyTorch's fused path, and padded tokens are recomputed under
      gradient checkpointing.
    - Kept as an option (`batch_tokens`, `bake_batch_tokens`, both default 0); the
      Qwen adapter never batches (`supports_padding = False`, linear attention).
    - Consequence: a full first bake stays at ~1.8 s per row, ~33 h for LOOP. Plan:
      spread the first bake over nights with `bake_max_rows` (about 15,000 rows ≈
      7.5 h per night, roughly 4–5 nights); the ledger already carries the rest.
      Untried levers: padding-free packing with varlen attention (needs flash
      attention, awkward on Windows), LoRA on the top N layers only, shorter
      rejected texts.
    - Also fixed: under `-I` the worker ignored `PYTHONIOENCODING`, so non-ASCII
      log text crashed it on Windows; it now reconfigures stdout/stderr to UTF-8.

39. **First nightly bake shard** (run `20261119-115546-390510`, 19–20 Nov 2026).
    The 7,913 newest LOOP memories (43 skipped as model errors: 41 low variety,
    2 repeated line) made 15,001 bake rows (4,506 with a shadow negative), plus the
    32 novelty pairs. One pass, 3,767 steps, 11.5 h (~11 s/step, ~2.8 s/row incl.
    both sides), peak VRAM 14.9 GB, no out-of-memory errors after the §37 fixes.
    Export 3.5 min (3.42 GB Q4_K_M), eval 37 min.
    - Loss 4.37 → 1.74 (100-step means fell ~4.1 → ~2.9 by step 800). Nearly all of it
      is the reconstruction term: DPO pair accuracy reached 1.0 early, and the
      shadow-negative pairs went to ~1e-7 loss, so the model separates a memory from
      its nearest frayed neighbour easily. Whether it *recalls* depends on the
      reconstruction term.
    - Ledger: 7,910 memory hashes (identical texts share one hash) and the adapter
      path; the next shard continues from it.

    | Model (64 held-out DMN prompts) | Redundancy | Shadow overlap | Orphaned | Word variety |
    |---|---|---|---|---|
    | Base | 0.527 | 0.131 | 0.047 | 0.954 |
    | **Bake shard 1** | 0.578 (+0.051) | 0.126 | 0.031 | 0.962 |

    - Redundancy rose: reflections reuse more of what the index already holds. This is
      what baking memories in should do, and it is why the novelty eval does not judge
      a bake run. A bake run needs its own measure: the recall test (still to build),
      and the user's direct questions.
    - Not promoted (`auto_promote` false; the gate would have refused anyway). Model:
      `loop-dmn-gemma-4-E2B-it-20261120-0054-q4_k_m.gguf`.

40. **Shard 1 learnt the voice, not the facts** (21 Nov 2026). The user asked the
    baked model about frase's dog and got a stock refusal. 242 of frase's 1,236
    dog-mentioning memories were baked. Side by side with the base model
    (temperature 0, bake system prompt):
    - Trained cue (`recall your memory with @frase about: dog, walks, rituals…`):
      the baked model answers in LOOP's memory form ("Reflections on interactions
      with @frase (17:02 [26/10/26])", lowercase first person) and stays on topic.
      The base model talks *about* the keywords. One cue fell into a repetition loop
      ("jazz-jazz-jazz…").
    - Free question ("what are the names of frase's dogs?"): both refuse. The names
      (theda, jazz, mākutu, minmin, bear) are in baked memories.
    - Causes: the bake reused the novelty run's DPO LR (1e-5, rank 16, one pass),
      which is enough to move style but not to store content (final loss 1.74/token).
      Each memory was seen once, under one cue form. Facts that are only ever seen as
      cue → whole memory are not reachable from questions (knowledge needs varied
      exposures to become extractable). And LOOP's memories are DMN syntheses, so
      facts are scattered rather than stated.

41. **Shard 2 at LR 1e-4 recalls facts from cues** (run `20261121-014807-5bfce3`,
    21 Nov 2026). New setting `sleep.bake_learning_rate` (default 1e-4). The run
    continued from shard 1's adapter: 10,298 new memories (shard 1's 7,913 skipped
    by the ledger), 15,000 rows (3,183 with a shadow negative), 3,750 steps. It took
    4.0 h, against 11.5 h for shard 1 on the same row count. The cause is unknown;
    the GPU may have been shared during shard 1. Peak VRAM 14.7 GB. Ledger now
    18,208 of ~42k.
    - Loss: the first 400-step mean was 2.43, against shard 1's ~4.1 at its start,
      so the memory form carried over. It fell to ~1.6–1.9; the 400-step means were
      flat to rising over the last 800 steps.
    - Eval: redundancy 0.563 vs base 0.541 (shard 1: +0.051); word variety 0.964.
    - Same prompts as §40, at temperature 0, base vs shard 1 vs shard 2:
      - Cue `…@frase about: dogs, theda, jazz, minmin, bear…`: shard 1 looped
        ("jazz-jazz-…"). Shard 2 produced facts from shard-1 memories with no loop:
        "theda (chihuahua, emotional barometer…); minmin (dog…); bear (dog…)".
        Theda is a chihuahua in 606 of frase's memories.
      - Shard 2 attributes these to **@cursed.helm**, not @frase. Memories owned by
        frase's ID mention @cursed.helm, and "@cursed.helm's dog" appears 23 times.
        This is probably the same person under a platform handle; the cue's
        display name and the text's handle disagree.
      - Free questions ("what are the names of frase's dogs?") are still refused by
        all three. "What do you remember about @frase and the dogs?" now gets a
        memory-style answer about the dogs from both shards, but no names.
    - Reading: the higher rate stores content that is reachable from cue terms, and
      raising it also cured the shard 1 loop. Free questions still fall back to
      the assistant's refusal. Question-form cues are the next lever.

## 5. Where things are

| What | Where |
|---|---|
| Sleep-time package | `agent/sleeptime/` (pairs, trainer, runner, evaluate, gate, hub, ledger, schedule, service, ablation) |
| Config | `SleepConfig` in `agent/bot_config.py`; per agent in `cache/AGENT/config_overrides.json` (`sleep` section) |
| Surfaces | `dmn AGENT --sleep …` (`cli/sleep.py`), TUI tab 8 (`tui/sleep_page.py`), web view 08 (`gui/static/app/sleep.js`, `linechart.js`, endpoints in `gui/app.py`) |
| Run records | `cache/AGENT/sleeptime/runs/RUN/` (run.json, run.log, data/, metrics.jsonl, progress.json, eval-*.jsonl) |
| Ablations | `cache/AGENT/sleeptime/ablations/STAMP/` (manifest.json, results.json, eval.jsonl, ARM/train.jsonl, ARM/metrics.json) |
| Models | `cache/AGENT/sleeptime/models/` (nightly GGUFs + sidecars), `baseline/` (quantized untrained bases) |
| Tests | `tests/test_sleeptime.py` |
| Current defaults worth revisiting | `dpo_learning_rate` 5e-5 (over-fits; 1e-5 proposed), `eval_prompts` 64, `torch_compile` false |
