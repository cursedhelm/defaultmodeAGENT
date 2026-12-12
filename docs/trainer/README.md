# Sleep-time trainer

Working notes for the sleep-time trainer: what has been learnt, and the plan to
replace the Unsloth-based worker with a trainer owned by this repo.

- **[findings.md](findings.md)**: the hypothesis, LOOP's data, every run and the
  vocabulary-noise ablation, and the engineering lessons (Windows/GPU, Unsloth/TRL,
  serving, data handling, environment).
- **[plan.md](plan.md)**: the in-repo trainer (PyTorch + transformers + peft in the
  repo `.venv`) with model adapters for Gemma 4 and Qwen 3.8, phases and acceptance
  criteria.

Related: [sleep-time training](../sleeptime.md) (operations) and
[learning from forgetting](../sleeptime_learning.md) (why).

## Status (18 Nov 2026)

- Sleep runs work end to end on Unsloth Studio's Python with `torch.compile` off
  (`sleep.torch_compile = false`) after Studio's 17 Nov self-update broke compiled
  training.
- No model has been promoted: LOOP has ~32 usable real pairs and eval differences so
  far are within noise.
- The first vocabulary-noise ablation over-fitted in every arm (LR 5e-5); a
  directional hint favours noise from the live vocabulary minus shadow terms.

## Next actions

1. ~~Phase 0~~ **done 18 Nov 2026:** `.venv-train` on `C:\Python312`, pinned
   `requirements-train.txt`, CUDA + 4-bit matmul + 4-bit model load verified
   (findings §20–22). The bot's `.venv` stays as it is; keep the `discordBOT` conda
   env until `.venv` is rebuilt, because `.venv` uses its interpreter and standard
   library.
2. ~~Phase 1~~ **done 18 Nov 2026:** model adapters for Qwen 3.5/3.8 and Gemma 4
   pass the GPU smoke test without Unsloth (findings §23–27).
3. ~~Phase 2~~ **done:** the native DPO/SFT loop trains Gemma 4 E2B on LOOP's pairs
   (findings §28–31).
4. ~~Phase 3~~ **done:** parity at LR 1e-5 (findings §32). Defaults are now
   `sleep.backend = native` and `dpo_learning_rate = 1e-5`.
5. ~~Cross-validated noise ablation~~ **done** (findings §33): both noise arms beat
   real-only on held-out loss (3 of 4 folds each); excluding shadow terms is not yet
   distinguished from full-live noise. Follow-ups: more seeds, noise ratios, a
   dilution control.
6. ~~Noise confirmation~~ **done** (findings §34): noise beat real-only and a
   dilution control across 3 seeds; full-live vocabulary had the lowest held-out
   loss. Defaults: `noise_ratio = 1.0`, `noise_vocabulary = live`.
7. ~~Phases 4–5~~ **done** (findings §35–36): native export works; full native runs
   on LOOP show DPO with noise lowering redundancy slightly (0.530 vs 0.541) and
   SFT raising it (0.564 vs 0.543). Neither passed the promotion margin.
8. **Phase 9, memory baking: built and first-tested** (findings §37; toggle
   `sleep.training_mode = bake`, novelty stays the default). Padded batching was
   slower (§38), so the first full bake (~33 h at ~1.8 s/row) runs over several
   nights with `bake_max_rows` (~15,000 rows/night). **Shard 1 done 20 Nov 2026**
   (findings §39: 7,913 memories, loss 4.37 → 1.74, redundancy up as expected).
   Next: the user's direct-question test, the recall test, shards 2–5; later,
   top-N-layer LoRA as a speed lever.
   Original design notes (plan.md): all live memories (per-owner
   opt-out), live-vocabulary noise and nearest shadow memory as negatives,
   DPO + reconstruction loss, a ledger of trained memories, nightly increments
   continuing from the previous adapter. A first full bake of LOOP is ~10–12 h
   (~3–4 h reconstruction-only); nightly increments take minutes. Measure
   batching, cached reference log-probs and top-N-layer LoRA first.
9. **The live test** can run alongside. Serve and promote the DPO model
   (`dmn loop --sleep promote 20261118-232603-73bbe4`; see "Testing a sleep-trained
   model as the DMN" in `../sleeptime.md`) and measure whether its reflections fray
   less than the original model's. Later: Qwen 3.8 27B feasibility (Phase 8), a
   native download path, and noise ratios other than 1.0.
3. Run ablation v2 on it: LR 1e-5, held-out curves, 4-fold cross-validation by seed.
