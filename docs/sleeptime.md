# Sleep-time training

While agents are awake, the DMN writes reflections and its term pruning decides
which ones survive. Reflections that fray to zero move to the shadow index:
their content is already carried by the memories that wore them down. Sleep-time
training turns that record into a model. It trains a LoRA on a full-weight
Hugging Face base, merges it, writes a quantized GGUF to a llama.cpp model folder,
checks it against the index, and points the DMN at it. Training and export use the
in-repo trainer by default (`sleep.backend = native`). `unsloth` runs them on Unsloth
Studio's stack instead.

There are two training modes. **Novelty** (the default) learns which reflections
survive, and content stays in the index. **Bake** also trains the live memories
themselves into the weights (see [memory baking](#memory-baking-training_mode--bake)).

It runs only when main inference has stopped, either by hand or on an optional
nightly schedule. For why the signal is forgetting and how the two indexes
provide it, see [learning from forgetting](sleeptime_learning.md). Findings so far
and notes on the in-repo trainer are in [trainer/](trainer/README.md).

## What it learns from

`agent/sleeptime/pairs.py` reads the agent's DMN log events (the exact prompt and
reflection), the active index and the shadow index. For a seed drawn more than
once, a reflection still in the active index is preferred over one that frayed
into shadow, whether pruning thinned it to zero or spike dissolved it as an orphan.

| Method | Data | Learns |
|---|---|---|
| `dpo` (default) | prompt, surviving reflection, frayed reflection | prefer what the index keeps over what it already holds |
| `sft` | prompt, surviving reflection | imitate surviving reflections |

Only the reflection is trained on (prompt/completion form), whatever the model's
chat template.

**Prompts are re-rendered with the agent's current YAML** (`rerender_prompts`,
on by default). Logged prompts carry whatever `dmn_thought_generation` and
`generate_dmn_thought` were in use at the time; LOOP's logs span several
generations of both. Each pair's seed and connected memories (`TEXT [Weight: x]`
under "N Connected memories:" or the older "Considering N thoughts:") are
recovered and refilled into today's templates, with the DMN's own timestamp
rewriting and the intensities it actually sent. Reflections are untouched, so
the fraying signal is unchanged, and training matches the prompts the model will
be served. Eval prompts are re-rendered the same way.

Pairs are dropped rather than truncated when a prompt exceeds `max_prompt_chars`
or either reflection exceeds `max_reflection_chars`: a cut prompt loses its
system prompt or seed, and a cut reflection teaches an unfinished thought.

## A run

| Stage | What happens |
|---|---|
| gate | Every agent's runtime lease is free (no Discord, CLI, web or TUI chat runtime), Unsloth Studio is not training or serving a model, and `min_free_vram_gb` is free. The trained agent's lease is then held for the whole run, so no session can start mid-training. |
| acquire | Download the base's safetensors to the shared Hugging Face cache, unless already cached. |
| build | Write `sft.jsonl` / `dpo.jsonl`. A run with no pairs stops here as `skipped`. |
| train | QLoRA: the full safetensors weights are loaded in 4-bit and a LoRA adapter is trained on them, language layers only for vision-language bases. |
| export | Load the base in 16-bit, merge the adapter, quantize to `sleep.quantization`, and write `AGENT-dmn-BASE-DATE-QUANT.gguf` plus a `.json` sidecar to `models_dir`. |
| baseline | Quantize the untrained base the same way, once per base and revision. |
| eval | Score held-out recent DMN prompts (seeds never trained on) for the base, the candidate and the current model. |
| promote | If eval passes and `auto_promote` is on, set `dmn.dmn_api_type`/`dmn.dmn_model` in `config_overrides.json` and prune old models. Applies on the next launch. |

GPU stages run one at a time in a separate worker process, so only one model is on
the GPU. With `backend = native`, train and export run `agent/sleeptime/train/`
under `.venv-train` (or `sleep.trainer_python`), and export converts with the
llama.cpp checkout in `sleep.llama_cpp_dir` (default `~/.unsloth/llama.cpp`). With
`backend = unsloth`, they run `agent/sleeptime/trainer.py` under Unsloth Studio's
Python. Download always uses Studio's Python. A host opened during a run reports
that the agent is sleeping instead of failing obscurely.

### Eval: the index as judge

Each model generates on a private `llama-server` (Unsloth's llama.cpp build), and
every reflection is scored against the agent's real indexes:

- **redundancy**: share of its terms already in the seed or its BM25 neighbours, which is what pruning would wear away. Lower is better.
- **shadow_overlap**: closest Jaccard match to a frayed memory.
- **orphan**: shares no term with another memory of that owner.
- **distinct2**: distinct word-bigram ratio, a guard against repetition.

A candidate is promoted only if its redundancy is `promote_margin` below the base
(and not above the current model), without more empty, repetitive or orphaned
reflections. A model that fails stays in `models_dir` and can be promoted by hand.

## Serving

Promotion points the DMN route at `serve_provider` (default `llama-server`) with
the model named after the file. Serve the folder with llama-server's router mode,
which can keep the main model and the DMN model loaded together:

```powershell
llama-server --models-dir "C:\path\to\models" --models-max 2 --port 8080 --jinja --reasoning off
```

`--reasoning off` matters for thinking models such as Qwen 3.5: the training
targets are the DMN's stored reflections, which carry no model thinking trace, and
eval runs the same way. With thinking on, a reflection can spend its whole token
budget thinking and come back empty.

Set `providers.llama_server.api_base` to that server. Unsloth Studio can also
list the folder by adding it as a scan folder.

## Testing a sleep-trained model as the DMN

Every run leaves its quantized model in `models_dir` (default
`cache/AGENT/sleeptime/models/`) as `AGENT-dmn-BASE-DATE-QUANT.gguf`, with a `.json`
sidecar recording the run, method, counts, training metrics and eval scores.
With `auto_promote` off, nothing changes until you choose a model.

1. **Pick a run.** `dmn AGENT --sleep status` lists runs with their eval verdict;
   the Sleep views show the curves and scorecard.
2. **Serve the models folder** with llama.cpp's router (any recent `llama-server`;
   Unsloth's build is at `~/.unsloth/llama.cpp/build/bin/Release/`):

   ```powershell
   llama-server --models-dir "C:\...\cache\loop\sleeptime\models" --models-max 2 `
     --port 8080 --jinja --reasoning off
   ```

   `--reasoning off` matters for thinking models: training targets are the DMN's
   stored reflections, without a model thinking trace. Point
   `providers.llama_server.api_base` at this server (Config view or
   `config_overrides.json`).
3. **Promote** the run: `dmn AGENT --sleep promote RUN_ID` (or Promote in the Sleep
   view). This sets `dmn.dmn_api_type = llama-server` and `dmn.dmn_model` to the
   file's name; it takes effect on the agent's next launch.
4. **Launch the agent** and start the DMN. Its reflections now come from the
   sleep-trained model.
5. **Roll back** with `dmn AGENT --sleep rollback`, or clear `dmn.dmn_api_type` and
   `dmn.dmn_model` to return to the original DMN route.

The live test is the point of all this: do the promoted model's reflections fray
less? Over the following days, compare how many of its reflections survive in the
active index against reflections written by the original model.

## Memory baking (`training_mode = bake`)

Bake mode trains live memories into the DMN model, so unlike novelty mode it does
put content into the weights. Each memory is a
recall example (cue → memory text, reconstruction loss), preferred over a
live-vocabulary noise string and, when one is close in topic, the nearest frayed
shadow memory (DPO). Long memories are split; repetitive model errors are skipped;
owners in `sleep.exclude_owners` are never baked.

- **Sharded first bake:** `sleep.bake_max_rows` caps each night (LOOP: 15,000 rows,
  ~7.5 h at ~1.8 s per row). Memories bake newest first. A ledger
  (`cache/AGENT/sleeptime/trained.json`) records what is baked; each night continues
  the previous adapter with the next shard, and once the backlog is done only new or
  edited memories train. A night with nothing new skips training.
- **Novelty mode stays available:** `training_mode = novelty` (the default) is the
  shallow noise-driven run, retrained from the base each time.
- A deleted memory stays in the weights until the adapter is rebuilt from the base
  (move `trained.json` aside to start over).

### Asking a baked model what it knows

Serve the GGUF directly and ask in the form it was trained on:

```powershell
llama-server -m "C:\...\cache\loop\sleeptime\models\loop-dmn-gemma-4-E2B-it-DATE-q4_k_m.gguf" `
  --jinja --reasoning off --port 8081
```

Open `http://127.0.0.1:8081` (llama-server's chat page) and use the system prompt
`you are loop, remembering. recall the memory exactly as it was kept.` with a cue
such as `recall your memory with @frase about: coffee, porch, mornings`. The cue
names the person as cached in `tui_names.json` and a few distinctive words. Free-form
questions ("what does frase like?") test generalisation beyond the training format
and are a harder, more interesting test. Compare against the untrained base
(`cache/loop/sleeptime/baseline/…gguf`) asked the same way.

## Surfaces

**CLI** (never connects a provider):

```powershell
dmn LOOP --sleep search gemma-4 --author unsloth
dmn LOOP --sleep select unsloth/gemma-4-E2B-it
dmn LOOP --sleep download
dmn LOOP --sleep status
dmn LOOP --sleep start [--method sft|dpo]   # detached; refuses while agents run
dmn LOOP --sleep log [RUN_ID]
dmn LOOP --sleep cancel
dmn LOOP --sleep promote RUN_ID
dmn LOOP --sleep rollback
dmn LOOP --sleep schedule 03:00             # or: schedule off
dmn LOOP --sleep run                        # run in this terminal
```

`/sleep` inside a chat session shows the same status. `--format json` gives
machine-readable output.

**Web** (view 08 Sleep) and **TUI** (tab 8) show the same things:

- **Run**: gate status, Start, Cancel. A run uses the saved run settings.
- **Selected run**: a progress bar with the current stage (loading, scoring pairs
  with the frozen reference, training step N of M with elapsed time and an
  estimate, merging, evaluating prompt N of M per model), and per-step curves
  streamed while training runs: loss (DPO starts near 0.693, no preference),
  *picks the survivor* (preference accuracy; 0.5 is chance), reward margin, and
  the surviving vs frayed rewards. The web charts have hover tooltips and a table
  view; the TUI shows sparklines with first/latest/min/max.
- **Eval**: the scorecard for the untrained base, this run and the current DMN
  model, with each metric's change against the base and the verdict. Scores fill
  in as each model finishes.
- **Run settings**: method, learning rates, epochs, max steps, beta, eval prompts,
  promotion and the other per-run fields, saved to the agent's overrides for the
  next run. (Web shows them all; the TUI shows the common ones, the rest are in
  Config > Sleep.)
- **Runs**, **Base model** search and select, **DMN model** rollback, **schedule**
  and the run log.

The worker writes `metrics.jsonl` and `progress.json` into the run folder as it
trains, and the runner records eval progress in `run.json`; both views poll these.

## Scheduling

Off unless `sleep.schedule` is set. Setting it creates a Windows Task Scheduler
task `defaultMODE\sleep-AGENT` running `run_cli.py AGENT --sleep run --scheduled`.
A scheduled run that finds agents running re-checks every `recheck_minutes` for
up to `window_minutes`, then skips the night. Clearing the schedule deletes the task.

## Files

```text
cache/AGENT/sleeptime/
  sleep.json            only while a run is active
  state.json            current and previous promoted models
  runs/RUN_ID/          run.json, run.log, data/, adapter/, metrics.json, eval-*.jsonl
  models/               default models_dir
  baseline/             quantized untrained bases
  worker/               the GPU worker's working folder (Unsloth's compiled cache)
  download.json/.log    background base download
```

Run events (`sleep_run_started`, `sleep_stage_completed`, `sleep_run_finished`)
also go to the agent's SQL log, so they appear in the Logs views.

## Settings (`sleep`)

| Setting | Default | Meaning |
|---|---|---|
| `base_model` | none | Hugging Face repository with full safetensors weights |
| `backend` | `native` | `native` (in-repo trainer in `.venv-train`) or `unsloth` (Unsloth Studio's stack) |
| `trainer_python`, `llama_cpp_dir` | autodetect | Native trainer interpreter (`.venv-train`) and llama.cpp checkout used for export |
| `training_mode` | `novelty` | `novelty` (survivors vs frayed, retrained from the base each run) or `bake` (also bakes live memories, continuing one adapter across nights) |
| `method` | `dpo` | `dpo` or `sft` |
| `noise_ratio`, `noise_vocabulary` | `1.0`, `live` | Vocabulary-noise pairs per real pair (native DPO; 0 is off) and the vocabulary they are drawn from |
| `rerender_prompts` | true | Refill logged seeds and memories into the current YAML templates |
| `max_seq_length` | 6144 | Tokens per example; a third is reserved for the reflection |
| `max_prompt_chars` | 12000 | Longer prompts are left out |
| `max_reflection_chars` | 6000 | Pairs with a longer reflection are left out |
| `max_vram_fraction` | 0.9 | Beyond this share of the card, training fails instead of paging into system RAM |
| `quantization` | `q4_k_m` | `q4_k_m`, `q5_k_m`, `q8_0`, `f16` |
| `models_dir` | `cache/AGENT/sleeptime/models` | llama.cpp model folder |
| `auto_promote` | true | Point the DMN at a model that passes eval |
| `min_free_vram_gb` | 12 | Required before a run starts |
| `schedule` | none | Nightly `HH:MM`; none means manual only |
| `studio_python`, `llama_server` | autodetect | Paths under `~/.unsloth` |

Training hyperparameters (`lora_r`, `lora_alpha`, `epochs`, learning rates,
`dpo_beta`, `max_steps`) and eval settings are in `SleepConfig` in
`agent/bot_config.py`.
