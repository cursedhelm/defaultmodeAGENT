# Learning from forgetting

While an agent is awake, its Default Mode Network keeps deciding which of its
reflections are worth keeping. Sleep-time training turns that record of keeping and
forgetting into a model. This document explains what the DMN leaves behind, how a
training example is built from it, and why the signal is *forgetting* rather than
replay. For running it, see [sleep-time training](sleeptime.md).

## Two indexes

**The active index** (`memory_cache.pkl`) is an inverted index: each term points to
the memories containing it. Posting lists hold raw term frequency as repeated
memory ids, so a memory's total posting count is its weight. That weight does two
jobs. BM25 retrieval reads it, and the DMN uses it to choose which memory to
reflect on next: richer memories are drawn more often.

**The shadow index** (`shadow_memory_cache.pkl`) is an append-only archive of every
memory the active index has let go. Its postings are rebuilt from the full text,
so it records *what* was forgotten. It is never searched during conversation or
reflection; nothing in it competes for recall.

## How a reflection frays

Each DMN cycle draws a seed memory, retrieves its neighbours, writes a new
reflection, and then thins the neighbours (`_thin_overlapping_associations` in
`agent/dmn/defaultmode.py`):

- **Only overlap is worn.** A neighbour loses postings only on terms it shares with
  the seed. Terms that are unique to it are never touched.
- **Repetition goes first.** The thinning budget (`decay_rate` × the overlap
  weight encountered) is spent on the densest associations first.
- **The seed and the new reflection keep their weight.** Posting mass keeps
  moving from what has already been said to what was just said.

A memory that keeps meeting seeds it overlaps with eventually has no postings
left. `_cleanup_disconnected_memories` then moves it to the shadow index.

There is a second route. A memory with no neighbours left is an orphan, and
SPIKE / SEEKING gives it one bounded chance to find grounding on a live surface. If
that produces a grounded successor, the successor carries the thread forward; if
it ends in silence, the source is released. Either way the source moves to the
shadow index too. Often this is the last stage of the same process: thinning
stripped the shared terms until nothing connected the memory to anything else.

Both routes describe the same condition. A frayed reflection is not wrong or
unwanted. Its content is already represented in the memories that wore it down, so
writing it again adds nothing.

## Why forgetting is the signal

Sleep-time learning in language models usually means **consolidation by
replay**: rehearse what was experienced so that it moves from context into the
weights. defaultMODE does not need that. Content already persists in the index and
returns through retrieval whenever something calls it up.

What the index cannot do is *write*. It can only judge what has been written. The
DMN's pruning is a running judgment about which reflections stay distinct and
which dissolve into the existing network. Sleep-time training moves that judgment
into the model that writes reflections, so that it writes fewer of the thoughts the
network would only absorb.

The working assumption is that **forgetting marks redundancy, not
error.** In practice, that shapes the design in four ways:

- **Content stays in the index.** The model is not trained to recall frayed
  memories; it learns which *kind* of reflection survives. This describes the
  default *novelty* mode. The optional *bake* mode (`sleep.training_mode = bake`)
  deliberately does replay live memories into the weights. It is consolidation in
  the usual sense, run alongside this signal, not instead of it. See
  [memory baking](sleeptime.md#memory-baking-training_mode--bake).
- **The preference is selectionist.** Nothing tells the model what is true or
  good. The agent's own memory dynamics, running over its own experience, decide
  what persists, and training follows that selection. It is closer to habituation
  (do not return to an exhausted state) than to correction.
- **"Rejected" is only a column name.** Direct Preference Optimisation calls the
  dispreferred response `rejected`. Here it is the frayed reflection: already
  carried elsewhere, not wrong.
- **The signal is self-limiting.** If the model learns to write reflections that
  fray less, thinning finds less overlap to wear down, evictions slow, and fewer
  new pairs appear. A model that succeeds produces less of the data that trained
  it, and the active index grows more varied instead.

## From DMN logs to training pairs

Every DMN generation is logged (`dmn_thought_generated`) with the exact system
prompt, user turn, seed and reflection. Heavy seeds are drawn many times, so one
seed often has several reflections with different fates: some still in the active
index, some in the shadow index. Each such seed gives pairs of

```text
prompt   = the DMN prompt for that seed and its connected memories
chosen   = a reflection that survived
rejected = a reflection on the same seed that frayed
```

The same pairs feed two methods, so they differ only in how the signal is used:

| Method | Trains on | Learns |
|---|---|---|
| DPO | prompt, surviving, frayed | prefer what the index keeps over what it already holds |
| SFT | prompt, surviving | imitate reflections that kept their place |

**Prompts are re-rendered with the agent's current YAML.** Logged prompts carry
whichever `dmn_thought_generation` and `generate_dmn_thought` were in use at the
time, and an agent's templates change as it is developed. Each pair's seed and
connected memories are recovered from the logged prompt and refilled into today's
templates, using the DMN's own timestamp rewriting and the intensities it actually
sent. The reflections are left exactly as written, so the fraying signal is
unchanged, and the model trains on the prompt style it will be served with.

Pairs whose prompt or reflections exceed the length limits are dropped, not
truncated: a cut prompt loses its seed or system prompt, and a cut reflection
teaches an unfinished thought.

## The index as judge

A new model is not judged by a benchmark or by another model. It writes reflections
for recent DMN prompts whose seeds it never trained on, and each reflection is
scored against the agent's own indexes:

| Measure | Question |
|---|---|
| **Redundancy** | What share of its terms is already in the seed or its BM25 neighbours, the overlap that thinning would wear away? |
| **Similarity to frayed** | How close does it come to something the network has already let go? |
| **Orphaned** | Does it share no term with any other memory of that person, so the DMN could not connect it? |
| **Word variety** | Is it repeating itself? |

The model is promoted only if its reflections are measurably less redundant than
the untrained base's, by `promote_margin`, without becoming more repetitive,
emptier or more orphaned. The orphan check matters because novelty is not the goal
by itself: a reflection that connects to nothing would vanish through the other
route. What survives sits between the two failure modes, connected enough to find
neighbours and distinct enough to keep its postings.

## The cycle

```mermaid
flowchart LR
    W[Awake: conversations and DMN cycles] -->|reflections and thinning| A[Active index]
    A -->|frayed memories| S[Shadow index]
    W -->|logged prompts and reflections| L[DMN logs]
    A --> P[Pairs: survived vs frayed]
    S --> P
    L --> P
    P -->|asleep: no agent running| T[Train, merge, quantize]
    T --> E{Index as judge}
    E -->|passes| M[DMN model for the next launch]
    E -->|fails| K[Kept on disk, not promoted]
    M --> W
```

Training runs only while every agent is stopped: it holds the agent's runtime lease
and needs the GPU to itself. A promoted model takes effect on the agent's next
launch, writes new reflections, and the DMN keeps pruning them, so the next sleep
has new evidence about what survives.

## Vocabulary noise (experimental)

Real pairs are rare: a seed needs both a surviving and a frayed reflection, and
LOOP's 20,000-odd surviving reflections give about 30 such pairs. The rest of the
surviving reflections have no partner. **Vocabulary noise** gives them one without
any outside model:

- Take the live index's vocabulary, each term weighted by its posting count: the
  words the agent's living memories are made of.
- Remove every term that appears in the shadow index. Frayed content already
  enters training as real, whole reflections, so the noise uses only what is still
  alive in memory.
- For a surviving reflection whose seed never frayed, sample a string of the same
  length from that vocabulary. It is lexically the agent's world and semantically
  nothing: the relations that make a reflection a thought are gone.
- Pair the reflection against that string. The model learns to prefer a coherent,
  particular composition over a lump of its own vocabulary: denoising, read the
  way diffusion is, toward novelty.

The idea is the author's own; no paper tests it. Two side effects of the
construction are worth knowing. The shadow index holds nearly every common word,
so live-minus-shadow noise is the vocabulary's rare long tail. And noise pairs are
trivially easy for the model, so they mainly shape confidence rather than
which pair wins.

**First result** (LOOP, Gemma 4 E2B, 4-fold cross-validation by seed, all 32 real
pairs held out once, 24 steps at learning rate 1e-5). Pooled held-out loss on real
pairs, where the untrained model scores 0.693:

| | Real pairs only | + live − shadow noise | + full live noise |
|---|---|---|---|
| Best | 0.541 (step 12) | 0.477 (step 22) | 0.479 (step 24) |
| Final (step 24) | 0.611 | 0.496 | 0.479 |

Both noise arms generalised better than real pairs alone, in 3 of 4 folds each.
Real-only memorised its pairs after step 12; the noise arms kept improving.

**Confirmed across three seeds, against a dilution control.** The control mixes
the same noise pairs in at zero weight, so the model meets real pairs exactly as
often but learns nothing from the noise. Final held-out loss, pooled over seeds:

| Real pairs only | Dilution control | + live − shadow noise | + full live noise |
|---|---|---|---|
| 0.589 | 0.558 | 0.509 (margin +0.97) | **0.479** (margin +0.88) |

Noise beat real-only in every seed, and beat the dilution control: the gain is
signal, not only regularisation. The full live vocabulary gave lower held-out loss
than live-minus-shadow in every seed; live-minus-shadow gave the most confident
preferences. So the core of the hypothesis holds (noise built from the agent's own
vocabulary helps it learn what its memory keeps), while removing shadow terms
from the noise is not needed for that. Details: `docs/trainer/findings.md` §33–34.

**Using it:** on by default for DPO on the native trainer: `sleep.noise_ratio`
1.0 (noise pairs per real pair; 0 turns it off) and `sleep.noise_vocabulary`
`live` (or `live_minus_shadow`). The Sleep views chart preference accuracy
separately for real and noise pairs. Ablations:
`dmn AGENT --sleep ablate STEPS RATIO FOLDS EVAL_EVERY SEED`.

## Current limits

- **The data is small.** Pairs need a seed with both a surviving and a frayed
  reflection. LOOP, with more than 22,000 logged DMN generations, yields about 30
  usable pairs today. The shadow archive starts when it was introduced, so frayed
  history before then exists only in the eviction logs.
- **Early runs have not been promoted.** On LOOP, training learns the pairs
  (preference accuracy rises across epochs), but eval differences so far are
  within the noise of the held-out set.
- **The judge is approximate.** It mirrors the DMN's BM25 and tokenization without
  the index's learned stopwords, and it scores single reflections, not their fate
  over weeks of DMN cycles. The definitive test is the eviction rate of a promoted
  model's reflections once it is live.
- **Thinking traces stay in.** Stored reflections keep tags such as `<thinking>`,
  because the DMN stores them that way, so the model learns them as part of a
  reflection.
