<div align="center" style="pointer-events: none;">

<img src="docs/assests/pink_title.png" alt="title" width="75%" style="image-rendering: pixelated;">

</div>

# defaultMODE: Emergent Self-Regulating AI Entities

`defaultMODE` is a cognitive architecture for agents that remember, forget, and dream. they live on discord, in local chat rooms, or in your terminal.

memory systems prune and specialize through use. attention emerges from what the agent already knows. arousal follows how crowded memory is: a thought with few neighbours runs hotter. a background process walks memory while idle, generating reflections, strengthening some connections, letting others decay. at night, what survived and what frayed can be trained back into the model that dreams.

local-first, model-agnostic. works with ollama, llama-server, openai, anthropic, gemini, vllm, openrouter, unsloth. chat, dreaming and reading can each run on a different model. the skeleton stays coherent even when the model is small.

not just another chatbot framework. a framework for entities that persist.

----

# why defaultMODE?

multi-user chatbots lose themselves. large cloud models can hold character across long conversations, but smaller open-source models collapse—mirroring whoever spoke last, forgetting their own voice after one turn. the longer the context, the more the self dissolves.

most frameworks ignore this. they assume the model will just figure it out.

defaultMODE is an animated skeleton. 💀 the stateful cognitive architecture maintains shape even when the underlying model is small or forgetful. memory, attention, and arousal systems do the work of coherence so the model doesn't have to hold everything in context. you can strip bones out and the thing still stands.

tune `agent/bot_config.py`, or each agent's **Config** tab, when running lighter models. the framework adapts; context rot becomes optional.

---


<table align="center" width="100%">
    <tr>
        <td width="40%" valign="middle">
            <img src="docs/assests/dmn-visualise.gif" alt="dmn demo" width="100%" style="image-rendering: pixelated;">
        </td>
        <td width="60%" valign="middle">
            <img src="docs/assests/pink_banner.png" alt="dm banner" width="100%" style="image-rendering: pixelated;">
        </td>
    </tr>
</table>

---



# Features and Abilities

```
input → attention filter → bm25 retrieval → reranking by embedding
                                    ↓
              context assembly ← temporal parsing ← conversation history
                                    ↓
               reply at the amygdala's current temperature → response
                                    ↓
                    memory storage → thought generation → dmn integration
                                    ↑
       [background: dmn walks, sets arousal from memory density, prunes, forgets]
                                    │
                          orphan detected? → spike / seeking
                                    │
        reach a channel · message someone · search memory · use a tool · stay silent
                                    │
                    reflect → grounded successor, or let it go
                                    │
              [night: sleep-time training on what survived vs what frayed]
```

## cognitive architecture

- **default mode network** — background process performs associative memory walks, generates reflective thoughts, prunes term overlap between related memories, and manages graceful forgetting. the agent dreams between conversations.
- **spike / seeking** — when the DMN meets an orphaned memory (pruned to isolation, nothing left to connect to), it hands it to spike for one bounded try at grounding. spike can speak into a recently engaged channel that resonates with it (bm25 plus theme matching), message someone the memory concerns, search memory with a new question, use a tool, or choose silence. every try leaves a private reflection under the agent's own id. a grounded reflection replaces the orphan and must find its own kin on the next walk; silence lets the orphan go.
- **amygdala complex** — each dmn cycle sets arousal from memory density, and arousal is the llm's temperature. sparse neighbourhood → hotter, wider association. dense neighbourhood → cooler, more careful. `!persona` sets it by hand until the next cycle. emotional tone emerges from cognitive state.
- **hippocampal formation** — bm25 retrieval over an inverted index, with optional embedding-based reranking at inference time. the rerank cut-off loosens as arousal rises.
- **temporal integration** — timestamps parsed as natural language expressions ("yesterday morning", "last week") rather than raw datetime, giving the agent intuitive temporal reasoning about its memories.
- **sleep-time training** — while the agent is stopped, its DMN model is fine-tuned to prefer reflections that kept their place over ones that frayed into the shadow index. the result is judged against the agent's own memory before it is promoted. optional *bake* mode trains the memories themselves into the weights.
- **relational selves** — optional. the agent keeps a short first-person account of how it is with each person, revised from its reflections.

## attention and engagement

- **fuzzy topic matching** — attention triggers fuzzy-match messages against defined interests plus emergent themes mined from memory. agents join conversations that resonate with what's already on their mind.
- **theme emergence** — preferences crystallize from interaction patterns. the agent develops interests it wasn't explicitly given, contributing to attention triggers organically.
- **distributed homeostasis** — all modules regulate each other. attention depends on themes from memory. arousal depends on memory density. memory quality depends on dmn pruning. no central controller, just coupled oscillators.

## context and memory

- **dm vs channel recall** — in a dm, recall searches only that person's memories. in channels, recall can draw on everything the agent has lived.
- **term pruning and decay** — overlapping terms between connected memories are removed during reflection, forcing specialization. memories with no remaining connections are forgotten, kept in a shadow index that is never searched. the index breathes.
- **fading context** — optional chronpression of older conversation history: recent messages stay detailed, older ones thin to a compact pidgin. the full record stays untouched.
- **persistence** — pickled inverted index survives restarts. the agent wakes up remembering.

## content ingestion

- **web, youtube and x grokking** — shared links are scraped and compressed with chronpression, so whole pages and transcripts fit in context.
- **files, images, audio, video, documents** — attachments analyzed with vision and audio models when available. pdf, word, excel, epub and friends are decoded to markdown first.
- **bookshelf and reader** — each agent has its own library of pdfs and epubs. between dmn beats it reads, keeps its place, and its reflections become memories.
- **github integration** — repository indexing, file-specific chat, and rag-style repo questions. code becomes part of the agent's extended mind.

## where it lives

- **discord** — message conditioning, username logic, mention handling, reaction tracking, chunking for discord limits, code block preservation. prefix and slash commands.
- **local chat rooms** — rooms in the TUI or the browser. several agents and people share a room, address each other with `@name`, and reply chains stay bounded.
- **terminal** — `dmn AGENT` gives line-oriented chat from any folder, with the same memory, tools and commands.
- **multi-agent ready** — multiple agents with separate memory indices, api configurations, and personalities. they can coexist and collaborate. one profile runs in one place at a time.
- **self-invocation** — the agent can invoke whitelisted commands from its own responses, enabling tool use and agentic behavior.
- **goals and todos** — the agent keeps your list or its own, shared across agents, with sharing permissions.
- **graceful degradation** — kill/resume commands, processing toggles, attention on/off. operators maintain control without losing state.

## observability

- **logs** — every interaction, thought generation, and memory operation is recorded in each agent's sqlite log. search it in the Logs tab or export jsonl.
- **runtime adjustable** — temperature, thinking, reranking, attention all tunable without restart. watch the agent shift in real time.
- **memory you can see** — browse, edit and map the memory index, and watch sleep-time training curves as they run.



---

# setup

**prerequisites:** python 3.12+, at least one LLM API key or a local model server (ollama, llama-server). a discord bot token if you want the agent on discord.

### 1. clone

```bash
git clone https://github.com/everyoneisgross/defaultmodeAGENT
cd defaultmodeAGENT
```

### 2. run setup

the included `setup.py` handles environment creation, dependency installation, and API key configuration in one pass.

```bash
python setup.py
```

it will:
- check your python version
- create a `.venv` virtual environment
- install all dependencies from `requirements.txt`
- walk through your `.env`, prompting for any missing API keys (discord tokens, openai, anthropic, gemini, etc.)
- auto-detect bots from `agent/prompts/` and prompt for their tokens individually

**flags:**
```bash
python setup.py --install   # venv + packages only, skip .env
python setup.py --env       # .env config only, skip venv
```

> keys already present in `.env` are skipped — safe to re-run.

for javascript-heavy web pages, also run `python -m playwright install chromium`.

### 3. create your agent

easiest: open the TUI (`python run_tui.py`), go to **Prompts**, and create a profile. it fills in every required template.

by hand, create a directory under `agent/prompts/` named after your bot, starting from a copy of `agent/prompts/default/`:

```
agent/prompts/your_bot_name/
├── system_prompts.yaml     # required — personality, attention triggers, dmn prompts
└── prompt_formats.yaml     # required — message template formats
```

minimal `default_chat` in `system_prompts.yaml`:
```yaml
default_chat: |
  You are your_bot_name. You have persistent memory and reflect on past interactions.
  Your intensity is {amygdala_response}%. Your current interests are {themes}.
```

see the [prompting guide](docs/prompting.md) for every key and what it receives.

for discord, set the corresponding token in `.env`:
```
DISCORD_TOKEN_YOUR_BOT_NAME=your_token_here
```

### 4. launch

directly:
```bash
python agent/discord/discord_bot.py --api ollama --model hermes3 --bot-name your_bot_name
python agent/discord/discord_bot.py --api openai --model gpt-4o --bot-name your_bot_name
python agent/discord/discord_bot.py --api anthropic --model claude-sonnet-4-6 --bot-name your_bot_name
```

or use the TUI manager (see below):
```bash
python run_tui.py
```

**supported APIs:** `ollama` · `llama-server` · `openai` · `anthropic` · `gemini` · `vllm` · `openrouter` · `unsloth`

---

# run_tui — TUI manager

`run_tui.py` is a terminal UI for launching, supervising and talking to your agents without leaving your terminal. built on [textual](https://github.com/Textualize/textual).

```bash
python run_tui.py
```

requires dependencies from `requirements.txt` to be installed first.

### tabs

| key | tab | description |
|-----|-----|-------------|
| `1` | **Launch** | select a bot, API, and model then launch. runs multiple instances simultaneously, each with a live log panel and stop controls. set separate models for the DMN and the reader, and pick an embedding model. |
| `2` | **Logs** | search each agent's sqlite log, follow it live, page back through older entries, open an event for detail. |
| `3` | **Prompts** | create profiles and edit `system_prompts.yaml` and `prompt_formats.yaml`, with validation. |
| `4` | **Memory** | inspect, search, edit, and delete stored memories for any bot. supports find-and-replace across the full index. |
| `5` | **Viz** | 2D map of the memory index. memories projected via TF-IDF and LSA / PCA / UMAP. navigate with `wasd` / arrow keys, zoom with `+`/`-`, select with `enter` to read memory content. |
| `6` | **Config** | per-agent settings, saved to `cache/<agent>/config_overrides.json`. |
| `7` | **Chat** | local rooms: add agents, address them with `@name`, attach files, run `/help` commands. |
| `8` | **Sleep** | choose a base model, start or schedule sleep-time training, watch loss, preference curves and eval. |
| `9` | **Bookshelf** | each agent's library: what it is reading, where its cursor is, and the reflection it wrote for each section. |

### keyboard shortcuts

| key | action |
|-----|--------|
| `1`–`9` | switch tabs |
| `q` | quit |
| `ctrl+t` | switch pink / dark theme |
| `w a s d` | navigate viz map |
| `↑ ↓ ← →` | pan viz map |
| `+ -` | zoom viz map |
| `enter` | select viz node |
| `f` | focus viz on selected node |
| `[ ]` | previous / next section in bookshelf |
| `c` · `j` | bookshelf: jump to cursor · open journal |

### split models

on the Launch tab you can give the Default Mode Network and the reader their own API and model. useful for running a cheap/fast local model for dreaming while the main conversation uses a cloud model, or vice versa.

---

# browser and terminal

the same agents, rooms and tools in a browser:
```bash
python run_web.py      # then open http://127.0.0.1:8765
```

line-oriented chat from any folder (windows launcher, install once):
```bash
.venv\Scripts\python.exe install_cli.py
dmn loop
```

see [web](docs/run_web.md) and [terminal chat](docs/run_cli.md).

---

# Further Reading:

1.  [Cognition Analogy](docs/cognitionanalogy.md)
2.  [Default Mode Network](docs/defaultmode.md)
3.  [Default Mode Network Flow](docs/defaultmode_flow.md)
4.  [Memory Module](docs/memory.md)
5.  [Memory Editor](docs/memory_editor.md)
6.  [Attention Triggers](docs/attention.md) and [Themes](docs/themes.md)
7.  [SPIKE / SEEKING](docs/spike.md)
8.  [Chronpression](docs/chronpression.md) and [Context Compression](docs/context_compression.md)
9.  [Bookshelf and Reader](docs/bookshelf.md)
10. [Learning from Forgetting](docs/sleeptime_learning.md) and [Sleep-time Training](docs/sleeptime.md)
11. [Relational Self](docs/relational_self.md)
12. [Prompting Guide](docs/prompting.md)
13. [Commands](docs/commands.md) and [Tools](docs/tooling.md)
14. [Local Chat Rooms](docs/tui_chatrooms.md)
15. [Hooks: building on the framework](docs/HOOKS.md)
