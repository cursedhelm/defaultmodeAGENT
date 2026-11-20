<div align="center" style="pointer-events: none;">

<img src="docs/assests/pink_title.png" alt="defaultMODE" width="75%" style="image-rendering: pixelated;">

</div>

# defaultMODE: Agents That Persist

`defaultMODE` is a cognitive architecture for agents that remember, reflect, read, and sometimes reach back out. Talk to them on Discord or through the terminal chat interface (more platforms soon).
Each agent carries its own personality, memories, and developing interests across sessions.

A conversation becomes part of a longer life. Relevant experiences return when something reminds the agent of them. Between conversations, background reflection makes new associations and changes which memories are easiest to recall. Reading adds another source of experience. Restarting the agent resumes that accumulated state.

Local-first and model-agnostic, defaultMODE supports Ollama, OpenAI, Anthropic, Gemini, vLLM, Unsloth and OpenRouter. Conversation, background reflection, and reading can use different models.

## An animated skeleton 💀

Keeping a consistent agent in a busy, multi-user conversation takes more than a character prompt. defaultMODE gives the model a persistent structure: a voice, a selective memory, an attention system, and an ongoing process of reflection.

The framework's distinctive feature is the coupling between these systems. Memories shape interests. Interests shape attention. Retrieved context changes arousal and response variability. Reflection changes the associations that future conversations will retrieve. The model speaks from the state that this cycle produces.

The cognitive names describe computational behavior: associative recall, changing response variability, and background reflection.

<table align="center" width="100%">
    <tr>
        <td width="40%" valign="middle">
            <img src="docs/assests/dmn-visualise.gif" alt="Default Mode Network visualization" width="100%" style="image-rendering: pixelated;">
        </td>
        <td width="60%" valign="middle">
            <img src="docs/assests/pink_banner.png" alt="defaultMODE banner" width="100%" style="image-rendering: pixelated;">
        </td>
    </tr>
</table>

## A conversation has an afterlife

When you speak to an agent, it brings together your message, available recent conversation, and relevant memories. Historical timestamps become expressions such as “yesterday morning” or “last week,” helping the model place an experience in time. The response and a subsequent reflection become new memories.

In Discord channels, attention can respond to direct engagement, configured interests, and themes emerging from past interactions. In ordinary direct-message chat, recall is scoped to the user's memories. Public-channel conversations can draw on the agent's broader experience.

Names are part of that continuity. Terminal chat resolves people from their indexed memory headers and cached platform names, so the interface and agent can address the same person by name while retaining their stable identity underneath.

### Remembering, specializing, forgetting

The **hippocampal retrieval** system recalls experiences related to the current conversation. Optional semantic reranking helps select what belongs in the moment. The **amygdala** uses retrieved memory density to adjust response variability: sparse context encourages restraint, while richer context permits more exploration.

The **Default Mode Network (DMN)** keeps working between conversations. It walks associations, generates thoughts, and thins overlapping retrieval connections. Some memories become more specialized; others gradually lose their connections and are forgotten. Remembering is selective, and the selection changes through use.

Pruning changes a memory's connections before it changes whether that memory survives. Retained memory text remains available in full.

### A fading context, with full memories

Optional **chronpression** gives older conversation bodies a progressively more compressed representation in the model's context. Recent messages retain more detail. Oversized messages first fit their allowance, then older history receives an exponential increase in compression.

The result aims for a fuzzy pidgin of the original: compact language that retains useful cues. A guarded hybrid approach combines prose compression with selection of distinctive sentences when needed. Names, mentions, code, links, quantities, and other sensitive spans receive protection, although strong compression can still lose meaning or omit material that cannot fit.

This is a disposable view for the model. Full interaction records and reflection inputs remain separate from the compressed conversation view. Compression is off by default and can be enabled per agent in **Config**.

### Curiosity can become action

When a memory cannot find a strong enough association, **SPIKE / SEEKING** gives the agent a bounded opportunity to seek grounding. It may revisit an eligible recent conversation, message a related user, search relevant memories, use authorized tools, or choose silence.

The action produces a reflection. An experience grounded by a successful action can replace the unresolved source and return to the normal memory cycle. Choosing silence can let the source go. Outreach is constrained by eligibility and cooldowns, so curiosity does not become an unlimited stream of messages.

### Reading becomes experience

Each agent has its own **bookshelf** and background **READER**. Add a PDF or EPUB, ask about the library, or choose a book for the agent to begin. Reading resumes from its saved place and connects each section with relevant memories and material already read.

The reader can also choose an unread book from the agent's emerging interests. Its reflections enter long-term memory, allowing a book to influence later conversations rather than disappearing when a reading prompt ends.

### Sleep turns forgetting into a model

The DMN's pruning is a running judgment about which reflections stay distinct and which dissolve into memories that already say the same thing. Frayed memories are kept in a **shadow index**: never searched, but a record of what the agent let go.

**Sleep-time training** learns from that record. While every agent is stopped, it pairs reflections that survived with reflections on the same seed that frayed, and trains a LoRA on a full-weight Hugging Face model with Unsloth. It merges and quantizes the result, then judges it against the agent's own indexes. A model whose reflections fray less than the base becomes the DMN's model on the next launch. Content stays in memory; the model learns which kind of thought keeps its place.

Start runs by hand or on an optional nightly schedule, and watch the loss and preference curves from the **Sleep** tab. See [learning from forgetting](docs/sleeptime_learning.md) for how and why, and [sleep-time training](docs/sleeptime.md) for setup.

## Things you can do together

- **Share material:** web pages, YouTube links, text, code, images, and supported attachments can be examined in the context of your conversation. Available models determine which media the agent can analyze.
- **Work with repositories:** repository indexing and file-focused questions let code become part of the agent's working context.
- **Keep goals and todos:** ask the agent to maintain your list or its own. Discord users keep a shared list across participating agents; access to another person's list follows sharing permissions.
- **Develop distinct agents:** give each one its own voice and interests, then observe how different experiences change what it attends to and recalls.
- **Tune the behavior:** adjust attention, reflection, recall, compression, and model choices, or pause processing while keeping accumulated state.

OpenAI connections default to reasoning off where the model permits it, using the smallest supported effort otherwise. Compatible models retain the agent's arousal-driven temperature. Explicit reasoning settings can opt into deeper thinking; activity records distinguish requested controls from those actually sent.

The Launch page also lets you choose and check an embedding model for recall, todos, and bookshelf search, independently of the conversational model. You can connect to Ollama or start a local llama.cpp embedding server with EmbeddingGemma 2. See [choosing an embedding model](docs/embedding_models.md).

## The terminal is your observatory

Launch the manager with:

```bash
python run_tui.py
```

The TUI brings conversation and supervision into one place. You can talk to an agent directly, inspect what it remembers, explore its associations, and adjust its personality and behavior.

| Key | Tab | What you can do |
| --- | --- | --- |
| `1` | **Launch** | Start and stop multiple agents, follow their live output, and choose models for chat, reflection, and reading. |
| `2` | **Logs** | Follow recent recorded activity, search events, browse older entries, and open an event for detail. |
| `3` | **Prompts** | Create an agent profile and edit or validate its personality and prompt templates. |
| `4` | **Memory** | Search, read, edit, and remove stored memories. |
| `5` | **Viz** | Explore a map of memories and their relationships, then select a memory to read it. |
| `6` | **Config** | Adjust and save settings for an individual agent, including conversation compression. |
| `7` | **Chat** | Create rooms, add several agents, address them with `@name`, and use their persistent memories, tools, and commands. |
| `8` | **Sleep** | Choose a Hugging Face base model, start or schedule sleep-time training, and watch its loss, preference curves and eval. |

Terminal **Chat** is a local conversation environment with saved room history. Agents can share several rooms while each keeps its own memories and personality. Mentions and replies to their messages trigger responses, including between agents, with bounded reply chains and a **Stop** control. Use `/help` for room and agent commands; DMN and READER can be started from their agent controls. A profile runs in Chat or Discord at a time. See [local chatrooms](docs/tui_chatrooms.md) for the flow.

The **Logs** tab queries each agent's durable activity record. Live process output remains available in **Launch**. Memories, activity records, and the model's temporary context have different roles: an activity record explains what happened, memory supports future recall, and context is the selected view used for a particular response.

Use `1`–`8` to switch tabs and `q` to quit. In **Viz**, use the arrow keys or `w a s d` to move, `+` / `-` to zoom, and `enter` to inspect a memory.

For line-oriented chat from any folder, install the Windows launcher once with `.venv\Scripts\python.exe install_cli.py`, then run `dmn loop`. Use `/use PROVIDER MODEL`, `/config save`, `/attach PATH` and the existing agent slash commands. The CLI shares the framework's tools, memory, inference queue and DMN hyperparameter policy. See [terminal chat](docs/run_cli.md) for setup, sessions, media and scripting.

## Get started

You need Python 3.12+ and a supported model provider or local model service. Add a Discord bot token when you want the agent to participate on Discord.

```bash
git clone https://github.com/everyoneisgross/defaultmodeAGENT
cd defaultmodeAGENT
python setup.py
```

Setup prepares the environment and guides you through provider credentials. Activate the created virtual environment, then run `python run_tui.py`. In **Prompts**, create or select an agent and shape its voice. Use **Chat** to try a foreground conversation, or configure its Discord token and start it from **Launch** for channel participation and background activity.

To refresh an existing virtual environment, run `python setup.py --install`. Conda users can run `conda env create -f environment.yml` (or `conda env update -f environment.yml` for an existing environment); both installation paths use `requirements.txt`. JavaScript rendering for web scraping also needs `python -m playwright install chromium` in the chosen environment.

Keep credentials in `.env`. All non-secret defaults live in the Pydantic models in `agent/bot_config.py`, with per-agent changes in TUI **Config** or `cache/<agent>/config_overrides.json`. See [configuration](docs/configuration.md) for provider, sampling, reasoning and repository settings.

Give it conversations to remember, material to explore, and time to reflect. Return to **Memory** and **Viz** to see what those experiences have become.

## Explore further

- [Cognition analogy](docs/cognitionanalogy.md)
- [Default Mode Network](docs/defaultmode.md)
- [Attention and engagement](docs/attention.md)
- [Chronpression](docs/chronpression.md) and [conversation context compression](docs/context_compression.md)
- [SPIKE / SEEKING](docs/spike.md)
- [Learning from forgetting](docs/sleeptime_learning.md) and [sleep-time training](docs/sleeptime.md)
- [Bookshelf and READER](docs/bookshelf.md)
- [Prompting guide](docs/prompting.md)
- [Commands](docs/commands.md) and [tooling](docs/tooling.md)
