# cognition analogy

defaultMODE borrows names from the brain: hippocampus, amygdala, default mode
network. the names are a design guide, not a claim about minds. each one stands for
a concrete piece of code, listed below with what it actually does and the loose
human idea that inspired it.

<div align="center" width="100%">

<img src="assests/flow.png" alt="flow diagram" width="75%" style="image-rendering: pixelated;">

</div>

## the mapping

| name | code | what it does | loose human analogue |
|---|---|---|---|
| sensory surface | platform adapters (`agent/adapters/`) | a message, file or link arrives from discord, a local room or the terminal | seeing, hearing |
| attention | `dmn/attention.py` | decides whether an unaddressed message is worth answering: fuzzy match against configured triggers and emergent themes | something catches your ear |
| working context | `agent_core.py`, `context.py` | recent conversation, the message, fetched links and recalled memories assembled into one prompt | holding the moment in mind |
| inverted index | `UserMemoryIndex` (`dmn/memory.py`) | maps terms to the memories that contain them; BM25 ranks them | a web of associations |
| memory weight | posting counts in the index | a memory's weight is how many term postings it still holds. reflection thins shared postings; a memory with none left is forgotten | how strongly something is still connected |
| hippocampal retrieval | `memory.search` + `hippocampus.py` | BM25 search, then optional embedding rerank; the cut-off loosens as arousal rises | being reminded of something |
| amygdala | `amygdala_response` | each DMN cycle sets it from how many related memories the seed finds (fewer → higher). it is the temperature for replies and reflections | arousal: wound up or settled |
| temporal parsing | `temporality.py` | stored timestamps become "yesterday morning", "last week" | a felt sense of when |
| reply | the model call | the response, written from the assembled context at the current temperature | speaking |
| encoding | `add_memory` | the exchange is stored as a new memory, then reflected on in the background | laying down an experience |
| default mode network | `DMNProcessor` (`dmn/defaultmode.py`) | between conversations: pick a weighted seed, find its neighbours, write a reflection, thin what they share | mind-wandering |
| term pruning | `_thin_overlapping_associations` | neighbours lose postings on terms shared with the seed, densest first. memories become more distinct | keeping the gist, losing the repeats |
| forgetting | `_cleanup_disconnected_memories` | a memory with no postings left moves to the shadow index and is never recalled | forgetting what nothing calls up |
| seeking | `SpikeProcessor` (`dmn/spike.py`) | an orphaned thought gets one bounded try at grounding: speak in a recent channel, message someone, search memory, use a tool, or stay silent | the urge to ask |
| reading | `ReadingProcessor` (`tools/bookshelf/`) | reads the agent's own books between DMN beats; reflections become memories | reading for yourself |
| sleep | `agent/sleeptime/` | while the agent is stopped, trains the DMN model to prefer reflections that survived over ones that frayed | sleep consolidation |

## the loop

```mermaid
%%{init: {'theme':'dark', 'themeVariables': { 'primaryColor':'#000', 'primaryTextColor':'#ff69b4', 'primaryBorderColor':'#ff1493', 'lineColor':'#ff69b4', 'secondaryColor':'#1a1a1a', 'tertiaryColor':'#0d0d0d', 'background':'#000', 'mainBkg':'#000', 'secondBkg':'#1a1a1a', 'tertiaryBkg':'#0d0d0d', 'textColor':'#ff69b4', 'fontFamily':'Comic Sans MS, cursive', 'fontSize':'14px'}}}%%

graph TB
    subgraph "awake: a message"
        Input[message / file / link]
        Attention{attention}
        Context[working context]
        Search[bm25 search]
        Hippo[hippocampus rerank]
        Reply[reply]
        Input --> Attention
        Attention -->|addressed or on-topic| Context
        Context --> Search --> Hippo --> Context
        Context --> Reply
    end

    subgraph "memory"
        Index[(inverted index)]
        Memories[(memories)]
        Shadow[(shadow index: forgotten)]
        Themes[[themes]]
        Index <--> Memories
        Memories --> Themes
    end

    subgraph "idle: the dmn"
        Seed[weighted seed]
        Neighbours[neighbours]
        Amygdala[amygdala: set from neighbourhood density]
        Thought[reflection]
        Thin[thin shared terms]
        Seek[seeking: one bounded try]
        Seed --> Neighbours
        Neighbours -->|found| Amygdala --> Thought --> Thin
        Neighbours -->|none: orphan| Seek
    end

    subgraph "night: sleep"
        Train[train on survived vs frayed]
    end

    Reply -->|stored + reflected on| Memories
    Search --> Index
    Seed --> Index
    Thought --> Memories
    Thin -->|no postings left| Shadow
    Seek -->|grounded: successor| Memories
    Seek -->|silence| Shadow
    Themes --> Attention
    Themes --> Context
    Amygdala -->|temperature| Reply
    Memories --> Train
    Shadow --> Train
    Train -->|next launch| Thought

    classDef store fill:#ff1493,stroke:#ff69b4,stroke-width:4px,color:#000
    classDef awake fill:#ff69b4,stroke:#ff1493,stroke-width:2px,color:#000
    classDef idle fill:#da70d6,stroke:#ba55d3,stroke-width:2px,color:#000
    classDef state fill:#ffb6c1,stroke:#ff69b4,stroke-width:2px,color:#000

    class Index,Memories,Shadow store
    class Themes,Context awake
    class Seed,Neighbours,Thought,Thin,Seek idle
    class Amygdala state
```

## where the analogy stops

- memory is lexical. two memories that mean the same thing in different words share
  no terms; only the optional embedding rerank sees past that.
- the amygdala is one number. it shapes how freely the model writes, not what it
  feels.
- nothing here claims experience. whether there is anything it is like to be this
  system is left open (see [default mode network](defaultmode.md)).
