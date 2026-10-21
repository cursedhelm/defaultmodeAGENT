# Local embedding latency comparison — 22 October 2026

AllMiniLM was substantially faster for short requests. The difference narrowed
for complete, uncached memory reranking because its smaller passage budget
required more embeddings. Once vectors and passage plans were cached, neither
backend needed to be called for a repeated query over the same documents.

## Results

Values are wall-clock seconds, median [minimum–maximum]. The direct endpoint
measurements have five samples per workload and model; framework measurements
have three. Models were tested sequentially in alternating order.

| Workload | Gemma 2 / llama-server | AllMiniLM / Ollama |
| --- | ---: | ---: |
| Direct endpoint: one short query | 1.090 [1.051–1.462] | 0.193 [0.123–0.248] |
| Direct endpoint: 16 short documents | 11.477 [11.385–15.514] | 3.032 [2.689–4.130] |
| Framework: new query + 32 longer memories, empty vector/plan caches | 21.464 [20.842–25.028] | 18.678 [17.775–21.907] |
| Framework: new query + same 32 cached memories | 1.923 [1.487–2.019] | 0.710 [0.638–0.789] |
| Framework: same query + same memories, all cached | 0.00265 [0.00264–0.00316] | 0.00414 [0.00410–0.00461] |

AllMiniLM had 5.7× lower median latency for a direct query and 3.8× lower latency
for the short document batch. The full uncached rerank was approximately 13%
faster with AllMiniLM (2.8 seconds saved in this workload), with overlapping
observed ranges. This does not establish a reliable 13% improvement for other
workloads or contention levels.

The first observed AllMiniLM request took 14.267 seconds, including loading the
previously unloaded model. Gemma was already resident; its first observed request
took 1.095 seconds. These are different initial conditions, not comparable cold
start measurements. All table entries exclude those initial requests.

## Configuration and workload

| Setting | Gemma 2 | AllMiniLM |
| --- | --- | --- |
| Model | `unsloth/embeddinggemma-2-GGUF:UD-Q4_K_XL` | `all-minilm:latest` |
| Provider / endpoint | llama-server, `127.0.0.1:9931` | Ollama, `127.0.0.1:11434` |
| Vector dimensions | 768 | 384 |
| Framework token budget | 2048 | 160, the framework's AllMiniLM default |
| Configured passage target | 384 | 384, reduced by the smaller input budget |
| Batch limits | 16 items / 2048 tokens | 16 items / 2048 tokens |
| Passages representing 32 longer memories | 32 | 96 |
| Unique document vectors actually generated | 32 | 72, after duplicate passage elimination |
| Embedding transport calls, query + documents | 8 | 6 |

The query contained 14 tokens by the framework's local tokenizer. Short documents
contained 69–71 tokens each. Longer memories contained 357–365 tokens each,
11,600 tokens in total. These counts describe the common source workload using
`cl100k_base`; each model has its own tokenizer. All inputs were deterministic
synthetic text, with varied projects and repeated reflective prose. They were
not sampled from private memories.

Direct measurements used the same source texts, with Gemma's production query
and document prefixes, through `/v1/embeddings`. They excluded framework
preparation and vector caching. Endpoint lease wait was below 0.5 ms in these
direct samples. Framework measurements used the current working tree's production
`EmbeddingService.sets()`, `api_client.get_embeddings()`, and passage-coverage
cosine scorer. They included splitting, token checks, batching, deduplication,
queue acquisition, transport, and scoring. Query and document stages were
sequential. Empty-cache measurements recreated the service while keeping the
model loaded. Cached measurements retained that service's vectors and plans.

Every framework result was checked for contiguous source coverage from the
first to the last character. After timing, all 72 unique AllMiniLM document
passages were also submitted to Ollama's native `/api/embed` with
`truncate=false`; all were accepted, representing all 96 passages. This confirms
the comparison did not gain AllMiniLM speed by silently dropping source text.

The final cosine scoring stage was only about 3–4 ms. Generating uncached vectors
dominated the full rerank, rather than the numerical ranking calculation.

## Conditions and limits

This compared the two installed serving setups, not two models in an identical
server. Ollama reported AllMiniLM F16, 23M parameters, 384 dimensions, GPU
residency, and a running context length of 256. Gemma was served by llama.cpp
build `b11540-1e6f04a75`, with one slot and a 2048-token context. The benchmark did
not change either server's configuration or the agent's selected embedding model.

The RTX 4090 was shared with the actively generating foreground model throughout
the before/after observations. Reported GPU memory use rose from 22,081 to
22,252 MiB out of 23,028 MiB, and observed GPU utilization was 98–100%. These are
live contention measurements, not isolated maximum-throughput measurements.
Retrieval quality was not evaluated.

## Reproduction and raw evidence

From the repository root:

```powershell
.venv\Scripts\python.exe scratch\diagnostics\compare_embedding_models.py
```

The diagnostic script and complete JSON result are local artifacts:

- `scratch/diagnostics/compare_embedding_models.py`
- `scratch/diagnostics/embedding_comparison_2026-10-22.json`

The JSON includes every timing sample, query/document/scoring stage timings,
batch item counts, endpoint metadata, GPU snapshots, and the no-truncation check.
It contains no vectors or private agent I/O. No benchmark request failed.
