# Relational self consolidation

Each agent can maintain a first-person self-description for its relationship
with another participant. It is a product of experience, separate from the
searchable memory index. Existing selves enter foreground chat/attachment
context and the DMN seed owner's reflection context.

Enable **Relational self → enabled** in the TUI configuration page and restart
the agent, or merge this section into `cache/<agent>/config_overrides.json`:

```json
{
  "self_consolidation": {
    "enabled": true,
    "top_k": 16,
    "similarity_threshold": 0.2,
    "context_tokens": 4096,
    "document_tokens": 1024,
    "temperature": 0.3,
    "include_chronpression": false
  }
}
```

The feature defaults to disabled. Turning it off retains saved documents but
stops both consolidation and context loading. Local chronpression remains
model-free unless `include_chronpression` is explicitly enabled.

## Lifecycle

1. DMN generates and cleans a reflection, with the seed owner's existing self
   included when available.
2. Before storing the reflection or its thinking traces, the service searches
   the agent's entire active memory corpus using that reflection.
3. It sums normalized lexical retrieval scores by canonical owner. A shared
   experience divides its contribution among its owners. Exact duplicate text
   is counted once within the retrieved set. The current agent's own index
   owner is excluded; other agents can be relational targets. A tie or absence
   of useful evidence skips the episode.
4. The selected owner, attribution scores, associated experiences and reflection
   are frozen in a durable queue at `selves/consolidation.sqlite3`. The ordinary
   DMN memory is saved before waiting for another model call. Attribution may
   select a different relationship from the original seed owner.
5. A separate background worker loads that owner's latest document and runs a
   consolidation model turn. The worker starts with the agent and resumes pending
   work after restart. It obeys foreground priority and the processing toggle.
6. The model may leave the self unchanged or call `self_revise(markdown, reason)`
   with a complete replacement. It can add, revise, merge or remove statements.
   Only a successful tool call writes the document; generated prose/JSON does
   not. There is at most one committed revision per episode and three model
   rounds. The tool itself never invokes another model.
7. Ordinary DMN neighbour thinning and cleanup continue independently. Failed or
   interrupted self work remains pending; failures retry after
   `self_consolidation.retry_seconds` (default 240). A completed no-change decision
   removes the job. The self's metadata records the committing episode, so a
   restart after the write but before acknowledgement does not repeat the write.

The outbox also stores the completed DMN memory and its original owner. Recovery
restores it if interruption occurred between the outbox commit and memory save.
This recovery applies to episodes queued by this version; older abandoned
in-memory attempts have no outbox record to resume. Supporting evidence is reused
from the original selection, avoiding self-matches against the newly saved thought.

There is no startup sweep creating one file for every known user. Each eligible
DMN reflection nominates one dominant relationship, and the model may decline to
revise it. Chat, READER and SPIKE do not directly trigger self consolidation; their
memories can supply evidence to a later DMN cycle.

## Agent prompts

Every existing agent has a `self_consolidation` entry in both its
`system_prompts.yaml` and `prompt_formats.yaml`. New agents created through the
prompt editor receive the default entries. Older external prompt sets fall
back to the defaults until they define their own.

Supported format values are `agent_name`, `user_name`, `amygdala_response`,
`current_self`, `reflection`, `associated_memories`, `timestamp`, `last_revised`,
and `document_tokens`. Names omit their initial `@`, so prompts write
`@{user_name}`. The self describes the agent's relationship, rather than storing
a factual profile of the other person.

## Persistence and rendering

Documents live in `cache/<agent>/selves/<userid>_self.md`. Numeric Discord IDs
retain readable filenames; other canonical keys use a stable hash to support
Windows paths. Configured principal aliases select the same document. Display
name changes do not change its identity.

A machine-managed HTML comment records the owner key and an absolute update
timestamp. The rest is editable Markdown. Writes use atomic replacement and
check the revision that the model saw. The model cannot choose an arbitrary
path or another owner through the tool. Oversized existing documents are left
untouched until their configured limit or contents are adjusted.

Context rendering uses the runtime's Discord/TUI name resolver, with indexed
name fallbacks, and a freshly referenced `TemporalParser`. Model context uses
`@names` and natural-language time; storage metadata is not included. Unresolved
names are explicitly rendered as `@unresolved-user`. Context and document size
are bounded separately.

The service never inserts the self or its consolidation reasoning into the
memory index. Foreground interactions and ordinary DMN reflections can still
form new memories influenced by the self. Shadow memory is not searched for
owner attribution.

`self_consolidation_queued`, `self_consolidation_prepared`, `self_revised`,
`self_consolidation_recovered`, `self_consolidation_skipped`, and
`self_consolidation_error` events record selection and outcomes. Prepared means
the prompt is ready, not that inference has been admitted. Correlated
`inference_queued`, `inference_started`, periodic waiting/running events and
`inference_finished` show the actual runtime request lifetime. Successful
revisions include previous/new contents and revision hashes in agent logs.

See [the LOOP flow audit](agent_flow_audit_2026-10-22.md) for the observed queueing
failure and the current end-to-end map.
