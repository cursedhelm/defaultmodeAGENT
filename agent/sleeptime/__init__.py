"""Sleep-time training: the DMN's survival and fraying of reflections become a nightly model.

pairs     datasets from the active/shadow indexes and the DMN logs
trainer   GPU worker run under Unsloth Studio's Python (download, train, export)
gate      starts only when no agent, Studio job or other process holds the GPU
hub       Hugging Face search for full-weight bases
evaluate  the index as judge of a model's reflections
ledger    run records, active-run marker, promoted-model pointer
runner    one run, in its own process
schedule  optional Windows Task Scheduler entry
service   the facade the CLI, TUI and web app call
"""
