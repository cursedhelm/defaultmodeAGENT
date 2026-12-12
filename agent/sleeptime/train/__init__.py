"""In-repo sleep-time trainer (runs in .venv-train; see docs/trainer/plan.md).

models   ModelAdapter registry: loading, language-only LoRA targets, chat rendering
smoke    GPU acceptance check for an adapter (load, LoRA, render, two optimizer steps)

Imports only the standard library, pydantic and the training stack, never the
bot's modules, so .venv and .venv-train stay independent.
"""
