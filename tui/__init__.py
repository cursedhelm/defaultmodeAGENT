"""TUI package for the DefaultMODE Agent Manager."""

__all__ = ["LaunchPage", "LogsPage", "PromptsPage", "MemoryPage", "VizPage", "ConfigPage", "ChatPage", "SleepPage", "BookshelfPage"]


def __getattr__(name):
    """Utility/host consumers do not need to initialize every Textual page."""
    if name not in __all__:
        raise AttributeError(name)
    from importlib import import_module
    import re
    module = re.sub(r'(?<!^)(?=[A-Z])', '_', name).lower()
    value = getattr(import_module(f'tui.{module}'), name)
    globals()[name] = value
    return value
