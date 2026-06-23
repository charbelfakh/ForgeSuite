"""Thread-local loaded tools for pipeline execution workers."""

from __future__ import annotations

import threading

from core.tools.base import LoadedTool, ToolLoadContext
from core.tools.registry import get_tool

_tls = threading.local()


def tool_for_current_thread(tool_name: str, preset: str) -> LoadedTool:
    """Return a LoadedTool bound to the current worker thread."""
    cache: dict[tuple[str, str], LoadedTool] | None = getattr(_tls, "tools", None)
    if cache is None:
        cache = {}
        _tls.tools = cache
    key = (tool_name, preset)
    loaded = cache.get(key)
    if loaded is None:
        loaded = get_tool(tool_name).load(ToolLoadContext.from_preset(preset))
        cache[key] = loaded
    return loaded


def clear_thread_tools() -> None:
    if hasattr(_tls, "tools"):
        del _tls.tools
