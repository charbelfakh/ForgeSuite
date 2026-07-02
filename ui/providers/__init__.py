"""Chat-provider adapters for ForgeAssist (Qt-free, SDKs lazy-imported).

The ViewModel/worker talk to a single provider-neutral interface
(:class:`~ui.providers.base.ChatProvider`); each adapter translates the neutral
conversation/tool representation to and from one vendor's SDK. This keeps the
agentic loop in ``assistant_vm.py`` free of any vendor-specific wire format.
"""

from __future__ import annotations

from ui.providers.base import (
    ChatProvider,
    ToolCall,
    ToolResult,
    ToolSpec,
    TurnResult,
)

__all__ = [
    "ChatProvider",
    "ToolCall",
    "ToolResult",
    "ToolSpec",
    "TurnResult",
]
