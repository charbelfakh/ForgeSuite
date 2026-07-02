"""Provider-neutral types and the :class:`ChatProvider` interface.

Qt-free and SDK-free: only plain dataclasses + a typing ``Protocol``. The agentic
loop stores conversation history as a list of neutral message dicts and hands it
to a provider each turn; the provider renders it to its own wire format, runs one
streamed turn, and returns a :class:`TurnResult`.

Neutral message dicts (what the worker keeps in history)::

    {"role": "user", "text": str}
    {"role": "assistant", "text": str, "tool_calls": [ToolCall-as-dict, ...]}
    {"role": "tool", "results": [ToolResult-as-dict, ...]}

``ToolCall``/``ToolResult`` are stored as plain dicts in history (JSON-friendly):
``{"id", "name", "args"}`` and ``{"id", "content", "is_error"}``.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Callable, Protocol, runtime_checkable


@dataclass(frozen=True)
class ToolSpec:
    """A tool the model may call, in a vendor-neutral shape.

    ``parameters`` is a JSON Schema object describing the tool's input; each
    adapter renders it to its own format (Anthropic ``input_schema``, OpenAI
    ``function.parameters``, Gemini ``function_declarations``).
    """

    name: str
    description: str
    parameters: dict[str, Any]


@dataclass(frozen=True)
class ToolCall:
    """A model's request to invoke a tool."""

    id: str
    name: str
    args: dict[str, Any]

    def as_dict(self) -> dict[str, Any]:
        return {"id": self.id, "name": self.name, "args": dict(self.args)}


@dataclass(frozen=True)
class ToolResult:
    """The outcome of a tool call, fed back to the model on the next turn."""

    id: str
    content: str
    is_error: bool = False

    def as_dict(self) -> dict[str, Any]:
        return {"id": self.id, "content": self.content, "is_error": self.is_error}


@dataclass(frozen=True)
class TurnResult:
    """One assistant turn: any text it produced plus any tool calls it requested.

    When ``tool_calls`` is empty the turn is final; otherwise the worker runs the
    tools and calls the provider again with the results appended.

    ``input_tokens``/``output_tokens`` are this request's usage as reported by the
    provider (0 when unknown); the worker sums them across the loop's requests.
    """

    text: str = ""
    tool_calls: list[ToolCall] = field(default_factory=list)
    input_tokens: int = 0
    output_tokens: int = 0


@runtime_checkable
class ChatProvider(Protocol):
    """One streamed agentic turn against a vendor, in neutral terms.

    Implementations translate ``messages``/``tools``/``system`` to their SDK,
    stream the response (emitting text via ``on_text`` and any reasoning summary
    via ``on_thinking``), and return a :class:`TurnResult`. They must poll
    ``cancel`` and abort promptly, returning ``None`` when cancelled mid-stream.
    """

    def stream_turn(
        self,
        *,
        system: str,
        messages: list[dict[str, Any]],
        tools: list[ToolSpec],
        on_text: Callable[[str], None],
        on_thinking: Callable[[str], None],
        cancel: Callable[[], bool],
    ) -> TurnResult | None: ...
