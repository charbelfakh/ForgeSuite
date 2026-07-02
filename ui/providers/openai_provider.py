"""OpenAI (ChatGPT) adapter for the ForgeAssist agentic loop.

Translates the neutral conversation/tool representation (see
:mod:`ui.providers.base`) to and from the OpenAI Chat Completions API, and streams
one turn. The ``openai`` SDK is only referenced through the client object injected
by :func:`ui.assistant_client.build_provider`, so this module imports without it.
"""

from __future__ import annotations

import json
from typing import Any, Callable

from ui.providers.base import ToolCall, ToolSpec, TurnResult

# Large enough to fit a full many-node pipeline document emitted as tool-call
# arguments; a smaller cap truncates the JSON mid-stream and json.loads then
# silently falls back to empty args. Truncation is also surfaced loudly below.
_MAX_TOKENS = 16384


def _render_tools(tools: list[ToolSpec]) -> list[dict[str, Any]]:
    return [
        {
            "type": "function",
            "function": {
                "name": t.name,
                "description": t.description,
                "parameters": t.parameters,
            },
        }
        for t in tools
    ]


def _render_messages(system: str, messages: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Neutral history → OpenAI Chat Completions ``messages`` array."""
    out: list[dict[str, Any]] = [{"role": "system", "content": system}]
    for msg in messages:
        role = msg.get("role")
        if role == "user":
            out.append({"role": "user", "content": msg.get("text", "")})
        elif role == "assistant":
            entry: dict[str, Any] = {"role": "assistant", "content": msg.get("text") or None}
            tool_calls = msg.get("tool_calls", [])
            if tool_calls:
                entry["tool_calls"] = [
                    {
                        "id": call["id"],
                        "type": "function",
                        "function": {
                            "name": call["name"],
                            "arguments": json.dumps(call.get("args", {})),
                        },
                    }
                    for call in tool_calls
                ]
            out.append(entry)
        elif role == "tool":
            for r in msg.get("results", []):
                out.append(
                    {"role": "tool", "tool_call_id": r["id"], "content": r["content"]}
                )
    return out


class OpenAIProvider:
    """Streams one agentic turn against the OpenAI Chat Completions API."""

    def __init__(self, client: Any, model: str) -> None:
        self._client = client
        self._model = model

    def stream_turn(
        self,
        *,
        system: str,
        messages: list[dict[str, Any]],
        tools: list[ToolSpec],
        on_text: Callable[[str], None],
        on_thinking: Callable[[str], None],
        cancel: Callable[[], bool],
    ) -> TurnResult | None:
        stream = self._client.chat.completions.create(
            model=self._model,
            max_tokens=_MAX_TOKENS,
            messages=_render_messages(system, messages),
            tools=_render_tools(tools),
            stream=True,
            stream_options={"include_usage": True},
        )
        text_parts: list[str] = []
        input_tokens = output_tokens = 0
        finish_reason: str | None = None
        # Tool-call fragments arrive split across chunks, keyed by their index.
        acc: dict[int, dict[str, str]] = {}
        try:
            for chunk in stream:
                if cancel():
                    return None  # stream closed in finally
                usage = getattr(chunk, "usage", None)
                if usage is not None:
                    # Sent in a final chunk (with empty choices) when include_usage.
                    input_tokens = int(getattr(usage, "prompt_tokens", 0) or 0)
                    output_tokens = int(getattr(usage, "completion_tokens", 0) or 0)
                choices = getattr(chunk, "choices", None)
                if not choices:
                    continue
                if getattr(choices[0], "finish_reason", None):
                    finish_reason = choices[0].finish_reason
                delta = choices[0].delta
                if getattr(delta, "content", None):
                    on_text(delta.content)
                    text_parts.append(delta.content)
                for tc in getattr(delta, "tool_calls", None) or []:
                    slot = acc.setdefault(tc.index, {"id": "", "name": "", "args": ""})
                    if getattr(tc, "id", None):
                        slot["id"] = tc.id
                    fn = getattr(tc, "function", None)
                    if fn is not None:
                        if getattr(fn, "name", None):
                            slot["name"] = fn.name
                        if getattr(fn, "arguments", None):
                            slot["args"] += fn.arguments
        finally:
            stream.close()
        # A "length" finish truncates the reply mid-block: any tool-call arguments
        # are incomplete JSON that would parse to empty args and run a tool on a
        # broken document. Fail loudly instead of silently.
        if finish_reason == "length":
            raise RuntimeError(
                f"The model's reply hit the {_MAX_TOKENS}-token output limit and was "
                "truncated before it finished the tool call. Try a smaller or more "
                "focused request (e.g. build the pipeline in stages)."
            )
        return TurnResult(
            text="".join(text_parts),
            tool_calls=_build_calls(acc),
            input_tokens=input_tokens,
            output_tokens=output_tokens,
        )


def _build_calls(acc: dict[int, dict[str, str]]) -> list[ToolCall]:
    calls: list[ToolCall] = []
    for index in sorted(acc):
        slot = acc[index]
        if not slot["name"]:
            continue
        try:
            args = json.loads(slot["args"]) if slot["args"] else {}
        except json.JSONDecodeError:
            args = {}
        calls.append(ToolCall(id=slot["id"], name=slot["name"], args=args))
    return calls
