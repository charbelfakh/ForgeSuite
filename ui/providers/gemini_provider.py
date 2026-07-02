"""Google Gemini adapter for the ForgeAssist agentic loop.

Translates the neutral conversation/tool representation (see
:mod:`ui.providers.base`) to and from the Google Gen AI (`google-genai`)
``generate_content`` API, and streams one turn. The SDK is only referenced
through the client object injected by :func:`ui.assistant_client.build_provider`,
so this module imports without it. Config/contents are passed as plain dicts (the
SDK accepts and converts them), so no ``google.genai.types`` import is needed.

Gemini has no tool-call ids — function calls/responses are matched by function
*name*. The adapter therefore sets :attr:`ToolCall.id` to the function name; the
worker echoes it back as the ``ToolResult`` id, which we map to the response name.
"""

from __future__ import annotations

import json
from typing import Any, Callable

from ui.providers.base import ToolCall, ToolSpec, TurnResult

# Large enough to fit a full many-node pipeline document emitted as a function
# call; a smaller cap truncates the reply mid-block and drops/mangles the call.
# Truncation is also surfaced loudly below.
_MAX_TOKENS = 16384


def _render_tools(tools: list[ToolSpec]) -> list[dict[str, Any]]:
    declarations: list[dict[str, Any]] = []
    for t in tools:
        decl: dict[str, Any] = {"name": t.name, "description": t.description}
        # Gemini rejects an empty parameter object; only include real params.
        if t.parameters.get("properties"):
            decl["parameters"] = t.parameters
        declarations.append(decl)
    return [{"function_declarations": declarations}]


def _render_contents(messages: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Neutral history → Gemini ``contents`` array (assistant role = "model")."""
    out: list[dict[str, Any]] = []
    for msg in messages:
        role = msg.get("role")
        if role == "user":
            out.append({"role": "user", "parts": [{"text": msg.get("text", "")}]})
        elif role == "assistant":
            parts: list[dict[str, Any]] = []
            text = msg.get("text") or ""
            if text:
                parts.append({"text": text})
            for call in msg.get("tool_calls", []):
                parts.append(
                    {"function_call": {"name": call["name"], "args": call.get("args", {})}}
                )
            out.append({"role": "model", "parts": parts})
        elif role == "tool":
            parts = []
            for r in msg.get("results", []):
                try:
                    response = json.loads(r["content"])
                except (json.JSONDecodeError, TypeError):
                    response = {"result": r["content"]}
                if not isinstance(response, dict):
                    response = {"result": response}
                parts.append(
                    {"function_response": {"name": r["id"], "response": response}}
                )
            out.append({"role": "user", "parts": parts})
    return out


class GeminiProvider:
    """Streams one agentic turn against the Google Gen AI API."""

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
        config = {
            "system_instruction": system,
            "tools": _render_tools(tools),
            "max_output_tokens": _MAX_TOKENS,
        }
        stream = self._client.models.generate_content_stream(
            model=self._model,
            contents=_render_contents(messages),
            config=config,
        )
        text_parts: list[str] = []
        tool_calls: list[ToolCall] = []
        input_tokens = output_tokens = 0
        truncated = False
        for chunk in stream:
            if cancel():
                return None
            usage = getattr(chunk, "usage_metadata", None)
            if usage is not None:
                # Cumulative on each chunk; keep the latest non-zero counts.
                input_tokens = int(getattr(usage, "prompt_token_count", 0) or 0)
                output_tokens = int(getattr(usage, "candidates_token_count", 0) or 0)
            for candidate in getattr(chunk, "candidates", None) or []:
                if str(getattr(candidate, "finish_reason", "") or "").endswith("MAX_TOKENS"):
                    truncated = True
                content = getattr(candidate, "content", None)
                if content is None:
                    continue
                for part in getattr(content, "parts", None) or []:
                    text = getattr(part, "text", None)
                    if text:
                        on_text(text)
                        text_parts.append(text)
                    fc = getattr(part, "function_call", None)
                    if fc is not None:
                        tool_calls.append(
                            ToolCall(
                                id=fc.name,
                                name=fc.name,
                                args=dict(getattr(fc, "args", None) or {}),
                            )
                        )
        # A MAX_TOKENS finish truncates the reply mid-block, dropping or mangling
        # the function call — fail loudly rather than run a tool on a broken doc.
        if truncated:
            raise RuntimeError(
                f"The model's reply hit the {_MAX_TOKENS}-token output limit and was "
                "truncated before it finished the tool call. Try a smaller or more "
                "focused request (e.g. build the pipeline in stages)."
            )
        return TurnResult(
            text="".join(text_parts),
            tool_calls=tool_calls,
            input_tokens=input_tokens,
            output_tokens=output_tokens,
        )
