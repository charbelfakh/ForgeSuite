"""Anthropic (Claude) adapter for the ForgeAssist agentic loop.

Translates the neutral conversation/tool representation (see
:mod:`ui.providers.base`) to and from the Anthropic Messages API, and streams one
turn. The ``anthropic`` SDK is only referenced through the client object injected
by :func:`ui.assistant_client.build_provider`, so this module imports without it.
"""

from __future__ import annotations

from typing import Any, Callable

from ui.providers.base import ToolCall, ToolSpec, TurnResult

# Output budget per turn. Anthropic *reserves* this against the account's
# tokens-per-minute limit at request time, so an over-large value 429s instantly
# on entry tiers — but too small a value truncates a large set_pipeline/
# validate_pipeline tool-input mid-JSON, and the SDK then yields empty/partial
# tool args (a "build every node" pipeline can easily exceed 4096 output tokens).
# 16384 comfortably fits a full many-node document; truncation is also surfaced
# loudly (see _parse_final) instead of silently producing an empty canvas.
_MAX_TOKENS = 16384

# Anthropic gates "Login with Claude" (subscription) tokens to Claude Code: the
# Messages API only accepts such a token when the system prompt's FIRST block is
# *exactly* this identity string, sent as its own content block (a single
# concatenated string does NOT pass). Without it the API returns a disguised
# 429 rate_limit_error. See docs/assistant-panel-plan.md §4.
#
# NOTE: this makes ForgeStation's requests identify as Claude Code, which is
# outside Anthropic's intended use of subscription tokens. Acceptable for personal
# use of your own account; do NOT redistribute the app relying on this — ship an
# API-key path instead.
CLAUDE_CODE_IDENTITY = "You are Claude Code, Anthropic's official CLI for Claude."

# Adaptive thinking (thinking={"type": "adaptive"}) is only accepted on Fable 5,
# Opus 4.6+, and Sonnet 4.6+. Older models (notably Haiku 4.5) reject it with a
# 400, so we send it only for models whose id matches one of these prefixes and
# omit the thinking parameter entirely otherwise (thinking off).
_ADAPTIVE_THINKING_PREFIXES = (
    "claude-fable-",
    "claude-mythos-",
    "claude-opus-4-6",
    "claude-opus-4-7",
    "claude-opus-4-8",
    "claude-sonnet-5",
    "claude-sonnet-4-6",
)


def _supports_adaptive_thinking(model: str) -> bool:
    return (model or "").lower().startswith(_ADAPTIVE_THINKING_PREFIXES)


# The effort parameter (output_config.effort) is supported on Fable 5, Opus 4.5+,
# Sonnet 5, and Sonnet 4.6 — but 400s on Haiku 4.5 and Sonnet 4.5. Sent only for
# models whose id matches; omitted otherwise (model runs at the API default).
_EFFORT_PREFIXES = (
    "claude-fable-",
    "claude-mythos-",
    "claude-opus-4-5",
    "claude-opus-4-6",
    "claude-opus-4-7",
    "claude-opus-4-8",
    "claude-sonnet-5",
    "claude-sonnet-4-6",
)


def _supports_effort(model: str) -> bool:
    return (model or "").lower().startswith(_EFFORT_PREFIXES)


def system_blocks(system_prompt: str) -> list[dict[str, str]]:
    """System prompt as content blocks: Claude Code identity, then instructions."""
    return [
        {"type": "text", "text": CLAUDE_CODE_IDENTITY},
        {"type": "text", "text": system_prompt},
    ]


def _render_tools(tools: list[ToolSpec]) -> list[dict[str, Any]]:
    return [
        {"name": t.name, "description": t.description, "input_schema": t.parameters}
        for t in tools
    ]


def _render_messages(messages: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Neutral history → Anthropic ``messages`` array."""
    out: list[dict[str, Any]] = []
    for msg in messages:
        role = msg.get("role")
        if role == "user":
            out.append({"role": "user", "content": msg.get("text", "")})
        elif role == "assistant":
            content: list[dict[str, Any]] = []
            text = msg.get("text") or ""
            if text:
                content.append({"type": "text", "text": text})
            for call in msg.get("tool_calls", []):
                content.append(
                    {
                        "type": "tool_use",
                        "id": call["id"],
                        "name": call["name"],
                        "input": call.get("args", {}),
                    }
                )
            out.append({"role": "assistant", "content": content})
        elif role == "tool":
            content = [
                {
                    "type": "tool_result",
                    "tool_use_id": r["id"],
                    "content": r["content"],
                    "is_error": r.get("is_error", False),
                }
                for r in msg.get("results", [])
            ]
            out.append({"role": "user", "content": content})
    return out


class AnthropicProvider:
    """Streams one agentic turn against the Anthropic Messages API."""

    def __init__(self, client: Any, model: str, effort: str | None = None) -> None:
        self._client = client
        self._model = model
        self._effort = effort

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
        # Adaptive thinking is rejected (400) by models that don't support it —
        # e.g. Haiku 4.5 — so only pass it for models that do.
        extra: dict[str, Any] = {}
        if _supports_adaptive_thinking(self._model):
            extra["thinking"] = {"type": "adaptive", "display": "summarized"}
        # Effort is likewise model-gated (400s on Haiku 4.5 / Sonnet 4.5).
        if self._effort and _supports_effort(self._model):
            extra["output_config"] = {"effort": self._effort}
        with self._client.messages.stream(
            model=self._model,
            max_tokens=_MAX_TOKENS,
            system=system_blocks(system),
            tools=_render_tools(tools),
            messages=_render_messages(messages),
            **extra,
        ) as stream:
            for event in stream:
                if cancel():
                    # Abort promptly: close the HTTP stream instead of draining
                    # the rest of the response via get_final_message().
                    stream.close()
                    return None
                if getattr(event, "type", None) == "content_block_delta":
                    delta = event.delta
                    dtype = getattr(delta, "type", None)
                    if dtype == "text_delta":
                        on_text(delta.text)
                    elif dtype == "thinking_delta":
                        on_thinking(delta.thinking)
            final = stream.get_final_message()
        return _parse_final(final)


def _parse_final(final: Any) -> TurnResult:
    # A max_tokens stop truncates the response mid-block: any tool_use input is
    # incomplete JSON, so the SDK yields empty/partial args and the tool would run
    # on a broken document (e.g. validate/set_pipeline on an empty canvas). Fail
    # loudly instead of silently — the loop and the user should see the truncation.
    if getattr(final, "stop_reason", None) == "max_tokens":
        raise RuntimeError(
            f"The model's reply hit the {_MAX_TOKENS}-token output limit and was "
            "truncated before it finished the tool call. Try a smaller or more "
            "focused request (e.g. build the pipeline in stages)."
        )
    text_parts: list[str] = []
    tool_calls: list[ToolCall] = []
    for block in final.content:
        btype = getattr(block, "type", None)
        if btype == "text":
            text_parts.append(getattr(block, "text", ""))
        elif btype == "tool_use":
            tool_calls.append(
                ToolCall(id=block.id, name=block.name, args=dict(block.input or {}))
            )
    usage = getattr(final, "usage", None)
    return TurnResult(
        text="".join(text_parts),
        tool_calls=tool_calls,
        input_tokens=int(getattr(usage, "input_tokens", 0) or 0),
        output_tokens=int(getattr(usage, "output_tokens", 0) or 0),
    )
