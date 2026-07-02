"""Tests for the Anthropic adapter's model-aware request construction.

No SDK or network: a fake client records the kwargs passed to messages.stream.
"""

from __future__ import annotations

from types import SimpleNamespace

import pytest

from ui.providers.anthropic_provider import (
    _MAX_TOKENS,
    AnthropicProvider,
    _supports_adaptive_thinking,
    _supports_effort,
)
from ui.providers.base import ToolSpec


@pytest.mark.parametrize(
    "model,expected",
    [
        ("claude-opus-4-8", True),
        ("claude-sonnet-5", True),
        ("claude-sonnet-4-6", True),
        ("claude-fable-5", True),
        ("claude-haiku-4-5-20251001", False),
        ("claude-haiku-4-5", False),
    ],
)
def test_supports_adaptive_thinking(model, expected):
    assert _supports_adaptive_thinking(model) is expected


class _FakeStream:
    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False

    def __iter__(self):
        return iter(())

    def get_final_message(self):
        return SimpleNamespace(content=[], usage=SimpleNamespace(input_tokens=1, output_tokens=2))


class _TruncatedStream(_FakeStream):
    def get_final_message(self):
        # A max_tokens stop with an incomplete tool_use block (empty input).
        return SimpleNamespace(
            content=[SimpleNamespace(type="tool_use", id="1", name="t", input={})],
            usage=SimpleNamespace(input_tokens=1, output_tokens=_MAX_TOKENS),
            stop_reason="max_tokens",
        )


class _RecordingMessages:
    def __init__(self, sink, stream_cls=_FakeStream):
        self._sink = sink
        self._stream_cls = stream_cls

    def stream(self, **kwargs):
        self._sink.update(kwargs)
        return self._stream_cls()


class _FakeClient:
    def __init__(self, sink, stream_cls=_FakeStream):
        self.messages = _RecordingMessages(sink, stream_cls)


@pytest.mark.parametrize(
    "model,expected",
    [
        ("claude-opus-4-8", True),
        ("claude-sonnet-5", True),
        ("claude-opus-4-5", True),
        ("claude-haiku-4-5-20251001", False),
        ("claude-sonnet-4-5", False),
    ],
)
def test_supports_effort(model, expected):
    assert _supports_effort(model) is expected


def _run(model: str, effort: str | None = None) -> dict:
    sink: dict = {}
    provider = AnthropicProvider(_FakeClient(sink), model, effort=effort)
    provider.stream_turn(
        system="sys",
        messages=[{"role": "user", "text": "hi"}],
        tools=[ToolSpec(name="t", description="d", parameters={"type": "object", "properties": {}})],
        on_text=lambda _t: None,
        on_thinking=lambda _t: None,
        cancel=lambda: False,
    )
    return sink


def test_adaptive_model_sends_thinking():
    sink = _run("claude-opus-4-8")
    assert sink["thinking"] == {"type": "adaptive", "display": "summarized"}


def test_haiku_omits_thinking():
    sink = _run("claude-haiku-4-5-20251001")
    assert "thinking" not in sink


def test_effort_sent_for_supported_model():
    sink = _run("claude-opus-4-8", effort="low")
    assert sink["output_config"] == {"effort": "low"}


def test_effort_omitted_for_haiku():
    sink = _run("claude-haiku-4-5-20251001", effort="low")
    assert "output_config" not in sink


def test_no_effort_when_none():
    sink = _run("claude-opus-4-8", effort=None)
    assert "output_config" not in sink


def test_max_tokens_budget_fits_large_documents():
    # Guards against regressing to a cap so small it truncates a big tool-input
    # document (the "build every node" pipeline was truncated at 4096).
    sink = _run("claude-opus-4-8")
    assert sink["max_tokens"] == _MAX_TOKENS
    assert _MAX_TOKENS >= 16384


def test_truncated_turn_raises_instead_of_empty_args():
    # A max_tokens stop must surface loudly, not silently yield empty tool args
    # that would run validate/set_pipeline on a broken document.
    provider = AnthropicProvider(_FakeClient({}, _TruncatedStream), "claude-opus-4-8")
    with pytest.raises(RuntimeError, match="truncated"):
        provider.stream_turn(
            system="sys",
            messages=[{"role": "user", "text": "build everything"}],
            tools=[ToolSpec(name="t", description="d", parameters={"type": "object", "properties": {}})],
            on_text=lambda _t: None,
            on_thinking=lambda _t: None,
            cancel=lambda: False,
        )
