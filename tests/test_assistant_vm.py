"""Tests for the in-app assistant ViewModel, worker loop, and canvas bridge.

Uses fakes for the Anthropic client and the canvas bridge so nothing here needs
the optional SDK or a network connection.
"""

from __future__ import annotations

import sys
import threading

import pytest

from ui import assistant_client
from ui.providers import ToolCall, TurnResult
from ui.providers.anthropic_provider import (
    CLAUDE_CODE_IDENTITY,
    system_blocks,
)
from ui.viewmodels.assistant_vm import (
    SESSION_TOKEN_BUDGET,
    AssistantViewModel,
    AssistantWorker,
    _CanvasCall,
    _confirm_summary,
    _permission,
)


@pytest.fixture(scope="module")
def qapp():
    from PySide6.QtWidgets import QApplication

    app = QApplication.instance()
    if app is None:
        app = QApplication(sys.argv)
    return app


def _good_doc() -> dict:
    return {
        "version": 1,
        "nodes": [
            {"id": "src", "type": "SourceImageNode", "x": 0, "y": 0, "config": {}},
            {"id": "blob", "type": "BlobDetectNode", "x": 1, "y": 0, "config": {}},
            {"id": "verdict", "type": "CountVerdictNode", "x": 2, "y": 0, "config": {}},
        ],
        "edges": [
            {"from_node": "src", "from_port": "image", "to_node": "blob", "to_port": "image"},
            {"from_node": "blob", "from_port": "count", "to_node": "verdict", "to_port": "count"},
        ],
    }


class _FakeBridge:
    def __init__(self) -> None:
        self.applied: dict | None = None
        self.created: tuple | None = None
        self.switched: int | None = None
        self.loaded_example: str | None = None
        self._pipelines = [{"index": 0, "name": "Pipeline 1", "active": True}]

    def read_pipeline(self) -> dict:
        return _good_doc()

    def apply_pipeline(self, document: dict) -> dict:
        self.applied = document
        return {"ok": True, "errors": []}

    def run_pipeline(self, on_done) -> None:
        on_done({"ok": True, "verdict": "PASS"})

    def list_pipelines(self) -> list:
        return list(self._pipelines)

    def create_pipeline(self, name, document) -> dict:
        self.created = (name, document)
        index = len(self._pipelines)
        self._pipelines.append(
            {"index": index, "name": name or f"Pipeline {index + 1}", "active": True}
        )
        return {"ok": True, "index": index, "name": name or "Pipeline", "errors": []}

    def switch_pipeline(self, index) -> dict:
        if not isinstance(index, int) or not (0 <= index < len(self._pipelines)):
            return {"ok": False, "errors": [f"No open pipeline at index {index}."]}
        self.switched = index
        return {"ok": True, "index": index, "errors": []}

    def apply_example(self, example_id) -> dict:
        self.loaded_example = example_id
        index = len(self._pipelines)
        self._pipelines.append(
            {"index": index, "name": str(example_id), "active": True}
        )
        return {"ok": True, "index": index, "name": str(example_id),
                "errors": [], "warnings": []}


def _make_vm(qapp, bridge=None):
    return AssistantViewModel(
        bridge or _FakeBridge(),
        get_model=lambda: "claude-opus-4-8",
        set_model=lambda model: None,
        get_effort=lambda: "high",
        set_effort=lambda effort: None,
    )


# ── model selection ──────────────────────────────────────────────────────────
def test_available_models_and_current(qapp, monkeypatch):
    from ui import assistant_client

    monkeypatch.setattr(assistant_client, "get_selected_provider", lambda: "anthropic")
    vm = _make_vm(qapp)
    ids = [mid for mid, _ in vm.available_models()]
    assert "claude-opus-4-8" in ids
    assert vm.current_model() == "claude-opus-4-8"


def test_current_model_normalizes_foreign_id(qapp, monkeypatch):
    from ui import assistant_client

    monkeypatch.setattr(assistant_client, "get_selected_provider", lambda: "openai")
    # Stored model is a Claude id, but the selected provider is OpenAI: it should
    # fall back to that provider's default rather than leak a foreign id.
    vm = AssistantViewModel(
        _FakeBridge(),
        get_model=lambda: "claude-opus-4-8",
        set_model=lambda model: None,
        get_effort=lambda: "high",
        set_effort=lambda effort: None,
    )
    assert vm.current_model() == "gpt-4o"


def test_set_model_persists(qapp):
    saved = {}
    vm = AssistantViewModel(
        _FakeBridge(),
        get_model=lambda: "claude-opus-4-8",
        set_model=lambda model: saved.update(model=model),
        get_effort=lambda: "high",
        set_effort=lambda effort: None,
    )
    vm.set_model("claude-haiku-4-5-20251001")
    assert saved["model"] == "claude-haiku-4-5-20251001"


def test_effort_helpers(qapp):
    saved = {}
    vm = AssistantViewModel(
        _FakeBridge(),
        get_model=lambda: "claude-opus-4-8",
        set_model=lambda model: None,
        get_effort=lambda: "medium",
        set_effort=lambda effort: saved.update(effort=effort),
    )
    ids = [eid for eid, _ in vm.available_efforts()]
    assert "high" in ids and "max" in ids
    assert vm.current_effort() == "medium"
    vm.set_effort("low")
    assert saved["effort"] == "low"


def test_current_effort_normalizes_unknown(qapp):
    vm = AssistantViewModel(
        _FakeBridge(),
        get_model=lambda: "claude-opus-4-8",
        set_model=lambda model: None,
        get_effort=lambda: "bogus",
        set_effort=lambda effort: None,
    )
    assert vm.current_effort() == "high"


# ── tool dispatch ────────────────────────────────────────────────────────────
def test_dispatch_list_node_types(qapp):
    vm = _make_vm(qapp)
    result = vm._dispatch_tool("list_node_types", {})
    assert result["ok"] is True
    assert any(e["type"] == "BlobDetectNode" for e in result["node_types"])


def test_dispatch_validate_good_and_bad(qapp):
    vm = _make_vm(qapp)
    good = vm._dispatch_tool("validate_pipeline", {"document": _good_doc()})
    assert good["ok"] is True and good["valid"] is True

    bad = {
        "version": 1,
        "nodes": [
            {"id": "src", "type": "SourceImageNode", "x": 0, "y": 0, "config": {}},
            {"id": "out", "type": "ScoreOutputNode", "x": 1, "y": 0, "config": {}},
        ],
        "edges": [
            {"from_node": "src", "from_port": "image", "to_node": "out", "to_port": "score"},
        ],
    }
    result = vm._dispatch_tool("validate_pipeline", {"document": bad})
    assert result["ok"] is True and result["valid"] is False and result["errors"]


def test_dispatch_unknown_tool(qapp):
    vm = _make_vm(qapp)
    result = vm._dispatch_tool("nope", {})
    assert result["ok"] is False


def test_dispatch_list_examples(qapp):
    vm = _make_vm(qapp)
    result = vm._dispatch_tool("list_examples", {})
    assert result["ok"] is True
    ids = {e["id"] for e in result["examples"]}
    assert "blob_count" in ids
    # Every entry carries an availability flag the model uses to avoid dead demos.
    assert all("available" in e for e in result["examples"])


# ── canvas-tool execution (UI-thread handler) ────────────────────────────────
def test_run_canvas_tool_get(qapp):
    bridge = _FakeBridge()
    vm = _make_vm(qapp, bridge)
    call = _CanvasCall("get_pipeline", {})
    vm._run_canvas_tool(call)
    out = call.result.get_nowait()
    assert out["ok"] is True
    assert {n["id"] for n in out["document"]["nodes"]} == {"src", "blob", "verdict"}


def test_run_canvas_tool_set_routes_to_bridge(qapp):
    bridge = _FakeBridge()
    vm = _make_vm(qapp, bridge)
    call = _CanvasCall("set_pipeline", {"document": _good_doc()})
    vm._run_canvas_tool(call)
    out = call.result.get_nowait()
    assert out["ok"] is True
    assert bridge.applied is not None


def test_run_canvas_tool_set_rejects_non_dict(qapp):
    vm = _make_vm(qapp)
    call = _CanvasCall("set_pipeline", {"document": "not-a-dict"})
    vm._run_canvas_tool(call)
    out = call.result.get_nowait()
    assert out["ok"] is False


def test_run_canvas_tool_list_pipelines(qapp):
    bridge = _FakeBridge()
    vm = _make_vm(qapp, bridge)
    call = _CanvasCall("list_pipelines", {})
    vm._run_canvas_tool(call)
    out = call.result.get_nowait()
    assert out["ok"] is True
    assert out["pipelines"][0]["name"] == "Pipeline 1"
    assert out["pipelines"][0]["active"] is True


def test_run_canvas_tool_create_routes_to_bridge(qapp):
    bridge = _FakeBridge()
    vm = _make_vm(qapp, bridge)
    call = _CanvasCall("create_pipeline", {"name": "Inspect", "document": _good_doc()})
    vm._run_canvas_tool(call)
    out = call.result.get_nowait()
    assert out["ok"] is True
    assert bridge.created == ("Inspect", _good_doc())


def test_run_canvas_tool_create_allows_empty_document(qapp):
    bridge = _FakeBridge()
    vm = _make_vm(qapp, bridge)
    call = _CanvasCall("create_pipeline", {})
    vm._run_canvas_tool(call)
    out = call.result.get_nowait()
    assert out["ok"] is True
    assert bridge.created == (None, None)


def test_run_canvas_tool_create_rejects_non_dict_document(qapp):
    bridge = _FakeBridge()
    vm = _make_vm(qapp, bridge)
    call = _CanvasCall("create_pipeline", {"document": "not-a-dict"})
    vm._run_canvas_tool(call)
    out = call.result.get_nowait()
    assert out["ok"] is False
    assert bridge.created is None  # never reached the bridge


def test_run_canvas_tool_switch_routes_to_bridge(qapp):
    bridge = _FakeBridge()
    bridge._pipelines.append({"index": 1, "name": "Pipeline 2", "active": False})
    vm = _make_vm(qapp, bridge)
    call = _CanvasCall("switch_pipeline", {"index": 1})
    vm._run_canvas_tool(call)
    out = call.result.get_nowait()
    assert out["ok"] is True
    assert bridge.switched == 1


def test_run_canvas_tool_load_example_routes_to_bridge(qapp):
    bridge = _FakeBridge()
    vm = _make_vm(qapp, bridge)
    call = _CanvasCall("load_example", {"example_id": "blob_count"})
    vm._run_canvas_tool(call)
    out = call.result.get_nowait()
    assert out["ok"] is True
    assert bridge.loaded_example == "blob_count"


# ── worker agentic loop with a fake provider ─────────────────────────────────
class _FakeProvider:
    """Returns scripted TurnResults in order, ignoring the request payload."""

    def __init__(self, scripted):
        self._scripted = list(scripted)

    def stream_turn(self, **kwargs):
        return self._scripted.pop(0)


def test_worker_runs_tool_then_finishes(qapp):
    vm = _make_vm(qapp)
    provider = _FakeProvider(
        [
            TurnResult(
                tool_calls=[
                    ToolCall(id="t1", name="validate_pipeline",
                             args={"document": _good_doc()})
                ]
            ),
            TurnResult(text="Looks valid."),
        ]
    )

    captured: list = []
    tools_seen: list = []
    worker = AssistantWorker(
        provider=provider,
        history=[{"role": "user", "text": "validate the pipeline"}],
        dispatch=vm._dispatch_tool,
        cancel_event=threading.Event(),
    )
    worker.messagesProduced.connect(captured.append)
    worker.toolActivity.connect(lambda name, status: tools_seen.append((name, status)))
    worker.run()  # synchronous — direct-connected slots fire inline

    assert captured, "worker should emit produced messages"
    produced = captured[0]
    # assistant(tool_calls) -> tool(results) -> assistant(text)
    assert produced[0]["role"] == "assistant"
    assert produced[0]["tool_calls"][0]["name"] == "validate_pipeline"
    tool_msg = produced[1]
    assert tool_msg["role"] == "tool"
    result = tool_msg["results"][0]
    assert result["id"] == "t1"
    assert result["is_error"] is False and "valid" in result["content"]
    assert produced[2]["role"] == "assistant" and produced[2]["text"] == "Looks valid."
    assert ("validate_pipeline", "ok") in tools_seen


def test_worker_sums_and_emits_token_usage(qapp):
    vm = _make_vm(qapp)
    provider = _FakeProvider(
        [
            TurnResult(
                tool_calls=[ToolCall(id="t1", name="validate_pipeline",
                                     args={"document": _good_doc()})],
                input_tokens=100, output_tokens=20,
            ),
            TurnResult(text="Looks valid.", input_tokens=150, output_tokens=30),
        ]
    )
    usage: list = []
    worker = AssistantWorker(
        provider=provider,
        history=[{"role": "user", "text": "validate"}],
        dispatch=vm._dispatch_tool,
        cancel_event=threading.Event(),
    )
    worker.turnUsage.connect(lambda i, o: usage.append((i, o)))
    worker.run()
    assert usage == [(250, 50)]  # summed across both provider calls


def test_vm_accumulates_session_tokens(qapp):
    vm = _make_vm(qapp)
    updates: list = []
    vm.usageUpdated.connect(lambda *args: updates.append(args))
    vm._on_turn_usage(100, 20)
    vm._on_turn_usage(150, 30)
    assert updates[0] == (100, 20, 100, 20)
    assert updates[1] == (150, 30, 250, 50)  # session totals accumulate
    vm.reset()
    vm._on_turn_usage(5, 5)
    assert updates[2] == (5, 5, 5, 5)  # reset zeroes the session


def test_worker_reports_failure(qapp):
    vm = _make_vm(qapp)

    class _BoomProvider:
        def stream_turn(self, **kwargs):
            raise RuntimeError("kaboom")

    failures: list = []
    worker = AssistantWorker(
        provider=_BoomProvider(),
        history=[{"role": "user", "text": "hi"}],
        dispatch=vm._dispatch_tool,
        cancel_event=threading.Event(),
    )
    worker.failed.connect(failures.append)
    worker.run()
    assert failures and "kaboom" in failures[0]


# ── credential gating ────────────────────────────────────────────────────────
def test_resolve_status_no_sdk(monkeypatch):
    monkeypatch.setattr(assistant_client, "sdk_available", lambda provider=None: False)
    status = assistant_client.resolve_status()
    assert status.available is False and status.source == "no_sdk"


def test_resolve_status_oauth(monkeypatch, tmp_path):
    _isolate_tokens(monkeypatch, tmp_path)
    monkeypatch.setattr(assistant_client, "sdk_available", lambda provider=None: True)
    monkeypatch.delenv("ANTHROPIC_AUTH_TOKEN", raising=False)
    assistant_client._store_tokens(
        {"access_token": "at", "refresh_token": "rt", "expires_in": 3600}
    )
    status = assistant_client.resolve_status()
    assert status.available is True and status.source == "oauth"


def test_send_without_credential_emits_error(qapp, monkeypatch):
    monkeypatch.setattr(assistant_client, "sdk_available", lambda provider=None: False)
    vm = _make_vm(qapp)
    errors: list = []
    vm.errorOccurred.connect(errors.append)
    vm.send("hello")
    assert errors and not vm.busy


# ── OAuth "Login with Claude" flow ───────────────────────────────────────────
def _isolate_tokens(monkeypatch, tmp_path):
    monkeypatch.setattr(assistant_client, "_config_dir", lambda: str(tmp_path))
    monkeypatch.setattr(
        assistant_client, "_token_path", lambda: str(tmp_path / "oauth_tokens.json")
    )


def test_start_oauth_builds_pkce_url():
    from urllib.parse import parse_qs, urlparse

    flow = assistant_client.start_oauth()
    q = parse_qs(urlparse(flow.authorize_url).query)
    assert q["code_challenge_method"] == ["S256"]
    assert q["client_id"] == [assistant_client._OAUTH_CLIENT_ID]
    assert q["state"] == [flow.state]
    assert q["code_challenge"] and q["code_challenge"][0] != flow.verifier


def test_finish_oauth_exchanges_and_stores(monkeypatch, tmp_path):
    _isolate_tokens(monkeypatch, tmp_path)
    monkeypatch.setattr(assistant_client, "sdk_available", lambda provider=None: True)
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    monkeypatch.delenv("ANTHROPIC_AUTH_TOKEN", raising=False)

    seen: dict = {}

    def fake_post(url, payload):
        seen.update(payload)
        return {"access_token": "at", "refresh_token": "rt", "expires_in": 3600}

    monkeypatch.setattr(assistant_client, "_post_json", fake_post)
    flow = assistant_client.start_oauth()
    status = assistant_client.finish_oauth(flow, f"the-code#{flow.state}")

    assert seen["grant_type"] == "authorization_code"
    assert seen["code"] == "the-code"
    assert seen["code_verifier"] == flow.verifier
    assert status.available and status.source == "oauth"
    assert assistant_client.has_stored_oauth()


def test_finish_oauth_rejects_state_mismatch(monkeypatch, tmp_path):
    _isolate_tokens(monkeypatch, tmp_path)
    flow = assistant_client.start_oauth()
    with pytest.raises(ValueError):
        assistant_client.finish_oauth(flow, "the-code#wrong-state")


def test_system_blocks_lead_with_claude_code_identity():
    # The subscription-token gate requires the Claude Code identity as the exact
    # first content block (not concatenated into one string).
    blocks = system_blocks("Some ForgeStation instructions.")
    assert blocks[0] == {"type": "text", "text": CLAUDE_CODE_IDENTITY}
    assert CLAUDE_CODE_IDENTITY.startswith("You are Claude Code")
    assert len(blocks) == 2 and "ForgeStation" in blocks[1]["text"]


def test_logout_clears_token(monkeypatch, tmp_path):
    _isolate_tokens(monkeypatch, tmp_path)
    assistant_client._store_tokens(
        {"access_token": "at", "refresh_token": "rt", "expires_in": 3600}
    )
    assert assistant_client.has_stored_oauth()
    assistant_client.logout()
    assert not assistant_client.has_stored_oauth()


# ── provider selection + per-provider keys ───────────────────────────────────
def test_save_api_key_selects_provider(monkeypatch, tmp_path):
    _isolate_tokens(monkeypatch, tmp_path)
    assert assistant_client.get_selected_provider() == "anthropic"
    assistant_client.save_api_key("sk-openai", "openai")
    assert assistant_client.get_selected_provider() == "openai"
    assert assistant_client.has_stored_api_key("openai")
    assert not assistant_client.has_stored_api_key("anthropic")


def test_resolve_status_openai_api_key(monkeypatch, tmp_path):
    _isolate_tokens(monkeypatch, tmp_path)
    monkeypatch.setattr(assistant_client, "sdk_available", lambda provider=None: True)
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    assistant_client.save_api_key("sk-openai", "openai")
    status = assistant_client.resolve_status()
    assert status.available and status.source == "api_key" and status.provider == "openai"


def test_logout_clears_only_selected_provider(monkeypatch, tmp_path):
    _isolate_tokens(monkeypatch, tmp_path)
    assistant_client.save_api_key("sk-anthropic", "anthropic")
    assistant_client.save_api_key("sk-openai", "openai")  # selects openai
    assistant_client.logout()  # selected = openai
    assert not assistant_client.has_stored_api_key("openai")
    assert assistant_client.has_stored_api_key("anthropic")


def test_model_for_normalizes_across_providers():
    assert assistant_client._model_for("openai", "claude-opus-4-8") == "gpt-4o"
    assert assistant_client._model_for("openai", "gpt-4o-mini") == "gpt-4o-mini"
    assert assistant_client._model_for("anthropic", "") == "claude-haiku-4-5-20251001"
    # A stored Claude id still passes through unchanged.
    assert assistant_client._model_for("anthropic", "claude-opus-4-7") == "claude-opus-4-7"


# ── OpenAI adapter (fake streaming client) ───────────────────────────────────
def _ns(**kw):
    import types as _types

    return _types.SimpleNamespace(**kw)


class _FakeOpenAIStream:
    def __init__(self, chunks):
        self._chunks = list(chunks)
        self.closed = False

    def __iter__(self):
        return iter(self._chunks)

    def close(self):
        self.closed = True


class _FakeCompletions:
    def __init__(self, stream):
        self._stream = stream
        self.kwargs = None

    def create(self, **kwargs):
        self.kwargs = kwargs
        return self._stream


class _FakeOpenAIClient:
    def __init__(self, stream):
        self.chat = _ns(completions=_FakeCompletions(stream))


def test_openai_provider_streams_text():
    from ui.providers.openai_provider import OpenAIProvider

    chunks = [
        _ns(choices=[_ns(delta=_ns(content="Hello ", tool_calls=None))]),
        _ns(choices=[_ns(delta=_ns(content="world", tool_calls=None))]),
    ]
    provider = OpenAIProvider(_FakeOpenAIClient(_FakeOpenAIStream(chunks)), "gpt-4o")
    texts: list = []
    result = provider.stream_turn(
        system="sys",
        messages=[{"role": "user", "text": "hi"}],
        tools=[],
        on_text=texts.append,
        on_thinking=lambda _t: None,
        cancel=lambda: False,
    )
    assert "".join(texts) == "Hello world"
    assert result.text == "Hello world" and not result.tool_calls


def test_openai_provider_assembles_tool_call():
    from ui.providers.openai_provider import OpenAIProvider

    # Arguments arrive split across two chunks (as the real API streams them).
    chunks = [
        _ns(choices=[_ns(delta=_ns(content=None, tool_calls=[
            _ns(index=0, id="call_1", function=_ns(name="validate_pipeline", arguments='{"doc'))
        ]))]),
        _ns(choices=[_ns(delta=_ns(content=None, tool_calls=[
            _ns(index=0, id=None, function=_ns(name=None, arguments='ument": 1}'))
        ]))]),
    ]
    provider = OpenAIProvider(_FakeOpenAIClient(_FakeOpenAIStream(chunks)), "gpt-4o")
    result = provider.stream_turn(
        system="sys",
        messages=[{"role": "user", "text": "validate"}],
        tools=[],
        on_text=lambda _t: None,
        on_thinking=lambda _t: None,
        cancel=lambda: False,
    )
    assert len(result.tool_calls) == 1
    call = result.tool_calls[0]
    assert call.id == "call_1" and call.name == "validate_pipeline"
    assert call.args == {"document": 1}


# ── Gemini adapter (fake streaming client) ───────────────────────────────────
class _FakeGeminiModels:
    def __init__(self, chunks):
        self._chunks = list(chunks)
        self.kwargs = None

    def generate_content_stream(self, **kwargs):
        self.kwargs = kwargs
        return iter(self._chunks)


class _FakeGeminiClient:
    def __init__(self, chunks):
        self.models = _FakeGeminiModels(chunks)


def _gemini_chunk(parts):
    return _ns(candidates=[_ns(content=_ns(parts=parts))])


def test_gemini_provider_streams_text_and_tool_call():
    from ui.providers.gemini_provider import GeminiProvider

    chunks = [
        _gemini_chunk([_ns(text="Checking", function_call=None)]),
        _gemini_chunk([
            _ns(text=None, function_call=_ns(name="validate_pipeline", args={"document": 1}))
        ]),
    ]
    client = _FakeGeminiClient(chunks)
    provider = GeminiProvider(client, "gemini-2.0-flash")
    texts: list = []
    result = provider.stream_turn(
        system="sys",
        messages=[{"role": "user", "text": "validate"}],
        tools=[],
        on_text=texts.append,
        on_thinking=lambda _t: None,
        cancel=lambda: False,
    )
    assert "".join(texts) == "Checking"
    assert len(result.tool_calls) == 1
    call = result.tool_calls[0]
    # Gemini has no ids; the adapter uses the function name as the id.
    assert call.id == "validate_pipeline" and call.name == "validate_pipeline"
    assert call.args == {"document": 1}


# ── permission modes ─────────────────────────────────────────────────────────
def test_permission_table():
    assert _permission("plan", "set_pipeline") == "deny"
    assert _permission("plan", "run_pipeline") == "deny"
    assert _permission("plan", "get_pipeline") == "allow"  # read-only always allowed
    assert _permission("ask", "set_pipeline") == "ask"
    assert _permission("ask", "run_pipeline") == "ask"
    assert _permission("accept_edits", "set_pipeline") == "allow"
    assert _permission("accept_edits", "run_pipeline") == "ask"  # runs still confirm
    assert _permission("auto", "set_pipeline") == "ask"  # auto confirms edits + runs
    assert _permission("auto", "run_pipeline") == "ask"
    assert _permission("bypass", "set_pipeline") == "allow"  # only bypass skips confirm
    assert _permission("bypass", "run_pipeline") == "allow"
    assert _permission("ask", "validate_pipeline") == "allow"
    # Workspace tools: create/switch are gated like set_pipeline; list is read-only.
    assert _permission("plan", "create_pipeline") == "deny"
    assert _permission("plan", "switch_pipeline") == "deny"
    assert _permission("plan", "list_pipelines") == "allow"
    assert _permission("ask", "create_pipeline") == "ask"
    assert _permission("ask", "switch_pipeline") == "ask"
    assert _permission("accept_edits", "create_pipeline") == "allow"
    assert _permission("accept_edits", "switch_pipeline") == "allow"
    assert _permission("bypass", "create_pipeline") == "allow"
    assert _permission("ask", "list_pipelines") == "allow"
    # Examples: load_example is gated like an edit; list_examples is read-only.
    assert _permission("plan", "load_example") == "deny"
    assert _permission("ask", "load_example") == "ask"
    assert _permission("accept_edits", "load_example") == "allow"
    assert _permission("ask", "list_examples") == "allow"


def test_confirm_summary_counts_nodes():
    assert "3-node" in _confirm_summary("set_pipeline", {"document": _good_doc()})
    assert "Run" in _confirm_summary("run_pipeline", {})


def test_confirm_summary_create_and_switch():
    create = _confirm_summary(
        "create_pipeline", {"name": "Inspect", "document": _good_doc()}
    )
    assert "Inspect" in create and "3 nodes" in create
    assert "(empty)" in _confirm_summary("create_pipeline", {})
    assert "#2" in _confirm_summary("switch_pipeline", {"index": 2})
    assert "blob_count" in _confirm_summary(
        "load_example", {"example_id": "blob_count"}
    )


def test_mode_helpers(qapp):
    saved = {}
    vm = AssistantViewModel(
        _FakeBridge(),
        get_model=lambda: "claude-opus-4-8",
        set_model=lambda m: None,
        get_effort=lambda: "high",
        set_effort=lambda e: None,
        get_mode=lambda: "plan",
        set_mode=lambda m: saved.update(mode=m),
    )
    ids = [mid for mid, _ in vm.available_modes()]
    assert {"ask", "accept_edits", "plan", "auto", "bypass"} <= set(ids)
    assert vm.current_mode() == "plan"
    vm.set_mode("auto")
    assert saved["mode"] == "auto"


def test_current_mode_normalizes_unknown(qapp):
    vm = AssistantViewModel(
        _FakeBridge(),
        get_model=lambda: "claude-opus-4-8",
        set_model=lambda m: None,
        get_effort=lambda: "high",
        set_effort=lambda e: None,
        get_mode=lambda: "bogus",
        set_mode=lambda m: None,
    )
    assert vm.current_mode() == "ask"  # default when unset/unknown


def test_default_mode_is_ask(qapp):
    # No get_mode injected → falls back to the conservative default.
    vm = _make_vm(qapp)
    assert vm.current_mode() == "ask"


def test_plan_mode_denies_edit(qapp):
    bridge = _FakeBridge()
    vm = _make_vm(qapp, bridge)
    vm._active_mode = "plan"
    out = vm._dispatch_tool("set_pipeline", {"document": _good_doc()})
    assert out["ok"] is False and out["error"]["type"] == "PermissionError"
    assert bridge.applied is None  # never reached the canvas


def test_ask_mode_decline_blocks_run(qapp):
    vm = _make_vm(qapp)
    vm._active_mode = "ask"
    # Same-thread connection → the slot answers synchronously during emit.
    vm.confirmationRequested.connect(lambda req: req.result.put(False))
    out = vm._dispatch_tool("run_pipeline", {})
    assert out["ok"] is False and "declined" in out["error"]["message"]


def test_request_confirmation_returns_answer(qapp):
    vm = _make_vm(qapp)
    vm.confirmationRequested.connect(lambda req: req.result.put(True))
    assert vm._request_confirmation("run_pipeline", "Run?") is True


# ── token budget guard ───────────────────────────────────────────────────────
def _fake_available(monkeypatch):
    monkeypatch.setattr(
        assistant_client,
        "resolve_status",
        lambda: type("S", (), {"available": True, "label": ""})(),
    )


def test_budget_prompt_holds_message(qapp, monkeypatch):
    _fake_available(monkeypatch)
    vm = _make_vm(qapp)
    vm._session_tokens_in = SESSION_TOKEN_BUDGET  # push the session over the ceiling
    prompts: list = []
    vm.budgetPrompt.connect(lambda total, ceiling: prompts.append((total, ceiling)))
    vm.send("do a thing")
    assert prompts and prompts[0][0] >= SESSION_TOKEN_BUDGET
    assert vm._pending_text == "do a thing" and not vm.busy


def test_approve_budget_raises_ceiling_and_clears(qapp, monkeypatch):
    _fake_available(monkeypatch)
    # build_provider is reached only on the resend; make it a no-op failure so the
    # resend short-circuits without spawning a worker thread.
    monkeypatch.setattr(
        assistant_client,
        "build_provider",
        lambda *a, **k: (_ for _ in ()).throw(RuntimeError("no sdk")),
    )
    vm = _make_vm(qapp)
    vm._session_tokens_in = SESSION_TOKEN_BUDGET
    vm.send("hello")
    assert vm._pending_text == "hello"
    vm.approve_budget()
    assert vm._budget_ceiling == 2 * SESSION_TOKEN_BUDGET
    assert vm._pending_text == ""  # consumed by the resend


def test_reset_restores_budget(qapp):
    vm = _make_vm(qapp)
    vm._budget_ceiling = 5 * SESSION_TOKEN_BUDGET
    vm._pending_text = "queued"
    vm.reset()
    assert vm._budget_ceiling == SESSION_TOKEN_BUDGET and vm._pending_text == ""


# ── undo hint + system-prompt plumbing ───────────────────────────────────────
def test_run_canvas_tool_set_emits_canvas_edited(qapp):
    vm = _make_vm(qapp)
    edits: list = []
    vm.canvasEdited.connect(lambda: edits.append(True))
    call = _CanvasCall("set_pipeline", {"document": _good_doc()})
    vm._run_canvas_tool(call)
    assert call.result.get_nowait()["ok"] is True
    assert edits == [True]


def test_worker_passes_system_prompt(qapp):
    seen: dict = {}

    class _Capturing:
        def stream_turn(self, **kwargs):
            seen.update(kwargs)
            return TurnResult(text="hi")

    worker = AssistantWorker(
        provider=_Capturing(),
        history=[{"role": "user", "text": "x"}],
        dispatch=lambda *a: {},
        cancel_event=threading.Event(),
        system="SYS-XYZ",
    )
    worker.run()
    assert seen["system"] == "SYS-XYZ"


def test_gemini_renders_tool_response_by_name():
    from ui.providers.gemini_provider import _render_contents

    contents = _render_contents(
        [{"role": "tool", "results": [{"id": "run_pipeline",
                                       "content": '{"ok": true, "verdict": "PASS"}',
                                       "is_error": False}]}]
    )
    part = contents[0]["parts"][0]["function_response"]
    assert part["name"] == "run_pipeline"
    assert part["response"] == {"ok": True, "verdict": "PASS"}
