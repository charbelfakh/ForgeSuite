"""ViewModel + worker for the in-app Claude assistant panel.

Imports only ``QtCore`` (no ``QtWidgets``, no concrete View types) per the MVVM
rules. Canvas-touching tools are executed through an injected *bridge* object
(duck-typed), so the ViewModel never reaches into the View. Anthropic is imported
lazily by the client resolver, so this module loads without the optional SDK.

Threading: the agentic tool-use loop runs on :class:`AssistantWorker` (a QThread).
Tools that must touch the live Qt canvas are marshalled back to the UI thread via
a queued signal + a per-call ``queue.Queue`` the worker blocks on. SDK-free tools
(validate / list_node_types / list_presets) run directly on the worker thread.
"""

from __future__ import annotations

import logging
import queue
import threading
from dataclasses import dataclass, field
from typing import Any, Callable

from PySide6.QtCore import QObject, Qt, QThread, Signal

from mcp_server import tools as mcp_tools
from ui import assistant_client
from ui.providers import ChatProvider, ToolSpec

LOG = logging.getLogger("forgestation")

# Tools whose execution must happen on the UI thread (they read/modify the canvas,
# the open-pipeline workspace, or drive the run engine). Everything else is pure
# and runs on the worker thread.
_CANVAS_TOOLS = {
    "get_pipeline",
    "set_pipeline",
    "run_pipeline",
    "list_pipelines",
    "create_pipeline",
    "switch_pipeline",
    "load_example",
}

# The tools that change or execute the live canvas / workspace. Permission modes
# gate exactly these; read-only tools (incl. list_pipelines, list_examples) are
# always allowed.
_GATED_TOOLS = {
    "set_pipeline",
    "run_pipeline",
    "create_pipeline",
    "switch_pipeline",
    "load_example",
}

_MAX_TOOL_WAIT_S = 600.0  # safety cap so a stuck run can't block the worker forever
_MAX_ITERATIONS = 24  # hard stop on the agentic loop

# Soft ceiling on cumulative session tokens. When crossed, ``send`` asks the user
# to confirm before spending more (each approval raises the ceiling by this much),
# so a runaway tool loop can't quietly rack up cost on an expensive model.
SESSION_TOKEN_BUDGET = 1_000_000


def _permission(mode: str, tool: str) -> str:
    """Decision for running ``tool`` under permission ``mode``.

    Returns ``"allow"`` (run it), ``"ask"`` (confirm with the user first), or
    ``"deny"`` (blocked). Only :data:`_GATED_TOOLS` are ever gated.
    """
    if tool not in _GATED_TOOLS:
        return "allow"
    if mode == "plan":
        return "deny"
    if mode == "bypass":
        return "allow"  # the only mode that runs edits/runs without asking
    if mode == "accept_edits":
        # Edits (canvas + workspace) apply straight away; only runs, which execute
        # models, still confirm.
        return "ask" if tool == "run_pipeline" else "allow"
    return "ask"  # ask, auto — confirm both edits and runs


# Appended to the system prompt so the model knows how its edits/runs are gated.
# "Edits" below means every gated workspace/canvas change: set_pipeline,
# create_pipeline, switch_pipeline, and load_example.
_MODE_NOTES = {
    "ask": "Mode: ASK. Edits (set_pipeline, create_pipeline, switch_pipeline, "
    "load_example) and runs (run_pipeline) require the user's confirmation before they "
    "take effect.",
    "accept_edits": "Mode: ACCEPT EDITS. Edits (set_pipeline, create_pipeline, "
    "switch_pipeline, load_example) apply automatically; runs still require the user's "
    "confirmation.",
    "plan": "Mode: PLAN (read-only). Do NOT call set_pipeline, create_pipeline, "
    "switch_pipeline, load_example or run_pipeline — they are disabled and will be "
    "rejected. Investigate with the read-only tools and reply with a concise, numbered "
    "plan for the user to approve.",
    "auto": "Mode: AUTO. Work through the task, but the user must confirm each edit "
    "(set_pipeline, create_pipeline, switch_pipeline, load_example) and run "
    "(run_pipeline) before it takes effect.",
    "bypass": "Mode: BYPASS. All tools run without confirmation.",
}


def _confirm_summary(name: str, tool_input: dict[str, Any]) -> str:
    """One-line, human-readable description of a gated tool call for the prompt."""
    if name == "set_pipeline":
        doc = tool_input.get("document")
        nodes = doc.get("nodes") if isinstance(doc, dict) else None
        count = len(nodes) if isinstance(nodes, list) else "?"
        return f"Replace the entire canvas with a {count}-node pipeline?"
    if name == "create_pipeline":
        doc = tool_input.get("document")
        nodes = doc.get("nodes") if isinstance(doc, dict) else None
        count = len(nodes) if isinstance(nodes, list) else 0
        name_part = tool_input.get("name")
        label = f' "{name_part}"' if name_part else ""
        with_nodes = f" with {count} nodes" if count else " (empty)"
        return f"Create a new pipeline{label}{with_nodes}?"
    if name == "switch_pipeline":
        return f"Switch the active pipeline to entry #{tool_input.get('index')}?"
    if name == "load_example":
        return (
            f"Load the '{tool_input.get('example_id')}' example as a new pipeline?"
        )
    if name == "run_pipeline":
        return "Run the current pipeline through the inspection engine?"
    return f"Allow ForgeAssist to run {name}?"

SYSTEM_PROMPT = """\
You are an assistant embedded in ForgeStation, an offline industrial machine-vision \
desktop app. Users build image-inspection pipelines as a typed node DAG that produces \
PASS/DEFECT verdicts.

You can read and edit the LIVE pipeline canvas the user is looking at, and run it.

Workflow:
- Call list_node_types() first to learn the valid node types, their input/output ports \
(with kinds), and each type's default config. Ports only connect when kinds match.
- Call get_pipeline() to read the current canvas as a JSON document {nodes, edges}.
- To change the canvas, build a COMPLETE document and call set_pipeline(document) — it \
replaces the whole canvas in one undoable step (Ctrl+Z reverts your edit). It validates \
first and returns errors without mutating the canvas if the document is invalid.
- Call validate_pipeline(document) to check wiring/types/cycles before applying. It \
reports two levels: structurally_valid (wiring/kinds/cycles OK → set_pipeline will \
accept it) and valid (also runnable: templates/presets/models load). A document that is \
structurally valid but not runnable (e.g. a TemplateMatchNode with no template yet) CAN \
be applied — set_pipeline succeeds and returns the not-yet-runnable issues as warnings; \
the user can finish configuring those nodes in the UI. Don't invent placeholder paths \
or preset ids to silence such errors; apply and relay the warnings instead.
- Call run_pipeline() to execute the current canvas and get the verdict/score.
- Nodes like ToolInferenceNode, ObjectDetectNode, ImageClassifyNode need a trained \
preset in their config — use list_presets() to find valid preset ids.

There is a gallery of ready-made example pipelines. Call list_examples() to see them \
({id, name, description, available}) and load_example(example_id) to open one as a new \
tab. Prefer loading a relevant example over hand-building a pipeline from scratch. Only \
load examples whose "available" is true — the others reference models/data not on this \
machine and won't run. load_example does NOT run the pipeline; call run_pipeline after \
if the user wants results.

Multiple pipelines can be open at once (tabs in the Pipelines list). get_pipeline, \
set_pipeline and run_pipeline always act on the ONE active pipeline. To work across the \
workspace:
- Call list_pipelines() to see every open pipeline as {index, name, active}.
- Call create_pipeline(name?, document?) to open a NEW pipeline tab and make it active. \
Pass a name to label it and a complete document to populate it (same shape/validation as \
set_pipeline); omit document for an empty one. Use this when the user wants a fresh \
pipeline instead of overwriting the current canvas.
- Call switch_pipeline(index) to make an existing open pipeline active; afterwards \
get_pipeline/set_pipeline/run_pipeline target it. This is how you edit a pipeline other \
than the front one. Switching is blocked while a run is in progress.

A node is {"id", "type", "x", "y", "config"}. An edge is \
{"from_node", "from_port", "to_node", "to_port"}. Keep node ids stable when editing. \
Lay out new nodes left-to-right with ~220px x-spacing. Be concise."""

_DOC_SCHEMA = {
    "type": "object",
    "description": "A pipeline document: {nodes:[...], edges:[...], version:1}.",
}

# Provider-neutral tool catalogue (see ui.providers.base.ToolSpec). Each adapter
# renders these to its own format (Anthropic input_schema, OpenAI function params,
# Gemini function declarations).
TOOL_SPECS: list[ToolSpec] = [
    ToolSpec(
        name="list_node_types",
        description="List every node type with title, description, input/output "
        "ports (and kinds), and its default config. Call this first.",
        parameters={"type": "object", "properties": {}},
    ),
    ToolSpec(
        name="get_pipeline",
        description="Read the current live canvas as a pipeline document.",
        parameters={"type": "object", "properties": {}},
    ),
    ToolSpec(
        name="set_pipeline",
        description="Replace the whole live canvas with the given document "
        "(one undoable step). Requires structural validity only; nodes that "
        "aren't runnable yet are applied and reported in warnings. Returns "
        "{ok, errors, warnings}.",
        parameters={
            "type": "object",
            "properties": {"document": _DOC_SCHEMA},
            "required": ["document"],
        },
    ),
    ToolSpec(
        name="validate_pipeline",
        description="Validate a pipeline document without applying it. Returns "
        "{ok, valid, structurally_valid, errors, levels}: structurally_valid = "
        "wiring/kinds/cycles OK (set_pipeline will accept it); valid = also "
        "runnable (all templates/presets/models load).",
        parameters={
            "type": "object",
            "properties": {"document": _DOC_SCHEMA},
            "required": ["document"],
        },
    ),
    ToolSpec(
        name="run_pipeline",
        description="Run the current live canvas and return the verdict / score "
        "summary. Uses the app's real engine and any loaded models.",
        parameters={"type": "object", "properties": {}},
    ),
    ToolSpec(
        name="list_presets",
        description="List trained model presets (for anomaly / object-detection "
        "nodes), grouped by module.",
        parameters={"type": "object", "properties": {}},
    ),
    ToolSpec(
        name="list_examples",
        description="List the bundled example pipelines as "
        "{id, name, description, available}. 'available' is false when the example "
        "needs local models/data absent on this machine (don't load those). Pass an "
        "id to load_example.",
        parameters={"type": "object", "properties": {}},
    ),
    ToolSpec(
        name="load_example",
        description="Open a bundled example pipeline (by id from list_examples) as a "
        "NEW pipeline tab, keeping its authored layout. Does not run it — call "
        "run_pipeline after if the user wants results. Returns {ok, index, name, "
        "errors, warnings}.",
        parameters={
            "type": "object",
            "properties": {
                "example_id": {
                    "type": "string",
                    "description": "Example id from list_examples (e.g. 'blob_count').",
                },
            },
            "required": ["example_id"],
        },
    ),
    ToolSpec(
        name="list_pipelines",
        description="List every open pipeline in the workspace as "
        "{index, name, active}. get_pipeline/set_pipeline/run_pipeline act on the "
        "active one.",
        parameters={"type": "object", "properties": {}},
    ),
    ToolSpec(
        name="create_pipeline",
        description="Open a NEW pipeline tab and make it active. Optionally give it "
        "a name and a complete document to populate it (validated like set_pipeline; "
        "omit for an empty pipeline). Use instead of set_pipeline when the user wants "
        "a fresh pipeline rather than overwriting the current canvas. Returns "
        "{ok, index, name, errors, warnings}.",
        parameters={
            "type": "object",
            "properties": {
                "name": {
                    "type": "string",
                    "description": "Label for the new pipeline tab (optional).",
                },
                "document": _DOC_SCHEMA,
            },
        },
    ),
    ToolSpec(
        name="switch_pipeline",
        description="Make the open pipeline at the given index active, so "
        "get_pipeline/set_pipeline/run_pipeline target it. Use list_pipelines() to "
        "find indices. Blocked while a run is in progress. Returns {ok, index, name, "
        "errors}.",
        parameters={
            "type": "object",
            "properties": {
                "index": {
                    "type": "integer",
                    "description": "Index of the pipeline to activate (from "
                    "list_pipelines).",
                },
            },
            "required": ["index"],
        },
    ),
]


@dataclass
class _CanvasCall:
    """A tool call that must run on the UI thread; the worker blocks on ``result``."""

    name: str
    tool_input: dict[str, Any]
    result: "queue.Queue[dict[str, Any]]" = field(default_factory=queue.Queue)


@dataclass
class _ConfirmRequest:
    """A confirmation the View must answer; the worker blocks on ``result``."""

    name: str
    summary: str
    result: "queue.Queue[bool]" = field(default_factory=queue.Queue)


class AssistantWorker(QThread):
    """Runs one assistant turn (streaming + tool-use loop) off the UI thread.

    Provider-agnostic: it drives the loop over the neutral conversation history
    (see :mod:`ui.providers.base`) and delegates the vendor wire format to the
    injected :class:`~ui.providers.base.ChatProvider`.
    """

    assistantDelta = Signal(str)
    thinkingDelta = Signal(str)
    toolActivity = Signal(str, str)  # (tool_name, "start"|"ok"|"error")
    messagesProduced = Signal(list)  # messages to append to the conversation history
    turnUsage = Signal(int, int)  # (input_tokens, output_tokens) summed over the turn
    failed = Signal(str)

    def __init__(
        self,
        *,
        provider: ChatProvider,
        history: list[dict[str, Any]],
        dispatch: Callable[[str, dict[str, Any]], dict[str, Any]],
        cancel_event: threading.Event,
        system: str = SYSTEM_PROMPT,
    ) -> None:
        super().__init__()
        self._provider = provider
        self._messages = list(history)
        self._dispatch = dispatch
        self._cancel = cancel_event
        self._system = system

    def run(self) -> None:
        produced: list[dict[str, Any]] = []
        tokens_in = tokens_out = 0
        try:
            for _ in range(_MAX_ITERATIONS):
                if self._cancel.is_set():
                    break
                result = self._provider.stream_turn(
                    system=self._system,
                    messages=self._messages,
                    tools=TOOL_SPECS,
                    on_text=self.assistantDelta.emit,
                    on_thinking=self.thinkingDelta.emit,
                    cancel=self._cancel.is_set,
                )
                if result is None:  # cancelled mid-stream
                    break
                tokens_in += result.input_tokens
                tokens_out += result.output_tokens
                assistant_msg = {
                    "role": "assistant",
                    "text": result.text,
                    "tool_calls": [c.as_dict() for c in result.tool_calls],
                }
                produced.append(assistant_msg)
                self._messages.append(assistant_msg)

                if not result.tool_calls:
                    break

                results = []
                for call in result.tool_calls:
                    self.toolActivity.emit(call.name, "start")
                    outcome = self._dispatch(call.name, dict(call.args or {}))
                    ok = bool(outcome.get("ok", True))
                    self.toolActivity.emit(call.name, "ok" if ok else "error")
                    results.append(
                        {
                            "id": call.id,
                            "content": _json_dumps(outcome),
                            "is_error": not ok,
                        }
                    )
                tool_msg = {"role": "tool", "results": results}
                produced.append(tool_msg)
                self._messages.append(tool_msg)
            self.messagesProduced.emit(produced)
            if tokens_in or tokens_out:
                self.turnUsage.emit(tokens_in, tokens_out)
        except Exception as exc:  # noqa: BLE001 - surfaced to the panel, never swallowed
            LOG.error("Assistant turn failed", exc_info=True)
            self.failed.emit(f"{type(exc).__name__}: {exc}")


def _json_dumps(payload: dict[str, Any]) -> str:
    import json

    try:
        return json.dumps(payload, ensure_ascii=False)
    except (TypeError, ValueError):
        return json.dumps({"ok": False, "error": "result not serializable"})


class AssistantViewModel(QObject):
    """Conversation state, credential status, and the agentic-loop driver.

    The View injects a *bridge* whose methods all run on the UI thread:
      - ``read_pipeline() -> dict``
      - ``apply_pipeline(document: dict) -> dict``  → {"ok": bool, "errors": [...]}
      - ``run_pipeline(on_done: Callable[[dict], None]) -> None``  (async)
      - ``list_pipelines() -> list[dict]``  → [{"index", "name", "active"}]
      - ``create_pipeline(name, document) -> dict``  → {"ok", "index", "errors", ...}
      - ``switch_pipeline(index: int) -> dict``  → {"ok", "index", "errors", ...}
      - ``apply_example(example_id: str) -> dict``  → {"ok", "index", "errors", ...}
        (backs the ``load_example`` tool)
    """

    messageAdded = Signal(str, str)  # (role, text)
    assistantDelta = Signal(str)
    thinkingDelta = Signal(str)
    toolActivity = Signal(str, str)
    turnComplete = Signal()
    # (turn_in, turn_out, session_in, session_out) token counts after each turn.
    usageUpdated = Signal(int, int, int, int)
    busyChanged = Signal(bool)
    statusChanged = Signal(str)  # human-readable credential status
    connectedChanged = Signal(bool)  # True once a credential resolves (assistant usable)
    errorOccurred = Signal(str)
    canvasEdited = Signal()  # a set_pipeline succeeded (View surfaces the undo hint)
    # A gated tool needs the user's yes/no; carries a _ConfirmRequest the View answers.
    confirmationRequested = Signal(object)
    # Session token budget crossed: (session_total, ceiling). View asks to continue.
    budgetPrompt = Signal(int, int)

    # Worker → UI-thread marshalling channel for canvas tools.
    _canvasToolRequested = Signal(object)

    def __init__(
        self,
        bridge: Any,
        *,
        get_model: Callable[[], str],
        set_model: Callable[[str], None],
        get_effort: Callable[[], str],
        set_effort: Callable[[str], None],
        get_mode: Callable[[], str] | None = None,
        set_mode: Callable[[str], None] | None = None,
        parent: QObject | None = None,
    ) -> None:
        super().__init__(parent)
        self._bridge = bridge
        self._get_model = get_model
        self._set_model = set_model
        self._get_effort = get_effort
        self._set_effort = set_effort
        self._get_mode = get_mode or (lambda: assistant_client.DEFAULT_MODE)
        self._set_mode = set_mode or (lambda _mode: None)
        self._history: list[dict[str, Any]] = []
        self._session_tokens_in = 0
        self._session_tokens_out = 0
        # Captured at send() time so the worker thread reads a stable value.
        self._active_mode = assistant_client.DEFAULT_MODE
        self._budget_ceiling = SESSION_TOKEN_BUDGET
        self._pending_text = ""  # message held back pending a budget-continue answer
        self._worker: AssistantWorker | None = None
        self._cancel = threading.Event()
        self._canvasToolRequested.connect(
            self._run_canvas_tool, Qt.ConnectionType.QueuedConnection
        )

    # ── public API ───────────────────────────────────────────────────────────
    @property
    def busy(self) -> bool:
        return self._worker is not None and self._worker.isRunning()

    def refresh_status(self) -> assistant_client.CredentialStatus:
        status = assistant_client.resolve_status()
        self.statusChanged.emit(status.label)
        self.connectedChanged.emit(status.available)
        return status

    # ── API key ──────────────────────────────────────────────────────────────
    def set_api_key(self, api_key: str, provider: str = "anthropic") -> bool:
        """Store an API key for ``provider`` and select it. Returns True if a
        credential now resolves."""
        try:
            assistant_client.save_api_key(api_key.strip(), provider)
        except Exception as exc:  # noqa: BLE001 - surfaced to the panel
            self.errorOccurred.emit(f"Could not save API key: {type(exc).__name__}: {exc}")
            return False
        status = self.refresh_status()
        return status.available

    def select_provider(self, provider: str) -> None:
        """Switch the active provider (e.g. before an OAuth login)."""
        assistant_client.set_selected_provider(provider)
        self.refresh_status()

    def api_key_providers(self) -> list[tuple[str, str]]:
        """(id, label) pairs for providers that have an adapter and take an API key."""
        return [
            (p, assistant_client.PROVIDER_LABELS[p])
            for p in ("anthropic", "openai", "gemini")
        ]

    # ── model selection ──────────────────────────────────────────────────────
    def available_models(self) -> list[tuple[str, str]]:
        """(id, label) model choices for the currently selected provider."""
        return assistant_client.models_for()

    def current_model(self) -> str:
        """The stored model, normalized to the active provider's family so the
        picker never highlights a foreign id after a provider switch."""
        return assistant_client.normalize_model(self._get_model() or "")

    def set_model(self, model: str) -> None:
        """Persist the model the assistant should use for the next turn."""
        self._set_model(model)

    def available_efforts(self) -> list[tuple[str, str]]:
        """(id, label) reasoning-effort choices."""
        return assistant_client.effort_levels()

    def current_effort(self) -> str:
        """The stored effort level, normalized to a valid value."""
        return assistant_client.normalize_effort(self._get_effort() or "")

    def set_effort(self, effort: str) -> None:
        """Persist the reasoning-effort level for the next turn."""
        self._set_effort(effort)

    # ── permission mode ──────────────────────────────────────────────────────
    def available_modes(self) -> list[tuple[str, str]]:
        """(id, label) permission-mode choices."""
        return assistant_client.assistant_modes()

    def current_mode(self) -> str:
        """The stored permission mode, normalized to a valid value."""
        return assistant_client.normalize_mode(self._get_mode() or "")

    def set_mode(self, mode: str) -> None:
        """Persist the permission mode for the next turn."""
        self._set_mode(mode)

    def approve_budget(self) -> None:
        """User agreed to keep spending past the token budget: raise the ceiling
        and send the message that was held back."""
        self._budget_ceiling += SESSION_TOKEN_BUDGET
        text, self._pending_text = self._pending_text, ""
        if text:
            self.send(text, _over_budget=True)

    # ── "Login with Claude" (OAuth) ──────────────────────────────────────────
    def begin_login(self) -> assistant_client.OAuthFlow:
        """Start the OAuth flow; the View opens the returned URL in a browser."""
        return assistant_client.start_oauth()

    def complete_login(
        self, flow: assistant_client.OAuthFlow, pasted_code: str
    ) -> bool:
        """Exchange the pasted code for tokens. Returns True on success.

        The token exchange is a single quick HTTPS POST; errors are surfaced via
        ``errorOccurred`` rather than raised.
        """
        try:
            status = assistant_client.finish_oauth(flow, pasted_code)
        except Exception as exc:  # noqa: BLE001 - surfaced to the panel
            self.errorOccurred.emit(f"Login failed: {type(exc).__name__}: {exc}")
            return False
        self.statusChanged.emit(status.label)
        self.connectedChanged.emit(status.available)
        return status.available

    def logout(self) -> None:
        assistant_client.logout()
        self.refresh_status()

    def send(self, text: str, _over_budget: bool = False) -> None:
        text = text.strip()
        if not text or self.busy:
            return
        status = assistant_client.resolve_status()
        if not status.available:
            self.errorOccurred.emit(status.label)
            return
        # Cost guard: once the session crosses the token budget, hold the message
        # and ask the user to confirm before spending more (approve_budget resends).
        session_total = self._session_tokens_in + self._session_tokens_out
        if not _over_budget and session_total >= self._budget_ceiling:
            self._pending_text = text
            self.budgetPrompt.emit(session_total, self._budget_ceiling)
            return

        # Capture the mode now so the worker thread reads a stable value, and tell
        # the model how its edits/runs are gated this turn.
        self._active_mode = assistant_client.normalize_mode(self._get_mode() or "")
        system = SYSTEM_PROMPT + "\n\n" + _MODE_NOTES.get(self._active_mode, "")
        try:
            provider = assistant_client.build_provider(
                self._get_model() or "claude-haiku-4-5-20251001",
                effort=assistant_client.normalize_effort(self._get_effort() or ""),
            )
        except Exception as exc:  # noqa: BLE001
            self.errorOccurred.emit(f"{type(exc).__name__}: {exc}")
            return

        self._history.append({"role": "user", "text": text})
        self.messageAdded.emit("user", text)

        self._cancel = threading.Event()
        worker = AssistantWorker(
            provider=provider,
            history=self._history,
            dispatch=self._dispatch_tool,
            cancel_event=self._cancel,
            system=system,
        )
        worker.assistantDelta.connect(self.assistantDelta, Qt.ConnectionType.QueuedConnection)
        worker.thinkingDelta.connect(self.thinkingDelta, Qt.ConnectionType.QueuedConnection)
        worker.toolActivity.connect(self.toolActivity, Qt.ConnectionType.QueuedConnection)
        worker.messagesProduced.connect(
            self._on_messages_produced, Qt.ConnectionType.QueuedConnection
        )
        worker.turnUsage.connect(self._on_turn_usage, Qt.ConnectionType.QueuedConnection)
        worker.failed.connect(self._on_failed, Qt.ConnectionType.QueuedConnection)
        worker.finished.connect(self._on_worker_finished, Qt.ConnectionType.QueuedConnection)
        self._worker = worker
        self.busyChanged.emit(True)
        worker.start()

    def stop(self) -> None:
        self._cancel.set()

    def reset(self) -> None:
        if self.busy:
            return
        self._history.clear()
        self._session_tokens_in = 0
        self._session_tokens_out = 0
        self._budget_ceiling = SESSION_TOKEN_BUDGET
        self._pending_text = ""

    # ── tool dispatch (called from the worker thread) ────────────────────────
    def _dispatch_tool(self, name: str, tool_input: dict[str, Any]) -> dict[str, Any]:
        decision = _permission(self._active_mode, name)
        if decision == "deny":
            return {
                "ok": False,
                "error": {
                    "type": "PermissionError",
                    "message": f"{name} is disabled in plan mode; describe the change "
                    "as text and the user will apply it.",
                },
            }
        if decision == "ask" and not self._request_confirmation(
            name, _confirm_summary(name, tool_input)
        ):
            return {
                "ok": False,
                "error": {
                    "type": "PermissionError",
                    "message": f"The user declined to run {name}.",
                },
            }
        if name in _CANVAS_TOOLS:
            call = _CanvasCall(name, tool_input)
            self._canvasToolRequested.emit(call)  # queued → runs on UI thread
            try:
                return call.result.get(timeout=_MAX_TOOL_WAIT_S)
            except queue.Empty:
                return {"ok": False, "error": {"type": "TimeoutError", "message": "tool timed out"}}
        if name == "validate_pipeline":
            return mcp_tools.validate_pipeline(tool_input.get("document", {}))
        if name == "list_node_types":
            return mcp_tools.list_node_types()
        if name == "list_presets":
            return mcp_tools.list_presets()
        if name == "list_examples":
            return mcp_tools.list_examples()
        return {"ok": False, "error": {"type": "ValueError", "message": f"unknown tool {name!r}"}}

    def _request_confirmation(self, name: str, summary: str) -> bool:
        """Ask the View (UI thread) to confirm a gated tool; block until answered.

        Called on the worker thread. The queued ``confirmationRequested`` signal
        hops to the View, which shows a modal and puts the answer on ``result``.
        """
        req = _ConfirmRequest(name=name, summary=summary)
        self.confirmationRequested.emit(req)
        try:
            return bool(req.result.get(timeout=_MAX_TOOL_WAIT_S))
        except queue.Empty:
            return False

    # ── UI-thread canvas tool execution ──────────────────────────────────────
    def _run_canvas_tool(self, call: _CanvasCall) -> None:
        try:
            if call.name == "get_pipeline":
                call.result.put({"ok": True, "document": self._bridge.read_pipeline()})
            elif call.name == "set_pipeline":
                document = call.tool_input.get("document")
                if not isinstance(document, dict):
                    call.result.put(
                        {"ok": False, "error": {"type": "TypeError",
                                                "message": "document must be an object"}}
                    )
                    return
                outcome = self._bridge.apply_pipeline(document)
                call.result.put(outcome)
                if outcome.get("ok"):
                    # Surface the undo hint so a canvas-wiping edit is discoverable.
                    self.canvasEdited.emit()
            elif call.name == "list_pipelines":
                call.result.put(
                    {"ok": True, "pipelines": self._bridge.list_pipelines()}
                )
            elif call.name == "create_pipeline":
                document = call.tool_input.get("document")
                if document is not None and not isinstance(document, dict):
                    call.result.put(
                        {"ok": False, "error": {"type": "TypeError",
                                                "message": "document must be an object"}}
                    )
                    return
                call.result.put(
                    self._bridge.create_pipeline(
                        call.tool_input.get("name"), document
                    )
                )
            elif call.name == "switch_pipeline":
                call.result.put(
                    self._bridge.switch_pipeline(call.tool_input.get("index"))
                )
            elif call.name == "load_example":
                call.result.put(
                    self._bridge.apply_example(call.tool_input.get("example_id"))
                )
            elif call.name == "run_pipeline":
                self._bridge.run_pipeline(on_done=call.result.put)
            else:  # pragma: no cover - guarded by _CANVAS_TOOLS
                call.result.put({"ok": False, "error": {"type": "ValueError",
                                                         "message": "unknown canvas tool"}})
        except Exception as exc:  # noqa: BLE001 - never let the worker hang on an exception
            call.result.put(
                {"ok": False, "error": {"type": type(exc).__name__, "message": str(exc)}}
            )

    # ── worker callbacks (UI thread) ─────────────────────────────────────────
    def _on_messages_produced(self, messages: list[dict[str, Any]]) -> None:
        # Worker mutated a copy; adopt the appended assistant/tool-result turns so
        # the conversation continues correctly on the next send.
        self._history.extend(messages)

    def _on_turn_usage(self, turn_in: int, turn_out: int) -> None:
        self._session_tokens_in += turn_in
        self._session_tokens_out += turn_out
        self.usageUpdated.emit(
            turn_in, turn_out, self._session_tokens_in, self._session_tokens_out
        )

    def _on_failed(self, message: str) -> None:
        self.errorOccurred.emit(message)

    def _on_worker_finished(self) -> None:
        self._worker = None
        self.busyChanged.emit(False)
        self.turnComplete.emit()
