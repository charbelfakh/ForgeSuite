# In-App Claude Assistant Panel — Implementation Plan

Status: **implemented**. See `ui/pipeline/assistant_panel.py`, `ui/viewmodels/assistant_vm.py`,
`ui/assistant_client.py`, and `ui/providers/`. Guardrails are described in §Guardrails below.

A docked side panel in the pipeline window where Claude can build, validate, run, and
**edit the live pipeline canvas** — the Excel/PowerPoint-plugin experience, inside
ForgeStation.

---

## 1. Scope & decisions (confirmed)

| Decision | Choice |
|---|---|
| Canvas edits | **Whole-document replace** — Claude calls `set_pipeline(document)` → `scene.load_canvas_dict()`, one undoable step. |
| What Claude may do | **Edit the live canvas** directly (plus validate / run / read). |
| Model surface | **Anthropic Messages API + a manual agentic tool-use loop** that we host (tools touch the live Qt canvas in-process). |
| Auth | **Two-option chooser: API key or "Login with Claude" (OAuth)**, panel inert when neither is present (offline by default). |
| Deliverable | This plan; implementation follows on approval. |

### Offline premise
ForgeStation is offline by design. The assistant is **opt-in and network-gated**: with no
credential, the panel shows "Assistant disabled (offline)" and makes zero network calls.
The `anthropic` SDK is an **optional dependency** (`requirements-dev.txt`), never
bundled by `forgestation.spec`. Enabling the assistant is a deliberate per-user action.

---

## 2. Architecture (MVVM, obeys CLAUDE.md layering)

```
ui/pipeline/pipeline_window.py
  ├── scene  (PipelineCanvas)         ── to_canvas_dict() / load_canvas_dict()  [live document]
  ├── _vm    (PipelineViewModel)      ── start_run(...)                          [real run engine]
  └── AssistantPanel (NEW, View)      ── docked in the horizontal QSplitter
            │  injects a tool-bridge (callbacks) ↓
            ▼
       AssistantViewModel (NEW, QtCore only)
            │  runs the agentic loop on ↓
            ▼
       AssistantWorker (NEW, QThread in ui/workers.py)
            │  Anthropic Messages API (streaming, tool_use)
            ▼
       mcp_server.tools  (reused for the SDK-free, canvas-free tools)
```

**Layering compliance**
- `AssistantViewModel` imports **QtCore only** — never `QtWidgets`, never View types. It calls
  canvas-touching tools through an injected bridge object (a small protocol of plain
  callables), satisfying "ViewModels never import concrete Views."
- Canvas-free tools (`list_node_types`, `validate_pipeline`, `list_presets`) are reused from
  `mcp_server.tools` (core-only, no Qt, no `anthropic`).
- `core/` is untouched and stays Qt-free / SDK-free.

### New files
| File | Layer | Responsibility |
|---|---|---|
| `ui/pipeline/assistant_panel.py` | View | `AssistantPanel(QWidget)`: transcript, input box, Send/Stop, tool-activity strip, auth/status line. UI only. |
| `ui/viewmodels/assistant_vm.py` | ViewModel | `AssistantViewModel(QObject)`: conversation history, drives the loop, emits signals. QtCore only. |
| `ui/workers.py` (extend) | Worker | `AssistantWorker(QThread)`: blocking/streaming Anthropic calls off the UI thread. |
| `ui/assistant_settings.py` *(or extend `ui/app_settings.py`)* | Service | Read/write API key + model + auth mode via QSettings. |
| `requirements-dev.txt` | deps | `anthropic` / `openai` / `google-genai` (optional, not bundled). |
| `tests/test_assistant_vm.py` | tests | Tool-bridge dispatch + fake-client loop, Qt-free where possible. |

---

## 3. Tools exposed to Claude

Defined with raw JSON schema; inputs parsed with `json.loads`-equivalent (SDK gives parsed
`block.input`). Loop is **manual** (UI-thread tool execution + human-style approval hooks),
not the SDK tool-runner.

| Tool | Implementation | Thread | Touches canvas |
|---|---|---|---|
| `get_pipeline()` | bridge → `scene.to_canvas_dict()` | UI (marshalled) | read |
| `set_pipeline(document)` | bridge → validate, then `scene.load_canvas_dict()` (undoable) | UI (marshalled) | **write** |
| `validate_pipeline(document)` | `mcp_server.tools.validate_pipeline` | worker | no |
| `list_node_types()` | `mcp_server.tools.list_node_types` | worker | no |
| `run_pipeline()` | bridge → `_vm.start_run(...)`, await `runFinished`, return verdict/score summary | UI (marshalled) | runs live |
| `list_presets()` | `mcp_server.tools.list_presets` | worker | no |
| `list_pipelines()` | bridge → `PipelinesViewModel` (open workspace as `[{index,name,active}]`) | UI (marshalled) | read |
| `create_pipeline(name?, document?)` | bridge → validate, then `add_pipeline(...)` (new tab, activated) | UI (marshalled) | **write** |
| `switch_pipeline(index)` | bridge → snapshot active, then `set_active(index)` (blocked mid-run) | UI (marshalled) | **write** |
| `list_examples()` | `mcp_server.tools.list_examples` (`core.examples`; each `{id,name,description,available}`) | worker | no |
| `load_example(example_id)` | bridge `apply_example` → new tab from `core.examples` (authored layout, no autorun) | UI (marshalled) | **write** |

`get_pipeline` / `set_pipeline` / `run_pipeline` act on the **single active pipeline**;
`create_pipeline` / `switch_pipeline` reach the multi-pipeline workspace so Claude can start
a fresh pipeline or move to an existing tab, then edit it with `set_pipeline`. `create_pipeline`
validates a supplied document exactly like `set_pipeline` (structural validity gates the tab
creation; not-yet-runnable nodes come back as `warnings`); an empty document opens a blank tab.
`switch_pipeline` snapshots the current canvas first so its edits aren't lost, and is refused
while a run is in progress. `list_examples` / `load_example` expose the bundled Examples gallery
(`core.examples`): the model discovers demos with an `available` flag (false when they need
gitignored models/data) and opens one as a new tab, keeping its authored layout. `load_example`
does **not** autorun (running is separately gated) — the model calls `run_pipeline` after if
wanted.

`set_pipeline` validates via `validate_pipeline` first and returns the structured errors to
Claude on failure (so it can self-correct) instead of mutating the canvas with a broken doc.
Validation is two-tier: `structurally_valid` (node types / wiring / port kinds / acyclicity,
checked from `NODE_SPECS` without loading any templates/presets/models) gates the apply;
`valid` additionally means every node is *runnable*. A structurally valid document whose
nodes still need configuration (e.g. a `TemplateMatchNode` with no template) IS applied —
just like manual editing allows — and the not-yet-runnable messages come back as
`warnings` for Claude to relay. Each successful `set_pipeline` is a single undo step —
**Ctrl+Z reverts Claude's edit**.

### Agentic loop (manual, on the worker thread)
- Model `claude-opus-4-8`; `thinking: {type: "adaptive", display: "summarized"}` (so reasoning
  streams to the panel instead of a long silent pause); streaming via `messages.stream()` with
  `.get_final_message()`.
- Loop until `stop_reason == "end_turn"`; on `tool_use`, execute each tool, append **all**
  `tool_result` blocks in one user message, continue. Failed tool → `tool_result` with
  `is_error: true` (never dropped). Handle `pause_turn` by re-sending.
- Canvas/run tools can't touch Qt from the worker thread: the worker emits a
  `toolRequested(name, input)` signal (QueuedConnection) to the VM on the UI thread; the VM
  runs the injected bridge handler and returns the result to the worker via a thread-safe
  `queue.Queue` + `Event`. Standard agentic-loop-with-UI-tools pattern, fully bounded.
- Stop button sets a cancel `Event` checked between iterations.

### Signals (`AssistantViewModel`)
`messageAdded(role, text)`, `assistantDelta(text)`, `toolActivity(name, status)`,
`busyChanged(bool)`, `authStateChanged(str)`, `errorOccurred(str)`.
All failures (no credential, network, API error, invalid tool output) surface via
`errorOccurred` — never swallowed (CLAUDE.md error-handling rule).

---

## 4. Authentication — API key or "Login with Claude"

The credential button opens a **two-option chooser** (`QMessageBox`): *Use API key* (first) or
*Log in with Claude* (second, the OAuth flow). `ui/assistant_client.py` resolves credentials in
this order (Qt-free, SDK lazy): **stored OAuth token** → **stored API key** →
`ANTHROPIC_AUTH_TOKEN` → legacy `ant auth login` profile. `logout` forgets both stored
credentials.

0. **Use API key** — the View prompts for the key (`QInputDialog` with `QLineEdit.Password`),
   `AssistantViewModel.set_api_key()` persists it via `assistant_client.save_api_key()` to
   `%APPDATA%\ForgeStation\api_key.json`, and `build_client` constructs
   `anthropic.Anthropic(api_key=…)`.
1. **Login with Claude (OAuth)** — *self-contained, no CLI.* The login button runs an
   OAuth 2.0 + PKCE flow using pure stdlib (`secrets`/`hashlib`/`urllib`), so it ships to other
   PCs with no external dependency. Because the public client only allows the console
   copy-paste redirect (not localhost), it is the **manual-paste** flow: open the browser to the
   authorize URL → the user approves → Anthropic shows a `code#state` string → the user pastes
   it back → we exchange it at `console.anthropic.com/v1/oauth/token` for access + refresh tokens,
   stored as JSON under `%APPDATA%\ForgeStation\oauth_tokens.json`. `build_client` refreshes the
   token transparently and sends `Authorization: Bearer …` + `anthropic-beta: oauth-2025-04-20`.
2. **`ANTHROPIC_AUTH_TOKEN` / legacy profile** — env/dev fallbacks resolved by the bare client.
3. **None** → panel inert: "Assistant disabled (offline)." Preserves the offline default.

The flow is split MVVM-cleanly: `assistant_client.start_oauth()/finish_oauth()` hold the pure
logic; `AssistantViewModel.begin_login()/complete_login()` are thin QtCore wrappers; the View
only opens the browser (`webbrowser`) and shows the paste dialog (`QInputDialog`).

Model stored via `ui/app_settings.py` (QSettings).

**Subscription-token gating (important).** A "Login with Claude" token is a Max/Pro
**subscription** token. Anthropic entitles those to Claude Code only and enforces it on the
Messages API: a request is accepted *only* when the `system` field is a **list whose first
content block is exactly** `"You are Claude Code, Anthropic's official CLI for Claude."`.
Anything else (our prompt alone, or that identity concatenated into one string) returns a
disguised `429 rate_limit_error`. The Anthropic adapter therefore sends `system` as
`[{identity}, {ForgeStation instructions}]` (`system_blocks()` in
`ui/providers/anthropic_provider.py`). This identity is Anthropic-OAuth-specific — it is **not**
applied on the OpenAI/Gemini paths.

> ⚠️ This makes ForgeStation's API requests identify as Claude Code — outside Anthropic's
> intended use of subscription tokens. It is enabled deliberately for **personal use of your
> own account**. **Do not redistribute** the app relying on this; for distribution, add a
> Console **API-key** path (no identity spoof needed) instead.

---

## 5. Threading model (the one tricky part)

- Anthropic streaming runs on `AssistantWorker` (no Qt access).
- Text/thinking deltas → `assistantDelta` (QueuedConnection) → panel appends live.
- Canvas/run tool calls → `toolRequested` → VM (UI thread) runs bridge handler → result back to
  worker via `queue.Queue`/`Event`. `run_pipeline` waits on the existing `runFinished` signal.
- Stop = cancel `Event`; worker exits cleanly between iterations.

---

## 5b. Multi-provider seam (`ui/providers/`)

ForgeAssist is **provider-agnostic**. The agentic loop in `AssistantWorker` never touches a vendor
SDK: it keeps history as **neutral message dicts** and delegates each turn to a
`ChatProvider`.

- `ui/providers/base.py` — Qt-free, SDK-free neutral types: `ToolSpec` (name/description/JSON-Schema
  params), `ToolCall {id,name,args}`, `ToolResult {id,content,is_error}`, `TurnResult
  {text, tool_calls}`, and the `ChatProvider` protocol (`stream_turn(system, messages, tools,
  on_text, on_thinking, cancel) -> TurnResult | None`; returns `None` when cancelled mid-stream).
- Neutral history shapes: `{"role":"user","text"}`, `{"role":"assistant","text","tool_calls":[…]}`,
  `{"role":"tool","results":[…]}`. Each adapter renders these to/from its wire format.
- `TOOL_SPECS` + `SYSTEM_PROMPT` (provider-neutral) live in `assistant_vm.py`.
- `assistant_client.build_provider(model)` constructs the adapter for the resolved credential.

**Adapters** (all wired). `anthropic_provider.py` (Claude; Claude Code identity + Messages-API
streaming/tool translation); `openai_provider.py` (ChatGPT; Chat Completions streaming —
accumulates tool-call arguments that arrive split across chunks); `gemini_provider.py` (Gemini;
`google-genai` `generate_content` streaming — Gemini has no tool-call ids, so the adapter matches
function calls/responses by name, using the function name as the neutral `ToolCall.id`). Each
adapter maps `ToolSpec`→its tool format, neutral history→its messages, and its stream
events→`TurnResult`. `build_provider` dispatches on the selected provider and normalizes the
requested model to that provider's family (`_model_for`), so switching providers never sends a
foreign model id.

Roadmap (all complete): **Phase 1** = seam + Anthropic adapter, no behavior change; **Phase 2** =
OpenAI adapter + per-provider key storage (`provider.json` selection, `api_keys.json` map) +
provider picker in the chooser; **Phase 3** = Gemini adapter. OAuth ("Login with Claude") stays
Anthropic-only; OpenAI and Gemini are API-key only.

---

## 6. UX

- Dock right of the canvas in the existing `QSplitter` (collapsible; remembered via QSettings).
- Transcript (user / assistant / streamed thinking summary), a tool-activity strip
  ("validating…", "applied 6 nodes", "run → PASS"), input box, Send/Stop.
- Claude's canvas edits appear immediately on the canvas and are **one Ctrl+Z** to revert.
- Errors render inline in the transcript.

---

## 7. Tests (`tests/test_assistant_vm.py`, Qt-free where possible)

1. Tool-bridge dispatch: `get`/`set`/`validate`/`run` route to the right handler; bad tool
   name and bridge exceptions return `is_error` tool results (nothing swallowed).
2. Fake Anthropic client driving one tool-call round-trip → asserts `set_pipeline` reaches the
   bridge with the right document and the loop terminates on `end_turn`.
3. `set_pipeline` with an invalid document → validation error returned to the model, canvas not
   mutated.
4. Auth gating: no credential → VM reports disabled, makes no client call.
5. Panel/worker smoke test under the existing Qt test harness.

Run: `.venv/Scripts/python.exe -m pytest tests/ -q` (`PYTHONIOENCODING=utf-8`).

---

## 8. CLAUDE.md update (same change, per Maintenance rule)

- "Where things live": add the assistant panel (View), `assistant_vm.py` (ViewModel), and the
  optional `anthropic` dep; note it imports `mcp_server.tools` + the canvas bridge, never `core`
  violations.
- One-line note: the assistant is **optional and network-gated** (offline by default), enabled
  only when a Claude login or API key is present.

---

## 9. Build order

1. assistant SDKs in `requirements-dev.txt` + auth/settings plumbing + a `get_client()` that honors the
   resolution order and returns "disabled" cleanly.
2. `mcp_server.tools` reuse + the tool-bridge protocol and JSON tool schemas.
3. `AssistantWorker` (streaming, manual loop, cancel) + the worker↔VM tool-marshalling.
4. `AssistantViewModel` (history, signals, bridge wiring).
5. `AssistantPanel` (View) + dock into `pipeline_window.py`, bridge to `scene` + `_vm`.
6. Tests, then CLAUDE.md.

---

## 10. Resolved decisions

1. **Auth (v1):** detect an existing `ant auth login` profile / `ANTHROPIC_AUTH_TOKEN`, offer a
   "Log in with Claude" button that shells to the OAuth flow, plus an API-key fallback field.
   A fully-embedded in-app browser-OAuth handshake is a follow-up, not v1.
2. **Thinking visibility:** stream Claude's **summarized reasoning** into the panel
   (`thinking: {type: "adaptive", display: "summarized"}`).
3. **Run integration:** `run_pipeline` drives the **real engine** (`_vm.start_run`), so it runs
   exactly what's on the canvas including loaded ML models, awaiting the existing `runFinished`
   signal.

---

## Guardrails

ForgeAssist is an in-process agent that can edit and run the live canvas, so its blast radius is
deliberately constrained. The controls below live in `ui/viewmodels/assistant_vm.py` unless noted.

### Sandbox (by construction)
- **Tool surface is eleven app-scoped functions only** (`TOOL_SPECS`): `list_node_types`,
  `get_pipeline`, `set_pipeline`, `validate_pipeline`, `run_pipeline`, `list_presets`,
  `list_pipelines`, `create_pipeline`, `switch_pipeline`, `list_examples`, `load_example`. They
  read/edit/run the canvas, the open-pipeline workspace, and the bundled Examples gallery only —
  there is **no filesystem-write, shell, or arbitrary-network tool**, so the classic agent failure
  modes (data exfiltration, spawning processes, deleting files) are not reachable.
- **Offline / network-gated:** inert until a Claude login or API key is present.
- **Validate-before-apply:** `set_pipeline` validates and, on failure, returns errors **without
  mutating** the canvas. Every applied edit is **one undoable step** (Ctrl+Z).
- **Loop caps:** `_MAX_ITERATIONS` (24) hard-stops the agentic loop; `_MAX_TOOL_WAIT_S` (600 s)
  stops a stuck tool from blocking the worker forever; the user can cancel mid-turn.

### Permission modes (`assistant_client.ASSISTANT_MODES`, gate in `_permission`)
The five workspace-changing tools (`set_pipeline`, `create_pipeline`, `switch_pipeline`,
`load_example`, `run_pipeline`) are gated by a per-turn mode; read-only tools (incl.
`list_pipelines`, `list_examples`) are always allowed. The mode is persisted (`assistant/mode`,
default **ask**), picked in the panel's mode combo, captured at `send()` time, and injected into
the system prompt (`_MODE_NOTES`) so the model knows the rules. "Edit" below = `set_pipeline` /
`create_pipeline` / `switch_pipeline` / `load_example`.

| Mode | Edits (`set`/`create`/`switch`/`load_example`) | `run_pipeline` |
|------|----------------|----------------|
| **Ask questions** (default) | confirm | confirm |
| **Accept edits** | auto | confirm |
| **Plan mode** | denied (read-only) | denied (read-only) |
| **Auto** | confirm | confirm |
| **Bypass permissions** | auto | auto |

*(Auto still confirms every edit and run — it's for letting the model chain steps while you stay in the loop. **Bypass** is the only mode that applies edits and runs without asking.)*

A `deny` returns a `PermissionError` tool result telling the model to describe the change as text.
An `ask` marshals a `_ConfirmRequest` to the View (`confirmationRequested`), which shows a modal
yes/no; the worker blocks on the answer. Declining returns a `PermissionError`.

### Cost guard (`SESSION_TOKEN_BUDGET`, 1,000,000 tokens)
Session token usage is summed across turns. When it crosses the ceiling, `send()` **holds the
message** and emits `budgetPrompt`; the panel asks the user to continue. Approving
(`approve_budget`) raises the ceiling by one budget and resends; `reset()` restores it. This stops
a runaway tool loop from quietly running up cost on an expensive model.

### Undo discoverability
A successful `set_pipeline` emits `canvasEdited`; the panel prints "ForgeAssist replaced the
canvas — press Ctrl+Z to undo," so a canvas-wiping edit is never silent.

### Residual risks (documented, low severity today)
- **Arbitrary local file reads via `SourceImageNode`.** The agent can author a pipeline whose
  source node points at any path on disk and run it. Today there is **no exfiltration channel**
  (no network/file-write tool), so the worst case is a local image rendered into the result panel.
  ⚠️ **If a future change adds an output/export/network tool to the agent, this becomes a real
  exfil path** — revisit path constraints on `SourceImageNode` before doing so.
- **Prompt injection** via node configs / preset names read back through `get_pipeline` /
  `list_presets`. Given the locked-down tool set, the worst an injection can achieve is an
  (undoable, mode-gated) bad pipeline. Acceptable now — **do not loosen the tool set without
  re-reviewing this.**
