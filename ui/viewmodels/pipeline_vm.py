"""ViewModel for the Pipeline tab (runs, tools, results)."""

from __future__ import annotations

import json
import logging
import threading
from dataclasses import dataclass, field

import numpy as np
from PySide6.QtCore import QObject, Qt, Signal

from core import USE_DUMMY
from core.models.presets import tool_inference_label
from core.pipeline.executor import PipelineExecutionResult
from core.pipeline.graph import PipelineCycleError, PipelineGraphError
from core.pipeline.serialization import (
    PIPELINE_VERSION,
    PipelineDocument,
    SerializedEdge,
    SerializedNode,
    build_runtime_graph,
    default_node_config,
    document_from_dict,
)
from core.pipeline.source_image import load_source_from_config
from core.pipeline.topology import (
    resolve_caliper_picker_image,
    resolve_roi_picker_image,
)
from core.pipeline.types import PipelineValue
from core.template_matching import Pose, format_pose_output
from core.tools.base import LoadedTool, ToolLoadContext
from core.tools.registry import ANOMALY_DETECTION_TOOL, get_tool, resolve_tool_name
from ui.pipeline.graph_utils import filter_document_to_ancestors
from ui.viewmodels.base import BaseViewModel
from ui.viewmodels.pipeline_result import (
    PipelineResultView,
    _find_upstream_image,
    resolve_caliper_zone_preview,
    resolve_result_for_node,
    resolve_results_for_full_run,
    should_update_result_for_node,
)
from ui.workers import ModelLoadWorker, PipelineRunWorker

LOG = logging.getLogger("forgestation")


@dataclass(frozen=True)
class ToolInferenceSnapshot:
    node_id: str
    tool: str
    preset: str
    load_state: str
    loaded_tool: LoadedTool | None


@dataclass
class PipelineRunRequest:
    nodes: list[SerializedNode]
    edges: list[SerializedEdge]
    has_source_node: bool
    tool_nodes: list[ToolInferenceSnapshot]
    target_node_id: str | None = None
    known_node_ids: set[str] = field(default_factory=set)  # scene node ids for validation
    start_delay_ms: int = 0


@dataclass
class NodeRunStateUpdate:
    node_id: str
    state: str
    last_score: float | None = None
    last_count: int | None = None
    last_pose_summary: str | None = None
    last_run_ms: float | None = None


class PipelineViewModel(BaseViewModel):
    """Pipeline run orchestration, timing state, tool loading, and result state."""

    runStarted = Signal(object)
    runProgress = Signal(object)
    runFinished = Signal(object)
    runFailed = Signal(str)
    runUiIdle = Signal()
    levelStarted = Signal(list)
    nodeTimingUpdated = Signal(str, float)
    totalRuntimeUpdated = Signal(float)
    nodeStateChanged = Signal(object)
    resultSelected = Signal(str)
    resultChanged = Signal(object)
    #: Emitted after a full run with the list of end-module (terminal) result
    #: views, so the panel can stack every terminal's result at once.
    resultsChanged = Signal(object)
    statusMessage = Signal(str)
    errorOccurred = Signal(str)
    outputMessage = Signal(str)
    warningMessage = Signal(str)
    errorMessage = Signal(str)
    toolLoadStarted = Signal(str, str, str)
    toolLoaded = Signal(str, str, str, object)
    toolLoadFailed = Signal(str, str, str, str)
    forgeVisionInvalidated = Signal()

    def __init__(self, parent: QObject | None = None):
        super().__init__(parent)
        self._tool_cache: dict[tuple[str, str], LoadedTool] = {}
        self._tool_load_workers: dict[tuple[str, str], ModelLoadWorker] = {}
        self._tool_load_pending_nodes: dict[tuple[str, str], set[str]] = {}
        self._run_worker = PipelineRunWorker()
        self._run_worker.setParent(self)
        self._run_cancel_event: threading.Event | None = None
        self._run_worker_started = False
        self._connect_run_worker()
        self._last_result: PipelineExecutionResult | None = None
        self._node_outputs: dict[str, dict[str, PipelineValue]] = {}
        self._run_target_node_id: str | None = None
        self._last_nodes: list[SerializedNode] = []
        self._last_edges: list[SerializedEdge] = []
        self._node_timings: dict[str, float | None] = {}
        self._total_runtime_ms: float = 0.0
        self._selected_result_node_id: str | None = None
        self._run_sequence: int = 0
        self._has_completed_run: bool = False
        self.errorMessage.connect(self.errorOccurred.emit)
        self.outputMessage.connect(self.statusMessage.emit)

    @property
    def node_timings(self) -> dict[str, float | None]:
        return dict(self._node_timings)

    @property
    def total_runtime_ms(self) -> float:
        return self._total_runtime_ms

    @property
    def selected_result_node_id(self) -> str | None:
        return self._selected_result_node_id

    @property
    def is_running(self) -> bool:
        return self._pipeline_worker_running()

    @property
    def node_outputs(self) -> dict[str, dict[str, PipelineValue]]:
        return self._node_outputs

    @property
    def last_result(self) -> PipelineExecutionResult | None:
        return self._last_result

    def running_workers(self) -> list:
        workers = list(self._tool_load_workers.values())
        if self._run_worker.isRunning():
            workers.append(self._run_worker)
        return workers

    def resolve_source_images(
        self,
        source_nodes: list[tuple[str, dict]],
    ) -> dict[str, np.ndarray]:
        images: dict[str, np.ndarray] = {}
        for node_id, config in source_nodes:
            try:
                images[node_id] = load_source_from_config(config)
            except ValueError as exc:
                raise PipelineGraphError(
                    f"SourceImageNode {node_id!r}: {exc}"
                ) from exc
        return images

    def roi_picker_image(
        self,
        roi_node_id: str,
        nodes: list[SerializedNode],
        edges: list[SerializedEdge],
        source_images: dict[str, np.ndarray],
    ) -> np.ndarray:
        return resolve_roi_picker_image(nodes, edges, roi_node_id, source_images)

    # ── Pipeline document persistence ────────────────────────────────────────
    def save_pipeline_document(self, path: str, canvas_dict: dict) -> None:
        """Write a versioned pipeline document to *path* (raises OSError on failure)."""
        payload = {"version": PIPELINE_VERSION, **canvas_dict}
        with open(path, "w", encoding="utf-8") as handle:
            json.dump(payload, handle, indent=2)

    def read_pipeline_document(self, path: str) -> dict:
        """Read and parse a pipeline document from *path* (raises on I/O or JSON error)."""
        with open(path, encoding="utf-8") as handle:
            return json.load(handle)

    def to_canvas_dict(self, data: dict) -> dict:
        """Normalize a loaded document (canvas or document schema) to canvas shape."""
        if "modules" in data:
            return data
        doc = document_from_dict(data)
        return {
            "nodes": [
                {"id": n.id, "type": n.type, "x": n.x, "y": n.y, "config": n.config}
                for n in doc.nodes
            ],
            "edges": [
                {
                    "from_node": e.from_node,
                    "from_port": e.from_port,
                    "to_node": e.to_node,
                    "to_port": e.to_port,
                }
                for e in doc.edges
            ],
            "modules": [],
        }

    def caliper_picker_image(
        self,
        caliper_node_id: str,
        nodes: list[SerializedNode],
        edges: list[SerializedEdge],
    ) -> np.ndarray:
        # Prefer the actual image fed to this node on the last run — it reflects
        # upstream transforms (e.g. a Fixture warp) that a static resolve cannot.
        run_image = _find_upstream_image(caliper_node_id, edges, self._node_outputs)
        if run_image is not None:
            return run_image
        source_nodes = [
            (node.id, node.config)
            for node in nodes
            if node.type == "SourceImageNode"
        ]
        source_images = self.resolve_source_images(source_nodes)
        return resolve_caliper_picker_image(
            nodes, edges, caliper_node_id, source_images
        )

    def caliper_zone_preview(
        self,
        node_id: str,
        nodes: list[SerializedNode],
        edges: list[SerializedEdge],
    ) -> PipelineResultView | None:
        source_nodes = [
            (node.id, node.config)
            for node in nodes
            if node.type == "SourceImageNode"
        ]
        try:
            source_images = self.resolve_source_images(source_nodes)
        except PipelineGraphError:
            return None
        return resolve_caliper_zone_preview(
            node_id,
            nodes=nodes,
            edges=edges,
            node_outputs=self._node_outputs,
            source_images=source_images,
        )

    @property
    def run_sequence(self) -> int:
        return self._run_sequence

    def start_run(self, request: PipelineRunRequest) -> bool:
        if self._pipeline_worker_running():
            self.warningMessage.emit("Pipeline already running…")
            return False

        self._last_nodes = list(request.nodes)
        self._last_edges = list(request.edges)

        try:
            source_nodes = [
                (node.id, node.config)
                for node in request.nodes
                if node.type == "SourceImageNode"
            ]
            source_images = self.resolve_source_images(source_nodes)
        except PipelineGraphError as exc:
            self.errorMessage.emit(f"Source image — {exc}")
            return False

        if not source_images and not request.has_source_node:
            self.errorMessage.emit(
                "No source — add a Source Image node and configure a file or folder."
            )
            return False

        if request.target_node_id is not None and request.target_node_id not in request.known_node_ids:
            self.warningMessage.emit(f"Unknown node {request.target_node_id!r}.")
            return False

        try:
            doc = PipelineDocument(
                version=PIPELINE_VERSION,
                nodes=request.nodes,
                edges=request.edges,
            )
            target_node_id = request.target_node_id
            if target_node_id is not None:
                doc = filter_document_to_ancestors(doc, target_node_id)
            loaded_tools = self._collect_loaded_tools_for_doc(doc, request)
            graph = build_runtime_graph(
                doc, source_images=source_images, loaded_tools=loaded_tools
            )
            tool_reload_specs = self._tool_reload_specs_for_doc(doc) or None
        except (PipelineGraphError, PipelineCycleError, ValueError) as exc:
            self.errorMessage.emit(f"Pipeline invalid — {exc}")
            return False

        self._node_outputs.clear()
        self._node_timings.clear()
        self._total_runtime_ms = 0.0
        self._run_target_node_id = target_node_id

        self._ensure_run_worker_started()
        worker = self._run_worker
        delay_ms = request.start_delay_ms if self._has_completed_run else 0
        if delay_ms > 0:
            self.outputMessage.emit(f"Waiting {delay_ms} ms before run…")
        try:
            cancel_event = worker.submit(
                graph,
                tool_reload_specs,
                start_delay_ms=delay_ms,
            )
        except RuntimeError:
            self.warningMessage.emit("Pipeline already running…")
            return False

        self._run_cancel_event = cancel_event
        self._run_sequence += 1
        self.runStarted.emit(target_node_id)
        if target_node_id is None:
            self.outputMessage.emit("Running pipeline…")
        else:
            self.outputMessage.emit(f"Running pipeline to {target_node_id}…")
        return True

    def stop_run(self) -> None:
        worker = self._run_worker
        worker.request_cancel(self._run_cancel_event)
        self._run_cancel_event = None
        self.outputMessage.emit("Stopping pipeline…")

    def shutdown_run_worker(self, *, timeout_ms: int = 5000) -> None:
        if self._run_worker.isRunning():
            self._run_worker.shutdown(timeout_ms=timeout_ms)
        self._run_worker_started = False

    def _ensure_run_worker_started(self) -> None:
        if self._run_worker_started:
            return
        self._run_worker.start()
        self._run_worker_started = True

    def _connect_run_worker(self) -> None:
        worker = self._run_worker
        worker.level_started.connect(
            self._on_level_started,
            Qt.ConnectionType.QueuedConnection,
        )
        worker.node_finished.connect(
            self._on_node_finished,
            Qt.ConnectionType.QueuedConnection,
        )
        worker.node_failed.connect(
            self._on_node_failed,
            Qt.ConnectionType.QueuedConnection,
        )
        worker.finished_ok.connect(
            self._on_run_finished,
            Qt.ConnectionType.QueuedConnection,
        )
        worker.failed.connect(
            self._on_run_failed,
            Qt.ConnectionType.QueuedConnection,
        )
        worker.finished_ok.connect(self._on_run_finished_ui)
        worker.finished_ok.connect(self._clear_run_cancel_event)
        worker.failed.connect(self._on_run_finished_ui)
        worker.failed.connect(self._clear_run_cancel_event)

    def dummy_loaded_tool(self) -> LoadedTool:
        """Construct the stand-in Dummy tool (used in the no-ML dev/test build)."""
        return get_tool("Dummy").load(ToolLoadContext.from_preset("default"))

    def request_tool_load(self, node_id: str, tool_name: str, preset: str) -> None:
        if USE_DUMMY:
            self.toolLoaded.emit(node_id, tool_name, preset, self.dummy_loaded_tool())
            return

        key = (tool_name, preset)
        cached = self._tool_cache.get(key)
        if cached is not None:
            self.toolLoaded.emit(node_id, tool_name, preset, cached)
            self.outputMessage.emit(f"Model ready for {node_id}")
            return

        pending = self._tool_load_pending_nodes.setdefault(key, set())
        pending.add(node_id)
        self.toolLoadStarted.emit(node_id, tool_name, preset)

        worker = self._tool_load_workers.get(key)
        if worker is not None and worker.isRunning():
            self.outputMessage.emit(f"Loading {tool_inference_label(tool_name, preset)}…")
            return

        worker = ModelLoadWorker(tool_name, preset)
        worker.setParent(self)
        worker.succeeded.connect(
            lambda loaded, load_key=key, t=tool_name, p=preset: self._on_tool_loaded_shared(
                load_key, t, p, loaded
            )
        )
        worker.failed.connect(
            lambda msg, load_key=key, t=tool_name, p=preset: self._on_tool_load_failed_shared(
                load_key, t, p, msg
            )
        )
        worker.finished.connect(
            lambda load_key=key, w=worker: self._cleanup_tool_load_worker(load_key, w)
        )
        self._tool_load_workers[key] = worker
        self.outputMessage.emit(f"Loading {tool_inference_label(tool_name, preset)}…")
        worker.start()

    def invalidate_forgevision_models(self) -> None:
        ad_keys = [
            key
            for key in self._tool_cache
            if resolve_tool_name(key[0]) == ANOMALY_DETECTION_TOOL
        ]
        for key in ad_keys:
            self._tool_cache.pop(key, None)
            self._tool_load_pending_nodes.pop(key, None)
            worker = self._tool_load_workers.pop(key, None)
            if worker is not None and worker.isRunning():
                worker.wait(3000)
        self.forgeVisionInvalidated.emit()

    def invalidate_forgevision_preset(self, preset: str) -> None:
        del preset
        self.invalidate_forgevision_models()

    def result_for_node(self, node_id: str) -> PipelineResultView | None:
        if node_id not in self._node_outputs:
            return None
        return resolve_result_for_node(
            node_id,
            nodes=self._last_nodes,
            edges=self._last_edges,
            node_outputs=self._node_outputs,
        )

    def select_result(self, node_id: str) -> None:
        """Select a node whose outputs drive the result panel."""
        normalized = node_id.strip() or None
        if normalized == self._selected_result_node_id:
            return
        self._selected_result_node_id = normalized
        if normalized is not None:
            self.resultSelected.emit(normalized)
            view = self.result_for_node(normalized)
            if view is not None:
                self.resultChanged.emit(view)

    def refresh_result_after_run(self) -> None:
        target_id = self._run_target_node_id
        self._run_target_node_id = None
        if target_id is not None:
            # Single-block run: show just that node's output.
            view = resolve_result_for_node(
                target_id,
                nodes=self._last_nodes,
                edges=self._last_edges,
                node_outputs=self._node_outputs,
            )
            if view is not None:
                self._selected_result_node_id = view.source_node_id
                self.resultSelected.emit(view.source_node_id)
                self.resultChanged.emit(view)
            return
        # Full run: stack every end module (terminal node) in the result panel.
        views = resolve_results_for_full_run(
            nodes=self._last_nodes,
            edges=self._last_edges,
            node_outputs=self._node_outputs,
        )
        self._selected_result_node_id = views[0].source_node_id if views else None
        self.resultsChanged.emit(views)

    def clear_result(self) -> None:
        self._selected_result_node_id = None
        self.resultChanged.emit(
            PipelineResultView(kind="none", title="Result", source_node_id="")
        )

    def _record_node_timing(self, node_id: str, last_run_ms: float | None) -> None:
        self._node_timings[node_id] = last_run_ms
        self.nodeTimingUpdated.emit(
            node_id,
            float(last_run_ms) if last_run_ms is not None else -1.0,
        )

    def _record_total_runtime(self, total_ms: float) -> None:
        self._total_runtime_ms = total_ms
        self.totalRuntimeUpdated.emit(total_ms)

    def _collect_loaded_tools_for_doc(
        self,
        doc: PipelineDocument,
        request: PipelineRunRequest,
    ) -> dict[str, LoadedTool]:
        needed = {node.id for node in doc.nodes if node.type == "ToolInferenceNode"}
        snapshots = {item.node_id: item for item in request.tool_nodes}
        loaded: dict[str, LoadedTool] = {}
        for node_id in needed:
            snapshot = snapshots.get(node_id)
            if snapshot is None:
                raise PipelineGraphError(f"ToolInferenceNode {node_id!r} is missing from run request.")
            tool_name = snapshot.tool
            preset = snapshot.preset
            key = (tool_name, preset)

            if snapshot.load_state == "loading":
                worker = self._tool_load_workers.get(key)
                if worker is not None and worker.isRunning():
                    raise PipelineGraphError(
                        f"ToolInferenceNode {node_id!r} — model still loading, "
                        "wait for Load to finish."
                    )

            tool = snapshot.loaded_tool
            if tool is None:
                tool = self._tool_cache.get(key)
            if tool is None and snapshot.load_state == "loaded" and preset:
                try:
                    tool = get_tool(resolve_tool_name(tool_name)).load(
                        ToolLoadContext.from_preset(preset)
                    )
                except Exception as exc:
                    raise PipelineGraphError(
                        f"ToolInferenceNode {node_id!r} could not load model — {exc}"
                    ) from exc
                self._tool_cache[key] = tool
            if tool is None and USE_DUMMY:
                tool = get_tool("Dummy").load(ToolLoadContext.from_preset("default"))
            if tool is None:
                raise PipelineGraphError(
                    f"ToolInferenceNode {node_id!r} has no model — "
                    "train or activate one in the Models tab."
                )
            loaded[node_id] = tool
        return loaded

    def _tool_reload_specs_for_doc(
        self,
        doc: PipelineDocument,
    ) -> dict[str, tuple[str, str]]:
        specs: dict[str, tuple[str, str]] = {}
        for node in doc.nodes:
            if node.type != "ToolInferenceNode":
                continue
            cfg = {**default_node_config("ToolInferenceNode"), **node.config}
            tool_name = str(cfg.get("tool", ""))
            if tool_name == "Dummy" and USE_DUMMY:
                continue
            specs[node.id] = (tool_name, str(cfg.get("preset", "")))
        return specs

    def _pipeline_worker_running(self) -> bool:
        return self._run_worker.is_busy()

    def _clear_run_cancel_event(self) -> None:
        self._run_cancel_event = None

    def _on_level_started(self, node_ids: list) -> None:
        self.levelStarted.emit(node_ids)
        self.runProgress.emit(node_ids)

    def _on_node_finished(self, node_id: str, outputs: dict, last_run_ms: float | None = None) -> None:
        stored: dict[str, PipelineValue] = {}
        for port_name, value in outputs.items():
            data = value.data
            if isinstance(data, np.ndarray):
                data = np.array(data, copy=True)
            stored[port_name] = PipelineValue(value.kind, data)
        self._node_outputs[node_id] = stored

        node_type = next(
            (node.type for node in self._last_nodes if node.id == node_id),
            None,
        )
        update = NodeRunStateUpdate(
            node_id=node_id,
            state="done",
            last_run_ms=last_run_ms,
        )
        verdict = stored.get("verdict")
        if verdict is not None and getattr(verdict, "kind", None) == "verdict":
            update = NodeRunStateUpdate(
                node_id=node_id,
                state="done" if bool(verdict.data) else "failed",
                last_run_ms=last_run_ms,
            )
        elif "score" in stored and node_type == "ScoreOutputNode":
            update = NodeRunStateUpdate(
                node_id=node_id,
                state="done",
                last_score=float(stored["score"].data),
                last_run_ms=last_run_ms,
            )
        elif node_type in {"BlobDetectNode", "BlobFilterNode"} and "count" in stored:
            update = NodeRunStateUpdate(
                node_id=node_id,
                state="done",
                last_count=int(stored["count"].data),
                last_run_ms=last_run_ms,
            )
        elif node_type == "TemplateMatchNode" and "count" in stored:
            update = NodeRunStateUpdate(
                node_id=node_id,
                state="done",
                last_count=int(stored["count"].data),
                last_run_ms=last_run_ms,
            )
        elif node_type == "ObjectDetectNode" and "count" in stored:
            update = NodeRunStateUpdate(
                node_id=node_id,
                state="done",
                last_count=int(stored["count"].data),
                last_run_ms=last_run_ms,
            )
        elif node_type == "PoseOutputNode":
            pose_value = stored.get("pose")
            pose = pose_value.data if pose_value is not None else None
            if pose is not None and not isinstance(pose, Pose):
                pose = None
            summary = format_pose_output(node_id, pose)
            self.outputMessage.emit(summary)
            update = NodeRunStateUpdate(
                node_id=node_id,
                state="done",
                last_pose_summary=summary.split(" — ", 1)[-1],
                last_run_ms=last_run_ms,
            )
        self.nodeStateChanged.emit(update)
        if update.last_run_ms is not None or update.state in {"failed", "skipped"}:
            self._record_node_timing(update.node_id, update.last_run_ms)

        if should_update_result_for_node(
            node_id,
            target_node_id=self._run_target_node_id,
            edges=self._last_edges,
        ) and self._run_target_node_id is not None:
            display_id = self._run_target_node_id or node_id
            view = resolve_result_for_node(
                display_id,
                nodes=self._last_nodes,
                edges=self._last_edges,
                node_outputs=self._node_outputs,
            )
            if view is not None:
                self.resultChanged.emit(view)

    def _on_node_failed(self, node_id: str, message: str) -> None:
        self.nodeStateChanged.emit(
            NodeRunStateUpdate(node_id=node_id, state="failed", last_run_ms=None)
        )
        self.errorMessage.emit(f"Node {node_id} failed — {message}")

    def _on_run_finished(self, result: PipelineExecutionResult) -> None:
        self._last_result = result
        for node_id, last_run_ms in result.node_run_ms.items():
            self._record_node_timing(node_id, last_run_ms)
        self._record_total_runtime(result.total_last_run_ms)
        if result.cancelled:
            self.outputMessage.emit("Pipeline stopped.")
            if self._node_outputs:
                self.refresh_result_after_run()
            self.runFinished.emit(result)
            return

        self._has_completed_run = True

        for node_id in result.skipped_nodes:
            self.nodeStateChanged.emit(
                NodeRunStateUpdate(node_id=node_id, state="skipped", last_run_ms=None)
            )
        for node_id in result.failed_nodes:
            self.nodeStateChanged.emit(
                NodeRunStateUpdate(node_id=node_id, state="failed", last_run_ms=None)
            )

        leaves = result.leaf_outputs()
        summary_parts = []
        for node_id, ports in leaves.items():
            if "verdict" in ports:
                passed = bool(ports["verdict"].data)
                summary_parts.append(f"{node_id}={'PASS' if passed else 'DEFECT'}")
        summary = ", ".join(summary_parts) if summary_parts else "completed"
        extras = []
        if result.failed_nodes:
            extras.append(f"failed={sorted(result.failed_nodes)}")
        if result.skipped_nodes:
            extras.append(f"skipped={sorted(result.skipped_nodes)}")
        msg = f"Pipeline done — {summary}"
        if extras:
            msg += " (" + "; ".join(extras) + ")"
        self.outputMessage.emit(msg)
        self.refresh_result_after_run()
        self.runFinished.emit(result)

    def _on_run_failed(self, message: str) -> None:
        self._run_target_node_id = None
        self._has_completed_run = True
        self.errorMessage.emit(f"Pipeline run failed — {message}")
        self.runFailed.emit(message)

    def _on_run_finished_ui(self) -> None:
        self.runUiIdle.emit()

    def _on_tool_loaded_shared(
        self,
        key: tuple[str, str],
        tool_name: str,
        preset: str,
        loaded: LoadedTool,
    ) -> None:
        self._tool_cache[key] = loaded
        pending = self._tool_load_pending_nodes.pop(key, set())
        for node_id in pending:
            self.toolLoaded.emit(node_id, tool_name, preset, loaded)
        self.outputMessage.emit(f"Model loaded — {tool_inference_label(tool_name, preset)}")

    def _on_tool_load_failed_shared(
        self,
        key: tuple[str, str],
        tool_name: str,
        preset: str,
        msg: str,
    ) -> None:
        pending = self._tool_load_pending_nodes.pop(key, set())
        for node_id in pending:
            self.toolLoadFailed.emit(node_id, tool_name, preset, msg)
        self.warningMessage.emit(f"Tool load failed — {msg}")

    def _cleanup_tool_load_worker(self, key: tuple[str, str], worker: ModelLoadWorker) -> None:
        if self._tool_load_workers.get(key) is worker:
            self._tool_load_workers.pop(key, None)
        worker.deleteLater()
