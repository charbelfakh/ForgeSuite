"""Main pipeline workspace (single ForgeStation UI)."""

from __future__ import annotations

import json
import logging
import os
from typing import Callable

from PySide6.QtCore import Qt
from PySide6.QtGui import QKeySequence, QShortcut
from PySide6.QtWidgets import (
    QFileDialog,
    QHBoxLayout,
    QLabel,
    QMessageBox,
    QProgressBar,
    QPushButton,
    QSplitter,
    QVBoxLayout,
    QWidget,
)

from core import USE_DUMMY, NormRect
from core.caliper_zones import is_caliper_node_type, norm_rect_to_scan_band
from core.pipeline.graph import PipelineGraphError
from core.pipeline.serialization import PIPELINE_VERSION, document_from_dict
from core.tools.base import ToolLoadContext
from core.tools.registry import ANOMALY_DETECTION_TOOL, get_tool, resolve_tool_name
from ui.pipeline.canvas import NodeGraphicsItem, NodePalette, PipelineCanvasScene, PipelineCanvasView
from ui.pipeline.node_properties import open_node_properties
from ui.pipeline.output_panel import PipelineOutputPanel
from ui.pipeline.caliper_picker_dialog import open_caliper_zone_picker
from ui.pipeline.roi_picker_dialog import open_roi_picker
from ui.viewmodels.pipeline_result import PipelineResultView
from ui.viewmodels.pipeline_vm import (
    NodeRunStateUpdate,
    PipelineRunRequest,
    PipelineViewModel,
    ToolInferenceSnapshot,
)
from ui.theme import TEXT_MUTED
from ui.widgets import ResultLabel

LOG = logging.getLogger("forgestation")


class PipelineWindow(QWidget):
    def __init__(
        self,
        *,
        status_callback: Callable[[str], None],
        view_model: PipelineViewModel | None = None,
    ):
        super().__init__()
        self._status_callback = status_callback
        self._vm = view_model or PipelineViewModel(self)
        self._open_dialogs: dict[str, QWidget] = {}

        root = QVBoxLayout(self)

        header = QHBoxLayout()
        self.lbl_hint = QLabel("Drag modules from the palette. Double-click to configure.")
        header.addWidget(self.lbl_hint, stretch=1)
        self.btn_run = QPushButton("Run Pipeline")
        self.btn_save = QPushButton("Save Pipeline…")
        self.btn_load = QPushButton("Load Pipeline…")
        for btn in (self.btn_run, self.btn_save, self.btn_load):
            header.addWidget(btn)
        root.addLayout(header)

        splitter = QSplitter(Qt.Horizontal)
        palette_wrap = QWidget()
        palette_layout = QVBoxLayout(palette_wrap)
        self.palette = NodePalette()
        palette_layout.addWidget(self.palette)
        splitter.addWidget(palette_wrap)

        self.scene = PipelineCanvasScene()
        self.view = PipelineCanvasView(self.scene)

        canvas_column = QWidget()
        canvas_layout = QVBoxLayout(canvas_column)
        canvas_layout.setContentsMargins(0, 0, 0, 0)
        canvas_layout.setSpacing(0)
        canvas_splitter = QSplitter(Qt.Vertical)
        canvas_splitter.addWidget(self.view)
        self.output_panel = PipelineOutputPanel()
        canvas_splitter.addWidget(self.output_panel)
        canvas_splitter.setStretchFactor(0, 1)
        canvas_splitter.setStretchFactor(1, 0)
        canvas_splitter.setSizes([520, 180])
        canvas_layout.addWidget(canvas_splitter)
        splitter.addWidget(canvas_column)

        side = QWidget()
        side.setMinimumWidth(280)
        side_layout = QVBoxLayout(side)
        self._result_title = QLabel("Result")
        side_layout.addWidget(self._result_title)
        self.lbl_result = ResultLabel()
        side_layout.addWidget(self.lbl_result, stretch=1)
        self._lbl_detection_rows = QLabel("")
        self._lbl_detection_rows.setWordWrap(True)
        self._lbl_detection_rows.setStyleSheet(f"color: {TEXT_MUTED}; font-size: 11px;")
        side_layout.addWidget(self._lbl_detection_rows)
        self._lbl_total_runtime = QLabel("")
        self._lbl_total_runtime.setStyleSheet(f"color: {TEXT_MUTED}; font-size: 11px;")
        side_layout.addWidget(self._lbl_total_runtime)
        splitter.addWidget(side)
        splitter.setStretchFactor(1, 1)
        root.addWidget(splitter, stretch=1)

        self._output_log_handler = self.output_panel.attach_log_handler()

        self.progress = QProgressBar()
        self.progress.setMaximumWidth(220)
        self.progress.hide()
        root.addWidget(self.progress)

        self.btn_run.clicked.connect(self.on_run_pipeline)
        self.btn_save.clicked.connect(self.on_save_pipeline)
        self.btn_load.clicked.connect(self.on_load_pipeline)
        self.scene.connection_rejected.connect(
            lambda msg: self._warning(f"Connection rejected: {msg}")
        )
        self.scene.node_added.connect(self._wire_node)
        self.scene.selectionChanged.connect(self._on_scene_selection)

        delete_shortcut = QShortcut(QKeySequence.Delete, self.view)
        delete_shortcut.setContext(Qt.WidgetWithChildrenShortcut)
        delete_shortcut.activated.connect(self.scene.delete_selected)
        backspace_shortcut = QShortcut(QKeySequence.Backspace, self.view)
        backspace_shortcut.setContext(Qt.WidgetWithChildrenShortcut)
        backspace_shortcut.activated.connect(self.scene.delete_selected)
        copy_shortcut = QShortcut(QKeySequence.Copy, self.view)
        copy_shortcut.activated.connect(self.scene.copy_selected)
        paste_shortcut = QShortcut(QKeySequence.Paste, self.view)
        paste_shortcut.activated.connect(self.scene.paste_clipboard)

        self._bind_view_model()

    @property
    def view_model(self) -> PipelineViewModel:
        return self._vm

    def _bind_view_model(self) -> None:
        vm = self._vm
        vm.outputMessage.connect(self._status)
        vm.warningMessage.connect(self._warning)
        vm.errorMessage.connect(self._on_vm_error)
        vm.runStarted.connect(self._on_vm_run_started)
        vm.runUiIdle.connect(self._on_vm_run_ui_idle)
        vm.runProgress.connect(self._on_vm_run_progress)
        vm.levelStarted.connect(self._on_vm_level_started)
        vm.nodeTimingUpdated.connect(self._on_vm_node_timing_updated)
        vm.totalRuntimeUpdated.connect(self._on_vm_total_runtime_updated)
        vm.nodeStateChanged.connect(self._on_vm_node_state_changed)
        vm.resultChanged.connect(self._apply_result_view)
        vm.runFailed.connect(self._on_vm_run_failed_dialog)
        vm.runFinished.connect(self._on_vm_run_finished)
        vm.toolLoadStarted.connect(self._on_tool_load_started)
        vm.toolLoaded.connect(self._on_tool_loaded)
        vm.toolLoadFailed.connect(self._on_tool_load_failed)
        vm.forgeVisionInvalidated.connect(self._on_forgevision_invalidated)

    def _status(self, message: str) -> None:
        self._status_callback(message)
        self.output_panel.append_output(message)

    def _warning(self, message: str) -> None:
        self._status_callback(message)
        self.output_panel.append_warning(message)

    def _error(self, message: str) -> None:
        self._status_callback(message)
        self.output_panel.append_error(message)

    def _on_vm_error(self, message: str) -> None:
        self._error(message)
        if message.startswith("Source image — "):
            QMessageBox.critical(self, "Source image", message.split(" — ", 1)[-1])
        elif message.startswith("Pipeline invalid — "):
            QMessageBox.critical(self, "Pipeline invalid", message.split(" — ", 1)[-1])
        elif message.startswith("No source — "):
            QMessageBox.information(self, "No source", message.split(" — ", 1)[-1])

    def _on_vm_run_failed_dialog(self, message: str) -> None:
        QMessageBox.critical(self, "Pipeline run failed", message)

    def _wire_node(self, node: NodeGraphicsItem):
        node.properties_requested.connect(lambda n=node: self._open_node_properties(n))
        node.run_requested.connect(lambda nid=node.node_id: self.on_run_to_node(nid))
        node.run_stop_requested.connect(self.on_stop_pipeline_run)

    def _open_node_properties(self, node: NodeGraphicsItem):
        key = f"node:{node.node_id}"
        existing = self._open_dialogs.get(key)
        if existing is not None:
            existing.raise_()
            existing.activateWindow()
            return
        dialog = open_node_properties(
            node,
            on_load_tool=self._start_tool_load,
            on_pick_roi=self._start_roi_pick,
            on_pick_caliper_zone=self._start_caliper_zone_pick,
            parent=self,
        )
        dialog.finished.connect(lambda: self._open_dialogs.pop(key, None))
        self._open_dialogs[key] = dialog
        dialog.show()

    def _start_roi_pick(self, node_id: str):
        node = self.scene.get_node(node_id)
        if node is None or node.node_type != "CropRoiNode":
            return
        try:
            source_nodes = [
                (item.node_id, item.config)
                for item in self.scene.node_items()
                if item.node_type == "SourceImageNode"
            ]
            source_images = self._vm.resolve_source_images(source_nodes)
            nodes, edges = self.scene.to_document()
            image = self._vm.crop_source_image(node_id, nodes, edges, source_images)
        except (PipelineGraphError, ValueError) as exc:
            QMessageBox.information(self, "Crop ROI", str(exc))
            return

        def apply_roi(roi: NormRect):
            node.apply_roi(roi)
            self._status(f"Crop ROI set on {node_id}")

        dialog = open_roi_picker(
            image,
            initial=NormRect(
                float(node.config.get("x", 0.1)),
                float(node.config.get("y", 0.1)),
                float(node.config.get("width", 0.6)),
                float(node.config.get("height", 0.6)),
            ),
            on_apply=apply_roi,
            parent=self,
        )
        dialog.show()

    def _start_caliper_zone_pick(self, node_id: str, region: str = "scan"):
        node = self.scene.get_node(node_id)
        if node is None or not is_caliper_node_type(node.node_type):
            return
        try:
            nodes, edges = self.scene.to_document()
            image = self._vm.caliper_picker_image(node_id, nodes, edges)
        except (PipelineGraphError, ValueError) as exc:
            QMessageBox.information(self, "Caliper zone", str(exc))
            return

        height, width = image.shape[:2]

        def apply_zone(roi: NormRect) -> None:
            band = norm_rect_to_scan_band(roi, width, height)
            node.apply_caliper_scan_band(
                {
                    "x1": band.x1,
                    "y1": band.y1,
                    "x2": band.x2,
                    "y2": band.y2,
                    "band_width": band.band_width,
                },
                region=region,
            )
            self._status(f"Caliper zone set on {node_id}")
            self._refresh_result_panel_for_selection(node)

        dialog = open_caliper_zone_picker(
            image,
            node_type=node.node_type,
            config=dict(node.config),
            region=region,
            on_apply=apply_zone,
            parent=self,
        )
        dialog.show()

    def _start_tool_load(self, node_id: str, tool_name: str, preset: str):
        node = self.scene.get_node(node_id)
        if node is None:
            return
        node.config["tool"] = tool_name
        node.config["preset"] = preset
        self._vm.request_tool_load(node_id, tool_name, preset)

    def _on_tool_load_started(self, node_id: str, tool_name: str, preset: str) -> None:
        node = self.scene.get_node(node_id)
        if node is None:
            return
        node.config["tool"] = tool_name
        node.config["preset"] = preset
        node.set_load_state("loading")

    def _on_tool_loaded(
        self, node_id: str, tool_name: str, preset: str, loaded
    ) -> None:
        node = self.scene.get_node(node_id)
        if node is None:
            return
        node.config["tool"] = tool_name
        node.config["preset"] = preset
        node.set_loaded_tool(loaded)
        node.refresh_summary()

    def _on_tool_load_failed(
        self, node_id: str, tool_name: str, preset: str, msg: str
    ) -> None:
        node = self.scene.get_node(node_id)
        if node is None:
            return
        node.config["tool"] = tool_name
        node.config["preset"] = preset
        node.set_loaded_tool(None, failed=True)
        node.refresh_summary()
        QMessageBox.warning(self, "Tool load failed", msg)

    def _on_forgevision_invalidated(self) -> None:
        for node in self.scene.node_items():
            if node.node_type != "ToolInferenceNode":
                continue
            if resolve_tool_name(str(node.config.get("tool", ""))) != ANOMALY_DETECTION_TOOL:
                continue
            node.set_loaded_tool(None)
            node.set_load_state("not_loaded")
            node.refresh_summary()

    def invalidate_forgevision_models(self) -> None:
        """Drop cached ForgeVision loads after the Models tab changes."""
        self._vm.invalidate_forgevision_models()

    def invalidate_forgevision_preset(self, preset: str) -> None:
        """Backward-compatible alias — clears all ForgeVision cache entries."""
        self._vm.invalidate_forgevision_preset(preset)

    def _build_run_request(self, target_node_id: str | None) -> PipelineRunRequest:
        nodes, edges = self.scene.to_document()
        tool_nodes: list[ToolInferenceSnapshot] = []
        for node in self.scene.node_items():
            if node.node_type != "ToolInferenceNode":
                continue
            tool_nodes.append(
                ToolInferenceSnapshot(
                    node_id=node.node_id,
                    tool=str(node.config.get("tool", "")),
                    preset=str(node.config.get("preset", "")),
                    load_state=node.load_state,
                    loaded_tool=node.loaded_tool,
                )
            )
        return PipelineRunRequest(
            nodes=nodes,
            edges=edges,
            has_source_node=any(
                item.node_type == "SourceImageNode" for item in self.scene.node_items()
            ),
            tool_nodes=tool_nodes,
            target_node_id=target_node_id,
            known_node_ids={item.node_id for item in self.scene.node_items()},
        )

    def on_run_pipeline(self):
        self._start_pipeline_run(target_node_id=None)

    def on_run_to_node(self, target_node_id: str):
        self._start_pipeline_run(target_node_id=target_node_id)

    def on_stop_pipeline_run(self):
        self._vm.stop_run()

    def _start_pipeline_run(self, *, target_node_id: str | None):
        if target_node_id is not None and self.scene.get_node(target_node_id) is None:
            self._warning(f"Unknown node {target_node_id!r}.")
            QMessageBox.warning(self, "Run", f"Unknown node {target_node_id!r}.")
            return

        request = self._build_run_request(target_node_id)
        self._vm.start_run(request)

    def _on_vm_run_started(self, target_node_id: str | None) -> None:
        self.scene.reset_run_states()
        self._vm.clear_result()
        self._lbl_total_runtime.clear()
        self.btn_run.setEnabled(False)
        self.progress.setRange(0, 0)
        self.progress.show()

    def _on_vm_run_finished(self, result) -> None:
        if result.cancelled:
            for node in self.scene.node_items():
                if node.run_state in {"running", "skipped"}:
                    node.set_run_state("idle")

    def _on_vm_run_progress(self, node_ids: list) -> None:
        del node_ids

    def _on_vm_node_timing_updated(self, node_id: str, last_run_ms: float) -> None:
        node = self.scene.get_node(node_id)
        if node is None:
            return
        node.set_last_run_ms(None if last_run_ms < 0.0 else last_run_ms)

    def _on_vm_total_runtime_updated(self, total_ms: float) -> None:
        if total_ms > 0.0:
            self._lbl_total_runtime.setText(
                f"Total pipeline runtime: {total_ms:.1f} ms"
            )
        else:
            self._lbl_total_runtime.clear()

    def _on_vm_run_ui_idle(self) -> None:
        self.btn_run.setEnabled(True)
        self.progress.hide()

    def _on_vm_level_started(self, node_ids: list) -> None:
        for node_id in node_ids:
            node = self.scene.get_node(node_id)
            if node is not None:
                node.set_run_state("running")

    def _on_vm_node_state_changed(self, update: NodeRunStateUpdate) -> None:
        node = self.scene.get_node(update.node_id)
        if node is None:
            return
        node.set_run_state(update.state)
        if update.last_score is not None:
            node._last_score = update.last_score
            node.refresh_summary()
        if update.last_count is not None:
            node._last_count = update.last_count
            node.refresh_summary()
        if update.last_pose_summary is not None:
            node._last_pose_summary = update.last_pose_summary
            node.refresh_summary()

    def _apply_result_view(self, view: PipelineResultView) -> None:
        if view.kind == "none":
            self._clear_result_panel()
            return
        self._result_title.setText(view.title)
        if view.kind == "heatmap" and view.heatmap is not None:
            self.lbl_result.set_heatmap(view.heatmap)
        elif view.kind == "image" and view.image is not None:
            self.lbl_result.set_image(view.image)
        elif view.kind == "blob_overlay":
            self.lbl_result.set_blob_overlay(
                view.blob_image, list(view.blobs), view.blob_count
            )
        elif view.kind == "match_overlay":
            self.lbl_result.set_match_overlay(
                view.match_image, list(view.matches), view.match_count
            )
        elif view.kind == "detection_overlay":
            self.lbl_result.set_detection_overlay(
                view.detection_image,
                list(view.detections),
                view.detection_count,
            )
            self._lbl_detection_rows.setText(view.detection_rows_text or "")
        elif view.kind == "measurement_overlay" and view.measurement is not None:
            self.lbl_result.set_measurement_overlay(
                view.measurement_image,
                view.measurement,
            )
            self._lbl_detection_rows.clear()
        elif view.kind == "text" and view.text is not None:
            self.lbl_result.set_text(view.text)
        else:
            self._clear_result_panel()

    def _clear_result_panel(self):
        self._result_title.setText("Result")
        self.lbl_result.clear_result()
        self._lbl_detection_rows.clear()
        self._lbl_total_runtime.clear()

    def _on_scene_selection(self):
        for item in self.scene.selectedItems():
            if isinstance(item, NodeGraphicsItem):
                self._refresh_result_panel_for_selection(item)
                return

    def _refresh_result_panel_for_selection(self, node: NodeGraphicsItem):
        if node.node_id in self._vm.node_outputs:
            view = self._vm.result_for_node(node.node_id)
            if view is not None:
                self._apply_result_view(view)
                return
        nodes, edges = self.scene.to_document()
        if is_caliper_node_type(node.node_type):
            view = self._vm.caliper_zone_preview(node.node_id, nodes, edges)
            if view is not None:
                self._apply_result_view(view)
                return
        self._vm.select_result(node.node_id)

    def on_save_pipeline(self):
        path, _ = QFileDialog.getSaveFileName(self, "Save pipeline", "", "Pipeline (*.json)")
        if not path:
            return
        payload = {"version": PIPELINE_VERSION, **self.scene.to_canvas_dict()}
        try:
            with open(path, "w", encoding="utf-8") as handle:
                json.dump(payload, handle, indent=2)
        except OSError as exc:
            self._error(f"Save failed — {exc}")
            QMessageBox.critical(self, "Save failed", str(exc))
            return
        self._status(f"Saved pipeline: {os.path.basename(path)}")

    def on_load_pipeline(self):
        path, _ = QFileDialog.getOpenFileName(self, "Load pipeline", "", "Pipeline (*.json)")
        if not path:
            return
        try:
            with open(path, encoding="utf-8") as handle:
                data = json.load(handle)
            if "modules" in data:
                self.scene.load_canvas_dict(data)
            else:
                doc = document_from_dict(data)
                self.scene.load_document(doc.nodes, doc.edges)
        except (OSError, json.JSONDecodeError, KeyError, TypeError, ValueError) as exc:
            self._error(f"Load failed — {exc}")
            QMessageBox.critical(self, "Load failed", str(exc))
            return
        for node in self.scene.node_items():
            self._wire_node(node)
            if node.node_type == "ToolInferenceNode" and USE_DUMMY:
                node.set_loaded_tool(get_tool("Dummy").load(ToolLoadContext.from_preset("default")))
        self._status(f"Loaded pipeline: {os.path.basename(path)}")

    def running_workers(self) -> list:
        return self._vm.running_workers()
