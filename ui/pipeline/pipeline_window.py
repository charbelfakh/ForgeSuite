"""Main pipeline workspace (single ForgeStation UI)."""

from __future__ import annotations

import json
import logging
import os
from dataclasses import dataclass
from typing import Callable

from PySide6.QtCore import Qt, QTimer, Signal
from PySide6.QtGui import QKeySequence, QShortcut
from PySide6.QtWidgets import (
    QFileDialog,
    QFrame,
    QHBoxLayout,
    QLabel,
    QMenu,
    QMessageBox,
    QProgressBar,
    QPushButton,
    QSpinBox,
    QSplitter,
    QToolButton,
    QVBoxLayout,
    QWidget,
    QAbstractSpinBox,
)

from ui.app_settings import AppSettings
from core import USE_DUMMY, NormRect
from core.caliper_zones import is_caliper_node_type, norm_rect_to_scan_band
from core.pipeline.graph import PipelineGraphError
from core.pipeline.source_image import (
    advance_folder_source_index,
    auto_run_image_indices,
    resolve_source_mode,
)
from core.tools.registry import ANOMALY_DETECTION_TOOL, resolve_tool_name
from ui.pipeline.canvas import NodeGraphicsItem, NodePalette, PipelineCanvasScene, PipelineCanvasView
from ui.pipeline.live_preview import LivePreviewController
from ui.pipeline.node_properties import open_node_properties
from ui.pipeline.output_panel import PipelineOutputPanel
from ui.pipeline.caliper_picker_dialog import open_caliper_zone_picker
from ui.pipeline.color_picker_dialog import open_color_picker
from ui.pipeline.roi_picker_dialog import open_roi_picker
from ui.viewmodels.pipeline_result import (
    PipelineResultView,
    format_node_debug_text,
    verdict_banner_state,
)
from ui.viewmodels.pipeline_vm import (
    NodeRunStateUpdate,
    PipelineRunRequest,
    PipelineViewModel,
    ToolInferenceSnapshot,
)
from ui.theme import LAYOUT_GUTTER, TEXT_MUTED, TOOLBAR_BTN_HEIGHT, TOOLBAR_V_MARGIN
from ui.widgets import ResultLabel
from ui.icons import auto_run_icon, play_icon, redo_icon, stop_icon, toolbar_icon_size, undo_icon

LOG = logging.getLogger("forgestation")


@dataclass
class _AutoRunSession:
    source_node_id: str
    indices: list[int]
    next_position: int = 0


class PipelineWindow(QWidget):
    # Bubbles a help topic id (e.g. "module:BlurNode") up to the main window,
    # emitted by the palette hover card and node context menus / properties.
    help_requested = Signal(str)

    def __init__(
        self,
        *,
        status_callback: Callable[[str], None],
        view_model: PipelineViewModel | None = None,
        app_settings: AppSettings | None = None,
    ):
        super().__init__()
        self._status_callback = status_callback
        self._vm = view_model or PipelineViewModel(self)
        self._app_settings = app_settings or AppSettings()
        self._open_dialogs: dict[str, QWidget] = {}
        self._auto_run_active = False
        self._auto_run_session: _AutoRunSession | None = None
        self._auto_run_timer = QTimer(self)
        self._auto_run_timer.setSingleShot(True)
        self._auto_run_timer.timeout.connect(self._run_auto_run_step)

        root = QVBoxLayout(self)
        root.setContentsMargins(0, 0, 0, 0)
        root.setSpacing(0)

        toolbar = QWidget()
        toolbar.setObjectName("pipelineToolbar")
        toolbar_layout = QHBoxLayout(toolbar)
        toolbar_layout.setContentsMargins(
            LAYOUT_GUTTER, TOOLBAR_V_MARGIN, LAYOUT_GUTTER, TOOLBAR_V_MARGIN
        )
        toolbar_layout.setSpacing(8)
        toolbar_layout.setAlignment(Qt.AlignmentFlag.AlignVCenter)

        file_group = QWidget()
        file_group.setObjectName("pipelineFileGroup")
        file_layout = QHBoxLayout(file_group)
        file_layout.setContentsMargins(0, 0, 0, 0)
        file_layout.setSpacing(6)
        file_layout.setAlignment(Qt.AlignmentFlag.AlignVCenter)
        self.btn_save = QPushButton("Save Pipeline…")
        self.btn_save.setToolTip("Save the current pipeline to a JSON file (Ctrl+S)")
        self.btn_load = QPushButton("Load Pipeline…")
        self.btn_load.setToolTip("Load a pipeline from a JSON file (Ctrl+L)")
        self.btn_examples = QToolButton()
        self.btn_examples.setObjectName("pipelineExamplesButton")
        self.btn_examples.setText("Examples ▾")
        self.btn_examples.setPopupMode(QToolButton.ToolButtonPopupMode.InstantPopup)
        self.btn_examples.setCursor(Qt.CursorShape.PointingHandCursor)
        self.btn_examples.setToolTip("Load a ready-made demo pipeline")
        self._build_examples_menu()
        file_layout.addWidget(self.btn_save)
        file_layout.addWidget(self.btn_load)
        file_layout.addWidget(self.btn_examples)

        undo_sep = QFrame()
        undo_sep.setObjectName("pipelineToolbarSeparator")
        undo_sep.setFrameShape(QFrame.Shape.VLine)
        undo_sep.setFrameShadow(QFrame.Shadow.Plain)
        file_layout.addWidget(undo_sep)

        icon_size_undo = toolbar_icon_size()
        self.btn_undo = QToolButton()
        self.btn_undo.setObjectName("pipelineUndoButton")
        self.btn_undo.setToolButtonStyle(Qt.ToolButtonStyle.ToolButtonIconOnly)
        self.btn_undo.setIconSize(icon_size_undo)
        self.btn_undo.setFixedSize(TOOLBAR_BTN_HEIGHT, TOOLBAR_BTN_HEIGHT)
        self.btn_undo.setCursor(Qt.CursorShape.PointingHandCursor)
        self.btn_undo.setToolTip("Undo (Ctrl+Z)")
        self.btn_undo.setEnabled(False)

        self.btn_redo = QToolButton()
        self.btn_redo.setObjectName("pipelineRedoButton")
        self.btn_redo.setToolButtonStyle(Qt.ToolButtonStyle.ToolButtonIconOnly)
        self.btn_redo.setIconSize(icon_size_undo)
        self.btn_redo.setFixedSize(TOOLBAR_BTN_HEIGHT, TOOLBAR_BTN_HEIGHT)
        self.btn_redo.setCursor(Qt.CursorShape.PointingHandCursor)
        self.btn_redo.setToolTip("Redo (Ctrl+Y)")
        self.btn_redo.setEnabled(False)

        file_layout.addWidget(self.btn_undo)
        file_layout.addWidget(self.btn_redo)

        toolbar_layout.addWidget(file_group)
        toolbar_layout.addStretch()

        run_group = QWidget()
        run_group.setObjectName("pipelineRunGroup")
        run_layout = QHBoxLayout(run_group)
        run_layout.setContentsMargins(0, 0, 0, 0)
        run_layout.setSpacing(6)
        run_layout.setAlignment(Qt.AlignmentFlag.AlignVCenter)

        delay_group = QWidget()
        delay_group.setObjectName("pipelineDelayGroup")
        delay_layout = QHBoxLayout(delay_group)
        delay_layout.setContentsMargins(0, 0, 0, 0)
        delay_layout.setSpacing(6)
        delay_layout.setAlignment(Qt.AlignmentFlag.AlignVCenter)
        delay_label = QLabel("Run delay")
        delay_label.setObjectName("pipelineDelayLabel")
        delay_label.setAlignment(
            Qt.AlignmentFlag.AlignVCenter | Qt.AlignmentFlag.AlignRight
        )
        delay_label.setFixedHeight(TOOLBAR_BTN_HEIGHT)
        self.spin_run_delay = QSpinBox()
        self.spin_run_delay.setObjectName("pipelineRunDelaySpin")
        self.spin_run_delay.setRange(0, 600_000)
        self.spin_run_delay.setSingleStep(100)
        self.spin_run_delay.setSuffix(" ms")
        self.spin_run_delay.setFixedHeight(TOOLBAR_BTN_HEIGHT)
        self.spin_run_delay.setButtonSymbols(QAbstractSpinBox.ButtonSymbols.UpDownArrows)
        self.spin_run_delay.setGroupSeparatorShown(False)
        delay_edit = self.spin_run_delay.lineEdit()
        if delay_edit is not None:
            delay_edit.setObjectName("pipelineRunDelayEdit")
            delay_edit.setAlignment(Qt.AlignmentFlag.AlignRight)
            delay_edit.setFrame(False)
        self.spin_run_delay.setToolTip(
            "Pause between pipeline runs after the first completes "
            "(0 = no delay). Auto Run uses this between folder images."
        )
        self.spin_run_delay.setValue(self._app_settings.get_pipeline_run_delay_ms())
        self.spin_run_delay.valueChanged.connect(self._on_run_delay_changed)
        delay_layout.addWidget(delay_label)
        delay_layout.addWidget(self.spin_run_delay)
        run_layout.addWidget(delay_group)

        separator = QFrame()
        separator.setObjectName("pipelineToolbarSeparator")
        separator.setFrameShape(QFrame.Shape.VLine)
        separator.setFrameShadow(QFrame.Shadow.Plain)
        run_layout.addWidget(separator)

        icon_size = toolbar_icon_size()
        self.btn_run = QToolButton()
        self.btn_run.setObjectName("pipelineRunButton")
        self.btn_run.setToolButtonStyle(Qt.ToolButtonStyle.ToolButtonIconOnly)
        self.btn_run.setIconSize(icon_size)
        self.btn_run.setFixedSize(TOOLBAR_BTN_HEIGHT, TOOLBAR_BTN_HEIGHT)
        self.btn_run.setCursor(Qt.CursorShape.PointingHandCursor)
        self.btn_run.setToolTip("Run the pipeline once (F5)")
        self.btn_auto_run = QToolButton()
        self.btn_auto_run.setObjectName("pipelineAutoRunButton")
        self.btn_auto_run.setToolButtonStyle(Qt.ToolButtonStyle.ToolButtonIconOnly)
        self.btn_auto_run.setIconSize(icon_size)
        self.btn_auto_run.setFixedSize(TOOLBAR_BTN_HEIGHT, TOOLBAR_BTN_HEIGHT)
        self.btn_auto_run.setCursor(Qt.CursorShape.PointingHandCursor)
        self.btn_auto_run.setToolTip(
            "Run the full pipeline on every image in a folder source, "
            "or once for a single-file source. Uses Run delay between images."
        )
        self.btn_live = QToolButton()
        self.btn_live.setObjectName("pipelineLiveButton")
        self.btn_live.setText("● Live")
        self.btn_live.setCheckable(True)
        self.btn_live.setChecked(True)
        self.btn_live.setCursor(Qt.CursorShape.PointingHandCursor)
        self.btn_live.setToolTip(
            "Live preview: re-run automatically as you edit the pipeline"
        )
        run_layout.addWidget(self.btn_run)
        run_layout.addWidget(self.btn_auto_run)
        run_layout.addWidget(self.btn_live)

        self.progress = QProgressBar()
        self.progress.setObjectName("pipelineProgress")
        self.progress.setTextVisible(False)
        self.progress.setFixedWidth(120)
        self.progress.hide()
        run_layout.addWidget(self.progress)

        toolbar_layout.addWidget(run_group)
        root.addWidget(toolbar)

        splitter = QSplitter(Qt.Horizontal)
        palette_wrap = QWidget()
        palette_wrap.setObjectName("palettePanel")
        palette_layout = QVBoxLayout(palette_wrap)
        palette_layout.setContentsMargins(LAYOUT_GUTTER, LAYOUT_GUTTER, LAYOUT_GUTTER, LAYOUT_GUTTER)
        self.palette = NodePalette()
        self.palette.help_requested.connect(self.help_requested)
        palette_layout.addWidget(self.palette)
        splitter.addWidget(palette_wrap)

        self.scene = PipelineCanvasScene()
        self.scene.help_requested.connect(self.help_requested)
        self.view = PipelineCanvasView(self.scene)

        self._live_preview = LivePreviewController(
            self,
            run=lambda: self._start_pipeline_run(target_node_id=None),
            is_running=lambda: self._vm.is_running,
            stop=self.on_stop_pipeline_run,
            can_run=self._can_live_preview,
        )
        self.scene.document_changed.connect(self._live_preview.notify_changed)
        self.btn_live.toggled.connect(self._live_preview.set_enabled)

        canvas_column = QWidget()
        canvas_column.setObjectName("canvasColumn")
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
        side.setObjectName("resultPanel")
        side.setMinimumWidth(280)
        side_layout = QVBoxLayout(side)
        side_layout.setContentsMargins(LAYOUT_GUTTER, LAYOUT_GUTTER, LAYOUT_GUTTER, LAYOUT_GUTTER)
        side_layout.setSpacing(8)
        self._result_title = QLabel("Result")
        self._result_title.setObjectName("PaletteHeading")
        side_layout.addWidget(self._result_title)
        self._verdict_banner = QLabel("")
        self._verdict_banner.setObjectName("verdictBanner")
        self._verdict_banner.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self._verdict_banner.setVisible(False)
        side_layout.addWidget(self._verdict_banner)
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

        self.btn_run.clicked.connect(self._on_run_button_clicked)
        self.btn_auto_run.clicked.connect(self._on_auto_run_button_clicked)
        self.btn_save.clicked.connect(self.on_save_pipeline)
        self.btn_load.clicked.connect(self.on_load_pipeline)
        self.scene.connection_rejected.connect(
            lambda msg: self._warning(f"Connection rejected: {msg}")
        )
        self.scene.node_added.connect(self._wire_node)
        self.scene.node_renamed.connect(self._on_scene_node_renamed)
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
        undo_shortcut = QShortcut(QKeySequence.Undo, self)
        undo_shortcut.activated.connect(self.scene.undo)
        redo_shortcut = QShortcut(QKeySequence.Redo, self)
        redo_shortcut.activated.connect(self.scene.redo)

        save_shortcut = QShortcut(QKeySequence.Save, self)
        save_shortcut.activated.connect(self.on_save_pipeline)
        load_shortcut = QShortcut(QKeySequence("Ctrl+L"), self)
        load_shortcut.activated.connect(self.on_load_pipeline)
        run_shortcut = QShortcut(QKeySequence(Qt.Key_F5), self)
        run_shortcut.activated.connect(self._on_run_button_clicked)
        auto_run_shortcut = QShortcut(QKeySequence("Shift+F5"), self)
        auto_run_shortcut.activated.connect(self._on_auto_run_button_clicked)

        self.btn_undo.clicked.connect(self.scene.undo)
        self.btn_redo.clicked.connect(self.scene.redo)
        self.scene.undo_stack.can_undo_changed.connect(self._on_can_undo_changed)
        self.scene.undo_stack.can_redo_changed.connect(self._on_can_redo_changed)
        self._update_undo_icons()

        self._bind_view_model()
        self._update_run_controls()

    def _on_can_undo_changed(self, can: bool) -> None:
        self.btn_undo.setEnabled(can)
        self.btn_undo.setIcon(undo_icon(active=can))

    def _on_can_redo_changed(self, can: bool) -> None:
        self.btn_redo.setEnabled(can)
        self.btn_redo.setIcon(redo_icon(active=can))

    def _update_undo_icons(self) -> None:
        can_undo = self.scene.undo_stack.can_undo
        can_redo = self.scene.undo_stack.can_redo
        self.btn_undo.setIcon(undo_icon(active=can_undo))
        self.btn_undo.setEnabled(can_undo)
        self.btn_redo.setIcon(redo_icon(active=can_redo))
        self.btn_redo.setEnabled(can_redo)

    def _on_run_button_clicked(self) -> None:
        if self._vm.is_running and not self._auto_run_active:
            self.on_stop_pipeline_run()
            return
        self.on_run_pipeline()

    def _on_auto_run_button_clicked(self) -> None:
        if self._auto_run_active:
            self.on_stop_pipeline_run()
            return
        self.on_auto_run_pipeline()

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
        if self._auto_run_active:
            self._cancel_auto_run("Auto run stopped — pipeline run failed.")
        QMessageBox.critical(self, "Pipeline run failed", message)

    def _on_run_delay_changed(self, value: int) -> None:
        self._app_settings.set_pipeline_run_delay_ms(value)

    def _advance_folder_source_nodes(self) -> None:
        for node in self.scene.node_items():
            if node.node_type != "SourceImageNode":
                continue
            if advance_folder_source_index(node.config):
                node.refresh_summary()

    def _wire_node(self, node: NodeGraphicsItem):
        node.properties_requested.connect(lambda n=node: self._open_node_properties(n))
        node.run_requested.connect(lambda nid=node.node_id: self.on_run_to_node(nid))
        node.run_stop_requested.connect(self.on_stop_pipeline_run)
        self._auto_load_tool_inference_node(node)

    def _auto_load_tool_inference_node(self, node: NodeGraphicsItem) -> None:
        if node.node_type != "ToolInferenceNode":
            return
        if USE_DUMMY:
            node.set_loaded_tool(self._vm.dummy_loaded_tool())
            return
        from core.tools.registry import normalize_tool_inference_config

        normalize_tool_inference_config(node.config)
        preset = str(node.config.get("preset", "")).strip()
        if not preset:
            node.set_load_state("not_loaded")
            node.refresh_summary()
            return
        tool_name = str(node.config.get("tool", ANOMALY_DETECTION_TOOL))
        if node.load_state == "loading":
            return
        node.set_load_state("loading")
        self._start_tool_load(node.node_id, tool_name, preset)

    def _dialog_is_live(self, dialog: QWidget | None) -> bool:
        if dialog is None:
            return False
        try:
            from shiboken6 import isValid
        except ImportError:
            return True
        return isValid(dialog)

    def _purge_stale_open_dialogs(self) -> None:
        for key, dialog in list(self._open_dialogs.items()):
            if not self._dialog_is_live(dialog):
                self._open_dialogs.pop(key, None)

    def _unregister_open_dialog(self, dialog: QWidget) -> None:
        for key, value in list(self._open_dialogs.items()):
            if value is dialog:
                self._open_dialogs.pop(key, None)

    def _register_open_dialog(self, key: str, dialog: QWidget) -> None:
        self._unregister_open_dialog(dialog)
        dialog.finished.connect(lambda *_args, dlg=dialog: self._unregister_open_dialog(dlg))
        self._open_dialogs[key] = dialog

    def _rename_pipeline_node(self, node: NodeGraphicsItem, new_id: str) -> str | None:
        old_id = node.node_id
        try:
            self.scene.rename_node(node, new_id)
        except ValueError as exc:
            return str(exc)
        key = f"node:{old_id}"
        dialog = self._open_dialogs.get(key)
        if dialog is not None and self._dialog_is_live(dialog):
            self._open_dialogs.pop(key, None)
            self._open_dialogs[f"node:{node.node_id}"] = dialog
        elif dialog is not None:
            self._open_dialogs.pop(key, None)
        return None

    def _on_scene_node_renamed(self, old_id: str, new_id: str) -> None:
        if self._vm.selected_result_node_id == old_id:
            self._vm.select_result(new_id)
        if self._auto_run_session is not None and self._auto_run_session.source_node_id == old_id:
            self._auto_run_session.source_node_id = new_id

    def _open_node_properties(self, node: NodeGraphicsItem):
        self._purge_stale_open_dialogs()
        key = f"node:{node.node_id}"
        existing = self._open_dialogs.get(key)
        if existing is not None:
            if self._dialog_is_live(existing):
                existing.raise_()
                existing.activateWindow()
                return
            self._open_dialogs.pop(key, None)
        dialog = open_node_properties(
            node,
            on_load_tool=self._start_tool_load,
            on_pick_roi=self._start_roi_pick,
            on_pick_caliper_zone=self._start_caliper_zone_pick,
            on_pick_color=self._start_color_pick,
            on_capture_fixture=self._capture_fixture_reference,
            on_rename_node=lambda new_id: self._rename_pipeline_node(node, new_id),
            on_help=lambda nt=node.node_type: self.help_requested.emit(f"module:{nt}"),
            parent=self,
        )
        self._register_open_dialog(key, dialog)
        dialog.show()

    def _start_roi_pick(self, node_id: str):
        from core.roi import fixed_roi_type_for_node, is_roi_node_type

        node = self.scene.get_node(node_id)
        if node is None or not is_roi_node_type(node.node_type):
            return
        try:
            source_nodes = [
                (item.node_id, item.config)
                for item in self.scene.node_items()
                if item.node_type == "SourceImageNode"
            ]
            source_images = self._vm.resolve_source_images(source_nodes)
            nodes, edges = self.scene.to_document()
            image = self._vm.roi_picker_image(node_id, nodes, edges, source_images)
        except (PipelineGraphError, ValueError) as exc:
            QMessageBox.information(self, "ROI", str(exc))
            return

        def apply_roi(roi_config: dict):
            node.apply_roi_config(roi_config)
            self._status(f"ROI updated on {node_id}")

        dialog = open_roi_picker(
            image,
            initial_config=dict(node.config),
            fixed_roi_type=fixed_roi_type_for_node(node.node_type),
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

    def _start_color_pick(self, node_id: str, apply_band):
        """Open the color eyedropper on the image feeding *node_id*."""
        node = self.scene.get_node(node_id)
        if node is None or node.node_type not in ("ColorThresholdNode", "ColorPresenceNode"):
            return
        try:
            nodes, edges = self.scene.to_document()
            image = self._vm.caliper_picker_image(node_id, nodes, edges)
        except (PipelineGraphError, ValueError) as exc:
            QMessageBox.information(self, "Color", str(exc))
            return

        def on_apply(band: dict) -> None:
            apply_band(band)
            self._status(f"Color band sampled on {node_id}")
            self._refresh_result_panel_for_selection(node)

        dialog = open_color_picker(image, on_apply=on_apply, parent=self)
        dialog.show()

    def _capture_fixture_reference(self, node_id: str, apply_ref):
        """Capture the pose wired into a FixtureNode (from the last run) as its reference."""
        from core.fixture import reference_from_pose
        from core.template_matching import Pose

        nodes, edges = self.scene.to_document()
        pose_edge = next(
            (e for e in edges if e.to_node == node_id and e.to_port == "pose"), None
        )
        if pose_edge is None:
            QMessageBox.information(
                self, "Fixture", "Wire a pose (e.g. from Template Match) into this node first."
            )
            return
        outputs = self._vm.node_outputs.get(pose_edge.from_node, {})
        pose_value = outputs.get(pose_edge.from_port)
        if pose_value is None or not isinstance(pose_value.data, Pose):
            QMessageBox.information(
                self, "Fixture",
                "Run the pipeline first so a pose is available, then capture the reference.",
            )
            return
        reference = reference_from_pose(pose_value.data)
        apply_ref({
            "ref_x": reference.cx_norm,
            "ref_y": reference.cy_norm,
            "ref_angle_deg": reference.angle_deg,
        })
        self._status(f"Fixture reference captured on {node_id}")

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
        # The model is ready now — let a live preview that was held off re-run.
        self._live_preview.notify_changed()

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
            self._auto_load_tool_inference_node(node)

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
            start_delay_ms=int(self.spin_run_delay.value()),
        )

    def _can_live_preview(self) -> bool:
        """True when an auto re-run is safe: a configured source exists, no auto-run,
        and no tool model is still loading."""
        if self._auto_run_active:
            return False
        # Hold off while any model is loading — running now would fail validation.
        if any(
            n.node_type == "ToolInferenceNode" and n.load_state == "loading"
            for n in self.scene.node_items()
        ):
            return False
        for node in self.scene.node_items():
            if node.node_type == "SourceImageNode" and (
                str(node.config.get("image_path", "")).strip()
                or str(node.config.get("folder", "")).strip()
            ):
                return True
        return False

    def on_run_pipeline(self):
        self._cancel_auto_run(quiet=True)
        self._start_pipeline_run(target_node_id=None)

    def on_auto_run_pipeline(self):
        if self._vm.is_running or self._auto_run_active:
            return
        try:
            session = self._create_auto_run_session()
        except ValueError as exc:
            QMessageBox.information(self, "Auto Run", str(exc))
            return

        self._auto_run_session = session
        self._auto_run_active = True
        self._update_run_controls()
        total = len(session.indices)
        if total == 1:
            self._status("Auto run — 1 image")
        else:
            self._status(f"Auto run — {total} images")
        self._run_auto_run_step()

    def _create_auto_run_session(self) -> _AutoRunSession:
        sources = [
            node
            for node in self.scene.node_items()
            if node.node_type == "SourceImageNode"
        ]
        if not sources:
            raise ValueError("Add a Source Image node to the pipeline first.")
        if len(sources) > 1:
            raise ValueError(
                "Auto run uses the first Source Image node only — "
                "use one source per pipeline."
            )
        node = sources[0]
        indices = auto_run_image_indices(node.config)
        return _AutoRunSession(source_node_id=node.node_id, indices=indices)

    def _schedule_auto_run_step(self, *, delay_ms: int = 0) -> None:
        if not self._auto_run_active:
            return
        if delay_ms > 0:
            self._auto_run_timer.start(delay_ms)
        else:
            QTimer.singleShot(0, self._run_auto_run_step)

    def _run_auto_run_step(self, _busy_retry: int = 0) -> None:
        if not self._auto_run_active or self._auto_run_session is None:
            return
        session = self._auto_run_session
        if session.next_position >= len(session.indices):
            self._finish_auto_run()
            return

        image_index = session.indices[session.next_position]
        session.next_position += 1
        node = self.scene.get_node(session.source_node_id)
        if node is None:
            self._cancel_auto_run("Auto run stopped — source node missing.")
            return
        if resolve_source_mode(node.config) == "folder":
            node.config["index"] = image_index
            node.config["source_mode"] = "folder"
            node.refresh_summary()

        request = self._build_run_request(None)
        request.start_delay_ms = 0
        if self._vm.start_run(request):
            return

        session.next_position -= 1
        if (
            self._auto_run_active
            and self._vm.is_running
            and _busy_retry < 40
        ):
            QTimer.singleShot(
                50,
                lambda: self._run_auto_run_step(_busy_retry=_busy_retry + 1),
            )
            return
        if self._auto_run_active:
            self._cancel_auto_run("Auto run stopped — could not start pipeline run.")

    def _finish_auto_run(self) -> None:
        if not self._auto_run_active:
            return
        total = len(self._auto_run_session.indices) if self._auto_run_session else 0
        self._auto_run_session = None
        self._auto_run_active = False
        self._auto_run_timer.stop()
        self._update_run_controls()
        self._status(f"Auto run complete — {total} image(s)")

    def _cancel_auto_run(self, message: str = "", *, quiet: bool = False) -> None:
        if not self._auto_run_active and self._auto_run_session is None:
            return
        self._auto_run_session = None
        self._auto_run_active = False
        self._auto_run_timer.stop()
        self._update_run_controls()
        if message and not quiet:
            self._status(message)

    def _update_run_controls(self) -> None:
        running = self._vm.is_running
        run_stop_mode = running and not self._auto_run_active
        auto_stop_mode = self._auto_run_active

        self.btn_run.setProperty("stopMode", run_stop_mode)
        self.btn_auto_run.setProperty("stopMode", auto_stop_mode)
        self.btn_run.setIcon(
            stop_icon() if run_stop_mode else play_icon(active=not self._auto_run_active)
        )
        self.btn_auto_run.setIcon(
            stop_icon() if auto_stop_mode else auto_run_icon(active=not running)
        )
        self.btn_run.setToolTip(
            "Stop the pipeline run (F5)" if run_stop_mode else "Run the pipeline once (F5)"
        )
        if auto_stop_mode:
            auto_tip = "Stop auto run (Shift+F5)"
        else:
            auto_tip = (
                "Run the full pipeline on every image in a folder source, "
                "or once for a single-file source. Uses Run delay between images. "
                "(Shift+F5)"
            )
        self.btn_auto_run.setToolTip(auto_tip)

        self.btn_run.setEnabled(run_stop_mode or not running)
        self.btn_auto_run.setEnabled(auto_stop_mode or (not running and not self._auto_run_active))

        for button in (self.btn_run, self.btn_auto_run):
            button.style().unpolish(button)
            button.style().polish(button)

    def on_run_to_node(self, target_node_id: str):
        self._cancel_auto_run(quiet=True)
        self._start_pipeline_run(target_node_id=target_node_id)

    def on_stop_pipeline_run(self):
        if self._auto_run_active:
            self._cancel_auto_run("Auto run stopped.")
        if self._vm.is_running:
            self._vm.stop_run()

    def _start_pipeline_run(self, *, target_node_id: str | None):
        if target_node_id is not None and self.scene.get_node(target_node_id) is None:
            self._warning(f"Unknown node {target_node_id!r}.")
            QMessageBox.warning(self, "Run", f"Unknown node {target_node_id!r}.")
            return

        if (
            self._vm.run_sequence > 0
            and target_node_id is None
            and not self._auto_run_active
        ):
            self._advance_folder_source_nodes()

        request = self._build_run_request(target_node_id)
        self._vm.start_run(request)

    def _on_vm_run_started(self, target_node_id: str | None) -> None:
        self.scene.reset_run_states()
        self._vm.clear_result()
        self._lbl_total_runtime.clear()
        self._update_run_controls()
        self.progress.setRange(0, 0)
        self.progress.show()

    def _on_vm_run_finished(self, result) -> None:
        if result.cancelled:
            for node in self.scene.node_items():
                if node.run_state in {"running", "skipped"}:
                    node.set_run_state("idle")
            if self._auto_run_active:
                self._cancel_auto_run("Auto run stopped.")
            return

        self._emit_debug_outputs()
        self._update_verdict_banner()

        if self._auto_run_active and self._auto_run_session is not None:
            if result.failed_nodes:
                self._cancel_auto_run("Auto run stopped — pipeline reported failures.")
                return
            if self._auto_run_session.next_position >= len(self._auto_run_session.indices):
                self._finish_auto_run()
                return
            delay_ms = int(self.spin_run_delay.value())
            self._update_run_controls()
            if delay_ms > 0:
                self._status(f"Auto run — waiting {delay_ms} ms before next image…")
            self._schedule_auto_run_step(delay_ms=delay_ms)

    def _update_verdict_banner(self) -> None:
        """Show a bold PASS/DEFECT banner from the aggregated run verdicts."""
        state = verdict_banner_state(self._vm.node_outputs)
        if not state.visible:
            self._verdict_banner.setVisible(False)
            return
        self._verdict_banner.setText("✓  PASS" if state.passed else "✕  DEFECT")
        self._verdict_banner.setProperty("verdict", "pass" if state.passed else "defect")
        self._verdict_banner.setVisible(True)
        # Re-polish so the property-based stylesheet color updates.
        self._verdict_banner.style().unpolish(self._verdict_banner)
        self._verdict_banner.style().polish(self._verdict_banner)

    def _emit_debug_outputs(self) -> None:
        """Print the port outputs of every debug-enabled node to the Debug tab."""
        debug_nodes = [n for n in self.scene.node_items() if n.config.get("debug")]
        if not debug_nodes:
            return
        from datetime import datetime

        stamp = datetime.now().strftime("%H:%M:%S")
        self.output_panel.append_debug(f"───── Debug run @ {stamp} ─────")
        for node in debug_nodes:
            outputs = self._vm.node_outputs.get(node.node_id, {})
            self.output_panel.append_debug(
                format_node_debug_text(node.node_id, node.node_type, outputs)
            )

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
        self._update_run_controls()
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
        # Side listing is populated only by views that need it; clear it otherwise
        # so stale rows from a previous selection don't linger.
        self._lbl_detection_rows.clear()
        if view.kind == "heatmap" and view.heatmap is not None:
            self.lbl_result.set_heatmap(view.heatmap)
        elif view.kind == "image" and view.image is not None:
            self.lbl_result.set_image(view.image)
        elif view.kind == "text_overlay" and view.image is not None:
            # Image with region boxes; decoded strings listed below (not overlaid).
            self.lbl_result.set_image(view.image)
            self._lbl_detection_rows.setText(view.text or "")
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
        self._verdict_banner.setVisible(False)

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
        try:
            self._vm.save_pipeline_document(path, self.scene.to_canvas_dict())
        except OSError as exc:
            self._error(f"Save failed — {exc}")
            QMessageBox.critical(self, "Save failed", str(exc))
            return
        self._status(f"Saved pipeline: {os.path.basename(path)}")

    def _load_canvas_from_data(self, data: dict) -> None:
        """Load a parsed pipeline document (canvas or document schema) and wire nodes."""
        self.scene.load_canvas_dict(self._vm.to_canvas_dict(data), clear_history=True)
        for node in self.scene.node_items():
            self._wire_node(node)
        # Frame the freshly loaded graph so it isn't stranded off-screen.
        QTimer.singleShot(0, self.view.fit_to_content)

    def on_load_pipeline(self):
        path, _ = QFileDialog.getOpenFileName(self, "Load pipeline", "", "Pipeline (*.json)")
        if not path:
            return
        try:
            data = self._vm.read_pipeline_document(path)
            self._load_canvas_from_data(data)
        except (OSError, json.JSONDecodeError, KeyError, TypeError, ValueError) as exc:
            self._error(f"Load failed — {exc}")
            QMessageBox.critical(self, "Load failed", str(exc))
            return
        self._status(f"Loaded pipeline: {os.path.basename(path)}")

    def _build_examples_menu(self) -> None:
        from core.examples import example_available, examples

        menu = QMenu(self.btn_examples)
        for example in examples():
            available = example_available(example)
            label = example.name if available else f"{example.name}  (assets missing)"
            action = menu.addAction(label)
            action.setToolTip(example.description)
            action.setEnabled(available)
            action.triggered.connect(
                lambda _checked=False, e=example: self._on_example_selected(e)
            )
        self.btn_examples.setMenu(menu)

    def load_example(self, example_id: str) -> bool:
        """Load a curated example by id (e.g. from a Help-tab link). Returns success."""
        from core.examples import example_by_id

        example = example_by_id(example_id)
        if example is None:
            self._error(f"Unknown example: {example_id}")
            return False
        self._on_example_selected(example)
        return True

    def _on_example_selected(self, example) -> None:
        from core.examples import load_example_dict

        try:
            data = load_example_dict(example)
            self._load_canvas_from_data(data)
        except (OSError, json.JSONDecodeError, KeyError, TypeError, ValueError) as exc:
            self._error(f"Example failed — {exc}")
            QMessageBox.critical(self, "Example failed", str(exc))
            return
        self._status(f"Loaded example: {example.name}")
        if example.autorun:
            self._autorun_when_ready()

    def _autorun_when_ready(self, attempts: int = 0) -> None:
        """Run once every tool model has finished loading (polls briefly)."""
        loading = [
            n for n in self.scene.node_items()
            if n.node_type == "ToolInferenceNode" and n.load_state == "loading"
        ]
        if loading and attempts < 150:  # up to ~30 s for a heavy model to load
            self._status(f"Loading model for example… ({len(loading)} pending)")
            QTimer.singleShot(200, lambda: self._autorun_when_ready(attempts + 1))
            return
        self.on_run_pipeline()

    def running_workers(self) -> list:
        return self._vm.running_workers()
