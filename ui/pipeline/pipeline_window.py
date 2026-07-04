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
    QAbstractSpinBox,
    QFileDialog,
    QFrame,
    QHBoxLayout,
    QLabel,
    QMenu,
    QMessageBox,
    QScrollArea,
    QSpinBox,
    QSplitter,
    QToolButton,
    QVBoxLayout,
    QWidget,
)

from core import USE_DUMMY, NormRect
from core.caliper_zones import is_caliper_node_type, norm_rect_to_scan_band
from core.pipeline.graph import PipelineGraphError
from core.pipeline.source_image import (
    advance_folder_source_index,
    auto_run_image_indices,
    resolve_source_mode,
)
from core.tools.registry import ANOMALY_DETECTION_TOOL, resolve_tool_name
from ui.about_dialog import open_about_dialog
from ui.app_settings import APPLICATION, AppSettings
from ui.icons import auto_run_icon, play_icon, stop_icon, toolbar_icon_size
from ui.pipeline.assistant_panel import AssistantPanel
from ui.pipeline.caliper_picker_dialog import open_caliper_zone_picker
from ui.pipeline.canvas import (
    NodeGraphicsItem,
    NodePalette,
    PipelineCanvasScene,
    PipelineCanvasView,
)
from ui.pipeline.collapsible_panel import CollapsiblePanel
from ui.pipeline.color_picker_dialog import open_color_picker
from ui.pipeline.live_preview import LivePreviewController
from ui.pipeline.node_properties import open_node_properties
from ui.pipeline.output_panel import PipelineOutputPanel
from ui.pipeline.pipeline_list_panel import PipelineListPanel
from ui.pipeline.roi_picker_dialog import open_roi_picker
from ui.theme import (
    TEXT_MUTED,
    TEXT_SECONDARY,
    TOOLBAR_BTN_HEIGHT,
)
from ui.viewmodels.assistant_vm import AssistantViewModel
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
from ui.viewmodels.pipelines_vm import PipelinesViewModel
from ui.widgets import ResultLabel

LOG = logging.getLogger("forgestation")


@dataclass
class _AutoRunSession:
    source_node_id: str
    indices: list[int]
    next_position: int = 0


class _AssistantWindow(QWidget):
    """Free-floating top-level host for the undocked assistant panel.

    Emits :attr:`closed` when the user closes the window so the host can dock
    the panel back instead of destroying it.
    """

    closed = Signal()

    def __init__(self, parent: QWidget | None = None) -> None:
        # Qt.Window gives it its own frame; parenting keeps it above the app and
        # tied to the app lifetime without stealing the panel on parent close.
        super().__init__(parent, Qt.Window)
        self.setWindowTitle("ForgeAssist")

    def closeEvent(self, event):  # noqa: N802 - Qt override
        self.closed.emit()
        event.ignore()  # docking reparents and deletes us; don't double-destroy


class PipelineWindow(QWidget):
    # Bubbles a help topic id (e.g. "module:BlurNode") up to the main window,
    # emitted by the palette hover card and node context menus / properties.
    help_requested = Signal(str)
    # Asks the host to show the Help page without a specific topic — emitted by
    # the File-menu "Help" action.
    help_home_requested = Signal()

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

        # The Save/Load/Undo/Redo/Examples/Help actions live behind the shell
        # "File" tab, which opens the File menu as a popup, and the run controls
        # (below) live in the Result panel header — so there is no top toolbar
        # anymore. The menus are built (and wired) here so their pipeline logic
        # stays local. The curated-examples menu is built first so _build_file_menu
        # can nest it as the "Examples" submenu. See _build_examples_menu() and
        # _build_file_menu() / open_file_menu().
        self._build_examples_menu()
        self._build_file_menu()

        # Run controls (delay + run / auto-run / live). Added to the Result panel
        # header further down (side.add_header_trailing_widget) rather than a
        # toolbar. pipelineRunGroup is transparent, so it shows the Result panel's
        # background unchanged.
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

        splitter = QSplitter(Qt.Horizontal)
        # Same guard as the vertical columns: dragging a handle resizes panes but
        # can't vanish the Modules or Result columns; folding is the panels' job.
        splitter.setChildrenCollapsible(False)

        # Pipelines panel — the leftmost column. Lists every open pipeline; the
        # selected one is shown on the canvas. The window owns the single live
        # scene and swaps documents in/out as the active pipeline changes.
        self._pipelines_vm = PipelinesViewModel(self)
        self._pipeline_panel = PipelineListPanel(view_model=self._pipelines_vm)
        pipelines_wrap = CollapsiblePanel("Pipelines", collapse_to="left")
        pipelines_wrap.setObjectName("pipelinesPanel")
        pipelines_wrap.setMinimumWidth(160)
        pipelines_wrap.content_layout.addWidget(self._pipeline_panel)
        splitter.addWidget(pipelines_wrap)

        palette_wrap = CollapsiblePanel("Modules", collapse_to="left")
        palette_wrap.setObjectName("palettePanel")
        palette_wrap.setMinimumWidth(200)
        self.palette = NodePalette()
        self.palette.help_requested.connect(self.help_requested)
        palette_wrap.content_layout.addWidget(self.palette)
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
        # Dragging the handle must never crush a pane to nothing — folding is the
        # collapsible panel's job (via its toggle), not an accident of the drag.
        canvas_splitter.setChildrenCollapsible(False)
        canvas_splitter.addWidget(self.view)
        self.output_panel = PipelineOutputPanel()
        output_wrap = CollapsiblePanel("Output", collapse_to="down")
        output_wrap.content_layout.addWidget(self.output_panel)
        # The panel hosts its own collapse toggle in the action row, so drop the
        # redundant "OUTPUT" header and start straight at the terminals.
        output_wrap.hide_header()
        self.output_panel.collapse_requested.connect(output_wrap.toggle)
        canvas_splitter.addWidget(output_wrap)
        canvas_splitter.setStretchFactor(0, 1)
        canvas_splitter.setStretchFactor(1, 0)
        canvas_splitter.setSizes([520, 180])
        canvas_layout.addWidget(canvas_splitter)
        splitter.addWidget(canvas_column)

        right_column = QSplitter(Qt.Vertical)
        # Same guard as the canvas column: handle drags resize panes but can't
        # vanish them; the ForgeAssist panel folds to its strip via its toggle.
        right_column.setChildrenCollapsible(False)
        side = CollapsiblePanel("Result", collapse_to="up")
        self._result_panel = side
        side.setObjectName("resultPanel")
        side.setMinimumWidth(280)
        # Result is the primary readout and the only non-collapsing panel in this
        # column: hide its fold toggle. If it *could* collapse while the Assistant
        # below is also collapsed, both children of this vertical splitter would be
        # height-capped to their strips, which propagates up and implodes the whole
        # workspace. Keeping Result expanded guarantees the column always has filler.
        side.toggle_button.hide()
        # Run controls sit in the Result header, to the right of the "RESULT"
        # title (the title has stretch, so run_group is pushed to the far edge).
        # run_group is transparent, so the panel's background is unchanged.
        side.add_header_trailing_widget(run_group)
        # The tall run controls make this header band the tallest in the app.
        # The panel's top border + 6px outer top margin add space above the
        # header that the divider below has no match for, floating the row ~3px
        # low. Bias the header margins (top 6→3, bottom 6→9; sum unchanged, so
        # the divider stays put) to centre the RESULT row between the two rules.
        side.set_header_content_margins(0, 3, 0, 9)
        side_layout = side.content_layout
        self._verdict_banner = QLabel("")
        self._verdict_banner.setObjectName("verdictBanner")
        self._verdict_banner.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self._verdict_banner.setVisible(False)
        side_layout.addWidget(self._verdict_banner)
        # End modules are stacked here — one result block per terminal node after a
        # full run (or a single block for a node click / single-block run).
        self._results_container = QWidget()
        self._results_layout = QVBoxLayout(self._results_container)
        self._results_layout.setContentsMargins(0, 0, 0, 0)
        self._results_layout.setSpacing(10)
        self._results_scroll = QScrollArea()
        self._results_scroll.setObjectName("resultScroll")
        self._results_scroll.setWidgetResizable(True)
        self._results_scroll.setFrameShape(QFrame.Shape.NoFrame)
        self._results_scroll.setWidget(self._results_container)
        side_layout.addWidget(self._results_scroll, stretch=1)
        #: (ResultLabel, rows QLabel) for each rendered block; rebuilt per update.
        self._result_blocks: list[tuple[ResultLabel, QLabel]] = []
        self._apply_result_views([])
        self._lbl_total_runtime = QLabel("")
        self._lbl_total_runtime.setStyleSheet(f"color: {TEXT_MUTED}; font-size: 11px;")
        side_layout.addWidget(self._lbl_total_runtime)
        right_column.addWidget(side)
        # Canvas (index 2) is the only pane that grows; Pipelines (0), Modules (1)
        # and the right column (3, set below) keep their width.
        splitter.setStretchFactor(0, 0)
        splitter.setStretchFactor(1, 0)
        splitter.setStretchFactor(2, 1)

        self._assistant_vm = AssistantViewModel(
            self,  # the window implements the canvas bridge (read/apply/run)
            get_model=self._app_settings.get_assistant_model,
            set_model=self._app_settings.set_assistant_model,
            get_effort=self._app_settings.get_assistant_effort,
            set_effort=self._app_settings.set_assistant_effort,
            get_mode=self._app_settings.get_assistant_mode,
            set_mode=self._app_settings.set_assistant_mode,
            parent=self,
        )
        self._assistant_panel = AssistantPanel(view_model=self._assistant_vm)
        self._assistant_panel.dockToggleRequested.connect(self._toggle_assistant_dock)
        self._assistant_float: QWidget | None = None
        self._assistant_wrap = CollapsiblePanel("ForgeAssist", collapse_to="down")
        self._assistant_wrap.setObjectName("assistantPanelWrap")
        # Dock/undock toggle lives in the wrap header, next to the fold arrow.
        self._assistant_wrap.add_header_widget(self._assistant_panel.dock_button)
        # Pull the header flush against the transcript — no empty band between
        # the Undock/title row and the chat text.
        self._assistant_wrap.layout().setSpacing(0)
        self._assistant_wrap.content_layout.setContentsMargins(0, 0, 0, 0)
        self._assistant_wrap.content_layout.addWidget(self._assistant_panel)
        right_column.addWidget(self._assistant_wrap)
        right_column.setStretchFactor(0, 1)
        right_column.setStretchFactor(1, 0)
        right_column.setSizes([600, 200])
        self._right_column = right_column
        splitter.addWidget(right_column)
        splitter.setStretchFactor(3, 0)
        # Start the Pipelines column at a comfortable width; the canvas takes the slack.
        splitter.setSizes([216, 220, 724, 320])
        # Result sits on top of the Assistant in the right column; the Assistant
        # starts tucked down as a clickable strip at the bottom of that column.
        # Deferred to the first showEvent so the splitter has real geometry —
        # collapsing during construction feeds _force_strip degenerate sizes.
        self._assistant_tuck_pending = True
        self._assistant_run_done: Callable[[dict], None] | None = None
        self._vm.runFinished.connect(self._assistant_on_run_finished)
        self._vm.runFailed.connect(self._assistant_on_run_failed)
        root.addWidget(splitter, stretch=1)

        self._output_log_handler = self.output_panel.attach_log_handler()

        self.btn_run.clicked.connect(self._on_run_button_clicked)
        self.btn_auto_run.clicked.connect(self._on_auto_run_button_clicked)
        self.act_new.triggered.connect(self._on_pipeline_new_requested)
        self.act_save.triggered.connect(self.on_save_pipeline)
        self.act_load.triggered.connect(self.on_load_pipeline)
        self.act_help.triggered.connect(self.help_home_requested)
        self.act_about.triggered.connect(self._on_about)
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
        new_pipeline_shortcut = QShortcut(QKeySequence("Ctrl+N"), self)
        new_pipeline_shortcut.activated.connect(self._on_pipeline_new_requested)
        run_shortcut = QShortcut(QKeySequence(Qt.Key_F5), self)
        run_shortcut.activated.connect(self._on_run_button_clicked)
        auto_run_shortcut = QShortcut(QKeySequence("Shift+F5"), self)
        auto_run_shortcut.activated.connect(self._on_auto_run_button_clicked)

        self.act_undo.triggered.connect(self.scene.undo)
        self.act_redo.triggered.connect(self.scene.redo)
        self.scene.undo_stack.can_undo_changed.connect(self._on_can_undo_changed)
        self.scene.undo_stack.can_redo_changed.connect(self._on_can_redo_changed)
        self._update_undo_actions()

        self._bind_view_model()
        self._update_run_controls()

        # Multi-pipeline wiring. The panel emits *intents* (it can't safely swap
        # the scene itself); the window guards them and drives the ViewModel.
        self._pipeline_panel.newRequested.connect(self._on_pipeline_new_requested)
        self._pipeline_panel.activateRequested.connect(self._on_pipeline_activate_requested)
        self._pipeline_panel.removeRequested.connect(self._on_pipeline_remove_requested)
        self._pipelines_vm.activeChanged.connect(self._activate_pipeline)
        self._init_pipeline_workspace()

    def showEvent(self, event):  # noqa: N802 - Qt override
        super().showEvent(event)
        # Tuck the Assistant down once, after the splitter has real geometry so
        # the collapse maths in CollapsiblePanel works against true sizes.
        if self._assistant_tuck_pending:
            self._assistant_tuck_pending = False
            self._assistant_wrap.set_expanded(False)

    # ── assistant docking ────────────────────────────────────────────────────
    def _toggle_assistant_dock(self) -> None:
        if self._assistant_float is None:
            self._undock_assistant()
        else:
            self._dock_assistant()

    def _undock_assistant(self) -> None:
        """Pop the assistant panel out into a free-floating tool window."""
        win = _AssistantWindow(self)
        win.closed.connect(self._dock_assistant)
        layout = QVBoxLayout(win)
        layout.setContentsMargins(8, 8, 8, 8)
        layout.setSpacing(6)
        # The dock toggle normally lives in the wrap header (hidden while
        # floating), so carry it into the window's own header row instead.
        header = QHBoxLayout()
        header.setContentsMargins(0, 0, 0, 0)
        header.addStretch(1)
        header.addWidget(self._assistant_panel.dock_button, 0, Qt.AlignTop)
        layout.addLayout(header)
        # Reparenting into the floating window's layout pulls the panel out of
        # the collapsible wrap automatically.
        layout.addWidget(self._assistant_panel)
        self._assistant_float = win
        # Hide the now-empty wrap so the Result panel reclaims the column.
        self._assistant_wrap.setVisible(False)
        self._assistant_panel.set_floating(True)
        win.resize(420, 600)
        win.show()
        win.raise_()
        win.activateWindow()

    def _dock_assistant(self) -> None:
        """Return the assistant panel to its docked collapsible wrap."""
        win = self._assistant_float
        if win is None:
            return
        self._assistant_float = None
        # Break the close→dock loopback before we tear the window down.
        try:
            win.closed.disconnect(self._dock_assistant)
        except (TypeError, RuntimeError):
            pass
        # Return the dock toggle to the wrap header before re-parenting the body.
        self._assistant_wrap.add_header_widget(self._assistant_panel.dock_button)
        self._assistant_wrap.content_layout.addWidget(self._assistant_panel)
        self._assistant_wrap.setVisible(True)
        self._assistant_wrap.set_expanded(True)
        self._assistant_panel.set_floating(False)
        win.deleteLater()

    def _on_can_undo_changed(self, can: bool) -> None:
        self.act_undo.setEnabled(can)

    def _on_can_redo_changed(self, can: bool) -> None:
        self.act_redo.setEnabled(can)

    def _update_undo_actions(self) -> None:
        self.act_undo.setEnabled(self.scene.undo_stack.can_undo)
        self.act_redo.setEnabled(self.scene.undo_stack.can_redo)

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
        vm.resultsChanged.connect(self._apply_result_views)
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

    # ── Assistant canvas bridge (called on the UI thread by AssistantViewModel) ──
    def read_pipeline(self) -> dict:
        """Bridge: current live canvas as a pipeline document."""
        return self.scene.to_canvas_dict()

    def apply_pipeline(self, document: dict) -> dict:
        """Bridge: validate then replace the live canvas (one undoable step).

        Gates on *structural* validity (wiring/kinds/cycles) only — a node whose
        runtime resources aren't configured yet (e.g. a Template Match with no
        template) can still be placed, exactly as manual editing allows. Such
        not-yet-runnable errors are returned as ``warnings`` on success.
        """
        from mcp_server import tools as mcp_tools

        check = mcp_tools.validate_pipeline(document)
        if not check.get("ok", False):
            return {"ok": False, "errors": [check.get("error", {}).get("message", "invalid request")]}
        if not check.get("structurally_valid", False):
            return {"ok": False, "errors": check.get("errors", [])}
        warnings = [] if check.get("valid", False) else list(check.get("errors", []))
        document = self._autolayout_top_left(document)
        try:
            self.scene.load_canvas_dict(document)
        except Exception as exc:  # noqa: BLE001 - surface to the assistant, don't crash the UI
            return {"ok": False, "errors": [f"{type(exc).__name__}: {exc}"]}
        # Scroll the viewport to the scene's top-left where we just anchored the
        # graph — otherwise the view stays centred and the pipeline looks bunched
        # in the middle. Deferred so geometry has settled first.
        QTimer.singleShot(0, self._scroll_view_top_left)
        return {"ok": True, "errors": [], "warnings": warnings}

    def list_pipelines(self) -> list[dict]:
        """Bridge: the open-pipeline workspace as ``[{index, name, active}]``."""
        active = self._pipelines_vm.active_index
        return [
            {"index": i, "name": entry.name, "active": i == active}
            for i, entry in enumerate(self._pipelines_vm.entries)
        ]

    def create_pipeline(self, name: str | None, document: dict | None) -> dict:
        """Bridge: open a new pipeline tab (optionally populated) and activate it.

        A supplied *document* is validated exactly like :meth:`apply_pipeline` — a
        structurally-invalid document is rejected and no tab is created; not-yet-
        runnable nodes are allowed and reported as ``warnings``. The current
        canvas is snapshotted before the switch so its edits aren't lost.
        """
        from mcp_server import tools as mcp_tools

        if self._switch_blocked_by_run("creating a pipeline"):
            return {"ok": False, "errors": ["Finish or stop the current run first."]}
        warnings: list[str] = []
        doc: dict | None = None
        if document:
            check = mcp_tools.validate_pipeline(document)
            if not check.get("ok", False):
                return {"ok": False,
                        "errors": [check.get("error", {}).get("message", "invalid request")]}
            if not check.get("structurally_valid", False):
                return {"ok": False, "errors": check.get("errors", [])}
            warnings = [] if check.get("valid", False) else list(check.get("errors", []))
            doc = self._autolayout_top_left(document)
        # Snapshot the live canvas into its entry before add_pipeline activates the
        # new one (which swaps the scene), so the current pipeline keeps its edits.
        self._pipelines_vm.update_active_document(self.scene.to_canvas_dict())
        index = self._pipelines_vm.add_pipeline(name, doc or {}, activate=True)
        return {
            "ok": True,
            "index": index,
            "name": self._pipelines_vm.entries[index].name,
            "errors": [],
            "warnings": warnings,
        }

    def switch_pipeline(self, index) -> dict:
        """Bridge: make an already-open pipeline active (get/set/run then target it)."""
        if not isinstance(index, int) or not (0 <= index < self._pipelines_vm.count):
            return {"ok": False, "errors": [f"No open pipeline at index {index}."]}
        if index == self._pipelines_vm.active_index:
            return {"ok": True, "index": index,
                    "name": self._pipelines_vm.entries[index].name, "errors": []}
        if self._switch_blocked_by_run("switching pipelines"):
            return {"ok": False, "errors": ["Finish or stop the current run first."]}
        # Snapshot the current canvas so switching away doesn't discard its edits.
        self._pipelines_vm.update_active_document(self.scene.to_canvas_dict())
        self._pipelines_vm.set_active(index)
        return {
            "ok": True,
            "index": index,
            "name": self._pipelines_vm.entries[index].name,
            "errors": [],
        }

    def apply_example(self, example_id) -> dict:
        """Bridge: open a curated example (``core.examples``) as a new pipeline tab.

        Backs the assistant's ``load_example`` tool (named ``apply_example`` here to
        avoid colliding with the Help-link :meth:`load_example`, which returns bool
        and pops dialogs). Mirrors the File▸Examples menu load: the example joins as a
        new activated tab with its **authored** layout preserved (no auto-layout).
        Unlike the menu, it does **not** autorun — running executes models and is separately
        gated, so the assistant must call ``run_pipeline`` itself. An example that
        references local models/data missing on this machine still loads, with a
        ``warnings`` note that some nodes won't run until those are installed.
        """
        from core.examples import (
            example_available,
            example_by_id,
            load_example_dict,
        )

        example = example_by_id(str(example_id))
        if example is None:
            return {"ok": False, "errors": [f"Unknown example: {example_id!r}."]}
        if self._switch_blocked_by_run("loading an example"):
            return {"ok": False, "errors": ["Finish or stop the current run first."]}
        try:
            canvas = self._vm.to_canvas_dict(load_example_dict(example))
        except (OSError, json.JSONDecodeError, KeyError, TypeError, ValueError) as exc:
            return {"ok": False, "errors": [f"Example failed — {exc}"]}
        warnings: list[str] = []
        if not example_available(example):
            warnings.append(
                "This example references local models/data not present on this "
                "machine; some nodes won't run until those are installed."
            )
        # Snapshot the live canvas before add_pipeline activates the new tab.
        self._pipelines_vm.update_active_document(self.scene.to_canvas_dict())
        index = self._pipelines_vm.add_pipeline(example.name, canvas, activate=True)
        return {
            "ok": True,
            "index": index,
            "name": example.name,
            "errors": [],
            "warnings": warnings,
        }

    # Column/row pitch for the assistant auto-layout. Nodes are NODE_WIDTH (210)
    # wide, so a 260 column pitch leaves a 50px gap between adjacent blocks.
    _LAYOUT_COL_PITCH = 260.0
    _LAYOUT_ROW_PITCH = 200.0
    _LAYOUT_MARGIN = 60.0

    def _autolayout_top_left(self, document: dict) -> dict:
        """Lay the graph out left-to-right by DAG depth, anchored top-left.

        The assistant invents arbitrary node coordinates that land bunched and
        overlapping. We ignore them and assign positions deterministically:
        columns by longest-path depth from the sources, rows stacking nodes that
        share a column. Spacing comes from the pitch constants so blocks never
        crowd each other.
        """
        nodes = document.get("nodes")
        if not isinstance(nodes, list) or not nodes:
            return document
        edges = document.get("edges") or []
        ids = [str(n["id"]) for n in nodes if "id" in n]
        if not ids:
            return document
        preds: dict[str, list[str]] = {i: [] for i in ids}
        for e in edges:
            f, t = str(e.get("from_node")), str(e.get("to_node"))
            if f in preds and t in preds:
                preds[t].append(f)

        # Longest-path layering (the document is a validated DAG, so memoised
        # recursion terminates); guard against any stray cycle just in case.
        depth: dict[str, int] = {}

        def _depth(node_id: str, seen: frozenset[str]) -> int:
            if node_id in depth:
                return depth[node_id]
            if node_id in seen:
                return 0
            parents = preds[node_id]
            value = 0 if not parents else 1 + max(
                _depth(p, seen | {node_id}) for p in parents
            )
            depth[node_id] = value
            return value

        for node_id in ids:
            _depth(node_id, frozenset())

        rows_in_col: dict[int, int] = {}
        left = self.scene.sceneRect().left() + self._LAYOUT_MARGIN
        top = self.scene.sceneRect().top() + self._LAYOUT_MARGIN
        positions: dict[str, tuple[float, float]] = {}
        for node_id in ids:  # preserves document order within each column
            col = depth[node_id]
            row = rows_in_col.get(col, 0)
            rows_in_col[col] = row + 1
            positions[node_id] = (
                left + col * self._LAYOUT_COL_PITCH,
                top + row * self._LAYOUT_ROW_PITCH,
            )

        laid_out = dict(document)
        laid_out["nodes"] = [
            {**n, "x": positions[str(n["id"])][0], "y": positions[str(n["id"])][1]}
            if "id" in n and str(n["id"]) in positions else n
            for n in nodes
        ]
        return laid_out

    def _anchor_document_top_left(self, document: dict) -> dict:
        """Translate the whole graph so its bounding box sits at the scene's
        top-left margin, preserving each node's relative position.

        Unlike ``_autolayout_top_left`` (which re-lays the graph out from scratch),
        this keeps the authored layout of a loaded pipeline/example and only shifts
        it into the top-left corner, where ``_scroll_view_top_left`` parks the view.
        """
        nodes = document.get("nodes")
        if not isinstance(nodes, list) or not nodes:
            return document
        min_x = min(float(n.get("x", 0.0)) for n in nodes)
        min_y = min(float(n.get("y", 0.0)) for n in nodes)
        dx = (self.scene.sceneRect().left() + self._LAYOUT_MARGIN) - min_x
        dy = (self.scene.sceneRect().top() + self._LAYOUT_MARGIN) - min_y
        shifted = dict(document)
        shifted["nodes"] = [
            {**n, "x": float(n.get("x", 0.0)) + dx, "y": float(n.get("y", 0.0)) + dy}
            for n in nodes
        ]
        return shifted

    def _scroll_view_top_left(self) -> None:
        # Deferred via QTimer.singleShot(0, ...); the window can be torn down before
        # it fires (e.g. during test teardown), leaving a stale C++ view. Guard so
        # the callback no-ops instead of raising "C++ object already deleted".
        from shiboken6 import isValid

        if not isValid(self.view):
            return
        self.view.horizontalScrollBar().setValue(self.view.horizontalScrollBar().minimum())
        self.view.verticalScrollBar().setValue(self.view.verticalScrollBar().minimum())

    def run_pipeline(self, on_done: Callable[[dict], None]) -> None:
        """Bridge: run the live canvas; call *on_done* with the verdict summary.

        Drives the real run engine and resolves when the existing ``runFinished`` /
        ``runFailed`` signals fire (see ``_assistant_on_run_*``).
        """
        if self._vm.is_running or self._assistant_run_done is not None:
            on_done({"ok": False, "error": {"type": "RuntimeError", "message": "a run is already in progress"}})
            return
        self._cancel_auto_run(quiet=True)
        request = self._build_run_request(None)
        request.start_delay_ms = 0
        self._assistant_run_done = on_done
        if not self._vm.start_run(request):
            self._assistant_run_done = None
            on_done({"ok": False, "error": {"type": "RuntimeError",
                                            "message": "could not start run — check the pipeline and source image"}})

    def _assistant_on_run_finished(self, result) -> None:
        callback = self._assistant_run_done
        if callback is None:
            return
        self._assistant_run_done = None
        from core.pipeline.batch import extract_pipeline_verdict

        passed, score, had_verdict = extract_pipeline_verdict(self._vm.node_outputs)
        if result.failed_nodes:
            passed = False
        verdict = ("PASS" if passed else "DEFECT") if had_verdict else None
        callback(
            {
                "ok": True,
                "verdict": verdict,
                "passed": bool(passed),
                "had_verdict": bool(had_verdict),
                "score": float(score),
                "failed_nodes": sorted(result.failed_nodes),
            }
        )

    def _assistant_on_run_failed(self, message: str) -> None:
        callback = self._assistant_run_done
        if callback is None:
            return
        self._assistant_run_done = None
        callback({"ok": False, "error": {"type": "RunError", "message": message}})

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

    @staticmethod
    def _render_view_into(
        view: PipelineResultView, result_label: ResultLabel, rows_label: QLabel
    ) -> None:
        """Render one result view into a ResultLabel + its side-listing label."""
        # Side listing is populated only by views that need it; clear it otherwise
        # so stale rows from a previous view don't linger.
        rows_label.clear()
        if view.kind == "heatmap" and view.heatmap is not None:
            result_label.set_heatmap(view.heatmap)
        elif view.kind == "image" and view.image is not None:
            result_label.set_image(view.image)
        elif view.kind == "text_overlay" and view.image is not None:
            # Image with region boxes; decoded strings listed below (not overlaid).
            result_label.set_image(view.image)
            rows_label.setText(view.text or "")
        elif view.kind == "blob_overlay":
            result_label.set_blob_overlay(
                view.blob_image, list(view.blobs), view.blob_count
            )
        elif view.kind == "match_overlay":
            result_label.set_match_overlay(
                view.match_image, list(view.matches), view.match_count
            )
        elif view.kind == "detection_overlay":
            result_label.set_detection_overlay(
                view.detection_image,
                list(view.detections),
                view.detection_count,
            )
            rows_label.setText(view.detection_rows_text or "")
        elif view.kind == "measurement_overlay" and view.measurement is not None:
            result_label.set_measurement_overlay(
                view.measurement_image,
                view.measurement,
            )
        elif view.kind == "text" and view.text is not None:
            result_label.set_text(view.text)
        else:
            result_label.clear_result()

    def _clear_result_blocks(self) -> None:
        while self._results_layout.count():
            item = self._results_layout.takeAt(0)
            widget = item.widget()
            if widget is not None:
                widget.deleteLater()
        self._result_blocks = []

    def _add_result_block(self, view: PipelineResultView, show_title: bool) -> None:
        block = QWidget()
        layout = QVBoxLayout(block)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(2)
        if show_title:
            title = QLabel(view.title)
            title.setWordWrap(True)
            title.setStyleSheet(
                f"color: {TEXT_SECONDARY}; font-weight: 600; font-size: 11px;"
            )
            layout.addWidget(title)
        result_label = ResultLabel()
        layout.addWidget(result_label)
        rows_label = QLabel("")
        rows_label.setWordWrap(True)
        rows_label.setStyleSheet(f"color: {TEXT_MUTED}; font-size: 11px;")
        layout.addWidget(rows_label)
        self._render_view_into(view, result_label, rows_label)
        self._results_layout.addWidget(block)
        self._result_blocks.append((result_label, rows_label))

    def _apply_result_views(self, views: list[PipelineResultView]) -> None:
        """Stack one block per end-module result (or an empty placeholder)."""
        real = [v for v in views if v is not None and v.kind != "none"]
        self._clear_result_blocks()
        # The panel header is a fixed "Result" label — it never reflects the tool
        # name or per-result counts. Those belong to each block's own title (when
        # several end modules are shown) and the image overlay.
        self._result_panel.set_title("Result")
        if not real:
            placeholder = ResultLabel()
            self._results_layout.addWidget(placeholder)
            self._results_layout.addStretch(1)
            self._result_blocks.append((placeholder, QLabel("")))
            return
        show_title = len(real) > 1
        for view in real:
            self._add_result_block(view, show_title)
        self._results_layout.addStretch(1)

    def _apply_result_view(self, view: PipelineResultView) -> None:
        self._apply_result_views([] if view.kind == "none" else [view])

    def _clear_result_panel(self):
        self._apply_result_views([])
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
        # Reflect the saved file in the active pipeline entry (name + path).
        active = self._pipelines_vm.active_index
        self._pipelines_vm.set_active_path(active, path)
        name = os.path.splitext(os.path.basename(path))[0]
        if name:
            self._pipelines_vm.rename_pipeline(active, name)
        self.save_workspace()

    def on_load_pipeline(self):
        path, _ = QFileDialog.getOpenFileName(self, "Load pipeline", "", "Pipeline (*.json)")
        if not path:
            return
        try:
            data = self._vm.read_pipeline_document(path)
            canvas = self._vm.to_canvas_dict(data)
        except (OSError, json.JSONDecodeError, KeyError, TypeError, ValueError) as exc:
            self._error(f"Load failed — {exc}")
            QMessageBox.critical(self, "Load failed", str(exc))
            return
        # A loaded pipeline joins the list as a new entry and becomes active
        # (the activeChanged handler paints it onto the canvas).
        self._pipelines_vm.update_active_document(self.scene.to_canvas_dict())
        name = os.path.splitext(os.path.basename(path))[0] or "Pipeline"
        self._pipelines_vm.add_pipeline(name, canvas, path=path, activate=True)
        self._status(f"Loaded pipeline: {os.path.basename(path)}")

    # ── Multi-pipeline workspace ─────────────────────────────────────────────
    def _init_pipeline_workspace(self) -> None:
        """Seed the pipeline list from persisted settings, or with one empty entry."""
        state = self._app_settings.get_pipeline_workspace()
        if state and state.get("pipelines"):
            # load_state emits activeChanged → _activate_pipeline paints the scene.
            self._pipelines_vm.load_state(state)
        else:
            self._pipelines_vm.add_pipeline("Pipeline 1", {}, activate=True)
        # Wire persistence only after the initial (active) pipeline is loaded, so a
        # snapshot never clobbers a freshly restored document with the empty scene.
        self._pipelines_vm.pipelinesChanged.connect(self.save_workspace)

    def _load_document_into_scene(self, document: dict) -> None:
        """Paint a canvas-shaped *document* onto the live scene and wire its nodes.

        Anchor the graph to the scene's top-left (keeping its relative layout) and
        park the viewport there, so a freshly loaded pipeline/example sits at the
        far top-left instead of drifting to the middle of the view. Scrolling to
        the scrollbar minimum is robust to the viewport not having settled its
        final size yet (unlike framing the content, which re-centres on resize).
        """
        document = self._anchor_document_top_left(document or {"nodes": [], "edges": []})
        self.scene.load_canvas_dict(document, clear_history=True)
        for node in self.scene.node_items():
            self._wire_node(node)
        QTimer.singleShot(0, self._scroll_view_top_left)

    def _activate_pipeline(self, index: int) -> None:
        """Show the newly active pipeline on the canvas with a fresh Result panel."""
        entry = self._pipelines_vm.active_entry
        if entry is None:
            return
        self._cancel_auto_run(quiet=True)
        self._load_document_into_scene(entry.document)
        # Clear-on-switch: results/verdict/timings belong to the previous pipeline.
        self._vm.clear_result()
        self._clear_result_panel()
        self.scene.reset_run_states()
        self.save_workspace()

    def _switch_blocked_by_run(self, action: str) -> bool:
        """True (and warns) when a run/auto-run forbids swapping pipelines now."""
        if self._vm.is_running or self._auto_run_active:
            self._status(f"Finish or stop the current run before {action}.")
            return True
        return False

    def _on_pipeline_new_requested(self) -> None:
        self._pipelines_vm.update_active_document(self.scene.to_canvas_dict())
        self._pipelines_vm.add_pipeline(
            self._pipelines_vm.next_default_name(), {}, activate=True
        )

    def _on_pipeline_activate_requested(self, index: int) -> None:
        if index == self._pipelines_vm.active_index:
            return
        if self._switch_blocked_by_run("switching pipelines"):
            self._pipeline_panel.sync_active(self._pipelines_vm.active_index)
            return
        self._pipelines_vm.update_active_document(self.scene.to_canvas_dict())
        self._pipelines_vm.set_active(index)

    def _on_pipeline_remove_requested(self, index: int) -> None:
        if self._switch_blocked_by_run("removing a pipeline"):
            self._pipeline_panel.sync_active(self._pipelines_vm.active_index)
            return
        entries = self._pipelines_vm.entries
        if not (0 <= index < len(entries)):
            return
        # Removing a pipeline drops it from the list for good (no undo), so
        # confirm first — defaulting to No to avoid an accidental deletion.
        reply = QMessageBox.question(
            self,
            "Remove pipeline",
            f"Remove pipeline '{entries[index].name}'? This can't be undone.",
            QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
            QMessageBox.StandardButton.No,
        )
        if reply != QMessageBox.StandardButton.Yes:
            return
        # Snapshot the live scene first so removing a *non-active* pipeline keeps
        # the active one's unsaved edits.
        self._pipelines_vm.update_active_document(self.scene.to_canvas_dict())
        self._pipelines_vm.remove_pipeline(index)

    def save_workspace(self) -> None:
        """Persist the open-pipeline list (snapshotting the live active scene)."""
        if self._pipelines_vm.active_entry is not None:
            self._pipelines_vm.update_active_document(self.scene.to_canvas_dict())
        self._app_settings.set_pipeline_workspace(self._pipelines_vm.to_state())

    def _build_file_menu(self) -> None:
        """Build the Save/Load/Undo/Redo dropdown opened from the shell 'File' tab.

        A plain ``QMenu`` of labelled actions (matching the 'Examples' menu). The
        actions reuse the exact save/load/undo/redo wiring; shortcuts are
        unaffected — they are standalone ``QShortcut`` objects on the window.
        """
        menu = QMenu(self)
        menu.setObjectName("pipelineFileMenu")

        self.act_new = menu.addAction("New Pipeline")
        self.act_new.setToolTip("Add a new empty pipeline to the list (Ctrl+N)")
        self.act_save = menu.addAction("Save Pipeline…")
        self.act_save.setToolTip("Save the current pipeline to a JSON file (Ctrl+S)")
        self.act_load = menu.addAction("Load Pipeline…")
        self.act_load.setToolTip("Load a pipeline from a JSON file (Ctrl+L)")
        menu.addSeparator()
        self.act_undo = menu.addAction("Undo")
        self.act_undo.setToolTip("Undo (Ctrl+Z)")
        self.act_undo.setEnabled(False)
        self.act_redo = menu.addAction("Redo")
        self.act_redo.setToolTip("Redo (Ctrl+Y)")
        self.act_redo.setEnabled(False)
        menu.addSeparator()
        # Examples and Help used to be their own shell tabs; they now sit here,
        # between Undo/Redo and About. Examples is the same curated menu shown as
        # a submenu; Help asks the host to open the in-app guide page.
        menu.addMenu(self._examples_menu)
        self.act_help = menu.addAction("Help")
        self.act_help.setToolTip("Open the in-app help guide")
        menu.addSeparator()
        self.act_about = menu.addAction(f"About {APPLICATION}")
        self.act_about.setToolTip("Version and credits")

        self._file_menu = menu

    def open_file_menu(self, anchor_global) -> None:
        """Show the Save/Load/Undo/Redo dropdown with its top-left at *anchor_global*."""
        self._file_menu.popup(anchor_global)

    def _on_about(self) -> None:
        """Open the modal About dialog from the File menu."""
        open_about_dialog(self)

    def _build_examples_menu(self) -> None:
        """Build the curated-examples menu shown as the File menu's 'Examples' submenu."""
        from core.examples import example_available, examples

        menu = QMenu("Examples", self)
        for example in examples():
            available = example_available(example)
            label = example.name if available else f"{example.name}  (assets missing)"
            action = menu.addAction(label)
            action.setToolTip(example.description)
            action.setEnabled(available)
            action.triggered.connect(
                lambda _checked=False, e=example: self._on_example_selected(e)
            )
        self._examples_menu = menu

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
            canvas = self._vm.to_canvas_dict(data)
        except (OSError, json.JSONDecodeError, KeyError, TypeError, ValueError) as exc:
            self._error(f"Example failed — {exc}")
            QMessageBox.critical(self, "Example failed", str(exc))
            return
        # An example joins the list as a new entry and becomes active (the
        # activeChanged handler paints it onto the canvas).
        self._pipelines_vm.update_active_document(self.scene.to_canvas_dict())
        self._pipelines_vm.add_pipeline(example.name, canvas, activate=True)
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
