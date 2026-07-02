"""Panel listing the open pipelines (multi-pipeline workspace).

Pure View: renders :class:`~ui.viewmodels.pipelines_vm.PipelinesViewModel` state
and turns user gestures into intents. Selecting / adding / removing a pipeline
swaps the live canvas, which only ``PipelineWindow`` can do safely (it owns the
scene and knows when a run is in progress), so those gestures are emitted as
signals for the window to handle. Renaming touches no scene state, so it is
applied straight to the ViewModel.
"""

from __future__ import annotations

from PySide6.QtCore import Qt, Signal
from PySide6.QtWidgets import (
    QAbstractItemView,
    QHBoxLayout,
    QListWidget,
    QListWidgetItem,
    QMenu,
    QToolButton,
    QVBoxLayout,
    QWidget,
)

from ui.viewmodels.pipelines_vm import PipelinesViewModel


class PipelineListPanel(QWidget):
    """A list of open pipelines with New / Remove / Rename controls."""

    #: The user asked to add a new empty pipeline.
    newRequested = Signal()
    #: The user selected the pipeline at this row (a switch).
    activateRequested = Signal(int)
    #: The user asked to remove the pipeline at this row.
    removeRequested = Signal(int)

    def __init__(
        self,
        *,
        view_model: PipelinesViewModel | None = None,
        parent: QWidget | None = None,
    ) -> None:
        super().__init__(parent)
        self._vm = view_model or PipelinesViewModel()
        #: True while we mutate the list widget programmatically, so the
        #: resulting Qt signals don't get mistaken for user gestures.
        self._syncing = False

        root = QVBoxLayout(self)
        root.setContentsMargins(0, 0, 0, 0)
        root.setSpacing(6)

        self._list = QListWidget()
        self._list.setObjectName("pipelineList")
        self._list.setSelectionMode(QAbstractItemView.SelectionMode.SingleSelection)
        self._list.setEditTriggers(
            QAbstractItemView.EditTrigger.DoubleClicked
            | QAbstractItemView.EditTrigger.EditKeyPressed
        )
        self._list.setContextMenuPolicy(Qt.ContextMenuPolicy.CustomContextMenu)
        self._list.currentRowChanged.connect(self._on_row_changed)
        self._list.itemChanged.connect(self._on_item_changed)
        self._list.customContextMenuRequested.connect(self._on_context_menu)
        root.addWidget(self._list, 1)

        actions = QHBoxLayout()
        actions.setContentsMargins(0, 0, 0, 0)
        actions.setSpacing(4)
        self._btn_new = QToolButton()
        self._btn_new.setObjectName("pipelineNewButton")
        self._btn_new.setText("+ New")
        self._btn_new.setToolTip("Add a new empty pipeline (Ctrl+N)")
        self._btn_new.setCursor(Qt.CursorShape.PointingHandCursor)
        self._btn_new.clicked.connect(self.newRequested)
        actions.addWidget(self._btn_new)
        actions.addStretch(1)
        self._btn_remove = QToolButton()
        self._btn_remove.setObjectName("pipelineRemoveButton")
        self._btn_remove.setText("Remove")
        self._btn_remove.setToolTip("Remove the selected pipeline")
        self._btn_remove.setCursor(Qt.CursorShape.PointingHandCursor)
        self._btn_remove.clicked.connect(self._request_remove_current)
        actions.addWidget(self._btn_remove)
        root.addLayout(actions)

        self._vm.pipelinesChanged.connect(self._on_pipelines_changed)
        self._vm.activeChanged.connect(self.sync_active)
        self._rebuild([(e.pid, e.name) for e in self._vm.entries])

    @property
    def view_model(self) -> PipelinesViewModel:
        return self._vm

    # ── rendering (VM → view) ────────────────────────────────────────────────
    def _on_pipelines_changed(self, items: list) -> None:
        self._rebuild(items)

    def _rebuild(self, items: list) -> None:
        self._syncing = True
        try:
            self._list.clear()
            for pid, name in items:
                item = QListWidgetItem(name)
                item.setFlags(item.flags() | Qt.ItemFlag.ItemIsEditable)
                item.setData(Qt.ItemDataRole.UserRole, pid)
                self._list.addItem(item)
            active = self._vm.active_index
            if 0 <= active < self._list.count():
                self._list.setCurrentRow(active)
        finally:
            self._syncing = False
        self._update_remove_enabled()

    def sync_active(self, index: int) -> None:
        """Highlight *index* without treating it as a user selection.

        Used when the window rejects a switch (e.g. a run is in progress) and
        needs to snap the selection back to the still-active pipeline.
        """
        self._syncing = True
        try:
            if 0 <= index < self._list.count():
                self._list.setCurrentRow(index)
        finally:
            self._syncing = False
        self._update_remove_enabled()

    # ── gestures (view → intents / VM) ───────────────────────────────────────
    def _on_row_changed(self, row: int) -> None:
        if self._syncing or row < 0:
            return
        self.activateRequested.emit(row)

    def _on_item_changed(self, item: QListWidgetItem) -> None:
        if self._syncing:
            return
        # Read text/row before renaming — the VM emits pipelinesChanged, which
        # rebuilds the list and invalidates this item.
        row = self._list.row(item)
        self._vm.rename_pipeline(row, item.text())

    def _request_remove_current(self) -> None:
        row = self._list.currentRow()
        if row >= 0 and self._vm.count > 1:
            self.removeRequested.emit(row)

    def _on_context_menu(self, pos) -> None:
        item = self._list.itemAt(pos)
        if item is None:
            return
        row = self._list.row(item)
        menu = QMenu(self)
        act_rename = menu.addAction("Rename")
        act_remove = menu.addAction("Remove")
        act_remove.setEnabled(self._vm.count > 1)
        chosen = menu.exec(self._list.mapToGlobal(pos))
        if chosen == act_rename:
            self._list.editItem(item)
        elif chosen == act_remove:
            self.removeRequested.emit(row)

    def _update_remove_enabled(self) -> None:
        self._btn_remove.setEnabled(self._vm.count > 1)
