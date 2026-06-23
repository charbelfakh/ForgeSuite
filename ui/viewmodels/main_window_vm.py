"""ViewModel for the application shell (cross-tab coordination)."""

from __future__ import annotations

import logging

from PySide6.QtCore import QObject, Signal

from ui.viewmodels.base import BaseViewModel
from ui.viewmodels.models_tab_vm import ModelsTabViewModel
from ui.viewmodels.pipeline_vm import PipelineViewModel
from ui.workers import ImportWarmupWorker

LOG = logging.getLogger("forgestation")

INITIAL_STATUS_MESSAGE = (
    "ForgeStation — Pipeline tab: drag modules; Models tab: train and manage weights."
)

TAB_PIPELINE = 0
TAB_MODELS = 1

_WINDOW_TITLE = "ForgeStation"


class MainWindowViewModel(BaseViewModel):
    """Owns tab ViewModels and coordinates registry ↔ pipeline tool cache."""

    tabChanged = Signal(int)
    statusMessageChanged = Signal(str)

    def __init__(
        self,
        *,
        models_root_path=None,
        models: ModelsTabViewModel | None = None,
        pipeline: PipelineViewModel | None = None,
        parent: QObject | None = None,
    ):
        super().__init__(parent)
        self.models = models or ModelsTabViewModel(
            models_root_path=models_root_path,
            parent=self,
        )
        self.pipeline = pipeline or PipelineViewModel(parent=self)
        self._current_tab_index = TAB_PIPELINE
        self._import_warmup: ImportWarmupWorker | None = None
        self._background_warmup_started = False
        self._wire_child_view_models()

    @property
    def current_tab_index(self) -> int:
        return self._current_tab_index

    @property
    def window_title(self) -> str:
        return _WINDOW_TITLE

    def set_current_tab(self, index: int) -> None:
        """Record the active tab (view owns QTabWidget; VM holds shell state)."""
        if index == self._current_tab_index:
            return
        self._current_tab_index = index
        self.tabChanged.emit(index)

    def initial_status_message(self) -> str:
        return INITIAL_STATUS_MESSAGE

    def begin_background_warmup(self) -> None:
        """Start import and pipeline executor warmup once (UI startup)."""
        if self._background_warmup_started:
            return
        self._background_warmup_started = True
        self._import_warmup = ImportWarmupWorker()
        self._import_warmup.setParent(self)
        self._import_warmup.start()
        self.pipeline._ensure_run_worker_started()

    def drain_workers(self, *, timeout_ms: int = 3000) -> None:
        """Wait for pipeline and training background threads before exit."""
        self.pipeline.shutdown_run_worker(timeout_ms=timeout_ms)
        for worker in self.pipeline.running_workers():
            if worker is not None and worker.isRunning():
                worker.wait(timeout_ms)
        training = self.models.running_worker()
        if training is not None and training.isRunning():
            training.wait(timeout_ms)

    def on_application_closing(self) -> None:
        LOG.info("Application closing")

    def _wire_child_view_models(self) -> None:
        self.models.registryChanged.connect(self._on_models_registry_changed)
        self.models.statusMessage.connect(self._relay_status_message)
        self.pipeline.statusMessage.connect(self._relay_status_message)
        self.pipeline.warningMessage.connect(self._relay_status_message)
        self.pipeline.errorMessage.connect(self._relay_status_message)

    def _on_models_registry_changed(self) -> None:
        self.pipeline.invalidate_forgevision_models()

    def _relay_status_message(self, message: str) -> None:
        text = message.strip()
        if text:
            self.statusMessageChanged.emit(text)
