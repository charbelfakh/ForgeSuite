"""ViewModel for the application shell (cross-tab coordination)."""

from __future__ import annotations

import logging

from PySide6.QtCore import QObject, Signal

from ui.viewmodels.base import BaseViewModel
from ui.viewmodels.models_tab_vm import ModelsTabViewModel
from ui.viewmodels.pipeline_vm import PipelineViewModel
from ui.workers import ImportWarmupWorker, ModelWarmupWorker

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
        self._model_warmup: ModelWarmupWorker | None = None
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
        """Start import, executor, and model warmup once (UI startup)."""
        if self._background_warmup_started:
            return
        self._background_warmup_started = True
        self._import_warmup = ImportWarmupWorker()
        self._import_warmup.setParent(self)
        self._import_warmup.start()
        self.pipeline._ensure_run_worker_started()
        self._begin_model_warmup()

    def _begin_model_warmup(self) -> None:
        """Preload every trained model into the tool caches so first runs are instant.

        Enumerates the manifest (metadata only, cheap) and hands the resulting
        ``(tool_name, preset)`` pairs to a background worker. Skipped in the no-ML
        dummy build; a machine with no trained models has nothing to warm.
        """
        from core import USE_DUMMY

        if USE_DUMMY:
            return
        pairs = self._all_model_warm_pairs()
        if not pairs:
            return
        self._model_warmup = ModelWarmupWorker(pairs)
        self._model_warmup.setParent(self)
        self._model_warmup.start()

    @staticmethod
    def _all_model_warm_pairs() -> list[tuple[str, str]]:
        """Every trained model as ``(tool_name, preset)``, grouped by module."""
        from core.models.presets import (
            ANOMALY_DETECTION_MODULE,
            OBJECT_DETECTION_MODULE,
            list_presets_for_module,
        )
        from core.tools.registry import ANOMALY_DETECTION_TOOL, OBJECT_DETECTION_TOOL

        pairs: list[tuple[str, str]] = []
        for module_id, tool_name in (
            (ANOMALY_DETECTION_MODULE, ANOMALY_DETECTION_TOOL),
            (OBJECT_DETECTION_MODULE, OBJECT_DETECTION_TOOL),
        ):
            for preset in list_presets_for_module(module_id):
                pairs.append((tool_name, preset))
        return pairs

    def drain_workers(self, *, timeout_ms: int = 3000) -> None:
        """Wait for pipeline and training background threads before exit."""
        if self._model_warmup is not None and self._model_warmup.isRunning():
            self._model_warmup.wait(timeout_ms)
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
        # A retrained/deleted/activated model may change what a preset resolves to,
        # so drop the process-wide model caches (mtime-keying already guards against
        # a rebuilt file at the same path, but a deleted entry must not linger).
        from core.tools.forgevision_tool import clear_forgevision_model_cache
        from core.tools.object_detection_tool import clear_object_detection_model_cache

        clear_forgevision_model_cache()
        clear_object_detection_model_cache()
        self.pipeline.invalidate_forgevision_models()

    def _relay_status_message(self, message: str) -> None:
        text = message.strip()
        if text:
            self.statusMessageChanged.emit(text)
