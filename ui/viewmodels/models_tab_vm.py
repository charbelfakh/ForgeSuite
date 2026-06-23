"""ViewModel for the Models tab (registry + background training)."""

from __future__ import annotations

import logging
import uuid
from collections.abc import Callable
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path

from PySide6.QtCore import QObject, Signal

from core.models.modules import (
    list_trainable_module_ids,
    method_label,
    methods_for_module,
    module_label,
    normalize_method_id,
    normalize_module_id,
)
from core.models.paths import collect_image_paths
from core.models.records import ModelRecord, TrainConfig, TrainResult
from core.models.locations import models_root, thresholds_path
from core.models.store import ModelStore, ModelStoreError
from core.models.trainer import Trainer
from core.models.trainer_factory import create_trainer
from ui.training_worker import TrainingWorker
from ui.viewmodels.base import BaseViewModel

LOG = logging.getLogger("forgestation")


@dataclass
class _TrainingContext:
    record_id: str
    name: str
    category: str
    method: str
    source_path: str
    params: dict
    is_retrain: bool


class ModelsTabViewModel(BaseViewModel):
    """State and orchestration for the trained-model registry tab."""

    modelsChanged = Signal()
    selectionChanged = Signal(str)
    activeChanged = Signal(str)
    actionsEnabledChanged = Signal(bool)
    trainingStarted = Signal()
    trainingProgress = Signal(int)
    trainingMessage = Signal(str)
    trainingFinished = Signal(bool, str)
    errorOccurred = Signal(str)
    statusMessage = Signal(str)
    registryChanged = Signal()
    setActivePromptRequested = Signal(str, str, str)

    def __init__(
        self,
        *,
        models_root_path: Path | None = None,
        trainer_factory: Callable[[Path], Trainer] | None = None,
        parent: QObject | None = None,
    ):
        super().__init__(parent)
        root = Path(models_root_path or models_root())
        self._models_root = root
        self._trainer_factory = trainer_factory or create_trainer
        self._store = ModelStore(
            root / "manifest.json",
            thresholds_path(root.parent),
        )
        self._models: list[ModelRecord] = []
        self._selected_id: str | None = None
        self._training_context: _TrainingContext | None = None
        self._actions_enabled = True
        self.load_models()

    @property
    def actions_enabled(self) -> bool:
        return self._actions_enabled

    @property
    def models(self) -> list[ModelRecord]:
        return list(self._models)

    @property
    def selected_id(self) -> str | None:
        return self._selected_id

    @property
    def selected_record(self) -> ModelRecord | None:
        if not self._selected_id:
            return None
        return self._store.get(self._selected_id)

    @property
    def is_training(self) -> bool:
        return self.running_worker() is not None

    def load_models(self) -> None:
        self._store.reload()
        self._models = self._store.list_models()
        self.modelsChanged.emit()

    def select(self, record_id: str) -> None:
        normalized = record_id.strip() or None
        if normalized == self._selected_id:
            return
        self._selected_id = normalized
        self.selectionChanged.emit(record_id)

    def set_active(self, record_id: str) -> None:
        try:
            self._store.set_active(record_id)
            self.load_models()
            record = self._store.get(record_id)
            if record is not None:
                self.statusMessage.emit(f"Active model set — {record.key}")
            self.activeChanged.emit(record_id)
            self.registryChanged.emit()
        except Exception as exc:
            LOG.error("Set active failed", exc_info=True)
            self.errorOccurred.emit(str(exc))

    def delete(self, record_id: str) -> None:
        record = self._store.get(record_id)
        if record is None:
            self.errorOccurred.emit(f"Unknown model id: {record_id!r}")
            return
        try:
            self._store.delete(record_id)
            if self._selected_id == record_id:
                self.select("")
            self.load_models()
            self.statusMessage.emit(f"Deleted model — {record.name}")
        except Exception as exc:
            LOG.error("Delete model failed", exc_info=True)
            self.errorOccurred.emit(str(exc))

    def train_new(self, config: TrainConfig, *, source_path: str) -> None:
        record_id = str(uuid.uuid4())
        if config.params.get("model_id"):
            record_id = str(config.params["model_id"])
        self._start_training(
            config,
            context=_TrainingContext(
                record_id=record_id,
                name=config.name,
                category=config.category,
                method=config.method,
                source_path=source_path,
                params=dict(config.params),
                is_retrain=False,
            ),
        )

    def retrain(self, record_id: str, config: TrainConfig, *, source_path: str) -> None:
        self._start_training(
            config,
            context=_TrainingContext(
                record_id=record_id,
                name=config.name,
                category=config.category,
                method=config.method,
                source_path=source_path,
                params=dict(config.params),
                is_retrain=True,
            ),
        )

    def find_record_by_name(
        self,
        name: str,
        *,
        exclude_id: str | None = None,
    ) -> ModelRecord | None:
        return self._store.find_by_name(name, exclude_id=exclude_id)

    def list_trainable_modules(self) -> list[str]:
        return list_trainable_module_ids()

    def module_display_name(self, module_id: str) -> str:
        return module_label(module_id)

    def methods_for_module(self, module_id: str) -> list[str]:
        return methods_for_module(module_id)

    def method_display_name(self, method_id: str, *, module_id: str) -> str:
        return method_label(method_id, module_id=module_id)

    def normalize_module(self, value: str) -> str:
        return normalize_module_id(value)

    def normalize_method(self, module_id: str, method: str) -> str:
        return normalize_method_id(module_id, method)

    def collect_training_images(self, folder: str) -> list[str]:
        return collect_image_paths(folder)

    def _start_training(self, config: TrainConfig, *, context: _TrainingContext) -> None:
        if self.is_training:
            self.errorOccurred.emit("Training is already in progress.")
            return

        trainer = self._trainer_factory(self._models_root)
        self._training_context = context
        self._set_actions_enabled(False)
        self.trainingMessage.emit("Starting training…")
        self.trainingProgress.emit(0)
        self.trainingStarted.emit()
        self.statusMessage.emit("Training started…")

        worker = TrainingWorker(trainer, config)
        self._run_thread_worker(
            worker,
            run_slot=worker.run,
            progress_slot=self._on_training_progress,
            finished_slot=self._on_training_finished,
            failed_slot=self._on_training_failed,
        )

    def _on_training_progress(self, percent: int, message: str) -> None:
        self.trainingProgress.emit(percent)
        self.trainingMessage.emit(message)

    def _set_actions_enabled(self, enabled: bool) -> None:
        if enabled == self._actions_enabled:
            return
        self._actions_enabled = enabled
        self.actionsEnabledChanged.emit(enabled)

    def _on_training_finished(self, result: TrainResult) -> None:
        context = self._training_context
        if context is None:
            LOG.error("Training finished but session context was missing")
            self.trainingMessage.emit("")
            self._set_actions_enabled(True)
            self.trainingFinished.emit(False, "Training session context was missing")
            return
        self._complete_training(result, context)

    def _complete_training(self, result: TrainResult, context: _TrainingContext) -> None:
        self._training_context = None
        self.trainingMessage.emit("")

        record = ModelRecord(
            id=context.record_id,
            name=context.name,
            method=context.method,
            category=context.category,
            created_at=datetime.now(timezone.utc),
            num_train_images=result.num_images,
            threshold=result.suggested_threshold,
            weights_path=result.weights_path,
            source_data_path=context.source_path,
            params=dict(context.params),
            metrics=dict(result.metrics),
            classes=[
                str(name)
                for name in (result.metrics.get("classes") or [])
            ],
            is_active=False,
            task=str(
                result.metrics.get("task")
                or context.params.get("task")
                or "detect"
            ),
        )

        try:
            if context.is_retrain:
                existing = self._store.get(context.record_id)
                if existing is not None:
                    record.is_active = existing.is_active
                self._store.update(record)
            else:
                self._store.add(record)
        except Exception as exc:
            LOG.error("Failed to persist trained model", exc_info=True)
            self._set_actions_enabled(True)
            self.trainingFinished.emit(False, f"Could not save model record:\n{exc}")
            return

        self.load_models()
        self._set_actions_enabled(True)
        self.statusMessage.emit(f"Training finished — {record.name}")
        self.registryChanged.emit()
        self.trainingFinished.emit(True, record.name)
        LOG.info("Model record saved id=%s name=%s", record.id, record.name)
        self.setActivePromptRequested.emit(record.id, record.name, record.key)

    def _on_training_failed(self, message: str) -> None:
        self._show_training_failure(message)

    def _show_training_failure(self, message: str) -> None:
        self._training_context = None
        self.trainingMessage.emit("")
        self._set_actions_enabled(True)
        LOG.error("Training failed: %s", message)
        self.statusMessage.emit("Training failed")
        self.trainingFinished.emit(False, message)
