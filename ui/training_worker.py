"""
Background training worker — QObject moved onto a QThread.

The worker-object pattern keeps slow Qt-free training off the UI thread:
  1. TrainingWorker (QObject) lives on the worker thread after moveToThread().
  2. QThread.started → worker.run() executes train() there.
  3. progress / finished / failed signals cross back to the UI thread safely.

Never touch widgets from run(); emit signals only.
"""

from __future__ import annotations

import logging

from PySide6.QtCore import QObject, Signal

from core.models.records import TrainConfig, TrainResult
from core.models.trainer import Trainer

LOG = logging.getLogger("forgestation")


class TrainingWorker(QObject):
    progress = Signal(int, str)
    finished = Signal(object)  # TrainResult
    failed = Signal(str)

    def __init__(self, trainer: Trainer, config: TrainConfig):
        super().__init__()
        self._trainer = trainer
        self._config = config

    def run(self) -> None:
        try:
            LOG.info(
                "Training started name=%s method=%s category=%s images=%d",
                self._config.name,
                self._config.method,
                self._config.category,
                len(self._config.image_paths),
            )

            def on_progress(percent: int, message: str) -> None:
                self.progress.emit(percent, message)

            result = self._trainer.train(self._config, on_progress)
            LOG.info(
                "Training finished weights=%s threshold=%.6f duration=%.2fs",
                result.weights_path,
                result.suggested_threshold,
                result.duration_s,
            )
            self.finished.emit(result)
        except Exception as exc:
            LOG.error(
                "Training failed name=%s method=%s category=%s",
                self._config.name,
                self._config.method,
                self._config.category,
                exc_info=True,
            )
            self.failed.emit(f"{type(exc).__name__}: {exc}")
