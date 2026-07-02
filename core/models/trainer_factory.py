"""Select the appropriate Trainer implementation (Qt-free)."""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path

from core import USE_DUMMY
from core.models.modules import normalize_record_fields, resolve_backend
from core.models.records import TrainConfig, TrainResult
from core.models.trainer import DummyTrainer, Trainer


class _ModuleTrainer:
    """Dispatch training to the backend registered for each trainable module."""

    def __init__(self, *, trainers_by_backend: dict[str, Trainer]):
        self._trainers_by_backend = dict(trainers_by_backend)

    @property
    def _anomaly_trainer(self) -> Trainer:
        return self._trainers_by_backend["forgevision"]

    @property
    def _detection_trainer(self) -> Trainer:
        return self._trainers_by_backend["yolo"]

    def train(
        self,
        config: TrainConfig,
        progress: Callable[[int, str], None],
    ) -> TrainResult:
        module_id, method_id = normalize_record_fields(
            category=config.category,
            method=config.method,
        )
        backend = resolve_backend(module_id, method_id)
        try:
            trainer = self._trainers_by_backend[backend.backend_id]
        except KeyError as exc:
            raise ValueError(
                f"No trainer registered for backend {backend.backend_id!r}"
            ) from exc
        return trainer.train(config, progress)


def create_trainer(output_root: Path | str) -> Trainer:
    """
    Return a Trainer for the current environment.

    USE_DUMMY forces dummy trainers. Otherwise backend-specific trainers are used
    when their dependencies are importable; dummy trainers are the fallback.
    """
    root = Path(output_root)
    if USE_DUMMY:
        from core.tools.yolo_trainer import DummyDetectionTrainer

        return _ModuleTrainer(
            trainers_by_backend={
                "forgevision": DummyTrainer(root),
                "yolo": DummyDetectionTrainer(root),
            },
        )

    from core.tools.forgevision_trainer import ForgeVisionTrainer, forgevision_available
    from core.tools.yolo_trainer import (
        DummyDetectionTrainer,
        YoloTrainer,
        ultralytics_available,
    )

    forgevision_trainer: Trainer = (
        ForgeVisionTrainer(root, device="cpu")
        if forgevision_available()
        else DummyTrainer(root)
    )
    yolo_trainer: Trainer = (
        YoloTrainer(root, device="cpu")
        if ultralytics_available()
        else DummyDetectionTrainer(root)
    )
    return _ModuleTrainer(
        trainers_by_backend={
            "forgevision": forgevision_trainer,
            "yolo": yolo_trainer,
        },
    )
