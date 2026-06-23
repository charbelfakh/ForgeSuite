"""Qt-free model registry and training abstractions."""

from core.models.records import ModelRecord, TrainConfig, TrainResult
from core.models.resolver import ActiveModelResolution, resolve_active_model
from core.models.store import ModelStore
from core.models.trainer import DummyTrainer, Trainer

__all__ = [
    "ActiveModelResolution",
    "DummyTrainer",
    "ModelRecord",
    "ModelStore",
    "TrainConfig",
    "TrainResult",
    "Trainer",
    "resolve_active_model",
]
