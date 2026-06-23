"""Dataclasses for trained model records and training I/O."""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime


@dataclass
class ModelRecord:
    id: str
    name: str
    method: str
    category: str
    created_at: datetime
    num_train_images: int
    threshold: float
    weights_path: str
    source_data_path: str | None
    params: dict = field(default_factory=dict)
    metrics: dict = field(default_factory=dict)
    classes: list[str] = field(default_factory=list)
    is_active: bool = False
    task: str = "detect"

    @property
    def key(self) -> str:
        return f"{self.category}::{self.method}"


@dataclass
class TrainConfig:
    name: str
    method: str
    category: str
    image_paths: list[str]
    params: dict = field(default_factory=dict)


@dataclass
class TrainResult:
    weights_path: str
    suggested_threshold: float
    num_images: int
    metrics: dict
    duration_s: float
