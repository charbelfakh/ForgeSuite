"""Training protocol and dummy implementation (Qt-free, no PyTorch)."""

from __future__ import annotations

import time
import uuid
from collections.abc import Callable
from pathlib import Path
from typing import Protocol

from core.models.records import TrainConfig, TrainResult


class Trainer(Protocol):
    def train(
        self,
        config: TrainConfig,
        progress: Callable[[int, str], None],
    ) -> TrainResult: ...


class DummyTrainer:
    """Deterministic stand-in trainer for tests and offline development."""

    def __init__(self, output_root: Path | str = "models"):
        self._output_root = Path(output_root)

    def train(
        self,
        config: TrainConfig,
        progress: Callable[[int, str], None],
    ) -> TrainResult:
        if config.params.get("fail"):
            raise RuntimeError("DummyTrainer simulated failure")

        model_id = str(config.params.get("model_id") or uuid.uuid4())
        started = time.perf_counter()

        ticks = [
            (0, "Preparing training data"),
            (25, "Building feature bank"),
            (50, "Computing scores"),
            (75, "Suggesting threshold"),
            (100, "Finalizing weights"),
        ]
        last_percent = -1
        for percent, message in ticks:
            if percent < last_percent:
                raise RuntimeError("progress must be monotonic")
            progress(percent, message)
            last_percent = percent

        out_dir = self._output_root / model_id
        out_dir.mkdir(parents=True, exist_ok=True)
        weights_path = out_dir / "weights.bin"
        weights_path.write_bytes(b"DUMMY_WEIGHTS")

        duration_s = time.perf_counter() - started
        num_images = len(config.image_paths)
        suggested_threshold = float(config.params.get("suggested_threshold", 0.42))

        return TrainResult(
            weights_path=str(weights_path),
            suggested_threshold=suggested_threshold,
            num_images=num_images,
            metrics={
                "trainer": "dummy",
                "method": config.method,
                "category": config.category,
            },
            duration_s=duration_s,
        )
