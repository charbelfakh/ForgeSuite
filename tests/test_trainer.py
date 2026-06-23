"""Tests for core.models.trainer (Qt-free)."""

from __future__ import annotations

from pathlib import Path

import pytest

from core.models.records import TrainConfig
from core.models.trainer import DummyTrainer


def test_dummy_trainer_progress_is_monotonic_and_reaches_100(tmp_path: Path):
    trainer = DummyTrainer(output_root=tmp_path / "models")
    config = TrainConfig(
        name="test_model",
        method="patchcore",
        category="bottle",
        image_paths=["/a.png", "/b.png"],
        params={"model_id": "train-1", "suggested_threshold": 0.33},
    )
    seen: list[int] = []

    def progress(percent: int, message: str) -> None:
        seen.append(percent)
        assert isinstance(message, str) and message

    result = trainer.train(config, progress)

    assert seen == [0, 25, 50, 75, 100]
    assert result.num_images == 2
    assert result.suggested_threshold == pytest.approx(0.33)
    assert result.duration_s >= 0.0
    assert result.metrics["trainer"] == "dummy"
    assert Path(result.weights_path).exists()
    assert Path(result.weights_path).read_bytes() == b"DUMMY_WEIGHTS"


def test_dummy_trainer_failure_surfaces_cleanly(tmp_path: Path):
    trainer = DummyTrainer(output_root=tmp_path / "models")
    config = TrainConfig(
        name="fail_model",
        method="autoencoder",
        category="cable",
        image_paths=["/only.png"],
        params={"fail": True},
    )

    with pytest.raises(RuntimeError, match="simulated failure"):
        trainer.train(config, lambda _p, _m: None)
