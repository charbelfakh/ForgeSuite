"""Tests for ForgeVisionTrainer (Qt-free)."""

from __future__ import annotations

import importlib.util
import os
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from core.models.records import TrainConfig
from core.tools.forgevision_trainer import (
    ForgeVisionTrainer,
    forgevision_available,
    suggest_threshold_from_scores,
)

FORGEVISION_INTEGRATION = forgevision_available()


def test_suggest_threshold_patchcore_uses_percentile():
    scores = [0.1, 0.2, 0.3, 0.4, 1.0]
    threshold = suggest_threshold_from_scores(scores, "patchcore", percentile=80.0)
    assert threshold == pytest.approx(float(np.percentile(scores, 80.0)))


def test_suggest_threshold_autoencoder_uses_mean_plus_k_std():
    scores = [0.1, 0.2, 0.3, 0.4]
    threshold = suggest_threshold_from_scores(scores, "autoencoder", k_std=3.0)
    assert threshold == pytest.approx(float(np.mean(scores) + 3.0 * np.std(scores)))


def test_suggest_threshold_empty_returns_fallback():
    assert suggest_threshold_from_scores([], "patchcore") == pytest.approx(0.5)


def test_forgevision_trainer_raises_without_forgevision(tmp_path: Path, monkeypatch):
    monkeypatch.setattr(
        "core.tools.forgevision_trainer.forgevision_available",
        lambda: False,
    )
    trainer = ForgeVisionTrainer(output_root=tmp_path / "models")
    config = TrainConfig(
        name="missing_fv",
        method="patchcore",
        category="bottle",
        image_paths=["/missing.png"],
    )
    with pytest.raises(ImportError, match="forgevision"):
        trainer.train(config, lambda _p, _m: None)


@pytest.fixture
def tiny_train_images(tmp_path: Path) -> list[str]:
    paths: list[str] = []
    rng = np.random.default_rng(42)
    for index in range(3):
        arr = rng.integers(0, 255, size=(64, 64, 3), dtype=np.uint8)
        path = tmp_path / f"good_{index}.png"
        Image.fromarray(arr).save(path)
        paths.append(str(path))
    return paths


@pytest.mark.skipif(not FORGEVISION_INTEGRATION, reason="forgevision/torch not installed")
@pytest.mark.parametrize("method", ["patchwork", "autoencoder"])
def test_forgevision_trainer_integration(
    tmp_path: Path,
    tiny_train_images: list[str],
    method: str,
):
    prev_device = os.environ.get("FORGEVISION_DEVICE")
    os.environ["FORGEVISION_DEVICE"] = "cpu"
    trainer = ForgeVisionTrainer(output_root=tmp_path / "models")
    params = {
        "model_id": f"integration-{method}",
        "image_size": 64,
        "batch_size": 2,
        "epochs": 1,
        "coreset_ratio": 0.5,
    }
    config = TrainConfig(
        name=f"integration_{method}",
        method=method,
        category="test_module",
        image_paths=tiny_train_images,
        params=params,
    )
    seen: list[tuple[int, str]] = []

    def progress(percent: int, message: str) -> None:
        if seen:
            assert percent >= seen[-1][0]
        seen.append((percent, message))

    try:
        result = trainer.train(config, progress)
    finally:
        if prev_device is None:
            os.environ.pop("FORGEVISION_DEVICE", None)
        else:
            os.environ["FORGEVISION_DEVICE"] = prev_device

    assert seen[-1][0] == 100
    assert result.num_images == len(tiny_train_images)
    assert result.suggested_threshold > 0.0
    assert result.metrics["trainer"] == "forgevision"
    assert result.metrics["method"] == method
    assert Path(result.weights_path).exists()
    assert Path(result.weights_path).suffix == ".pth"

    if method == "autoencoder":
        assert "final_loss" in result.metrics
        assert any("epoch 1/1" in message for _pct, message in seen)
    else:
        assert any("Extracted features" in message for _pct, message in seen)


@pytest.mark.skipif(
    FORGEVISION_INTEGRATION,
    reason="only meaningful when forgevision is absent",
)
def test_integration_skipped_when_forgevision_missing():
    assert importlib.util.find_spec("forgevision") is None or importlib.util.find_spec("torch") is None
