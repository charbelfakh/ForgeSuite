"""Tests for core.models.trainer_factory (Qt-free)."""

from __future__ import annotations

from pathlib import Path

import pytest

from core.models.trainer import DummyTrainer
from core.models.trainer_factory import _ModuleTrainer, create_trainer


def test_create_trainer_honors_use_dummy(monkeypatch, tmp_path: Path):
    monkeypatch.setattr("core.models.trainer_factory.USE_DUMMY", True)
    trainer = create_trainer(tmp_path / "models")
    assert isinstance(trainer, _ModuleTrainer)


def test_create_trainer_prefers_forgevision_when_available(monkeypatch, tmp_path: Path):
    monkeypatch.setattr("core.models.trainer_factory.USE_DUMMY", False)
    monkeypatch.setattr(
        "core.tools.forgevision_trainer.forgevision_available",
        lambda: True,
    )
    from core.tools.forgevision_trainer import ForgeVisionTrainer

    trainer = create_trainer(tmp_path / "models")
    assert isinstance(trainer, _ModuleTrainer)
    # Anomaly path still uses ForgeVision when available.
    from core.tools.forgevision_trainer import ForgeVisionTrainer

    assert isinstance(trainer._anomaly_trainer, ForgeVisionTrainer)


def test_create_trainer_falls_back_to_dummy(monkeypatch, tmp_path: Path):
    monkeypatch.setattr("core.models.trainer_factory.USE_DUMMY", False)
    monkeypatch.setattr(
        "core.tools.forgevision_trainer.forgevision_available",
        lambda: False,
    )
    trainer = create_trainer(tmp_path / "models")
    assert isinstance(trainer, _ModuleTrainer)
    assert isinstance(trainer._anomaly_trainer, DummyTrainer)
