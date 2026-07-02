"""Tests for logging_setup."""

from __future__ import annotations

import logging

from core.logging_setup import setup_logging


def test_setup_logging_creates_handlers_without_error(tmp_path, monkeypatch):
    monkeypatch.setattr("core.logging_setup.log_directory", lambda: tmp_path)

    root = logging.getLogger()
    for handler in list(root.handlers):
        root.removeHandler(handler)

    logger = setup_logging()
    assert logger.name == "forgestation"
    assert root.handlers

    logger.info("test log line")
    log_file = tmp_path / "forgestation.log"
    assert log_file.exists()
    assert "test log line" in log_file.read_text(encoding="utf-8")
