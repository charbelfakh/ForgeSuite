"""Central logging configuration for ForgeStation."""

from __future__ import annotations

import logging
import sys
from logging.handlers import RotatingFileHandler
from pathlib import Path

LOG_FORMAT = "%(asctime)s %(levelname)s [%(name)s] %(message)s"
MAX_BYTES = 5 * 1024 * 1024
BACKUP_COUNT = 3


def app_base_dir() -> Path:
    """Directory containing the app entry point (project root or exe folder)."""
    if getattr(sys, "frozen", False):
        return Path(sys.executable).resolve().parent
    # This module lives in core/, so the project root is one level up.
    return Path(__file__).resolve().parent.parent


def log_directory() -> Path:
    """Return the log directory.

    Uses ``./logs/`` beside the project root or frozen executable. This avoids
    adding ``platformdirs`` and keeps logs easy to find during dev and for
    portable PyInstaller builds without touching the user profile.
    """
    return app_base_dir() / "logs"


def setup_logging(level: int = logging.INFO) -> logging.Logger:
    """Configure root logging with rotating file + console handlers."""
    log_dir = log_directory()
    log_dir.mkdir(parents=True, exist_ok=True)
    log_path = log_dir / "forgestation.log"

    root = logging.getLogger()
    if root.handlers:
        return logging.getLogger("forgestation")

    root.setLevel(level)
    formatter = logging.Formatter(LOG_FORMAT)

    file_handler = RotatingFileHandler(
        log_path,
        maxBytes=MAX_BYTES,
        backupCount=BACKUP_COUNT,
        encoding="utf-8",
    )
    file_handler.setFormatter(formatter)
    root.addHandler(file_handler)

    console_handler = logging.StreamHandler(sys.stderr)
    console_handler.setFormatter(formatter)
    root.addHandler(console_handler)

    logger = logging.getLogger("forgestation")
    logger.info("Logging initialized at %s", log_path)
    return logger
