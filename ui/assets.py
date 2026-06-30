"""Bundled asset path resolution and application icons."""

from __future__ import annotations

import sys
from pathlib import Path

from PySide6.QtGui import QIcon

from core.logging_setup import app_base_dir

_ICON_FILES = (
    "forgestation_favicon.png",
    "forgestation_mark_only.png",
    "forgestation_app_icon.png",
)


def asset_path(name: str) -> Path:
    """Resolve a file under assets/ in dev and frozen PyInstaller builds."""
    if getattr(sys, "frozen", False):
        return Path(sys._MEIPASS) / "assets" / name
    return app_base_dir() / "assets" / name


def app_window_icon() -> QIcon:
    """Multi-size window/taskbar icon for QApplication and main windows."""
    ico_path = asset_path("forgestation.ico")
    if ico_path.exists():
        return QIcon(str(ico_path))

    icon = QIcon()
    for name in _ICON_FILES:
        path = asset_path(name)
        if path.exists():
            icon.addFile(str(path))
    return icon
