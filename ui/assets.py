"""Bundled asset path resolution and application icons."""

from __future__ import annotations

import sys
from pathlib import Path

from PySide6.QtGui import QIcon

from core.logging_setup import app_base_dir

# Fallback PNGs (banner exports) used only if the generated .ico is missing.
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


def _icon_from(*names: str) -> QIcon:
    """First existing file in *names* as a QIcon (multi-size for .ico)."""
    for name in names:
        path = asset_path(name)
        if path.exists():
            return QIcon(str(path))
    icon = QIcon()
    for name in _ICON_FILES:
        path = asset_path(name)
        if path.exists():
            icon.addFile(str(path))
    return icon


def app_window_icon() -> QIcon:
    """Window title-bar / taskbar icon: the mark only (orange hexagon + target).

    The dark-blue badge is stripped out (see scripts/make_ico.py) so the mark
    stays legible on a dark title bar instead of reading as a dark square. Falls
    back to the full badge if the mark icon is absent.
    """
    return _icon_from("forgestation_tab.ico", "forgestation.ico")


def app_badge_icon() -> QIcon:
    """Full rounded-square badge icon, for the About dialog and packaged .exe."""
    return _icon_from("forgestation.ico")
