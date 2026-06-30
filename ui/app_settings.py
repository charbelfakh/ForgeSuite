"""Persistent UI settings via QSettings."""

from __future__ import annotations

from typing import Optional

from PySide6.QtCore import QSettings
from PySide6.QtWidgets import QComboBox, QDoubleSpinBox, QMainWindow

ORGANIZATION = "ForgeVision"
APPLICATION = "ForgeStation"


def create_settings(scope_path: str | None = None) -> QSettings:
    """Create QSettings, optionally isolated to an INI file (for tests)."""
    if scope_path is not None:
        QSettings.setPath(QSettings.Format.IniFormat, QSettings.Scope.UserScope, scope_path)
    return QSettings(ORGANIZATION, APPLICATION)


class AppSettings:
    KEY_FOLDER = "ui/last_folder"
    KEY_TOOL = "ui/tool"
    KEY_PRESET = "ui/preset"
    KEY_THRESHOLD = "ui/threshold"
    KEY_GEOMETRY = "ui/geometry"
    KEY_PIPELINE_RUN_DELAY_MS = "ui/pipeline_run_delay_ms"

    def __init__(self, settings: QSettings | None = None):
        self._settings = settings or create_settings()

    @property
    def settings(self) -> QSettings:
        return self._settings

    def get_last_folder(self) -> str:
        return self._settings.value(self.KEY_FOLDER, "", str)

    def set_last_folder(self, folder: str) -> None:
        self._settings.setValue(self.KEY_FOLDER, folder)

    def get_tool(self) -> str:
        return self._settings.value(self.KEY_TOOL, "", str)

    def set_tool(self, tool: str) -> None:
        self._settings.setValue(self.KEY_TOOL, tool)

    def get_preset(self) -> str:
        return self._settings.value(self.KEY_PRESET, "", str)

    def set_preset(self, preset: str) -> None:
        self._settings.setValue(self.KEY_PRESET, preset)

    def get_threshold(self) -> Optional[float]:
        value = self._settings.value(self.KEY_THRESHOLD)
        if value is None or value == "":
            return None
        return float(value)

    def set_threshold(self, threshold: float) -> None:
        self._settings.setValue(self.KEY_THRESHOLD, threshold)

    def get_pipeline_run_delay_ms(self) -> int:
        value = self._settings.value(self.KEY_PIPELINE_RUN_DELAY_MS, 0)
        try:
            return max(0, int(value))
        except (TypeError, ValueError):
            return 0

    def set_pipeline_run_delay_ms(self, delay_ms: int) -> None:
        self._settings.setValue(self.KEY_PIPELINE_RUN_DELAY_MS, max(0, int(delay_ms)))

    def save_window(self, window: QMainWindow) -> None:
        self._settings.setValue(self.KEY_GEOMETRY, window.saveGeometry())

    def restore_window(self, window: QMainWindow, default_width: int, default_height: int) -> None:
        geometry = self._settings.value(self.KEY_GEOMETRY)
        if geometry:
            window.restoreGeometry(geometry)
        else:
            window.resize(default_width, default_height)

    def save_from_controls(
        self,
        *,
        folder: str,
        tool_combo: QComboBox,
        preset_combo: QComboBox,
        threshold_spin: QDoubleSpinBox,
        window: QMainWindow,
    ) -> None:
        self.set_last_folder(folder)
        self.set_tool(tool_combo.currentText())
        self.set_preset(preset_combo.currentText())
        self.set_threshold(threshold_spin.value())
        self.save_window(window)
        self._settings.sync()
