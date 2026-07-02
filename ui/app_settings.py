"""Persistent UI settings via QSettings."""

from __future__ import annotations

import json
import os
from typing import Optional

from PySide6.QtCore import QSettings
from PySide6.QtWidgets import QMainWindow

ORGANIZATION = "ForgeVision"
APPLICATION = "ForgeStation"
APP_VERSION = "1.0.0"


def create_settings(scope_path: str | None = None) -> QSettings:
    """Create QSettings, optionally isolated to an INI file (for tests).

    With a *scope_path* the store is a standalone INI file inside that directory,
    which isolates it from the real per-user settings on every platform. (A plain
    ``QSettings(ORG, APP)`` uses the native backend — the Windows registry — so
    ``setPath`` alone would not isolate anything there.)
    """
    if scope_path is not None:
        ini_path = os.path.join(scope_path, f"{APPLICATION}.ini")
        return QSettings(ini_path, QSettings.Format.IniFormat)
    return QSettings(ORGANIZATION, APPLICATION)


class AppSettings:
    KEY_FOLDER = "ui/last_folder"
    KEY_TOOL = "ui/tool"
    KEY_PRESET = "ui/preset"
    KEY_THRESHOLD = "ui/threshold"
    KEY_GEOMETRY = "ui/geometry"
    KEY_PIPELINE_RUN_DELAY_MS = "ui/pipeline_run_delay_ms"
    KEY_PIPELINE_WORKSPACE = "ui/pipelines"
    KEY_ASSISTANT_MODEL = "assistant/model"
    KEY_ASSISTANT_EFFORT = "assistant/effort"
    KEY_ASSISTANT_MODE = "assistant/mode"

    DEFAULT_ASSISTANT_MODEL = "claude-haiku-4-5-20251001"
    DEFAULT_ASSISTANT_EFFORT = "high"
    # Conservative default: the assistant confirms canvas edits and runs.
    DEFAULT_ASSISTANT_MODE = "ask"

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

    def get_pipeline_workspace(self) -> Optional[dict]:
        """Return the persisted multi-pipeline workspace, or ``None`` if unset."""
        raw = self._settings.value(self.KEY_PIPELINE_WORKSPACE, "", str)
        if not raw:
            return None
        try:
            state = json.loads(raw)
        except (ValueError, TypeError):
            return None
        return state if isinstance(state, dict) else None

    def set_pipeline_workspace(self, state: dict) -> None:
        """Persist the multi-pipeline workspace (list of open pipelines + active)."""
        self._settings.setValue(self.KEY_PIPELINE_WORKSPACE, json.dumps(state))

    def get_assistant_model(self) -> str:
        return self._settings.value(
            self.KEY_ASSISTANT_MODEL, self.DEFAULT_ASSISTANT_MODEL, str
        )

    def set_assistant_model(self, model: str) -> None:
        self._settings.setValue(self.KEY_ASSISTANT_MODEL, model or self.DEFAULT_ASSISTANT_MODEL)
        self._settings.sync()

    def get_assistant_effort(self) -> str:
        return self._settings.value(
            self.KEY_ASSISTANT_EFFORT, self.DEFAULT_ASSISTANT_EFFORT, str
        )

    def set_assistant_effort(self, effort: str) -> None:
        self._settings.setValue(self.KEY_ASSISTANT_EFFORT, effort or self.DEFAULT_ASSISTANT_EFFORT)
        self._settings.sync()

    def get_assistant_mode(self) -> str:
        return self._settings.value(
            self.KEY_ASSISTANT_MODE, self.DEFAULT_ASSISTANT_MODE, str
        )

    def set_assistant_mode(self, mode: str) -> None:
        self._settings.setValue(self.KEY_ASSISTANT_MODE, mode or self.DEFAULT_ASSISTANT_MODE)
        self._settings.sync()

    def save_window(self, window: QMainWindow) -> None:
        self._settings.setValue(self.KEY_GEOMETRY, window.saveGeometry())

    def restore_window(self, window: QMainWindow, default_width: int, default_height: int) -> None:
        geometry = self._settings.value(self.KEY_GEOMETRY)
        if geometry:
            window.restoreGeometry(geometry)
        else:
            window.resize(default_width, default_height)
