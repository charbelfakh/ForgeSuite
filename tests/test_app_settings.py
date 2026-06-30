"""Tests for QSettings persistence helpers."""

from __future__ import annotations

import pytest

from ui.app_settings import AppSettings, create_settings


def test_settings_threshold_round_trip(tmp_path):
    scope = str(tmp_path)
    settings_a = AppSettings(create_settings(scope))
    settings_a.set_threshold(0.123456)
    settings_a.settings.sync()

    settings_b = AppSettings(create_settings(scope))
    assert settings_b.get_threshold() == pytest.approx(0.123456)


def test_settings_folder_tool_preset_round_trip(tmp_path):
    scope = str(tmp_path)
    settings_a = AppSettings(create_settings(scope))
    settings_a.set_last_folder(r"C:\images\batch1")
    settings_a.set_tool("ForgeVision")
    settings_a.set_preset("bottle::patchcore")
    settings_a.settings.sync()

    settings_b = AppSettings(create_settings(scope))
    assert settings_b.get_last_folder() == r"C:\images\batch1"
    assert settings_b.get_tool() == "ForgeVision"
    assert settings_b.get_preset() == "bottle::patchcore"
