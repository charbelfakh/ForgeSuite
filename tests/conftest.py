"""Pytest configuration for the tests package directory."""

from __future__ import annotations

import os
import sys
from pathlib import Path

# Run Qt headless so the suite works on CI (no display) and does not pop windows
# locally. Set before any test imports PySide6; `setdefault` lets a developer
# override (e.g. QT_QPA_PLATFORM=windows) to watch a widget test interactively.
os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

# Force matplotlib's non-interactive Agg backend before anything imports it.
# forgevision pulls in matplotlib, which otherwise auto-selects the "qtagg"
# backend when PySide6 is present and creates Qt objects that collide with the
# app's own event loop. main.py guards the real app the same way.
os.environ.setdefault("MPLBACKEND", "Agg")

_TESTS_DIR = Path(__file__).resolve().parent
if str(_TESTS_DIR) not in sys.path:
    sys.path.insert(0, str(_TESTS_DIR))
