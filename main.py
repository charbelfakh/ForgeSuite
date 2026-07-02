"""
ForgeStation — pipeline-first desktop shell.

Run:
    pip install PySide6 numpy opencv-python
    python main.py
"""

from __future__ import annotations

import logging
import sys

from PySide6.QtWidgets import QApplication

from core.logging_setup import setup_logging
from ui.app_settings import APP_VERSION, APPLICATION, ORGANIZATION
from ui.assets import app_window_icon
from ui.main_window import MainWindow
from ui.theme import apply_theme

LOG = logging.getLogger("forgestation")


def _preload_matplotlib_backend() -> None:
    """Import matplotlib with a headless backend on the main thread, up front.

    forgevision imports matplotlib while loading an anomaly model, and that load
    runs in a worker thread. Importing matplotlib for the first time inside a
    thread makes ``matplotlib.use()`` crash with a partially-initialized
    ``matplotlib.pyplot`` (circular import). Doing it here, before any worker
    starts, makes the later in-thread import a harmless no-op.
    """
    try:
        import matplotlib

        matplotlib.use("Agg")
        # Fully initialise pyplot here so the worker's import is a no-op and never
        # observes a partially-initialised module.
        import matplotlib.pyplot  # noqa: F401
    except Exception:  # matplotlib is a transitive, best-effort dependency
        LOG.debug("matplotlib backend preload skipped", exc_info=True)


def main():
    setup_logging()
    _preload_matplotlib_backend()
    app = QApplication(sys.argv)
    apply_theme(app)
    app.setOrganizationName(ORGANIZATION)
    app.setApplicationName(APPLICATION)
    app.setApplicationVersion(APP_VERSION)
    app.setWindowIcon(app_window_icon())
    LOG.info("Starting ForgeStation")
    win = MainWindow()
    win.show()
    sys.exit(app.exec())


if __name__ == "__main__":
    main()
