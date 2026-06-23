"""
ForgeStation — pipeline-first desktop shell.

Run:
    pip install PySide6 numpy opencv-python
    python main.py
"""

from __future__ import annotations

import logging
import sys

from PySide6.QtGui import QIcon
from PySide6.QtWidgets import QApplication

from app_settings import APPLICATION, ORGANIZATION
from logging_setup import app_base_dir, setup_logging
from ui.main_window import MainWindow, asset_path
from ui.theme import apply_theme

LOG = logging.getLogger("forgestation")


def main():
    setup_logging()
    app = QApplication(sys.argv)
    apply_theme(app)
    app.setOrganizationName(ORGANIZATION)
    app.setApplicationName(APPLICATION)
    icon_path = asset_path("forgestation.png")
    if icon_path.exists():
        app.setWindowIcon(QIcon(str(icon_path)))
    LOG.info("Starting ForgeStation")
    win = MainWindow()
    win.show()
    sys.exit(app.exec())


if __name__ == "__main__":
    main()
