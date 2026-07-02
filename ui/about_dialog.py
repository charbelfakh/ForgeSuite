"""Application "About" dialog — app identity, version, and credits."""

from __future__ import annotations

from PySide6.QtCore import Qt
from PySide6.QtWidgets import (
    QDialog,
    QDialogButtonBox,
    QHBoxLayout,
    QLabel,
    QVBoxLayout,
    QWidget,
)

from ui.app_settings import APP_VERSION, APPLICATION, ORGANIZATION
from ui.assets import app_badge_icon
from ui.theme import ACCENT, TEXT_MUTED, TEXT_SECONDARY

_DESCRIPTION = (
    "Offline desktop app for building and running 2D industrial "
    "visual-inspection pipelines. Drag modules onto a node graph, wire typed "
    "ports, run inference, and inspect results — no scripting required."
)
_COPYRIGHT = "© 2026 CharbelF"


def open_about_dialog(parent: QWidget | None = None) -> None:
    """Show the modal About dialog centred on *parent*."""
    AboutDialog(parent).exec()


class AboutDialog(QDialog):
    """Standard About box: logo, name, version, description, and credits."""

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setObjectName("aboutDialog")
        self.setWindowTitle(f"About {APPLICATION}")
        self.setModal(True)
        self.setMinimumWidth(420)

        root = QVBoxLayout(self)
        root.setContentsMargins(24, 24, 24, 20)
        root.setSpacing(16)

        header = QHBoxLayout()
        header.setSpacing(16)

        logo = QLabel()
        logo.setPixmap(app_badge_icon().pixmap(64, 64))
        header.addWidget(logo, 0, Qt.AlignTop)

        title_col = QVBoxLayout()
        title_col.setSpacing(2)
        name = QLabel(APPLICATION)
        name.setStyleSheet(f"font-size: 22px; font-weight: 600; color: {ACCENT};")
        version = QLabel(f"Version {APP_VERSION}")
        version.setStyleSheet(f"color: {TEXT_SECONDARY};")
        org = QLabel(f"by {ORGANIZATION}")
        org.setStyleSheet(f"color: {TEXT_MUTED};")
        title_col.addWidget(name)
        title_col.addWidget(version)
        title_col.addWidget(org)
        title_col.addStretch(1)
        header.addLayout(title_col, 1)
        root.addLayout(header)

        description = QLabel(_DESCRIPTION)
        description.setWordWrap(True)
        description.setStyleSheet(f"color: {TEXT_SECONDARY};")
        root.addWidget(description)

        credits = QLabel(
            f"{_COPYRIGHT}\n"
            "Licensed under the MIT License.\n"
            "Built with Python and PySide6 (Qt 6)."
        )
        credits.setStyleSheet(f"color: {TEXT_MUTED}; font-size: 11px;")
        root.addWidget(credits)

        buttons = QDialogButtonBox(QDialogButtonBox.Ok)
        buttons.accepted.connect(self.accept)
        root.addWidget(buttons)
